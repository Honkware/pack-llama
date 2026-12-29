"""Allocation anchors, block-KL disaggregation, lm_head gating, and MoE hybrid recipes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..core.specs import ModelTopology
from .milp import (
    _EMPIRICAL_EXL3_RD,
    _EXPERT_IDX_RE,
    _STANDARD_EXL3_BITS,
    VALID_EXL3_BITS,
    AllocationSolution,
    TensorGroupSens,
    _apply_hybrid_full_attn_floor,
    default_allowed_bits,
    generate_recipe,
    solve_joint_milp,
    write_recipe_yaml,
)


def shrink_per_tensor_alpha(
    raw_alpha: float | None,
    median_alpha: float,
    *,
    shrinkage: float = 0.5,
    lo: float = 1.2,
    hi: float = 2.6,
) -> float:
    """Empirical-Bayes / James-Stein shrink a 2-point per-tensor R-D slope toward the global median."""
    base = max(lo, min(hi, float(median_alpha)))
    if raw_alpha is None or not math.isfinite(float(raw_alpha)):
        return base
    w = max(0.0, min(1.0, float(shrinkage)))
    blended = (1.0 - w) * float(raw_alpha) + w * base
    return max(lo, min(hi, blended))


def _estimate_scalar_rfn_anchor(
    weight: Any,
    *,
    su: Any | None = None,
    had_k: int = 128,
    base_rfn: float = 0.15,
    min_mult: float = 0.5,
    max_mult: float = 2.5,
) -> float:
    """Lightweight outlier-aware Hadamard scalar RFN anchor capturing heavy-tailed weights (~5 ms/tensor)."""
    import torch

    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return float(base_rfn)
    k, n = w.shape
    # Sample up to 64 columns for fast kurtosis/crest estimation without allocating full copies.
    step = max(1, n // 64)
    ws = w[:, ::step]
    if su is not None and su.numel() == k:
        ws = ws * su.detach().to(device=ws.device, dtype=torch.float32).view(k, 1)
    if k >= had_k and k % had_k == 0:
        blk = ws.view(k // had_k, had_k, -1)
        rms = blk.square().mean(dim=1).clamp(min=1e-12).sqrt()
        peak = blk.abs().amax(dim=1)
        crest = float((peak / rms).mean().item())
    else:
        rms_v = float(ws.square().mean().clamp(min=1e-12).sqrt().item())
        crest = float(ws.abs().amax().item()) / rms_v
    # Typical Gaussian Hadamard-rotated block-128 crest factor is ~2.8; super-weights push it higher.
    ratio = crest / 2.8
    mult = max(float(min_mult), min(float(max_mult), ratio))
    return float(base_rfn) * mult


def _block_group_key(linear_name: str) -> str:
    """Group decoder linears into coarse functional blocks (layer.self_attn / layer.mlp / layer.conv / layer.experts)."""
    parts = linear_name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers":
        # e.g. model.layers.0.self_attn.q_proj -> model.layers.0.self_attn
        # e.g. model.layers.2.feed_forward.experts.3.w1 -> model.layers.2.feed_forward.experts
        if len(parts) >= 5 and parts[4] == "experts":
            return ".".join(parts[:5])
        return ".".join(parts[:4])
    if (
        len(parts) >= 5
        and parts[0] == "model"
        and parts[1] == "language_model"
        and parts[2] == "layers"
    ):
        # e.g. model.language_model.layers.0.self_attn.q_proj -> model.language_model.layers.0.self_attn
        # e.g. model.language_model.layers.2.feed_forward.experts.3.w1 -> model.language_model.layers.2.feed_forward.experts
        if len(parts) >= 6 and parts[5] == "experts":
            return ".".join(parts[:6])
        return ".".join(parts[:5])
    if "layers" in parts:
        l_idx = parts.index("layers")
        if l_idx + 3 < len(parts) and parts[l_idx + 1].isdigit():
            if l_idx + 4 < len(parts) and parts[l_idx + 3] == "experts":
                return ".".join(parts[: l_idx + 4])
            return ".".join(parts[: l_idx + 3])
    return linear_name


def disaggregate_block_kl_to_tensors(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    *,
    exact_tensor_kl: dict[str, float] | None = None,
    block_key_fn: Any = _block_group_key,
    damp_power: float = 0.5,
) -> dict[str, float]:
    """Disaggregate exact block-level E2E KL across member linears via Fisher distortion weights.

    When all members of a block are present in `exact_tensor_kl`, those exact measurements are used directly.
    """
    members_by_block: dict[str, list[str]] = {}
    for name in tensor_numels:
        members_by_block.setdefault(block_key_fn(name), []).append(name)

    exact = exact_tensor_kl or {}
    dp = float(damp_power)
    out: dict[str, float] = {}
    for bkey, members in members_by_block.items():
        if all(m in exact for m in members):
            for m in members:
                out[m] = max(float(exact[m]), 1e-12)
            continue
        b_val = max(float(block_kl.get(bkey, 1e-9)), 1e-12)
        if dp != 1.0:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) ** dp for m in members}
        else:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) for m in members}
        w_sum = sum(raw_w.values())
        for m in members:
            out[m] = max(b_val * (raw_w[m] / max(w_sum, 1e-18)), 1e-12)
    return out


def gate_lm_head_bits(
    kl_k6: float,
    kl_k8: float,
    head_numel: int,
    marginal_kl_per_bit: float,
    *,
    min_rel_margin: float = 0.05,
) -> int:
    """Return 6 if saving 2 bits/param on lm_head beats its KL cost inside the decoder budget, else 8."""
    head_cost = max(0.0, float(kl_k6) - float(kl_k8))
    decoder_gain = 2.0 * float(max(0, head_numel)) * max(0.0, float(marginal_kl_per_bit))
    return 6 if decoder_gain > head_cost * (1.0 + max(0.0, float(min_rel_margin))) else 8


def build_two_level_tensor_milp_recipe(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    target_bpw: float,
    *,
    probe_bpw: float = 2.5,
    head_bits: int = 8,
    exact_tensor_kl: dict[str, float] | None = None,
    long_block_kl: dict[str, float] | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    topo: ModelTopology | None = None,
    out_path: Path | str | None = None,
    lambda_long: float = 0.15,
    long_nonreg_eps: float = 0.02,
    damp_power: float = 0.5,
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Build per-tensor EXL3 recipe via two-level exact-block + Fisher-disaggregated HiGHS MILP."""
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    tensor_kl = disaggregate_block_kl_to_tensors(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        exact_tensor_kl=exact_tensor_kl,
        damp_power=damp_power,
    )
    long_tensor_kl = (
        disaggregate_block_kl_to_tensors(
            long_block_kl, tensor_numels, tensor_fisher_sens, damp_power=damp_power
        )
        if long_block_kl is not None
        else None
    )

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    groups: list[TensorGroupSens] = []
    for name, numel in tensor_numels.items():
        base_kl = tensor_kl[name]
        t_bits = _apply_hybrid_full_attn_floor(name, valid_bits, float(target_bpw), topo)
        kl_map = {
            float(b): base_kl
            * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
            for b in valid_bits
        }
        long_map = None
        if long_tensor_kl is not None:
            l_base = long_tensor_kl[name]
            long_map = {
                float(b): l_base
                * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
                for b in valid_bits
            }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name
        groups.append(
            TensorGroupSens(
                name=name,
                numel=int(numel),
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=t_bits,
                coupled_group=coupled,
            )
        )

    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
        lambda_long=float(lambda_long) if long_tensor_kl is not None else 0.0,
        long_nonreg_eps=float(long_nonreg_eps),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol, tensor_kl


def _estimate_ref_bf16_bytes(ref_dir: Path | str) -> int:
    """Estimate total checkpoint bytes from safetensors files on disk without loading weights."""
    root = Path(ref_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            import json

            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted({root / str(v) for v in wmap.values()})
        except Exception:
            shards = sorted(root.glob("*.safetensors"))
    else:
        shards = sorted(root.glob("*.safetensors"))
    return sum(p.stat().st_size for p in shards if p.is_file())


def build_moe_hybrid_recipe(
    tensor_numels: dict[str, int],
    target_bpw: float,
    *,
    head_bits: int = 8,
    attn_bits: float = 5.0,
    conv_bits: float = 4.0,
    dense_mlp_bits: float = 4.0,
    expert_base_bits: float | None = None,
    expert_floor_bits: float | None = None,
    out_path: Path | str | None = None,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Build an exact-budget MoE/hybrid allocation recipe promoting tiny shared layers to 4-5 bpw.

    Works for any sparse MoE or hybrid Conv/Attention + MoE model (e.g., LFM2-MoE, Qwen3-MoE,
    Mixtral, DeepSeek). Keeps early and late MoE expert layers at `expert_base_bits` and trims
    center MoE expert layers down to `expert_floor_bits` only until total bits <= target_bpw budget.
    """
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")

    base_b = float(
        expert_base_bits if expert_base_bits is not None else round(float(target_bpw) * 2.0) / 2.0
    )
    default_floor = (
        1.0
        if float(target_bpw) < 1.85
        else (1.5 if float(target_bpw) < 2.5 else max(2.0, base_b - 0.5))
    )
    floor_b = float(expert_floor_bits if expert_floor_bits is not None else default_floor)
    total_numel = sum(int(v) for v in tensor_numels.values())
    budget_bits = float(total_numel) * float(target_bpw)

    bits: dict[str, float] = {}
    expert_layers: dict[int, list[str]] = {}
    for name in tensor_numels:
        low = name.lower()
        if ".experts." in low or "block_sparse_moe.experts" in low:
            parts = name.split(".")
            lidx = 0
            for idx, tok in enumerate(parts[:-1]):
                if tok == "layers" and parts[idx + 1].isdigit():
                    lidx = int(parts[idx + 1])
                    break
            expert_layers.setdefault(lidx, []).append(name)
            bits[name] = base_b
        elif ".self_attn." in low or ".attn." in low or ".mixer." in low:
            bits[name] = float(attn_bits)
        elif ".conv." in low or "linear_attn" in low or "mamba" in low:
            bits[name] = float(conv_bits)
        else:
            bits[name] = float(dense_mlp_bits)

    cur_bits = sum(int(tensor_numels[n]) * bits[n] for n in tensor_numels)
    trimmed_layers: list[int] = []
    if expert_layers and cur_bits > budget_bits and floor_b < base_b:
        layer_ids = sorted(expert_layers.keys())
        mid = 0.5 * (layer_ids[0] + layer_ids[-1])
        trim_order = sorted(layer_ids, key=lambda idx: abs(idx - mid))
        for lidx in trim_order:
            if cur_bits <= budget_bits:
                break
            for n in expert_layers[lidx]:
                cur_bits -= int(tensor_numels[n]) * (bits[n] - floor_b)
                bits[n] = floor_b
            trimmed_layers.append(lidx)

    eff_bpw = cur_bits / max(1, total_numel)
    hist: dict[str, int] = {}
    for v in bits.values():
        hist[str(v)] = hist.get(str(v), 0) + 1
    recipe = generate_recipe(bits, head_bits=int(head_bits), target_bpw=float(target_bpw))
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    info = {
        "hist": hist,
        "trimmed_expert_layers": sorted(trimmed_layers),
        "total_tensors": len(bits),
        "effective_bpw": eff_bpw,
    }
    return recipe, eff_bpw, info
