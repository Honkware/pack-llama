"""DFlash-2 block attention/convolve helpers and prefill Hessian capture."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ...core.contract import (
    read_safetensors_header,
)
from ..recipe import is_protected_drafter_tensor
from .dflash_opt import (
    compute_survival_weighted_token_weights,
    optimal_shrink_hessian,
    paired_bootstrap_gate,
)


def extract_strided_assistant_anchors(
    token_ids: Sequence[int],
    assistant_mask: Sequence[bool] | None = None,
    *,
    num_anchors: int = 16,
    block_len: int = 64,
) -> list[tuple[int, int]]:
    """Extract up to ``num_anchors`` evenly strided ``(start, end)`` spans inside assistant regions.

    When ``assistant_mask`` is provided, every returned span satisfies:
      - ``0 <= start < end <= len(token_ids)``
      - ``end - start <= block_len``
      - ``all(assistant_mask[t] for t in range(start, end))``
    Prefers full ``block_len`` spans inside contiguous assistant regions when at least
    ``num_anchors`` such starts exist; otherwise strides across all assistant positions.
    """
    n_tok = len(token_ids)
    n_want = int(num_anchors)
    b_len = int(block_len)
    if n_want <= 0:
        raise ValueError(f"num_anchors must be > 0, got {num_anchors}")
    if b_len <= 0:
        raise ValueError(f"block_len must be > 0, got {block_len}")
    if assistant_mask is not None and len(assistant_mask) != n_tok:
        raise ValueError(
            f"assistant_mask length ({len(assistant_mask)}) must match token_ids length ({n_tok})"
        )
    if n_tok == 0:
        return []

    regions: list[tuple[int, int]] = []
    if assistant_mask is None:
        regions.append((0, n_tok))
    else:
        start_idx: int | None = None
        for idx, is_asst in enumerate(assistant_mask):
            if bool(is_asst):
                if start_idx is None:
                    start_idx = idx
            elif start_idx is not None:
                regions.append((start_idx, idx))
                start_idx = None
        if start_idx is not None:
            regions.append((start_idx, n_tok))

    if not regions:
        return []

    full_candidates: list[tuple[int, int]] = []
    all_candidates: list[tuple[int, int]] = []
    for r_start, r_end in regions:
        for pos in range(r_start, r_end):
            all_candidates.append((pos, r_end))
            if pos + b_len <= r_end:
                full_candidates.append((pos, r_end))

    pool = full_candidates if len(full_candidates) >= n_want else all_candidates
    if len(pool) <= n_want:
        return [(pos, min(r_end, pos + b_len)) for pos, r_end in pool]

    if n_want == 1:
        pos, r_end = pool[0]
        return [(pos, min(r_end, pos + b_len))]

    anchors: list[tuple[int, int]] = []
    last_idx = len(pool) - 1
    for i in range(n_want):
        p_idx = int(round(i * last_idx / float(n_want - 1)))
        pos, r_end = pool[p_idx]
        anchors.append((pos, min(r_end, pos + b_len)))
    return anchors


def enforce_drafter_protected_precision(
    bits_map: dict[str, float],
    *,
    min_bpw: float = 8.0,
    pin_fp16: bool = True,
) -> dict[str, float]:
    """Ensure candidate_selector and dynamic conv tensors stay at FP16 (>= 8.0 bpw)."""
    floor_val = max(8.0, float(min_bpw))
    target_val = 16.0 if pin_fp16 else floor_val
    out: dict[str, float] = {}
    for k, v in bits_map.items():
        if is_protected_drafter_tensor(k) and float(v) < target_val:
            out[k] = target_val
        else:
            out[k] = float(v)
    return out


def shrink_hessian_toward_diag(
    h_mat: torch.Tensor,
    n_tokens: int,
    *,
    min_full_rank_ratio: float = 4.0,
    base_ridge: float = 1e-4,
    iso_floor: float = 0.05,
    method: str = "oas",
    target_diag_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Shrink empirical H_in toward a structured diagonal/isotropic target when n_tokens is small.

    Defaults to analytical Oracle Approximating Shrinkage (OAS) with effective-rank adaptive
    ridge so rank-deficient low-token captures (e.g. down_proj dim=18944 with < 4*dim tokens)
    preserve channel variance heterogeneity without overfitting Marchenko-Pastur noise spikes.
    Also supports ``method="ledoit_wolf"`` and legacy ``method="linear"``.
    """
    return optimal_shrink_hessian(
        h_mat,
        n_tokens,
        min_full_rank_ratio=min_full_rank_ratio,
        base_ridge=base_ridge,
        iso_floor=iso_floor,
        method=method,
        target_diag_weight=target_diag_weight,
    )


def should_hot_patch(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tau_eps: float = 0.001,
    tps_margin: float = 1.005,
    sampled_tau_tol: float = 0.02,
    bootstrap_confidence: float = 0.90,
) -> tuple[bool, str]:
    """Strict no-regression hot-patch gate for DFlash-2 drafters.

    Accepts candidate only when deterministic greedy tau strictly beats baseline (without a
    material drop in fixed-seed sampled tau), OR greedy tau ties within tau_eps while greedy
    tok/s improves by >= tps_margin and sampled tau does not regress. When ``per_prompt``
    records are present on both runs, applies a paired bootstrap confidence gate to reject
    noisy wins caused by one or two outlier prompts.
    """
    c_g = candidate.get("modes", candidate).get("greedy", candidate)
    b_g = baseline.get("modes", baseline).get("greedy", baseline)
    c_s = candidate.get("modes", candidate).get("sampled_t0.6")
    b_s = baseline.get("modes", baseline).get("sampled_t0.6")

    cg_tau = float(c_g["tau"])
    bg_tau = float(b_g["tau"])
    cg_tps = float(c_g["tok_per_s"])
    bg_tps = float(b_g["tok_per_s"])

    sampled_ok = True
    if c_s is not None and b_s is not None:
        sampled_ok = float(c_s["tau"]) >= float(b_s["tau"]) - float(sampled_tau_tol)

    c_pp = c_g.get("per_prompt")
    b_pp = b_g.get("per_prompt")
    paired_info: dict[str, Any] | None = None
    if isinstance(c_pp, list) and isinstance(b_pp, list) and c_pp and b_pp:
        b_map = {str(r.get("id", i)): float(r["tau"]) for i, r in enumerate(b_pp) if "tau" in r}
        c_vals: list[float] = []
        b_vals: list[float] = []
        for i, r in enumerate(c_pp):
            pid = str(r.get("id", i))
            if pid in b_map and "tau" in r:
                c_vals.append(float(r["tau"]))
                b_vals.append(b_map[pid])
        if len(c_vals) >= 4:
            paired_info = paired_bootstrap_gate(
                c_vals,
                b_vals,
                min_mean_delta=float(tau_eps),
                confidence=float(bootstrap_confidence),
            )

    if cg_tau > bg_tau + float(tau_eps) and sampled_ok:
        if paired_info is not None and not paired_info["passed"]:
            return False, (
                f"paired_bootstrap_rejected (tau {bg_tau:.4f}->{cg_tau:.4f}, "
                f"ci=[{paired_info['ci_low']:.4f}, {paired_info['ci_high']:.4f}], "
                f"wins={paired_info['wins']}/{paired_info['n_pairs']})"
            )
        suffix = (
            f" [paired ci={paired_info['ci_low']:.4f}..{paired_info['ci_high']:.4f}]"
            if paired_info is not None
            else ""
        )
        return True, f"greedy_tau_win ({bg_tau:.4f} -> {cg_tau:.4f}){suffix}"
    if (
        abs(cg_tau - bg_tau) <= float(tau_eps)
        and cg_tps >= bg_tps * float(tps_margin)
        and sampled_ok
    ):
        return True, f"greedy_tps_win ({bg_tps:.2f} -> {cg_tps:.2f} tok/s)"
    return (
        False,
        f"no_clear_win (tau {bg_tau:.4f}->{cg_tau:.4f}, tps {bg_tps:.2f}->{cg_tps:.2f}, sampled_ok={sampled_ok})",
    )


def _apply_rms_weight(
    x: torch.Tensor,
    norm_mod: Any,
    eps: float = 1e-6,
    *,
    weight_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply an exllamav3 RMSNorm module weight in FP32 with safe fallback."""
    if norm_mod is None and weight_override is None:
        return x
    w = weight_override
    if w is None and norm_mod is not None:
        w = getattr(norm_mod, "weight", None)
        if w is None and hasattr(norm_mod, "get_tensors"):
            ts = norm_mod.get_tensors()
            if ts:
                w = next(iter(ts.values()))
    r_eps = float(
        getattr(norm_mod, "rms_norm_eps", getattr(norm_mod, "eps", eps))
        if norm_mod is not None
        else eps
    )
    y = x.float()
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + r_eps)
    if w is not None:
        y = y * w.to(device=y.device, dtype=y.dtype)
    return y


def _resolve_verifier_export_params(
    d_model: Any | None,
    t_model: Any,
    target_layer_ids: Sequence[int],
    *,
    tap_shift: int = 0,
) -> tuple[dict[str, Any], list[int | tuple[int, int]]]:
    """Resolve exllamav3 verifier export params via verifier_params_for when supported.

    When ``tap_shift == 0`` and the draft model implements ``verifier_params_for(target)``,
    returns its exact ``export_state_layers`` (and any ``export_state_norm_keys``).
    Otherwise falls back to ``{tid + tap_shift for tid in target_layer_ids}`` matched
    strictly against ``getattr(module, "layer_idx", None)`` (never raw list indices).
    """
    if (
        int(tap_shift) == 0
        and d_model is not None
        and callable(getattr(d_model, "verifier_params_for", None))
    ):
        v_params = dict(d_model.verifier_params_for(t_model))
        raw_exports = v_params.get("export_state_layers")
        if raw_exports:
            export_set = set(raw_exports)
            ordered: list[int | tuple[int, int]] = []
            for tid in target_layer_ids:
                itid = int(tid)
                if itid in export_set:
                    ordered.append(itid)
                else:
                    matches = [
                        (int(e[0]), int(e[1]))
                        for e in export_set
                        if isinstance(e, tuple) and len(e) == 2 and int(e[0]) == itid
                    ]
                    if matches:
                        ordered.append(matches[0])
            if len(ordered) != len(target_layer_ids):
                ordered = sorted(
                    (int(e) if isinstance(e, int) else (int(e[0]), int(e[1]))) for e in export_set
                )
            v_params["export_state_layers"] = export_set
            return v_params, ordered
    shifted = [int(tid) + int(tap_shift) for tid in target_layer_ids]
    return {"export_state_layers": set(shifted)}, list(shifted)


def _match_export_layer_key(
    mod: Any,
    instance: Any,
    export_set: set[Any],
) -> int | tuple[int, int] | None:
    """Match a target module against ``export_state_layers`` strictly via ``layer_idx``."""
    raw_lid = getattr(mod, "layer_idx", None)
    if raw_lid is None:
        return None
    lid = int(raw_lid)
    inst = int(instance) if isinstance(instance, int) else 0
    if (lid, inst) in export_set:
        return (lid, inst)
    if inst == 0 and lid in export_set:
        return lid
    return None


def _build_masked_draft_block(
    anchor_embed: torch.Tensor,
    mask_embed: torch.Tensor,
    block_len: int,
) -> torch.Tensor:
    """Build exact DFlash-2 runtime block input ``[anchor, mask_token_id x (block_len - 1)]``.

    At runtime, ``block_size - 1`` of ``block_size`` input positions (15/16 = 93.75%) are
    ``mask_token_id`` embeddings rather than real text tokens.
    """
    b_len = max(1, int(block_len))
    anchor = anchor_embed[:, :1, :]
    if b_len == 1:
        return anchor
    bsz = int(anchor.shape[0])
    m_vec = mask_embed.to(device=anchor.device, dtype=anchor.dtype).reshape(1, 1, -1)
    return torch.cat([anchor, m_vec.expand(bsz, b_len - 1, -1)], dim=1)


def _extract_linear_weight_oi(
    lin_mod: Any,
    *,
    dtype: torch.dtype = torch.float16,
    device_out: Any = "cpu",
) -> torch.Tensor | None:
    """Extract linear weight in ``[out_features, in_features]`` layout across FP16/EXL3 modules."""
    inner = getattr(lin_mod, "inner", None)
    if inner is not None and hasattr(inner, "get_weight_tensor"):
        w = inner.get_weight_tensor()
        if torch.is_tensor(w):
            in_f = getattr(lin_mod, "in_features", None)
            out_f = getattr(lin_mod, "out_features", None)
            if in_f is not None and out_f is not None and tuple(w.shape) == (int(in_f), int(out_f)):
                w = w.T
            return w.detach().to(device=device_out, dtype=dtype).contiguous()
    if hasattr(lin_mod, "weight") and torch.is_tensor(lin_mod.weight):
        return lin_mod.weight.detach().to(device=device_out, dtype=dtype).contiguous()
    if hasattr(lin_mod, "get_tensors"):
        for tk, tv in lin_mod.get_tensors().items():
            if (tk.endswith(".weight") or tk == "weight") and torch.is_tensor(tv):
                return tv.detach().to(device=device_out, dtype=dtype).contiguous()
    return None


def _grouped_dynamic_convolve_torch(
    hidden: torch.Tensor,
    dynamic: torch.Tensor,
    base: torch.Tensor,
    group_size: int,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable pure-PyTorch grouped dynamic causal conv matching exllamav3 arch_specific/dflash2.py."""
    batch, length, hidden_size = hidden.shape
    groups = hidden_size // group_size
    blocks = hidden.float().view(batch, length, groups, group_size)
    dyn = dynamic.float().view(batch, length, base.shape[0], groups, 1)
    out = torch.zeros_like(blocks)
    for offset in range(min(int(base.shape[0]), int(length))):
        values = blocks[:, : length - offset]
        kernel = base[offset].float().to(hidden.device).view(1, 1, groups, group_size)
        weights = kernel + dyn[:, offset:, offset]
        pad_out = out[:, offset:] + weights * values
        out = pad_out if offset == 0 else torch.cat([out[:, :offset], pad_out], dim=1)
    out = out.view(batch, length, hidden_size)
    if residual is not None:
        return residual.float() + out
    return out


def _apply_rope_torch(
    q: torch.Tensor | None,
    k: torch.Tensor | None,
    rope: Any,
    *,
    position_offset: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Exact differentiable pure-PyTorch RoPE matching exllamav3 NeoX/GPT-J conventions."""
    if rope is None:
        return q, k
    inv_freq = getattr(rope, "inv_freq", None)
    if inv_freq is None or not torch.is_tensor(inv_freq):
        return q, k
    ref = q if q is not None else k
    if ref is None:
        return q, k
    seq_len = int(ref.shape[1])
    inv_f = inv_freq.to(device=ref.device, dtype=torch.float32)
    rot_dim = int(inv_f.numel()) * 2
    attn_factor = float(getattr(rope, "attn_factor", 1.0))
    rope_cfg = getattr(rope, "rope_settings", None)
    style_val = int(getattr(rope_cfg, "rope_style", 2))

    pos = torch.arange(
        position_offset, position_offset + seq_len, device=ref.device, dtype=torch.float32
    )
    freqs = torch.outer(pos, inv_f)
    cos = (torch.cos(freqs) * attn_factor).view(1, seq_len, 1, -1)
    sin = (torch.sin(freqs) * attn_factor).view(1, seq_len, 1, -1)

    def _rot(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        tf = t.float()
        head_dim = int(tf.shape[-1])
        x_rot = tf[..., :rot_dim]
        if style_val == 1:
            # GPT-J interleaved pairs
            x1 = x_rot[..., 0::2]
            x2 = x_rot[..., 1::2]
            r1 = x1 * cos - x2 * sin
            r2 = x2 * cos + x1 * sin
            y_rot = torch.stack((r1, r2), dim=-1).flatten(-2)
        else:
            # NeoX split-half rotation (default for DFlash / DFlash-2)
            half = rot_dim // 2
            x1 = x_rot[..., :half]
            x2 = x_rot[..., half:]
            y_rot = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        out = torch.cat((y_rot, tf[..., rot_dim:]), dim=-1) if rot_dim < head_dim else y_rot
        return out.to(t.dtype) if not torch.is_grad_enabled() else out

    return _rot(q), _rot(k)


def _apply_k_rope_ctx(attn: Any, ck: torch.Tensor, *, position_offset: int = 0) -> torch.Tensor:
    """Apply k_norm + RoPE at ``position_offset`` to context keys (matching dflash.py:195-206)."""
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))
    k_norm = getattr(attn, "k_norm", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    if k_norm is not None:
        ck = _apply_rms_weight(ck, k_norm, norm_eps)
    elif k_norm_t is not None:
        ck_f = ck.float()
        ck = (
            ck_f
            * torch.rsqrt(ck_f.square().mean(dim=-1, keepdim=True) + norm_eps)
            * k_norm_t.to(device=ck.device, dtype=torch.float32)
        )
    rope = getattr(attn, "rope", None)
    _, ck_r = _apply_rope_torch(None, ck, rope, position_offset=position_offset)
    return ck_r if ck_r is not None else ck


def _dflash2_block_attention_forward(
    blk: Any,
    q_in: torch.Tensor,
    ctx_k: torch.Tensor | None,
    ctx_v: torch.Tensor | None,
    *,
    position_offset: int = 0,
    is_causal: bool = True,
) -> torch.Tensor:
    """Exact block self+cross attention for DFlash2Block matching exllamav3 semantics.

    Runs attn_norm -> attn_conv.prepare -> q_proj / q_norm / k_norm / RoPE ->
    scaled dot-product attention over ``[ctx_k, q_k]`` / ``[ctx_v, q_v]`` -> o_proj ->
    attn_conv.finish(residual=x), so ``o_proj`` inputs and downstream post-attention
    residuals feeding ``mlp_norm -> mlp_conv -> mlp`` are exact across every layer.
    """
    attn = blk.attn
    x = q_in.float()
    bsz, q_len, hidden = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])

    y_norm = blk.attn_norm.forward(x, {}, out_dtype=torch.half)
    y_conv, k_dyn = blk.attn_conv.prepare(y_norm, {})

    num_q = int(getattr(attn, "num_q_heads", 1))
    num_kv = int(getattr(attn, "num_kv_heads", num_q))
    head_dim = int(getattr(attn, "head_dim", hidden // max(1, num_q)))

    q = attn.q_proj.forward(y_conv, {}).view(bsz, q_len, num_q, head_dim)
    qk = attn.k_proj.forward(y_conv, {}).view(bsz, q_len, num_kv, head_dim)
    qv = attn.v_proj.forward(y_conv, {}).view(bsz, q_len, num_kv, head_dim)

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_norm_t = getattr(attn, "q_norm_tensor", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))

    if q_norm is not None:
        q = _apply_rms_weight(q, q_norm, norm_eps).to(q.dtype)
    elif q_norm_t is not None:
        q = q.float() * torch.rsqrt(q.float().square().mean(dim=-1, keepdim=True) + norm_eps)
        q = (q * q_norm_t.to(device=q.device, dtype=torch.float32)).to(q.dtype)

    if k_norm is not None:
        qk = _apply_rms_weight(qk, k_norm, norm_eps).to(qk.dtype)
    elif k_norm_t is not None:
        qk = qk.float() * torch.rsqrt(qk.float().square().mean(dim=-1, keepdim=True) + norm_eps)
        qk = (qk * k_norm_t.to(device=qk.device, dtype=torch.float32)).to(qk.dtype)

    rope = getattr(attn, "rope", None)
    if rope is not None:
        if not torch.is_grad_enabled() and hasattr(rope, "apply"):
            pos_t = torch.full((bsz,), int(position_offset), dtype=torch.int32, device=q.device)
            with contextlib.suppress(Exception):
                q, qk = rope.apply(q, qk, 0, pos_t, None, False, None, None, norm_eps, 0.0, None)
        else:
            q_r, qk_r = _apply_rope_torch(q, qk, rope, position_offset=position_offset)
            q = q_r if q_r is not None else q
            qk = qk_r if qk_r is not None else qk

    if ctx_k is not None and ctx_v is not None and ctx_k.shape[1] > 0:
        k_all = torch.cat([ctx_k.to(device=qk.device, dtype=qk.dtype), qk], dim=1)
        v_all = torch.cat([ctx_v.to(device=qv.device, dtype=qv.dtype), qv], dim=1)
        ctx_len = int(ctx_k.shape[1])
    else:
        k_all, v_all, ctx_len = qk, qv, 0

    # Expand GQA heads for portable SDPA execution.
    if num_kv != num_q:
        rep = num_q // max(1, num_kv)
        k_all = k_all.repeat_interleave(rep, dim=2)
        v_all = v_all.repeat_interleave(rep, dim=2)

    q_t = q.transpose(1, 2).float()
    k_t = k_all.transpose(1, 2).float()
    v_t = v_all.transpose(1, 2).float()

    # Every query attends to all preceding context tokens; block-to-block obeys is_causal.
    attn_mask = None
    if is_causal and q_len > 1:
        tot_len = ctx_len + q_len
        qi = torch.arange(q_len, device=q_t.device).unsqueeze(1)
        ki = torch.arange(tot_len, device=q_t.device).unsqueeze(0)
        allowed = ki <= (ctx_len + qi)
        attn_mask = torch.zeros((q_len, tot_len), dtype=q_t.dtype, device=q_t.device)
        attn_mask.masked_fill_(~allowed, float("-inf"))

    attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, num_q * head_dim).to(y_conv.dtype)
    o_out = attn.o_proj.forward(attn_out, {})
    x = blk.attn_conv.finish(o_out, k_dyn, residual=x)

    y_mlp_in = blk.mlp_norm.forward(x, {}, out_dtype=torch.half)
    y_mlp_conv, m_dyn = blk.mlp_conv.prepare(y_mlp_in, {})
    m_out = blk.mlp.forward(y_mlp_conv, {})
    x = blk.mlp_conv.finish(m_out, m_dyn, residual=x)
    return x


def _dflash2_block_autograd_forward(
    blk: Any,
    q_in: torch.Tensor,
    ctx_k: torch.Tensor | None,
    ctx_v: torch.Tensor | None,
    weights_oi: dict[str, torch.Tensor],
    captured_out_refs: dict[str, torch.Tensor],
    *,
    position_offset: int = 0,
    is_causal: bool = True,
    norm_weights: dict[str, torch.Tensor] | None = None,
    conv_base_kernels: dict[str, torch.Tensor] | None = None,
    svh_mults: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Pure-PyTorch differentiable DFlash2Block forward for exact ``hout_diag`` autograd.

    Avoids non-autograd exllamav3 CUDA extensions (LinearFP16, ext.rope, ext.dflash2_dynconv,
    ext.rms_norm) so every draft Linear output carries live ``requires_grad=True``.
    Optional ``norm_weights``, ``conv_base_kernels``, and ``svh_mults`` overrides enable
    E2E D-PAL polish without duplicating block math.
    """

    def _lin(mod: Any, inp: torch.Tensor) -> torch.Tensor:
        key = str(getattr(mod, "key", ""))
        w = weights_oi.get(key)
        if w is None:
            w = _extract_linear_weight_oi(mod, dtype=torch.float32, device_out=inp.device)
        if w is None:
            raise RuntimeError(f"missing linear weight for autograd key {key!r}")
        out = F.linear(inp.to(w.dtype), w).float()
        if svh_mults is not None and key in svh_mults:
            out = out * svh_mults[key].to(device=out.device, dtype=out.dtype)
        if key and out.requires_grad:
            captured_out_refs[key] = out
        return out

    def _rms(x_in: torch.Tensor, norm_mod: Any, eps: float) -> torch.Tensor:
        n_key = str(getattr(norm_mod, "key", "")) if norm_mod is not None else ""
        w_ovr = norm_weights.get(n_key) if (norm_weights is not None and n_key) else None
        return _apply_rms_weight(x_in, norm_mod, eps, weight_override=w_ovr)

    def _base_k(conv: Any, tap: int) -> torch.Tensor:
        c_key = str(getattr(conv, "key_base_kernel", ""))
        if not c_key:
            raw_k = str(getattr(conv, "key", ""))
            c_key = f"{raw_k}.base_kernel" if raw_k else ""
        if conv_base_kernels is not None and c_key in conv_base_kernels:
            return conv_base_kernels[c_key][tap]
        return conv.base_kernel[tap]

    def _conv_prepare(conv: Any, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        proj_mod = getattr(conv, "proj", conv)
        dyn = _lin(proj_mod, inp)
        k_sz = int(getattr(conv, "kernel_size", 2))
        groups = int(getattr(conv, "groups", 1))
        g_sz = int(getattr(conv, "group_size", inp.shape[-1] // max(1, groups)))
        dyn = dyn.view(*inp.shape[:-1], 2, k_sz, groups)
        y = _grouped_dynamic_convolve_torch(inp, dyn[..., 0, :, :], _base_k(conv, 0), g_sz)
        return y, dyn[..., 1, :, :]

    def _conv_finish(
        conv: Any, inp: torch.Tensor, dyn: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        groups = int(getattr(conv, "groups", 1))
        g_sz = int(getattr(conv, "group_size", inp.shape[-1] // max(1, groups)))
        return _grouped_dynamic_convolve_torch(inp, dyn, _base_k(conv, 1), g_sz, residual=residual)

    attn = blk.attn
    x = q_in.float()
    bsz, q_len, hidden = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    norm_eps = float(getattr(attn, "norm_eps", 1e-6))

    y_norm = _rms(x, blk.attn_norm, norm_eps)
    y_conv, k_dyn = _conv_prepare(blk.attn_conv, y_norm)

    num_q = int(getattr(attn, "num_q_heads", 1))
    num_kv = int(getattr(attn, "num_kv_heads", num_q))
    head_dim = int(getattr(attn, "head_dim", hidden // max(1, num_q)))

    q = _lin(attn.q_proj, y_conv).view(bsz, q_len, num_q, head_dim)
    qk = _lin(attn.k_proj, y_conv).view(bsz, q_len, num_kv, head_dim)
    qv = _lin(attn.v_proj, y_conv).view(bsz, q_len, num_kv, head_dim)

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_norm_t = getattr(attn, "q_norm_tensor", None)
    k_norm_t = getattr(attn, "k_norm_tensor", None)
    if q_norm is not None:
        q = _rms(q, q_norm, norm_eps)
    elif q_norm_t is not None:
        q = (
            q
            * torch.rsqrt(q.square().mean(dim=-1, keepdim=True) + norm_eps)
            * q_norm_t.to(device=q.device, dtype=torch.float32)
        )
    if k_norm is not None:
        qk = _rms(qk, k_norm, norm_eps)
    elif k_norm_t is not None:
        qk = (
            qk
            * torch.rsqrt(qk.square().mean(dim=-1, keepdim=True) + norm_eps)
            * k_norm_t.to(device=qk.device, dtype=torch.float32)
        )

    q_r, qk_r = _apply_rope_torch(
        q, qk, getattr(attn, "rope", None), position_offset=position_offset
    )
    q = q_r if q_r is not None else q
    qk = qk_r if qk_r is not None else qk

    if ctx_k is not None and ctx_v is not None and ctx_k.shape[1] > 0:
        k_all = torch.cat([ctx_k.float().to(qk.device), qk], dim=1)
        v_all = torch.cat([ctx_v.float().to(qv.device), qv], dim=1)
        ctx_len = int(ctx_k.shape[1])
    else:
        k_all, v_all, ctx_len = qk, qv, 0

    if num_kv != num_q:
        rep = num_q // max(1, num_kv)
        k_all = k_all.repeat_interleave(rep, dim=2)
        v_all = v_all.repeat_interleave(rep, dim=2)

    q_t = q.transpose(1, 2)
    k_t = k_all.transpose(1, 2)
    v_t = v_all.transpose(1, 2)

    attn_mask = None
    if is_causal and q_len > 1:
        tot_len = ctx_len + q_len
        qi = torch.arange(q_len, device=q_t.device).unsqueeze(1)
        ki = torch.arange(tot_len, device=q_t.device).unsqueeze(0)
        allowed = ki <= (ctx_len + qi)
        attn_mask = torch.zeros((q_len, tot_len), dtype=q_t.dtype, device=q_t.device)
        attn_mask.masked_fill_(~allowed, float("-inf"))

    attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)
    attn_out = attn_out.transpose(1, 2).reshape(bsz, q_len, num_q * head_dim)
    o_out = _lin(attn.o_proj, attn_out)
    x = _conv_finish(blk.attn_conv, o_out, k_dyn, x)

    y_mlp_in = _rms(x, blk.mlp_norm, norm_eps)
    y_mlp_conv, m_dyn = _conv_prepare(blk.mlp_conv, y_mlp_in)
    gates = getattr(blk.mlp, "gates", None) or [blk.mlp.gate_proj]
    ups = getattr(blk.mlp, "ups", None) or [blk.mlp.up_proj]
    downs = getattr(blk.mlp, "downs", None) or [blk.mlp.down_proj]
    m_out = None
    for g_mod, u_mod, d_mod in zip(gates, ups, downs, strict=True):
        gate_out = _lin(g_mod, y_mlp_conv)
        up_out = _lin(u_mod, y_mlp_conv)
        act_out = F.silu(gate_out) * up_out
        part = _lin(d_mod, act_out)
        m_out = part if m_out is None else (m_out + part)
    assert m_out is not None
    x = _conv_finish(blk.mlp_conv, m_out, m_dyn, x)
    return x


def _compute_dflash2_hout_loss(
    h_post_pred: torch.Tensor,
    head_d: torch.Tensor,
    *,
    out_mult: float = 1.0,
    softcap: float = 0.0,
    top_k: int = 16,
    target_logits: torch.Tensor | None = None,
    row_token_weights: torch.Tensor | None = None,
    block_size: int = 16,
    selector_eta: float = 0.25,
    sel_proj_w: torch.Tensor | None = None,
    pred_codebook: torch.Tensor | None = None,
    succ_codebook: torch.Tensor | None = None,
    anchor_ids: torch.Tensor | None = None,
    next_token_ids: torch.Tensor | None = None,
    selector_softcap_mode: str = "before_correction",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute survival-weighted DFlash-2 top-K KL plus real CandidateSelector transition CE.

    Scores predicted block positions ``1..B-1`` (``h_post_pred`` shape ``[B, L, H]``):
    - When ``target_logits`` is provided, uses top-K target support and exact Leviathan
      overlap ``1 - TV(p_t, p_d)`` combined with D-PAL prefix survival x continuation weights.
    - When ``sel_proj_w``, ``pred_codebook``, and ``succ_codebook`` are all present,
      computes exact ``CandidateSelector`` pairwise transition scores
      ``S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`` and survival-weighted transition CE.
    """
    raw_logits_g = F.linear(h_post_pred.to(head_d.dtype), head_d).float() * float(out_mult)
    logits_g = (
        torch.tanh(raw_logits_g / float(softcap)) * float(softcap)
        if float(softcap) > 0.0
        else raw_logits_g
    )
    bsz, pred_len, vocab = (
        int(logits_g.shape[0]),
        int(logits_g.shape[1]),
        int(logits_g.shape[2]),
    )
    k_eff = max(1, min(int(top_k), vocab))
    use_target = target_logits is not None and tuple(target_logits.shape) == (bsz, pred_len, vocab)

    with torch.no_grad():
        if use_target and target_logits is not None:
            t_logits = target_logits.detach().to(device=logits_g.device, dtype=torch.float32)
            t_top_vals, top_idx = torch.topk(t_logits, k=k_eff, dim=-1)
            p_ref = torch.softmax(t_top_vals, dim=-1)
            sw = compute_survival_weighted_token_weights(
                t_logits,
                draft_ref_logits=logits_g.detach(),
                block_size=max(2, int(block_size)),
            )
            assert isinstance(sw, torch.Tensor)
            w_pos = sw.to(device=logits_g.device, dtype=torch.float32).reshape(bsz, pred_len)
        else:
            top_vals, top_idx = torch.topk(logits_g.detach(), k=k_eff, dim=-1)
            p_ref = torch.softmax(top_vals, dim=-1)
            if row_token_weights is not None and int(row_token_weights.numel()) == bsz * pred_len:
                rw = row_token_weights.detach().to(device=logits_g.device, dtype=torch.float32)
                w_pos = (rw / rw.mean().clamp(min=1e-8)).reshape(bsz, pred_len)
            else:
                sw = compute_survival_weighted_token_weights(
                    logits_g.detach(),
                    block_size=max(2, int(block_size)),
                )
                assert isinstance(sw, torch.Tensor)
                w_pos = sw.to(device=logits_g.device, dtype=torch.float32).reshape(bsz, pred_len)

    d_top_logits = logits_g.gather(-1, top_idx)
    log_p_k = torch.log_softmax(d_top_logits, dim=-1)
    kl_per_pos = -(p_ref * log_p_k).sum(dim=-1)
    w_pos = w_pos.clamp(min=0.0)
    w_denom = w_pos.sum().clamp(min=1e-8)
    loss_kl = (kl_per_pos * w_pos).sum() / w_denom

    used_sel_ce = 0.0
    loss_sel = torch.zeros((), dtype=torch.float32, device=logits_g.device)
    if sel_proj_w is not None and float(selector_eta) > 0.0:
        gate = F.linear(h_post_pred.float(), sel_proj_w.float())
        if pred_codebook is not None and succ_codebook is not None:
            if (
                anchor_ids is not None
                and next_token_ids is not None
                and tuple(next_token_ids.shape) == (bsz, pred_len)
            ):
                anc = (
                    anchor_ids.detach().to(device=logits_g.device, dtype=torch.long).reshape(bsz, 1)
                )
                nxt = next_token_ids.detach().to(device=logits_g.device, dtype=torch.long)
                prev_ids = torch.cat([anc, nxt[:, :-1]], dim=1) if pred_len > 1 else anc
            elif anchor_ids is not None:
                anc = (
                    anchor_ids.detach().to(device=logits_g.device, dtype=torch.long).reshape(bsz, 1)
                )
                greedy_ids = top_idx[:, :, 0].detach()
                prev_ids = torch.cat([anc, greedy_ids[:, :-1]], dim=1) if pred_len > 1 else anc
            else:
                prev_ids = top_idx[:, :, 0].detach()

            cb_vocab = int(pred_codebook.shape[0])
            prev_ids = prev_ids.clamp(min=0, max=max(0, cb_vocab - 1))
            cand_ids = top_idx.clamp(min=0, max=max(0, int(succ_codebook.shape[0]) - 1))
            # Index only active candidate rows so huge vocab codebooks never allocate full FP32 copies.
            a_emb = F.embedding(prev_ids.to(pred_codebook.device), pred_codebook).to(
                device=logits_g.device, dtype=torch.float32
            )
            b_emb = F.embedding(cand_ids.to(succ_codebook.device), succ_codebook).to(
                device=logits_g.device, dtype=torch.float32
            )
            pair_score = torch.einsum("blr,blkr->blk", a_emb * gate, b_emb)
            unary_base = (
                raw_logits_g.gather(-1, top_idx)
                if selector_softcap_mode == "after_correction"
                else d_top_logits
            )
            sel_scores = unary_base + pair_score
            sel_log_p = torch.log_softmax(sel_scores, dim=-1)
            sel_ce_per_pos = -(p_ref * sel_log_p).sum(dim=-1)
            loss_sel = (sel_ce_per_pos * w_pos).sum() / w_denom
            used_sel_ce = 1.0
        else:
            loss_sel = 0.5 * gate.square().mean()
        loss_total = loss_kl + float(selector_eta) * loss_sel
    else:
        loss_total = loss_kl

    stats = {
        "loss_kl": float(loss_kl.detach().item()),
        "loss_sel": float(loss_sel.detach().item()),
        "loss_total": float(loss_total.detach().item()),
        "used_target_logits": 1.0 if use_target else 0.0,
        "used_selector_ce": used_sel_ce,
    }
    return loss_total, stats


def _load_hess_meta(hess_dir: Path | None) -> dict[str, Any]:
    if hess_dir is None:
        return {}
    meta_path = Path(hess_dir) / "_draft_hess_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _hess_dir_has_hout_diag(hess_dir: Path | None) -> bool:
    if hess_dir is None or not Path(hess_dir).is_dir():
        return False
    meta = _load_hess_meta(hess_dir)
    if any(
        isinstance(v, dict) and v.get("has_hout_diag")
        for k, v in meta.items()
        if not k.startswith("_")
    ):
        return True
    for sf in Path(hess_dir).glob("*.safetensors"):
        if sf.name.startswith("_"):
            continue
        try:
            header, _ = read_safetensors_header(sf)
            if "hout_diag" in header or "hout" in header:
                return True
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return False
