"""DFlash-2 block attention/convolve helpers and prefill Hessian capture."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..contract import (
    read_safetensors_header,
)
from ..draft_opt import (
    compute_draft_hout_diag_from_grads,
    compute_survival_weighted_token_weights,
    optimal_shrink_hessian,
    paired_bootstrap_gate,
    recommend_hreg,
)
from ..mtp_opt import assert_no_wiki_c4_drafter_rows
from .recipe import is_protected_drafter_tensor, resolve_drafter_profile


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
    except Exception:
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
        except Exception:
            continue
    return False


def capture_draft_hessians_prefill(
    target_dir: Path | str,
    draft_dir: Path | str,
    hess_dir: Path | str,
    token_rows: Sequence[torch.Tensor],
    *,
    target_layer_ids: Sequence[int] | None = None,
    tap_shift: int | None = None,
    block_size: int = 16,
    min_full_rank_ratio: float = 4.0,
    skip_fc_hin: bool = True,
    shrink_method: str = "oas",
    token_weights: Sequence[torch.Tensor] | None = None,
    target_logits_by_row: Sequence[torch.Tensor] | None = None,
    row_sources: Sequence[Any] | None = None,
    compute_hout: bool = False,
    selector_eta: float = 0.25,
    top_k: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Batched prefill target-coupled H_in (and optional hout_diag) capture for DFlash-2.

    Fixes vs naive draft capture:
    - Enforces 0% Wiki/C4 rows when ``row_sources`` metadata/texts are supplied.
    - Resolves ``tap_shift`` directly from the drafter config (0 for DFlash-2, 1 for DFlash-1).
    - Extracts target hidden taps via ``d_model.verifier_params_for(t_model)``
      (``export_state_layers``) when supported, falling back strictly to
      ``getattr(mod, "layer_idx", None)`` (never raw ``fwd_modules`` list indices).
    - Handles ``input_layer.aux_norms`` and ``input_embedding_scale`` when present.
    - Runs exact full block attention (q_norm, k_norm, RoPE, SDPA over ``[ctx_k, q_k]``) so
      ``o_proj`` and all downstream post-attention MLP residuals are exact across every layer.
    - Applies analytical OAS shrinkage (variance-preserving diagonal target + effective-rank
      adaptive ridge) to prevent rank-deficient Marchenko-Pastur overfitting.
    - Optionally weights H_in accumulation by survival/acceptance ``token_weights`` and exports
      exact per-tensor ``hout_diag`` via survival-weighted top-K KL against target logits plus
      real ``CandidateSelector`` transition CE for stock ``exllamav3 -hess <dir> -h1 --out_scales yaqa``.
    """
    if row_sources is not None:
        assert_no_wiki_c4_drafter_rows(row_sources)

    import gc

    from exllamav3 import Cache, Config, Model
    from exllamav3.modules import Linear
    from safetensors.torch import save_file

    from ..hessian import pack_upper_tri

    h_root = Path(hess_dir)
    h_root.mkdir(parents=True, exist_ok=True)
    prof = resolve_drafter_profile(draft_dir)
    d_cfg = Config.from_directory(str(draft_dir))
    resolved_shift = int(getattr(d_cfg, "tap_shift", 0)) if tap_shift is None else int(tap_shift)
    tids = tuple(
        int(x)
        for x in (target_layer_ids if target_layer_ids is not None else prof.target_layer_ids)
    )
    if not tids:
        raise ValueError(f"no target_layer_ids resolved for {draft_dir}")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    stride = max(1, int(block_size))

    # Build config-only draft model (0 VRAM) so Pass 1 can query verifier_params_for(t_model).
    d_model = Model.from_config(d_cfg)

    # Pre-select evenly spaced subset (up to 64 rows) for differentiable hout_diag capture.
    n_input_rows = len(token_rows)
    max_hout_rows = 64
    if compute_hout and n_input_rows > 0:
        if n_input_rows <= max_hout_rows:
            pre_hout_set = set(range(n_input_rows))
        else:
            pre_hout_set = {
                int(round(i * (n_input_rows - 1) / float(max_hout_rows - 1)))
                for i in range(max_hout_rows)
            }
    else:
        pre_hout_set = set()

    # Pass 1: batched prefill through target model to collect exact aux_hidden_states + mask embed on CPU.
    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    max_seq = max(int(r.shape[-1]) for r in token_rows)
    t_cache = Cache(t_model, max_num_tokens=max(2048, max_seq), max_batch_size=1)
    t_model.load()
    verifier_params, ordered_export_keys = _resolve_verifier_export_params(
        d_model, t_model, tids, tap_shift=resolved_shift
    )
    export_set = set(verifier_params.get("export_state_layers", ()))
    int_taps = [e for e in export_set if isinstance(e, int)]
    max_int_tap = max(int_taps) if int_taps else None
    taps_by_row: list[torch.Tensor] = []
    embeds_by_row: list[torch.Tensor] = []
    captured_target_logits: dict[int, torch.Tensor] = {}
    lm_head_weight: torch.Tensor | None = None
    mask_embed_cpu: torch.Tensor | None = None
    mask_token_id = int(getattr(d_cfg, "mask_token_id", 0))
    embed_modules = 1
    if len(getattr(t_model, "modules", ())) > 1:
        second_key = str(getattr(t_model.modules[1], "key", ""))
        if second_key.endswith("embed_norm"):
            embed_modules = 2
    try:
        if compute_hout and getattr(t_model, "logit_layer_idx", None) is not None:
            lm_mod = t_model.modules[t_model.logit_layer_idx]
            lm_head_weight = _extract_linear_weight_oi(
                lm_mod, dtype=torch.float16, device_out="cpu"
            )

        with torch.no_grad():
            # Compute exact target mask_token_id embedding for [anchor, mask x (block_size-1)] blocks.
            m_ids = torch.tensor([[mask_token_id]], dtype=torch.long, device="cpu")
            m_x: Any = m_ids
            m_params: dict[str, Any] = {"input_ids": m_ids}
            for e_mod in t_model.modules[:embed_modules]:
                m_x = e_mod.prepare_for_device(m_x, m_params)
                m_x = e_mod.forward(m_x, m_params)
            if torch.is_tensor(m_x):
                mask_embed_cpu = m_x.detach().to(torch.float16).cpu()

            for row_idx, row in enumerate(token_rows):
                ids = row.reshape(1, -1).to(dtype=torch.long, device="cpu")
                want_t_logits = (
                    compute_hout
                    and target_logits_by_row is None
                    and lm_head_weight is not None
                    and row_idx in pre_hout_set
                    and int(ids.shape[1]) > 1
                )
                params: dict[str, Any] = {"input_ids": ids, **verifier_params}
                params["export_state_layers"] = set(export_set)
                x = ids
                row_taps: dict[int | tuple[int, int], torch.Tensor] = {}
                deferred_keys: list[int | tuple[int, int]] = []
                for step_i, step in enumerate(t_model.fwd_modules):
                    mod, inst = (
                        (step[0], step[1]) if isinstance(step, tuple) else (step.module, step)
                    )
                    params["layer_instance"] = inst
                    exp_list_before = params.get("export_states")
                    prev_exp_len = len(exp_list_before) if exp_list_before is not None else 0
                    x = mod.prepare_for_device(x, params)
                    x = mod.forward(x, params)
                    if step_i == (embed_modules - 1) and torch.is_tensor(x):
                        embeds_by_row.append(x.detach().to(torch.float16).cpu())
                    match_key = _match_export_layer_key(mod, inst, export_set)
                    exp_list_after = params.get("export_states")
                    cur_exp_len = len(exp_list_after) if exp_list_after is not None else 0
                    if cur_exp_len > prev_exp_len and exp_list_after is not None:
                        for new_state in exp_list_after[prev_exp_len:]:
                            if match_key is not None and match_key not in row_taps:
                                row_taps[match_key] = new_state.detach().to(torch.float16).cpu()
                            elif deferred_keys:
                                d_key = deferred_keys.pop(0)
                                row_taps[d_key] = new_state.detach().to(torch.float16).cpu()
                    elif match_key is not None:
                        if params.get("_gr_export_next") is not None:
                            deferred_keys.append(match_key)
                        elif torch.is_tensor(x):
                            row_taps[match_key] = x.detach().to(torch.float16).cpu()

                    raw_lid = getattr(mod, "layer_idx", None)
                    if (
                        not want_t_logits
                        and not deferred_keys
                        and (
                            len(row_taps) == len(export_set)
                            or (
                                raw_lid is not None
                                and max_int_tap is not None
                                and len(export_set) == len(int_taps)
                                and int(raw_lid) >= max_int_tap
                                and len(row_taps) > 0
                            )
                        )
                    ):
                        break

                if (
                    want_t_logits
                    and lm_head_weight is not None
                    and torch.is_tensor(x)
                    and x.ndim == 3
                ):
                    b_len_r = int(ids.shape[1])
                    p0_g = min(b_len_r // 2, max(0, b_len_r - stride))
                    blk_len_g = min(stride, b_len_r - p0_g)
                    if blk_len_g > 1 and int(x.shape[-1]) == int(lm_head_weight.shape[0]):
                        captured_target_logits[row_idx] = (
                            x[:, p0_g + 1 : p0_g + blk_len_g, :].detach().to(torch.float16).cpu()
                        )

                ordered = [row_taps[k] for k in ordered_export_keys if k in row_taps]
                if not ordered and params.get("export_states"):
                    ordered = [s.detach().to(torch.float16).cpu() for s in params["export_states"]]
                if not ordered:
                    raise RuntimeError(
                        f"no target layer taps matched export_state_layers={sorted(map(str, export_set))}"
                    )
                taps_by_row.append(torch.cat(ordered, dim=-1).contiguous())
    finally:
        t_model.unload()
        del t_model, t_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: batched forward through BF16 drafter using exact masked blocks and context RoPE.
    d_model.load()
    all_linears: dict[str, Any] = {}
    linears: dict[str, Any] = {}
    protected_tensors: list[str] = []
    stack = list(d_model.modules)
    while stack:
        m = stack.pop()
        if isinstance(m, Linear):
            k = str(getattr(m, "key", ""))
            if k:
                all_linears[k] = m
            if k and is_protected_drafter_tensor(k):
                protected_tensors.append(k)
            elif k and not (skip_fc_hin and k == "fc"):
                linears[k] = m
        stack.extend(getattr(m, "modules", []))

    h_acc: dict[str, torch.Tensor] = {}
    cpu_bufs: dict[str, list[torch.Tensor]] = {}
    cpu_buf_rows: dict[str, int] = {}
    cpu_flush_rows = 1024
    w_counts: dict[str, float] = {}
    t_counts: dict[str, int] = {}
    hout_acc: dict[str, torch.Tensor] = {}
    hout_counts: dict[str, int] = {}
    orig_fwds: dict[str, Any] = {}
    current_row_w: list[torch.Tensor | None] = [None]

    def _flush_cpu_buf(k_name: str) -> None:
        chunks = cpu_bufs.get(k_name)
        if not chunks:
            return
        buf = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        h_acc[k_name].addmm_(buf.T, buf)
        chunks.clear()
        cpu_buf_rows[k_name] = 0

    # Keep large (e.g. 18944x18944) H_in accumulators on GPU when free VRAM has >= 6 GiB headroom
    # (400x faster than CPU addmm_); otherwise fall back to buffered CPU accumulation.
    gpu_budget = 0
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        head_reserve = (
            (lm_head_weight.numel() * 2) if (compute_hout and lm_head_weight is not None) else 0
        )
        gpu_budget = max(0, int(free_b) - head_reserve - 6 * (1024**3))
    gpu_used_acc = 0

    for k, lin in sorted(linears.items()):
        in_f = int(lin.in_features)
        mat_bytes = in_f * in_f * 4
        if dev.type == "cuda" and (in_f <= 8192 or (gpu_used_acc + mat_bytes <= gpu_budget)):
            acc_dev = str(dev)
            gpu_used_acc += mat_bytes
        else:
            acc_dev = "cpu"
        h_acc[k] = torch.zeros((in_f, in_f), dtype=torch.float32, device=acc_dev)
        if acc_dev == "cpu":
            cpu_bufs[k] = []
            cpu_buf_rows[k] = 0
        w_counts[k] = 0.0
        t_counts[k] = 0
        orig_fwds[k] = lin.forward

        def _make_hook(fn: Any, k_name: str, a_dev: str) -> Any:
            def _hook(x_in: Any, params_in: Any = None, **kwargs: Any) -> Any:
                if torch.is_tensor(x_in) and x_in.ndim >= 2:
                    xf = x_in.detach().reshape(-1, x_in.shape[-1]).float()
                    n_rows = int(xf.shape[0])
                    if n_rows > 0:
                        rw = current_row_w[0]
                        if rw is not None and rw.numel() == n_rows:
                            wf = rw.to(device=xf.device, dtype=torch.float32).clamp(min=0.0)
                            xs = xf * torch.sqrt(wf).unsqueeze(-1)
                            w_sum = float(wf.sum().item())
                        else:
                            xs = xf
                            w_sum = float(n_rows)
                        if a_dev == "cpu":
                            cpu_bufs[k_name].append(xs.cpu())
                            cpu_buf_rows[k_name] += n_rows
                            if cpu_buf_rows[k_name] >= cpu_flush_rows:
                                _flush_cpu_buf(k_name)
                        else:
                            h_acc[k_name].addmm_(xs.T, xs)
                        w_counts[k_name] += w_sum
                        t_counts[k_name] += n_rows
                return fn(x_in, **kwargs) if params_in is None else fn(x_in, params_in, **kwargs)

            return _hook

        lin.forward = _make_hook(orig_fwds[k], k, acc_dev)

    blocks = [
        m for m in getattr(d_model, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")
    ]
    final_norm = next(
        (m for m in reversed(getattr(d_model, "modules", [])) if getattr(m, "key", "") == "norm"),
        None,
    )
    sel_mod = getattr(d_model, "selector", None)
    sel_proj_w: torch.Tensor | None = None
    sel_pred_cb: torch.Tensor | None = None
    sel_succ_cb: torch.Tensor | None = None
    if sel_mod is not None:
        if hasattr(sel_mod, "hidden_proj"):
            sel_proj_w = _extract_linear_weight_oi(
                sel_mod.hidden_proj, dtype=torch.float32, device_out=dev
            )
        elif hasattr(sel_mod, "hidden_projection"):
            sel_proj_w = _extract_linear_weight_oi(
                sel_mod.hidden_projection, dtype=torch.float32, device_out=dev
            )
        raw_pred = getattr(sel_mod, "pred_codebook", None)
        if raw_pred is None:
            raw_pred = getattr(sel_mod, "predecessor_codebook", None)
        raw_succ = getattr(sel_mod, "succ_codebook", None)
        if raw_succ is None:
            raw_succ = getattr(sel_mod, "successor_codebook", None)
        if isinstance(raw_pred, torch.Tensor) and isinstance(raw_succ, torch.Tensor):
            sel_pred_cb = raw_pred.detach()
            sel_succ_cb = raw_succ.detach()
    sel_softcap_mode = str(getattr(d_cfg, "selector_softcap_mode", "before_correction"))

    input_layer = getattr(d_model, "input_layer", None)
    emb_scale = (
        float(getattr(input_layer, "input_embedding_scale", 1.0))
        if input_layer is not None
        else 1.0
    )
    aux_norms = list(getattr(input_layer, "aux_norms", ())) if input_layer is not None else []
    n_taps = len(tids)
    out_mult = float(getattr(d_cfg, "output_multiplier", 1.0))
    softcap = float(getattr(d_cfg, "final_logit_softcapping", 0.0))

    # Learned mask_embedding (if shipped by drafter) overrides target embedding table row.
    learned_mask_emb = (
        getattr(input_layer, "mask_embedding", None) if input_layer is not None else None
    )
    if isinstance(learned_mask_emb, torch.Tensor):
        mask_vec = learned_mask_emb.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
    elif mask_embed_cpu is not None:
        mask_vec = mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * emb_scale
    else:
        mask_vec = None

    # Evenly spaced subset (up to 64 rows) for differentiable hout_diag capture.
    n_total_rows = len(taps_by_row)
    max_hout_rows = 64
    if compute_hout and lm_head_weight is not None and blocks and n_total_rows > 0:
        if n_total_rows <= max_hout_rows:
            hout_rows = list(range(n_total_rows))
        else:
            hout_rows = sorted(
                {
                    int(round(i * (n_total_rows - 1) / float(max_hout_rows - 1)))
                    for i in range(max_hout_rows)
                }
            )
    else:
        hout_rows = []

    autograd_weights: dict[str, torch.Tensor] = {}
    head_d: torch.Tensor | None = None
    stride = max(1, int(block_size))

    def _prepare_row_ctx_and_q(
        taps_t: torch.Tensor, emb_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ch = taps_t.to(device=dev, dtype=torch.float16)
        if aux_norms and len(aux_norms) == n_taps and ch.shape[-1] % n_taps == 0:
            chunks = ch.chunk(n_taps, dim=-1)
            normed_chunks = [
                _apply_rms_weight(c_part, an).to(torch.float16)
                for c_part, an in zip(chunks, aux_norms, strict=True)
            ]
            ch = torch.cat(normed_chunks, dim=-1)
        qi = emb_t.to(device=dev, dtype=torch.float32) * emb_scale
        rmv = mask_vec if mask_vec is not None else qi[:, :1, :]
        return ch, qi, rmv

    try:
        # Pass 2a: exact [anchor, mask x (B-1)] H_in capture across all rows (no autograd weight copies yet).
        for row_idx, (taps, emb) in enumerate(zip(taps_by_row, embeds_by_row, strict=True)):
            row_w = (
                token_weights[row_idx].detach().reshape(-1)
                if (token_weights is not None and row_idx < len(token_weights))
                else None
            )
            ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(taps, emb)
            b_len = int(q_in.shape[1])

            with torch.no_grad():
                current_row_w[0] = row_w if (row_w is not None and row_w.numel() == b_len) else None
                if input_layer is not None:
                    proj_h = input_layer.proj.forward(ctx_h, {}, out_dtype=torch.half)
                    norm_h = input_layer.norm.forward(proj_h, {}, out_dtype=torch.half)
                else:
                    norm_h = ctx_h

                # Context K/V projections with exact k_norm + RoPE at position 0 (dflash.py:195-206).
                cur_ctx_k: list[torch.Tensor] = []
                cur_ctx_v: list[torch.Tensor] = []
                for blk in blocks:
                    attn = blk.attn
                    num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                    head_dim = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, num_kv)))
                    ck = attn.k_proj.forward(norm_h, {}).view(
                        norm_h.shape[0], norm_h.shape[1], num_kv, head_dim
                    )
                    cv = attn.v_proj.forward(norm_h, {}).view(
                        norm_h.shape[0], norm_h.shape[1], num_kv, head_dim
                    )
                    ck = _apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype)
                    cur_ctx_k.append(ck)
                    cur_ctx_v.append(cv)

                # Propagate each masked block [anchor_p0, mask x (block_size-1)] independently
                # through ALL draft layers attending to ctx_k/v[:, :p0+1].
                for p0 in range(0, b_len, stride):
                    p1 = min(p0 + stride, b_len)
                    blk_len = p1 - p0
                    current_row_w[0] = (
                        row_w[p0:p1] if (row_w is not None and row_w.numel() == b_len) else None
                    )
                    x_blk = _build_masked_draft_block(
                        q_in[:, p0 : p0 + 1, :], row_mask_vec, blk_len
                    )
                    for b_idx, blk in enumerate(blocks):
                        layer_type = (
                            d_cfg.layer_types[b_idx]
                            if b_idx < len(getattr(d_cfg, "layer_types", ()))
                            else "full_attention"
                        )
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        ck_slice = cur_ctx_k[b_idx][:, : p0 + 1, :, :]
                        cv_slice = cur_ctx_v[b_idx][:, : p0 + 1, :, :]
                        x_blk = _dflash2_block_attention_forward(
                            blk,
                            x_blk,
                            ck_slice,
                            cv_slice,
                            position_offset=p0,
                            is_causal=is_causal,
                        )

            if (row_idx + 1) % 32 == 0 or (row_idx + 1) == n_total_rows:
                print(
                    f"[pack-llama] draft hess capture: {row_idx + 1}/{n_total_rows} rows",
                    file=sys.stderr,
                    flush=True,
                )

        for k_name in list(cpu_bufs):
            _flush_cpu_buf(k_name)

        # Offload GPU H_in accumulators to CPU before allocating autograd weights for Pass 2b (~7+ GB freed).
        if hout_rows:
            for k_name in list(h_acc.keys()):
                if h_acc[k_name].device.type != "cpu":
                    h_acc[k_name] = h_acc[k_name].cpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            assert lm_head_weight is not None
            head_d = lm_head_weight.to(device=dev, dtype=torch.float16)
            ag_dtype = torch.float16 if dev.type == "cuda" else torch.float32
            for lk, lmod in all_linears.items():
                if "candidate_selector" in lk:
                    continue
                w_oi = _extract_linear_weight_oi(lmod, dtype=ag_dtype, device_out=dev)
                if w_oi is not None:
                    autograd_weights[lk] = w_oi

            # Pass 2b: differentiable pure-PyTorch hout_diag pass on evenly spaced mid-sequence masked blocks.
            for h_idx, row_idx in enumerate(hout_rows):
                ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(
                    taps_by_row[row_idx], embeds_by_row[row_idx]
                )
                b_len = int(q_in.shape[1])
                p0_g = min(b_len // 2, max(0, b_len - stride))
                blk_len_g = min(stride, b_len - p0_g)
                if blk_len_g <= 1:
                    continue
                captured_q_refs: dict[str, torch.Tensor] = {}
                captured_ctx_refs: dict[str, torch.Tensor] = {}
                with torch.enable_grad():
                    ctx_slice = ctx_h[:, : p0_g + 1, :].detach().float().requires_grad_(True)
                    if input_layer is not None and "fc" in autograd_weights:
                        w_fc = autograd_weights["fc"]
                        proj_hg = F.linear(ctx_slice.to(w_fc.dtype), w_fc).float()
                        if proj_hg.requires_grad:
                            captured_ctx_refs["fc"] = proj_hg
                        norm_hg = _apply_rms_weight(proj_hg, input_layer.norm)
                    else:
                        norm_hg = ctx_slice

                    x_blk_g = (
                        _build_masked_draft_block(
                            q_in[:, p0_g : p0_g + 1, :],
                            row_mask_vec,
                            blk_len_g,
                        )
                        .detach()
                        .requires_grad_(True)
                    )
                    xg_cur = x_blk_g
                    for b_idx, blk in enumerate(blocks):
                        attn = blk.attn
                        num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                        head_dim = int(
                            getattr(attn, "head_dim", norm_hg.shape[-1] // max(1, num_kv))
                        )
                        k_key = str(getattr(attn.k_proj, "key", ""))
                        v_key = str(getattr(attn.v_proj, "key", ""))
                        wk = autograd_weights.get(k_key)
                        wv = autograd_weights.get(v_key)
                        if wk is None or wv is None:
                            continue
                        ck_flat = F.linear(norm_hg.to(wk.dtype), wk).float()
                        cv_flat = F.linear(norm_hg.to(wv.dtype), wv).float()
                        if k_key and ck_flat.requires_grad:
                            captured_ctx_refs[k_key] = ck_flat
                        if v_key and cv_flat.requires_grad:
                            captured_ctx_refs[v_key] = cv_flat
                        ck_g = _apply_k_rope_ctx(
                            attn,
                            ck_flat.view(1, p0_g + 1, num_kv, head_dim),
                            position_offset=0,
                        )
                        cv_g = cv_flat.view(1, p0_g + 1, num_kv, head_dim)
                        layer_type = (
                            d_cfg.layer_types[b_idx]
                            if b_idx < len(getattr(d_cfg, "layer_types", ()))
                            else "full_attention"
                        )
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        xg_cur = _dflash2_block_autograd_forward(
                            blk,
                            xg_cur,
                            ck_g,
                            cv_g,
                            autograd_weights,
                            captured_q_refs,
                            position_offset=p0_g,
                            is_causal=is_causal,
                        )

                    # Match dflash2.py:340: score ONLY predicted positions 1..block_size-1 (never row 0 anchor).
                    h_post_pred = _apply_rms_weight(xg_cur[:, 1:, :], final_norm)
                    t_logits_g: torch.Tensor | None = None
                    if target_logits_by_row is not None and row_idx < len(target_logits_by_row):
                        raw_tl = target_logits_by_row[row_idx]
                        if raw_tl.ndim == 2:
                            raw_tl = raw_tl.unsqueeze(0)
                        if int(raw_tl.shape[1]) == b_len:
                            t_logits_g = raw_tl[:, p0_g + 1 : p0_g + blk_len_g, :]
                        elif int(raw_tl.shape[1]) == (blk_len_g - 1):
                            t_logits_g = raw_tl
                    elif row_idx in captured_target_logits:
                        t_logits_g = captured_target_logits[row_idx]

                    row_ids_g = token_rows[row_idx].reshape(-1)
                    anc_id_g = row_ids_g[p0_g : p0_g + 1] if int(row_ids_g.numel()) > p0_g else None
                    nxt_ids_g = (
                        row_ids_g[p0_g + 1 : p0_g + blk_len_g].unsqueeze(0)
                        if int(row_ids_g.numel()) >= (p0_g + blk_len_g)
                        else None
                    )
                    rw_pred_g: torch.Tensor | None = None
                    if token_weights is not None and row_idx < len(token_weights):
                        rw_full = token_weights[row_idx].detach().reshape(-1)
                        if int(rw_full.numel()) >= (p0_g + blk_len_g):
                            rw_pred_g = rw_full[p0_g + 1 : p0_g + blk_len_g]

                    loss_total, _ = _compute_dflash2_hout_loss(
                        h_post_pred,
                        head_d,
                        out_mult=out_mult,
                        softcap=softcap,
                        top_k=top_k,
                        target_logits=t_logits_g,
                        row_token_weights=rw_pred_g,
                        block_size=stride,
                        selector_eta=selector_eta,
                        sel_proj_w=sel_proj_w,
                        pred_codebook=sel_pred_cb,
                        succ_codebook=sel_succ_cb,
                        anchor_ids=anc_id_g,
                        next_token_ids=nxt_ids_g,
                        selector_softcap_mode=sel_softcap_mode,
                    )

                    merged_refs = dict(captured_q_refs)
                    merged_refs.update(captured_ctx_refs)
                    diags = compute_draft_hout_diag_from_grads(merged_refs, loss_total)
                    for dk, dv in diags.items():
                        if not torch.isfinite(dv).all():
                            continue
                        if dk not in hout_acc:
                            hout_acc[dk] = dv.clone()
                            hout_counts[dk] = 1
                        else:
                            hout_acc[dk].add_(dv)
                            hout_counts[dk] += 1
                    captured_q_refs.clear()
                    captured_ctx_refs.clear()
                if (h_idx + 1) % 16 == 0 or (h_idx + 1) == len(hout_rows):
                    print(
                        f"[pack-llama] draft hout_diag capture: {h_idx + 1}/{len(hout_rows)} rows ({len(hout_acc)} tensors)",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        autograd_weights.clear()
        head_d = None
        for k, fn in orig_fwds.items():
            linears[k].forward = fn
        d_model.unload()
        del d_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta: dict[str, Any] = {}
    all_keys = sorted(set(h_acc.keys()) | set(hout_acc.keys()))
    for k in all_keys:
        n_tok = t_counts.get(k, 0)
        w_tot = w_counts.get(k, 0.0)
        has_hin = k in h_acc and n_tok > 0 and w_tot > 0.0
        has_hout = k in hout_acc and hout_counts.get(k, 0) > 0
        if not has_hin and not has_hout:
            continue
        payload: dict[str, torch.Tensor] = {}
        entry: dict[str, Any] = {"has_hout_diag": has_hout}
        if has_hin:
            m_mean = (h_acc[k] / float(w_tot)).cpu()
            shrunk, s_info = shrink_hessian_toward_diag(
                m_mean,
                n_tok,
                min_full_rank_ratio=min_full_rank_ratio,
                method=shrink_method,
            )
            payload["hin"] = pack_upper_tri(shrunk)
            entry.update(
                {
                    "n_tokens": n_tok,
                    "weighted_tokens": round(float(w_tot), 2),
                    "dim": int(shrunk.shape[0]),
                    **s_info,
                }
            )
            del m_mean, shrunk
        if has_hout:
            payload["hout_diag"] = (hout_acc[k] / float(hout_counts[k])).contiguous().cpu()
        save_file(payload, str(h_root / f"{k}.safetensors"))
        meta[k] = entry
        del payload

    meta["_summary"] = {
        "tap_shift": resolved_shift,
        "target_layer_ids": list(tids),
        "shrink_method": shrink_method,
        "skip_fc_hin": bool(skip_fc_hin),
        "compute_hout": bool(compute_hout),
        "hout_tensors": sum(
            1
            for k, v in meta.items()
            if not k.startswith("_") and isinstance(v, dict) and v.get("has_hout_diag")
        ),
        "recommended_hreg": recommend_hreg(meta),
        "num_tensors": len([k for k in meta if not k.startswith("_")]),
        "protected_tensors": sorted(set(protected_tensors)),
    }
    (h_root / "_draft_hess_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta
