"""Exact pre-quant algebraic diagonal folding for SwiGLU/GeGLU up->down, SSM norm->o_proj, and opt-in RMSNorm->input."""

from __future__ import annotations

from typing import Any

import torch

from ..core.sym_ops import block_tri_diag, block_tri_scale_diag

_ALLOWED_GATED_ACTIVATIONS = frozenset({"silu", "gelu", "gelu_pytorch_tanh", "gelu_new"})


def _is_packed_fp16_linear(inner: Any) -> bool:
    return hasattr(inner, "dequant_weight")


def _extract_h_entry(
    capture_H: dict[str, Any] | None,
    qmap: Any,
    external_h: torch.Tensor | None,
) -> torch.Tensor | None:
    if isinstance(capture_H, dict) and qmap in capture_H:
        entry = capture_H[qmap]
        h_mat = entry.get("H") if isinstance(entry, dict) else None
        if isinstance(h_mat, torch.Tensor) and h_mat.ndim in (1, 2):
            return h_mat
    if isinstance(external_h, torch.Tensor) and external_h.ndim in (1, 2):
        return external_h
    return None


def _compute_optimal_diagonal(
    h_in: torch.Tensor,
    w_down: torch.Tensor,
    *,
    down_hout_diag: torch.Tensor | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    unpadded_dim: int | None = None,
) -> tuple[torch.Tensor, bool, int, int] | None:
    """Return ``(p, is_packed_1d, n_dim, pack_block)`` or None when shapes are incompatible."""
    pack_block = 64
    is_packed_1d = h_in.ndim == 1
    n_dim = int(w_down.shape[0])
    if n_dim <= 0:
        return None
    if is_packed_1d:
        nb = (n_dim + pack_block - 1) // pack_block
        if h_in.numel() != (nb * (nb + 1) // 2) * pack_block * pack_block:
            return None
    else:
        if h_in.shape[0] != n_dim or h_in.shape[1] != n_dim:
            return None

    work_dt = torch.float32 if h_in.is_cuda else torch.float64
    if is_packed_1d:
        h_diag = block_tri_diag(h_in, n_dim, pack_block).detach().to(work_dt).clamp(min=1e-12)
    else:
        h_diag = torch.diagonal(h_in).detach().to(work_dt).clamp(min=1e-12)

    wd_sq = w_down.detach().to(device=h_diag.device, dtype=work_dt).square()
    if isinstance(down_hout_diag, torch.Tensor) and down_hout_diag.numel() == w_down.shape[1]:
        ho_w = (
            down_hout_diag.detach()
            .to(device=h_diag.device, dtype=work_dt)
            .reshape(1, -1)
            .clamp(min=1e-12)
        )
        ho_w = ho_w / ho_w.mean().clamp(min=1e-12)
        row_e = (wd_sq * ho_w).mean(dim=1).clamp(min=1e-12)
    else:
        row_e = wd_sq.mean(dim=1).clamp(min=1e-12)

    p = (row_e / h_diag).pow(0.25)
    p = p / p.log().mean().exp().clamp(min=1e-12)
    p = p.clamp(float(clamp_min), float(clamp_max))
    if unpadded_dim is not None and 0 < int(unpadded_dim) < n_dim:
        p = p.clone()
        p[int(unpadded_dim) :] = 1.0
    return p, is_packed_1d, n_dim, pack_block


def _scale_h_in_inplace(
    h_in: torch.Tensor,
    p: torch.Tensor,
    *,
    is_packed_1d: bool,
    n_dim: int,
    pack_block: int,
) -> None:
    p_h = p.to(device=h_in.device, dtype=h_in.dtype)
    if is_packed_1d:
        block_tri_scale_diag(h_in, n_dim, p_h, pack_block)
    else:
        h_in.mul_(p_h.unsqueeze(1))
        h_in.mul_(p_h.unsqueeze(0))


def _meta_allows_up_down_fold(module_meta: Any) -> tuple[bool, int | None]:
    if module_meta is None:
        return True, None
    get_fn = (
        module_meta.get
        if isinstance(module_meta, dict)
        else lambda k, d=None: getattr(module_meta, k, d)
    )
    if get_fn("gated", True) is False:
        return False, None
    act_raw = str(get_fn("activation_fn", "silu") or "silu").strip().lower()
    if act_raw not in _ALLOWED_GATED_ACTIVATIONS:
        return False, None
    if any(bad in act_raw for bad in ("oai", "softcap")):
        return False, None
    for lim_key in ("act_limit", "act_limit2"):
        lim_val = get_fn(lim_key, 0.0)
        if lim_val is not None and float(lim_val) != 0.0:
            return False, None
    unpadded = get_fn("unpadded_inter_dim", None)
    return True, (int(unpadded) if unpadded is not None else None)


def apply_swiglu_up_down_fold(
    linears: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    module_meta: Any = None,
    down_hout_diag: torch.Tensor | None = None,
    down_hin: torch.Tensor | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    up_hout_div_out: dict[str, torch.Tensor] | None = None,
) -> int:
    """Apply exact diagonal balancing between paired SwiGLU/GeGLU ``(up_proj, down_proj)`` or ``(w3, w2)``."""
    allowed, unpadded_dim = _meta_allows_up_down_fold(module_meta)
    if not allowed or (not capture_H and down_hin is None):
        return 0

    pairs: list[tuple[Any, Any]] = []
    by_prefix_up: dict[str, Any] = {}
    by_prefix_down: dict[str, Any] = {}
    for lin in linears:
        key = str(getattr(lin, "key", ""))
        if key.endswith(".up_proj"):
            by_prefix_up[key[: -len(".up_proj")]] = lin
        elif key.endswith(".down_proj"):
            by_prefix_down[key[: -len(".down_proj")]] = lin
        elif key.endswith(".w3"):
            by_prefix_up[key[: -len(".w3")]] = lin
        elif key.endswith(".w2"):
            by_prefix_down[key[: -len(".w2")]] = lin
    for pref in sorted(set(by_prefix_up) & set(by_prefix_down)):
        pairs.append((by_prefix_up[pref], by_prefix_down[pref]))

    applied = 0
    with torch.no_grad():
        for up_lin, down_lin in pairs:
            up_inner = getattr(up_lin, "inner", up_lin)
            down_inner = getattr(down_lin, "inner", down_lin)
            if _is_packed_fp16_linear(up_inner) or _is_packed_fp16_linear(down_inner):
                continue
            w_up = getattr(up_inner, "weight", None)
            w_down = getattr(down_inner, "weight", None)
            if not isinstance(w_up, torch.Tensor) or not isinstance(w_down, torch.Tensor):
                continue
            if w_up.ndim != 2 or w_down.ndim != 2 or w_up.shape[1] != w_down.shape[0]:
                continue
            if getattr(up_inner, "bias", None) is not None:
                continue
            h_down = _extract_h_entry(capture_H, getattr(down_lin, "qmap", None), down_hin)
            if h_down is None:
                continue
            diag_res = _compute_optimal_diagonal(
                h_down,
                w_down,
                down_hout_diag=down_hout_diag,
                clamp_min=clamp_min,
                clamp_max=clamp_max,
                unpadded_dim=unpadded_dim,
            )
            if diag_res is None:
                continue
            p, is_packed_1d, n_dim, pack_block = diag_res
            inv_p = 1.0 / p
            w_up.mul_(p.to(device=w_up.device, dtype=w_up.dtype).unsqueeze(0))
            w_down.mul_(inv_p.to(device=w_down.device, dtype=w_down.dtype).unsqueeze(1))
            _scale_h_in_inplace(
                h_down, p, is_packed_1d=is_packed_1d, n_dim=n_dim, pack_block=pack_block
            )
            if up_hout_div_out is not None:
                up_key = str(getattr(up_lin, "key", ""))
                if up_key:
                    up_hout_div_out[up_key] = (
                        p.detach().to(device="cpu", dtype=torch.float32).square()
                    )
            applied += 1
    return applied


def apply_ssm_norm_out_fold(
    module: Any,
    linears: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    o_hout_diag: torch.Tensor | None = None,
    o_hin: torch.Tensor | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
) -> int:
    """Fold GDN/Mamba2 ``ssm_norm`` diagonal gain into its sole consumer ``o_proj`` preserving norm dtype."""
    norm = getattr(module, "ssm_norm", None) or getattr(module, "norm", None)
    if norm is None or (not capture_H and o_hin is None):
        return 0
    w_norm = getattr(norm, "weight", None)
    if not isinstance(w_norm, torch.Tensor) or w_norm.ndim != 1:
        return 0
    o_lin = next(
        (m for m in linears if str(getattr(m, "key", "")).endswith((".o_proj", ".out_proj"))),
        None,
    )
    if o_lin is None:
        return 0
    o_inner = getattr(o_lin, "inner", o_lin)
    if _is_packed_fp16_linear(o_inner):
        return 0
    w_o = getattr(o_inner, "weight", None)
    if not isinstance(w_o, torch.Tensor) or w_o.ndim != 2:
        return 0
    n_out = int(w_o.shape[0])
    n_norm = int(w_norm.numel())
    if n_norm <= 0 or n_out % n_norm != 0:
        return 0
    h_o = _extract_h_entry(capture_H, getattr(o_lin, "qmap", None), o_hin)
    if h_o is None:
        return 0

    with torch.no_grad():
        diag_res = _compute_optimal_diagonal(
            h_o,
            w_o,
            down_hout_diag=o_hout_diag,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
        )
        if diag_res is None:
            return 0
        p_full, is_packed_1d, n_dim, pack_block = diag_res
        if n_norm < n_out:
            n_heads = n_out // n_norm
            p_head = p_full.view(n_heads, n_norm).log().mean(dim=0).exp()
            p_head = p_head.clamp(float(clamp_min), float(clamp_max))
            p_eff = p_head.repeat(n_heads)
        else:
            p_head = p_full
            p_eff = p_full

        constant_bias = float(getattr(norm, "constant_bias", 0.0))
        orig_dtype = w_norm.dtype
        g_base = w_norm.detach().to(device=p_head.device, dtype=torch.float32) + constant_bias
        # Preserve float32/bfloat16 on ssm_norm weights (gated_rms_norm_gr rejects float16).
        new_norm = (g_base * p_head.to(torch.float32) - constant_bias).to(
            device=w_norm.device, dtype=orig_dtype
        )
        w_norm.copy_(new_norm)
        inv_p = 1.0 / p_eff
        w_o.mul_(inv_p.to(device=w_o.device, dtype=w_o.dtype).unsqueeze(1))
        _scale_h_in_inplace(
            h_o, p_eff, is_packed_1d=is_packed_1d, n_dim=n_dim, pack_block=pack_block
        )
    return 1


def apply_rmsnorm_input_fold(
    norm: Any,
    consumers: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    constant_bias: float | None = None,
    has_unverified_consumer: bool = False,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
) -> int:
    """Opt-in fail-closed RMSNorm->linear fold; returns 0 unless every consumer and bias are verified."""
    if has_unverified_consumer or constant_bias is None or not consumers or not capture_H:
        return 0
    w_norm = getattr(norm, "weight", None)
    if not isinstance(w_norm, torch.Tensor) or w_norm.ndim != 1:
        return 0
    forbidden_sfx = (".g_proj", ".a_proj", ".b_proj", ".routing_gate", ".shared_gate", ".gate")
    inners: list[tuple[Any, torch.Tensor, torch.Tensor]] = []
    for lin in consumers:
        key = str(getattr(lin, "key", ""))
        if any(key.endswith(sfx) for sfx in forbidden_sfx):
            return 0
        inner = getattr(lin, "inner", lin)
        if _is_packed_fp16_linear(inner):
            return 0
        w_c = getattr(inner, "weight", None)
        if not isinstance(w_c, torch.Tensor) or w_c.ndim != 2 or w_c.shape[0] != w_norm.numel():
            return 0
        h_c = _extract_h_entry(capture_H, getattr(lin, "qmap", None), None)
        if h_c is None:
            return 0
        inners.append((lin, w_c, h_c))

    n_dim = int(w_norm.numel())
    pack_block = 64
    with torch.no_grad():
        g = (w_norm.detach().to(torch.float64) + float(constant_bias)).clamp(min=1e-6)
        p = g.log().mean().exp() / g
        p = p.clamp(float(clamp_min), float(clamp_max))
        orig_dtype = w_norm.dtype
        new_norm = (
            (w_norm.detach().to(torch.float64) + float(constant_bias)) * p - float(constant_bias)
        ).to(device=w_norm.device, dtype=orig_dtype)
        w_norm.copy_(new_norm)
        inv_p = 1.0 / p
        for _lin, w_c, h_c in inners:
            w_c.mul_(inv_p.to(device=w_c.device, dtype=w_c.dtype).unsqueeze(1))
            _scale_h_in_inplace(
                h_c,
                p,
                is_packed_1d=(h_c.ndim == 1),
                n_dim=n_dim,
                pack_block=pack_block,
            )
    return 1


__all__ = [
    "apply_rmsnorm_input_fold",
    "apply_ssm_norm_out_fold",
    "apply_swiglu_up_down_fold",
]
