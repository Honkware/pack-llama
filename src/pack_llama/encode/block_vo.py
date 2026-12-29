"""H_out-weighted block V<->O diagonal equivalence transform and hooks."""

from __future__ import annotations

from typing import Any

import torch

from ..core.specs import ArchTrait
from ..core.sym_ops import block_tri_diag, block_tri_scale_diag, unpack_upper_tri_maybe


def apply_block_vo_diagonal_transform(
    linears: list[Any],
    capture_H: dict[str, Any] | None,
    *,
    traits: ArchTrait = ArchTrait.NONE,
    o_hout_diag: torch.Tensor | None = None,
    head_dim: int | None = None,
    o_hin: torch.Tensor | None = None,
    clamp_min: float = 0.25,
    clamp_max: float = 4.0,
    v_hout_div_out: dict[str, torch.Tensor] | None = None,
) -> bool:
    """Apply exact Diagonal V <-> O balancing on a TransformerBlock before quantizing V and O.

    Safe for both Glimmer-style elementwise gated attention (HAS_ATTN_GATE) and ungated GQA.
    When `o_hout_diag` is provided, weights o_proj output rows by E2E Fisher sensitivity.
    When `capture_H` is None, accepts an external `o_hin` matrix (e.g. uncalibrated / DFlash path).
    Skipped when HAS_V_NORM is set, when v_proj_ctx is present, or when v_proj/o_proj weights or H_o are unavailable.
    Updates W_V, W_O, and H_O in-place with zero functional drift.
    """
    if traits & ArchTrait.HAS_V_NORM:
        return False
    if not capture_H and o_hin is None:
        return False

    if any(
        str(getattr(m, "key", "")).endswith(".v_proj_ctx")
        or str(getattr(m, "key", "")) == "v_proj_ctx"
        for m in linears
    ):
        return False

    v_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".v_proj")), None)
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if v_lin is None or o_lin is None:
        return False

    v_inner = getattr(v_lin, "inner", v_lin)
    o_inner = getattr(o_lin, "inner", o_lin)
    if hasattr(v_inner, "dequant_weight") or hasattr(o_inner, "dequant_weight"):
        return False
    w_v = getattr(v_inner, "weight", None)
    w_o = getattr(o_inner, "weight", None)
    o_qmap = getattr(o_lin, "qmap", None)
    if not isinstance(w_v, torch.Tensor) or not isinstance(w_o, torch.Tensor):
        return False
    # Skip if v_proj has a bias (would require shifting o_proj bias too)
    if getattr(v_inner, "bias", None) is not None:
        return False

    h_o: torch.Tensor | None = None
    if isinstance(capture_H, dict) and o_qmap in capture_H:
        h_entry = capture_H[o_qmap]
        h_o = h_entry.get("H") if isinstance(h_entry, dict) else None
    elif isinstance(o_hin, torch.Tensor):
        h_o = o_hin
    if not isinstance(h_o, torch.Tensor) or h_o.ndim not in (1, 2):
        return False

    # exllamav3 LinearFP16 stores weight as (in_features, out_features):
    # w_v: (d_model, n_kv_dim), w_o: (n_q_dim, d_model), h_o: (n_q_dim, n_q_dim) or 1D PACK_BLOCK=64 packed.
    pack_block = 64
    is_packed_1d = h_o.ndim == 1
    if is_packed_1d:
        n_q_dim = int(w_o.shape[0])
        nb = (n_q_dim + pack_block - 1) // pack_block
        expected_numel = (nb * (nb + 1) // 2) * pack_block * pack_block
        if n_q_dim <= 0 or h_o.numel() != expected_numel:
            return False
    else:
        n_q_dim = int(h_o.shape[0])
        nb = 0
        if h_o.shape[1] != n_q_dim or w_o.shape[0] != n_q_dim:
            return False
    n_kv_dim = int(w_v.shape[1])
    if n_kv_dim <= 0 or n_q_dim % n_kv_dim != 0:
        return False
    g_ratio = n_q_dim // n_kv_dim
    work_dt = torch.float32 if h_o.is_cuda else torch.float64

    with torch.no_grad():
        if is_packed_1d:
            blocks = h_o.view(nb * (nb + 1) // 2, pack_block, pack_block)
            h_diag = block_tri_diag(h_o, n_q_dim, pack_block).detach().to(work_dt).clamp(min=1e-12)
        else:
            blocks = None
            h_diag = torch.diagonal(h_o).detach().to(work_dt).clamp(min=1e-12)
        wo_sq = w_o.detach().to(device=h_diag.device, dtype=work_dt).square()
        if isinstance(o_hout_diag, torch.Tensor) and o_hout_diag.numel() == w_o.shape[1]:
            ho_w = (
                o_hout_diag.detach()
                .to(device=h_diag.device, dtype=work_dt)
                .reshape(1, -1)
                .clamp(min=1e-12)
            )
            ho_w = ho_w / ho_w.mean().clamp(min=1e-12)
            o_row_e = (wo_sq * ho_w).mean(dim=1).clamp(min=1e-12)
        else:
            o_row_e = wo_sq.mean(dim=1).clamp(min=1e-12)
        # Pool across GQA groups for each KV output channel:
        # reshape (n_kv_heads, g_ratio, head_dim) -> average over g_ratio
        if head_dim is not None and int(head_dim) > 0 and n_kv_dim % int(head_dim) == 0:
            eff_head_dim = int(head_dim)
        else:
            eff_head_dim = 128 if (n_kv_dim % 128 == 0) else (64 if (n_kv_dim % 64 == 0) else 1)
        n_kv_heads = n_kv_dim // eff_head_dim
        h_grp = h_diag.view(n_kv_heads, g_ratio, eff_head_dim).mean(dim=1).reshape(n_kv_dim)
        o_grp = o_row_e.view(n_kv_heads, g_ratio, eff_head_dim).mean(dim=1).reshape(n_kv_dim)

        d_kv = (o_grp / h_grp).pow(0.25)
        d_kv = d_kv / d_kv.log().mean().exp().clamp(min=1e-12)
        d_kv = d_kv.clamp(clamp_min, clamp_max)

        # Expand to query dimension (n_kv_heads, g_ratio, eff_head_dim) -> (n_q_dim,)
        d_q = (
            d_kv.view(n_kv_heads, 1, eff_head_dim)
            .expand(n_kv_heads, g_ratio, eff_head_dim)
            .reshape(n_q_dim)
        )
        inv_d_q = 1.0 / d_q

        # W_V <- W_V * diag(d_kv); W_O <- diag(1/d_q) * W_O; H_O <- diag(d_q) * H_O * diag(d_q)
        # Because y_v_new = y_v * d, o_proj input scales by d, so H_o_new = D H_o D.
        w_v.mul_(d_kv.to(device=w_v.device, dtype=w_v.dtype).unsqueeze(0))
        w_o.mul_(inv_d_q.to(device=w_o.device, dtype=w_o.dtype).unsqueeze(1))
        d_h = d_q.to(device=h_o.device, dtype=h_o.dtype)
        if is_packed_1d and blocks is not None:
            block_tri_scale_diag(h_o, n_q_dim, d_h, pack_block)
        else:
            h_o.mul_(d_h.unsqueeze(1))
            h_o.mul_(d_h.unsqueeze(0))
        if v_hout_div_out is not None:
            v_key_str = str(getattr(v_lin, "key", ""))
            if v_key_str:
                v_hout_div_out[v_key_str] = (
                    d_kv.detach().to(device="cpu", dtype=torch.float32).square()
                )
    return True


def _unpack_sym_triu(t: torch.Tensor, n: int) -> torch.Tensor | None:
    """Unpack row-major upper-triangular symmetric matrix (or clone 2D) into a fresh float32 tensor."""
    return unpack_upper_tri_maybe(t, n)


def _load_o_hin(in_args: Any, linears: list[Any]) -> tuple[str, torch.Tensor] | None:
    """Load o_proj external 'hin' from in_args['hessians'] as a fresh 2D CPU float32 matrix."""
    if not isinstance(in_args, dict):
        return None
    hess_dir = in_args.get("hessians")
    if not hess_dir:
        return None
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if o_lin is None:
        return None
    import os

    path = os.path.join(str(hess_dir), f"{o_lin.key}.safetensors")
    if not os.path.isfile(path):
        return None
    n = int(getattr(o_lin, "in_features", 0) or 0)
    if n <= 0:
        o_inner = getattr(o_lin, "inner", o_lin)
        w_o = getattr(o_inner, "weight", None)
        if isinstance(w_o, torch.Tensor) and w_o.ndim == 2:
            n = int(w_o.shape[0])
    if n <= 0:
        return None
    try:
        from safetensors import SafetensorError, safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            if "hin" not in f.keys():  # noqa: SIM118
                return None
            unpacked = _unpack_sym_triu(f.get_tensor("hin"), n)
            if unpacked is None:
                return None
            return str(o_lin.key), unpacked
    except (OSError, ValueError, KeyError, RuntimeError, SafetensorError):
        return None


def _load_o_hout_diag(in_args: Any, linears: list[Any]) -> torch.Tensor | None:
    if not isinstance(in_args, dict):
        return None
    hess_dir = in_args.get("hessians")
    if not hess_dir:
        return None
    o_lin = next((m for m in linears if str(getattr(m, "key", "")).endswith(".o_proj")), None)
    if o_lin is None:
        return None
    import os

    path = os.path.join(str(hess_dir), f"{o_lin.key}.safetensors")
    if not os.path.isfile(path):
        return None
    try:
        from safetensors import SafetensorError, safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())  # noqa: SIM118
            if "hout_diag" in keys:
                return f.get_tensor("hout_diag").float()
            if "hout" in keys:
                o_inner = getattr(o_lin, "inner", o_lin)
                w_o = getattr(o_inner, "weight", None)
                m = int(
                    getattr(o_lin, "out_features", 0)
                    or (w_o.shape[1] if isinstance(w_o, torch.Tensor) and w_o.ndim == 2 else 0)
                )
                if m > 0:
                    unpacked = _unpack_sym_triu(f.get_tensor("hout"), m)
                    if unpacked is not None:
                        return torch.diagonal(unpacked).clone()
    except (OSError, ValueError, KeyError, RuntimeError, SafetensorError):
        return None
    return None
