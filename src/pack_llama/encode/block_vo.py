"""H_out-weighted block V<->O diagonal equivalence transform and hooks."""

from __future__ import annotations

import threading
from typing import Any

import torch

from ..specs import ArchTrait
from ..sym_ops import unpack_upper_tri_maybe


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
            diag_parts: list[torch.Tensor] = []
            start = 0
            for bi in range(nb):
                diag_parts.append(torch.diagonal(blocks[start]))
                start += nb - bi
            h_diag = torch.cat(diag_parts, dim=0)[:n_q_dim].detach().to(work_dt).clamp(min=1e-12)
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
        # Note: since y_v_new = y_v * d, input to o_proj scales by d, so H_o_new = E[(x*d)(x*d)^T] = D H_o D!
        w_v.mul_(d_kv.to(device=w_v.device, dtype=w_v.dtype).unsqueeze(0))
        w_o.mul_(inv_d_q.to(device=w_o.device, dtype=w_o.dtype).unsqueeze(1))
        d_h = d_q.to(device=h_o.device, dtype=h_o.dtype)
        if is_packed_1d and blocks is not None:
            d_pad = torch.zeros(nb * pack_block, dtype=h_o.dtype, device=h_o.device)
            d_pad[:n_q_dim] = d_h
            d_blocks = d_pad.view(nb, pack_block)
            start = 0
            for bi in range(nb):
                row_len = nb - bi
                blocks[start : start + row_len].mul_(d_blocks[bi].view(1, pack_block, 1))
                blocks[start : start + row_len].mul_(d_blocks[bi:].view(row_len, 1, pack_block))
                start += row_len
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
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            if "hin" not in f.keys():  # noqa: SIM118
                return None
            unpacked = _unpack_sym_triu(f.get_tensor("hin"), n)
            if unpacked is None:
                return None
            return str(o_lin.key), unpacked
    except Exception:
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
        from safetensors import safe_open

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
    except Exception:
        return None
    return None


def install_block_vo_hooks(
    convert_mod: Any,
    *,
    traits: ArchTrait = ArchTrait.NONE,
) -> dict[str, Any]:
    """Wrap convert_model.quantize_linears_single/parallel to apply H_out-weighted Diagonal V <-> O."""
    originals: dict[str, Any] = {}
    stats = {"vo_applied": 0}
    override_lock = threading.Lock()
    hin_overrides: dict[str, torch.Tensor] = {}
    v_hout_divs: dict[str, torch.Tensor] = {}

    def _rescale_hout_tensor(hout_t: Any, div_sq: torch.Tensor) -> Any:
        if hasattr(hout_t, "with_diag_div") and callable(hout_t.with_diag_div):
            shape: tuple[int, ...] = tuple(getattr(hout_t, "shape", ()))
            if len(shape) == 2 and shape[0] == div_sq.numel() and shape[1] == div_sq.numel():
                return hout_t.with_diag_div(div_sq)
            return hout_t
        if not isinstance(hout_t, torch.Tensor):
            return hout_t
        if hout_t.ndim == 1 and hout_t.numel() == div_sq.numel():
            return (
                hout_t.float()
                / div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12)
            ).to(hout_t.dtype)
        if (
            hout_t.ndim == 2
            and hout_t.shape[0] == div_sq.numel()
            and hout_t.shape[1] == div_sq.numel()
        ):
            inv_d = div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12).rsqrt()
            return (hout_t.float() * inv_d.unsqueeze(1) * inv_d.unsqueeze(0)).to(hout_t.dtype)
        return hout_t

    orig_get_h_data = getattr(convert_mod, "get_H_data", None)
    if orig_get_h_data is not None:
        originals["get_H_data"] = orig_get_h_data

        def _wrapped_get_h_data(in_args: Any, linear: Any, capture_H: Any, state: Any) -> Any:
            hd, hout = orig_get_h_data(in_args, linear, capture_H, state)
            lin_key = str(getattr(linear, "key", ""))
            with override_lock:
                h_ov = hin_overrides.get(lin_key)
                v_div = v_hout_divs.get(lin_key)
            if h_ov is not None and not state and isinstance(hd, dict):
                hd["H"] = h_ov
                hd["count"] = 1
                if not hd.get("H_swap_device"):
                    hd["H_swap_device"] = getattr(linear, "device", None)
            if v_div is not None and hout is not None:
                if isinstance(hout, dict):
                    hout = dict(hout)
                    for hk in ("hout_diag", "H_out", "hout"):
                        if hk in hout and (
                            isinstance(hout[hk], torch.Tensor) or hasattr(hout[hk], "with_diag_div")
                        ):
                            hout[hk] = _rescale_hout_tensor(hout[hk], v_div)
                else:
                    hout = _rescale_hout_tensor(hout, v_div)
            return hd, hout

        convert_mod.get_H_data = _wrapped_get_h_data

    orig_get_out_diags = getattr(convert_mod, "get_out_hessian_diags", None)
    if orig_get_out_diags is not None:
        originals["get_out_hessian_diags"] = orig_get_out_diags

        def _wrapped_get_out_diags(*args: Any, **kwargs: Any) -> Any:
            diags = orig_get_out_diags(*args, **kwargs)
            if isinstance(diags, dict):
                with override_lock:
                    cur_divs = dict(v_hout_divs)
                if cur_divs:
                    out_d = dict(diags)
                    for vk, d_sq in cur_divs.items():
                        if vk in out_d and isinstance(out_d[vk], torch.Tensor):
                            out_d[vk] = _rescale_hout_tensor(out_d[vk], d_sq)
                    return out_d
            return diags

        convert_mod.get_out_hessian_diags = _wrapped_get_out_diags

    for fn_name in ("quantize_linears_single", "quantize_linears_parallel"):
        if hasattr(convert_mod, fn_name):
            orig_fn = getattr(convert_mod, fn_name)
            originals[fn_name] = orig_fn

            def _make_wrapper(orig: Any) -> Any:
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    # Signature: (args, linears, config, strategy, idx, devices, device_ratios, capture_H, ...)
                    ov_key: str | None = None
                    local_v_divs: dict[str, torch.Tensor] = {}
                    if len(args) >= 8 and isinstance(args[1], list) and isinstance(args[7], dict):
                        o_hout_diag = _load_o_hout_diag(args[0], args[1])
                        cfg_hd = getattr(args[2], "head_dim", None)
                        if apply_block_vo_diagonal_transform(
                            args[1],
                            args[7],
                            traits=traits,
                            o_hout_diag=o_hout_diag,
                            head_dim=cfg_hd,
                            v_hout_div_out=local_v_divs,
                        ):
                            stats["vo_applied"] += 1
                    elif (
                        len(args) >= 8
                        and isinstance(args[1], list)
                        and args[7] is None
                        and orig_get_h_data is not None
                        and not (traits & ArchTrait.HAS_V_NORM)
                        and not any(
                            str(getattr(m, "key", "")).endswith(".v_proj_ctx")
                            or str(getattr(m, "key", "")) == "v_proj_ctx"
                            for m in args[1]
                        )
                    ):
                        loaded = _load_o_hin(args[0], args[1])
                        if loaded is not None:
                            o_key, h_o_ext = loaded
                            o_hout_diag = _load_o_hout_diag(args[0], args[1])
                            cfg_hd = getattr(args[2], "head_dim", None)
                            if apply_block_vo_diagonal_transform(
                                args[1],
                                None,
                                traits=traits,
                                o_hout_diag=o_hout_diag,
                                head_dim=cfg_hd,
                                o_hin=h_o_ext,
                                v_hout_div_out=local_v_divs,
                            ):
                                with override_lock:
                                    hin_overrides[o_key] = h_o_ext
                                ov_key = o_key
                                stats["vo_applied"] += 1
                    if local_v_divs:
                        with override_lock:
                            v_hout_divs.update(local_v_divs)
                    try:
                        return orig(*args, **kwargs)
                    finally:
                        if ov_key is not None or local_v_divs:
                            with override_lock:
                                if ov_key is not None:
                                    hin_overrides.pop(ov_key, None)
                                for vk in local_v_divs:
                                    v_hout_divs.pop(vk, None)

                return _wrapped

            setattr(convert_mod, fn_name, _make_wrapper(orig_fn))
    return {
        "originals": originals,
        "stats": stats,
        "hin_overrides": hin_overrides,
        "v_hout_divs": v_hout_divs,
    }


def remove_block_vo_hooks(convert_mod: Any, handle: dict[str, Any]) -> None:
    """Restore original quantize_linears_single/parallel and get_H_data functions on convert_mod."""
    for fn_name, orig_fn in handle.get("originals", {}).items():
        setattr(convert_mod, fn_name, orig_fn)
    overrides = handle.get("hin_overrides")
    if isinstance(overrides, dict):
        overrides.clear()
