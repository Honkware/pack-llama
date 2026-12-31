"""Reversible pre-quant algebraic diagonal folding hooks for exllamav3 conversion."""

from __future__ import annotations

import threading
from typing import Any

import torch

from ..core.specs import ArchTrait
from ..encode.algebraic_fold import apply_ssm_norm_out_fold, apply_swiglu_up_down_fold
from ..encode.block_vo import _load_o_hout_diag
from .contract_check import env_disabled


def _load_down_hout_diag(in_args: Any, linears: list[Any]) -> torch.Tensor | None:
    if not isinstance(in_args, dict):
        return None
    hess_dir = in_args.get("hessians")
    if not hess_dir:
        return None
    d_lin = next(
        (m for m in linears if str(getattr(m, "key", "")).endswith((".down_proj", ".w2"))),
        None,
    )
    if d_lin is None:
        return None
    from pathlib import Path

    from safetensors import safe_open

    key = str(getattr(d_lin, "key", ""))
    cand = Path(str(hess_dir)) / f"{key}.safetensors"
    if not cand.is_file():
        return None
    try:
        with safe_open(str(cand), framework="pt", device="cpu") as f:
            if "hout_diag" in set(f.keys()):
                return f.get_tensor("hout_diag").float()
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _rescale_up_hout(hout_t: Any, div_sq: torch.Tensor) -> Any:
    if hasattr(hout_t, "with_diag_div") and callable(hout_t.with_diag_div):
        shape: tuple[int, ...] = tuple(getattr(hout_t, "shape", ()))
        if len(shape) == 2 and shape[0] == div_sq.numel() and shape[1] == div_sq.numel():
            return hout_t.with_diag_div(div_sq)
        return hout_t
    if not isinstance(hout_t, torch.Tensor):
        return hout_t
    if hout_t.ndim == 1 and hout_t.numel() == div_sq.numel():
        return (
            hout_t.float() / div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12)
        ).to(hout_t.dtype)
    if hout_t.ndim == 2 and hout_t.shape[0] == div_sq.numel() and hout_t.shape[1] == div_sq.numel():
        inv_d = div_sq.to(device=hout_t.device, dtype=torch.float32).clamp(min=1e-12).rsqrt()
        return (hout_t.float() * inv_d.unsqueeze(1) * inv_d.unsqueeze(0)).to(hout_t.dtype)
    return hout_t


def _build_module_meta(cfg: Any, linears: list[Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {"gated": True}
    if cfg is not None:
        act = getattr(cfg, "hidden_act", None) or getattr(cfg, "activation_fn", None)
        if act is not None:
            meta["activation_fn"] = str(act)
        for attr in ("act_limit", "act_limit2"):
            val = getattr(cfg, attr, None)
            if val is not None:
                meta[attr] = float(val)
    for lin in linears:
        parent = getattr(lin, "parent", None)
        if parent is not None:
            for attr in ("activation_fn", "act_limit", "act_limit2", "gated"):
                if hasattr(parent, attr):
                    meta[attr] = getattr(parent, attr)
            unp = getattr(parent, "unpadded_intermediate_size", None)
            if unp is not None:
                meta["unpadded_inter_dim"] = int(unp)
            break
    if "unpadded_inter_dim" not in meta:
        for lin in linears:
            if str(getattr(lin, "key", "")).endswith((".up_proj", ".w3")):
                unp_lin = getattr(lin, "out_features_unpadded", None)
                if unp_lin is not None:
                    meta["unpadded_inter_dim"] = int(unp_lin)
                    break
    return meta


def install_algebraic_fold_hooks(
    convert_mod: Any,
    *,
    enable_up_down_fold: bool = False,
    enable_ssm_norm_fold: bool = True,
    enable_rms_norm_fold: bool = False,
    traits: ArchTrait = ArchTrait.NONE,
) -> dict[str, Any]:
    """Install reversible pre-quant SwiGLU/GeGLU up->down and SSM norm->o_proj folding hooks."""
    stats = {"up_down_applied": 0, "ssm_norm_applied": 0, "rms_norm_applied": 0}
    if env_disabled("PACK_LLAMA_DISABLE_ALGEBRAIC_FOLD") or not (
        enable_up_down_fold or enable_ssm_norm_fold or enable_rms_norm_fold
    ):
        return {"originals": {}, "stats": stats, "up_hout_divs": {}, "disabled": True}

    originals: dict[str, Any] = {}
    override_lock = threading.Lock()
    up_hout_divs: dict[str, torch.Tensor] = {}

    orig_get_h_data = getattr(convert_mod, "get_H_data", None)
    if orig_get_h_data is not None:
        originals["get_H_data"] = orig_get_h_data

        def _wrapped_get_h_data(in_args: Any, linear: Any, capture_H: Any, state: Any) -> Any:
            hd, hout = orig_get_h_data(in_args, linear, capture_H, state)
            lin_key = str(getattr(linear, "key", ""))
            with override_lock:
                u_div = up_hout_divs.get(lin_key)
            if u_div is not None and hout is not None:
                if isinstance(hout, dict):
                    hout = dict(hout)
                    for hk in ("hout_diag", "H_out", "hout"):
                        if hk in hout and (
                            isinstance(hout[hk], torch.Tensor) or hasattr(hout[hk], "with_diag_div")
                        ):
                            hout[hk] = _rescale_up_hout(hout[hk], u_div)
                else:
                    hout = _rescale_up_hout(hout, u_div)
            return hd, hout

        convert_mod.get_H_data = _wrapped_get_h_data

    orig_get_out_diags = getattr(convert_mod, "get_out_hessian_diags", None)
    if orig_get_out_diags is not None:
        originals["get_out_hessian_diags"] = orig_get_out_diags

        def _wrapped_get_out_diags(*args: Any, **kwargs: Any) -> Any:
            diags = orig_get_out_diags(*args, **kwargs)
            if isinstance(diags, dict):
                with override_lock:
                    cur_divs = dict(up_hout_divs)
                if cur_divs:
                    out_d = dict(diags)
                    for uk, d_sq in cur_divs.items():
                        if uk in out_d and isinstance(out_d[uk], torch.Tensor):
                            out_d[uk] = _rescale_up_hout(out_d[uk], d_sq)
                    return out_d
            return diags

        convert_mod.get_out_hessian_diags = _wrapped_get_out_diags

    for fn_name in (
        "quantize_linears_single",
        "quantize_linears_parallel",
        "quantize_affinity_gate_up",
    ):
        if not hasattr(convert_mod, fn_name):
            continue
        orig_fn = getattr(convert_mod, fn_name)
        originals[fn_name] = orig_fn

        def _make_wrapper(orig: Any) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                local_divs: dict[str, torch.Tensor] = {}
                if len(args) >= 8 and isinstance(args[1], list) and isinstance(args[7], dict):
                    in_args, linears, cfg, cap_h = args[0], args[1], args[2], args[7]
                    if enable_up_down_fold:
                        d_hout = _load_down_hout_diag(in_args, linears)
                        meta = _build_module_meta(cfg, linears)
                        stats["up_down_applied"] += apply_swiglu_up_down_fold(
                            linears,
                            cap_h,
                            module_meta=meta,
                            down_hout_diag=d_hout,
                            up_hout_div_out=local_divs,
                        )
                    if enable_ssm_norm_fold and (traits & ArchTrait.RECURRENT_SSM):
                        o_hout = _load_o_hout_diag(in_args, linears)
                        for lin in linears:
                            parent = getattr(lin, "parent", None)
                            if parent is not None and (
                                getattr(parent, "ssm_norm", None) is not None
                                or getattr(parent, "norm", None) is not None
                            ):
                                stats["ssm_norm_applied"] += apply_ssm_norm_out_fold(
                                    parent,
                                    linears,
                                    cap_h,
                                    o_hout_diag=o_hout,
                                )
                                break
                call_args = args
                call_kwargs = kwargs
                if local_divs:
                    if len(args) >= 10 and isinstance(args[9], dict):
                        scaled_os = dict(args[9])
                        for uk, d_sq in local_divs.items():
                            if uk in scaled_os:
                                scaled_os[uk] = _rescale_up_hout(scaled_os[uk], d_sq)
                        call_args = (*args[:9], scaled_os, *args[10:])
                    elif isinstance(kwargs.get("out_sens"), dict):
                        scaled_os = dict(kwargs["out_sens"])
                        for uk, d_sq in local_divs.items():
                            if uk in scaled_os:
                                scaled_os[uk] = _rescale_up_hout(scaled_os[uk], d_sq)
                        call_kwargs = {**kwargs, "out_sens": scaled_os}
                    with override_lock:
                        up_hout_divs.update(local_divs)
                try:
                    return orig(*call_args, **call_kwargs)
                finally:
                    if local_divs:
                        with override_lock:
                            for uk in local_divs:
                                up_hout_divs.pop(uk, None)

            return _wrapped

        setattr(convert_mod, fn_name, _make_wrapper(orig_fn))

    return {"originals": originals, "stats": stats, "up_hout_divs": up_hout_divs}


def remove_algebraic_fold_hooks(convert_mod: Any, handle: dict[str, Any]) -> None:
    """Restore original functions wrapped by install_algebraic_fold_hooks."""
    for fn_name, orig_fn in handle.get("originals", {}).items():
        setattr(convert_mod, fn_name, orig_fn)
    divs = handle.get("up_hout_divs")
    if isinstance(divs, dict):
        divs.clear()


__all__ = ["install_algebraic_fold_hooks", "remove_algebraic_fold_hooks"]
