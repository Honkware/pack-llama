"""Reversible H_out-weighted block V<->O diagonal equivalence hooks."""

from __future__ import annotations

import threading
from typing import Any

import torch

from ..core.specs import ArchTrait
from ..encode.block_vo import _load_o_hin, _load_o_hout_diag, apply_block_vo_diagonal_transform
from .contract_check import env_disabled


def install_block_vo_hooks(
    convert_mod: Any,
    *,
    traits: ArchTrait = ArchTrait.NONE,
) -> dict[str, Any]:
    """Wrap convert_model.quantize_linears_single/parallel to apply H_out-weighted Diagonal V <-> O."""
    if env_disabled("PACK_LLAMA_DISABLE_BLOCK_VO"):
        return {"originals": {}, "stats": {"vo_applied": 0}, "disabled": True}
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
    v_divs = handle.get("v_hout_divs")
    if isinstance(v_divs, dict):
        v_divs.clear()


__all__ = ["install_block_vo_hooks", "remove_block_vo_hooks"]
