"""Supplementary PTQ hooks delegating directly to encode/ and ldlq/ with zero fallback math."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from ..encode import _TLS as _ENCODE_TLS
from ..encode.kron import compute_block16_hot_first_order
from ..encode.scales import compute_vo_equivalence_transform
from ..ldlq.hessian import shrink_lw_qis
from .contract_check import env_disabled, require_symbols
from .patches_moe import build_ungated_moe_affinity_hook

DISABLE_PTQ_HOOKS_ENV = "PACK_LLAMA_DISABLE_PTQ_HOOKS"


def partition_gpu_pairs(num_gpus: int, device_names: list[str] | None = None) -> list[list[int]]:
    """Group multi-GPU indices into balanced homogeneous pairs for parallel conversion."""
    n = max(1, int(num_gpus))
    if n == 1:
        return [[0]]
    if device_names and len(device_names) == n:
        buckets: dict[str, list[int]] = {}
        for idx, name in enumerate(device_names):
            buckets.setdefault(name, []).append(idx)
        groups: list[list[int]] = []
        for idxs in buckets.values():
            for i in range(0, len(idxs), 2):
                groups.append(idxs[i : i + 2])
        return groups
    return [list(range(i, min(n, i + 2))) for i in range(0, n, 2)]


def clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
    """Apply softslab clamping on output-channel sensitivity scales for FP16 stability."""
    if scales.numel() == 0 or slab_size <= 0:
        return scales
    s = scales.detach().to(torch.float32)
    flat = s.reshape(-1)
    n = int(flat.numel())
    out = flat.clone()
    for start in range(0, n, slab_size):
        end = min(n, start + slab_size)
        blk = flat[start:end].clamp(min=1e-6)
        med = torch.median(blk)
        lo = (med * 0.25).clamp(min=1e-4)
        hi = (med * 4.0).clamp(max=16.0)
        out[start:end] = blk.clamp(min=float(lo.item()), max=float(hi.item()))
    return out.reshape(scales.shape).to(dtype=scales.dtype, device=scales.device)


def winsorized_quadratic_weights(router_w: torch.Tensor, cap_q: float = 0.995) -> torch.Tensor:
    """Compute winsorized quadratic routing weights p^2 preserving effective sample size."""
    w = router_w.detach().to(torch.float32).clamp(min=0.0)
    if w.numel() == 0:
        return w
    q = w * w
    mean_q = q.mean().clamp(min=1e-12)
    q_norm = q / mean_q
    if q_norm.numel() >= 16:
        cap = torch.quantile(q_norm.reshape(-1), cap_q).clamp(min=1.0)
        q_norm = torch.clamp(q_norm, max=cap)
    return q_norm.to(dtype=router_w.dtype, device=router_w.device)


def quantize_with_pre_ldl_order(
    weight: torch.Tensor,
    h_in: torch.Tensor,
    quant_fn: Any,
    *,
    block_size: int = 16,
) -> tuple[Any, torch.Tensor]:
    """Reorder columns by hot-first block-16 variance before calling quant_fn, then invert."""
    perm = compute_block16_hot_first_order(h_in, block_size=block_size)
    inv_perm = torch.argsort(perm)
    w_ord = weight.index_select(0, perm)
    h_ord = h_in.index_select(0, perm).index_select(1, perm)
    return quant_fn(w_ord, h_ord), inv_perm


def _clamp_su_overflow(su_t: torch.Tensor, x_max: Any) -> torch.Tensor:
    if not isinstance(x_max, torch.Tensor) or x_max.numel() != su_t.numel():
        return su_t
    lim = (16376.0 * 0.995) / x_max.detach().to(
        device=su_t.device, dtype=torch.float32
    ).abs().clamp(min=1e-12).reshape(su_t.shape)
    return torch.clamp(su_t.to(torch.float32), min=-lim, max=lim).to(su_t.dtype)


def _balance_gauge(su: torch.Tensor, sv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Balance (su, sv) geometric mean in FP32 to prevent FP16 overflow/underflow."""
    su_f = su.detach().to(torch.float32)
    sv_f = sv.detach().to(torch.float32)
    su_abs = su_f.abs().clamp(min=1e-6)
    sv_abs = sv_f.abs().clamp(min=1e-6)
    scale = torch.exp(0.5 * (sv_abs.log().mean() - su_abs.log().mean())).clamp(0.25, 4.0)
    return (su_f * scale).to(su.dtype), (sv_f / scale).to(sv.dtype)


@contextmanager
def install_ptq_hooks(
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
    exl3_convert_mod: Any | None = None,
    *,
    enable_salience_suh: bool = True,
    enable_slab_out_scales: bool = True,
    enable_quadratic_moe_h: bool = True,
    enable_hot_first: bool = True,
    enable_two_sided_refit: bool = True,
    enable_fp16_gauge_balance: bool = True,
    enable_viterbi_v2: bool = True,
    enable_ungated_moe_affinity: bool = True,
    enable_moe_down_lw_qis: bool = True,
    sigma_reg_out_floor: float = 0.05,
    strict: bool = False,
) -> Iterator[dict[str, int]]:
    """Reversibly install pack-llama PTQ hooks into stock exllamav3 without duplicate fallback math."""
    stats: dict[str, int] = {
        "salience_suh_calls": 0,
        "slab_out_scales_calls": 0,
        "quadratic_moe_calls": 0,
        "hot_first_calls": 0,
        "prepare_hout_damped_calls": 0,
        "two_sided_refit_calls": 0,
        "fp16_gauge_balance_calls": 0,
        "ungated_moe_affinity_experts": 0,
        "eb_shared_hessian_calls": 0,
        "viterbi_v2_enabled": 1 if enable_viterbi_v2 else 0,
    }
    if env_disabled(DISABLE_PTQ_HOOKS_ENV):
        yield stats
        return

    if exl3_quant_mod is None:
        from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod
    if exl3_linear_mod is None:
        from exllamav3.modules import linear as exl3_linear_mod
    if exl3_moe_aff_mod is None:
        try:
            from exllamav3.conversion import moe_affinity as exl3_moe_aff_mod
        except ModuleNotFoundError:
            exl3_moe_aff_mod = None
    if exl3_convert_mod is None:
        try:
            from exllamav3.conversion import convert_model as exl3_convert_mod
        except ModuleNotFoundError:
            exl3_convert_mod = None

    if strict:
        require_symbols(
            exl3_quant_mod,
            "exl3_quant_mod",
            ("regularize", "refit_scales"),
            disable_env=DISABLE_PTQ_HOOKS_ENV,
        )

    saved: list[tuple[Any, str, Any]] = []
    tls = threading.local()
    prev_viterbi_env = os.environ.get("PACK_LLAMA_VITERBI_V2")
    if enable_viterbi_v2:
        os.environ["PACK_LLAMA_VITERBI_V2"] = "1"

    def _patch(obj: Any, attr: str, new_fn: Any) -> None:
        if obj is not None and hasattr(obj, attr):
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, new_fn)

    if enable_slab_out_scales and hasattr(exl3_quant_mod, "sensitivity_out_scales"):
        orig_sens = exl3_quant_mod.sensitivity_out_scales

        def _pl_sensitivity_out_scales(
            out_channel_scales: torch.Tensor, out_sensitivity: torch.Tensor
        ) -> torch.Tensor | None:
            res = orig_sens(out_channel_scales, out_sensitivity)
            if res is None:
                return None
            stats["slab_out_scales_calls"] += 1
            return clamp_slab_scales(res, slab_size=128)

        _patch(exl3_quant_mod, "sensitivity_out_scales", _pl_sensitivity_out_scales)

    if enable_salience_suh and hasattr(exl3_quant_mod, "regularize"):
        orig_reg = exl3_quant_mod.regularize

        def _pl_regularize(
            weight: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            quant_args: dict[str, Any],
            verbose: bool,
            H_diag: torch.Tensor | None,
            pb: Any,
            skip_g_scale: bool = False,
            q_fallback: bool = False,
        ) -> Any:
            if isinstance(quant_args, dict):
                tls.out_hessian_diag = quant_args.get("out_hessian_diag")
                tls.x_max_abs = quant_args.get("x_max_abs")
            su_in = su
            if (
                H_diag is not None
                and not q_fallback
                and weight.ndim == 2
                and weight.shape[0] >= 128
            ):
                hd = H_diag.reshape(-1)
                if hd.numel() == weight.shape[0]:
                    u_opt = compute_vo_equivalence_transform(weight, hd)
                    if u_opt is not None:
                        su_in = (su.to(torch.float32) * u_opt.to(su.device, torch.float32).reshape(su.shape)).to(su.dtype)
                        stats["salience_suh_calls"] += 1
            return orig_reg(
                weight,
                su_in,
                sv,
                quant_args,
                verbose,
                H_diag,
                pb,
                skip_g_scale=skip_g_scale,
                q_fallback=q_fallback,
            )

        _patch(exl3_quant_mod, "regularize", _pl_regularize)

    if (
        enable_quadratic_moe_h
        and hasattr(exl3_linear_mod, "Linear")
        and hasattr(exl3_linear_mod.Linear, "capture_H")
    ):
        orig_cap = exl3_linear_mod.Linear.capture_H

        def _pl_capture_H(
            self: Any,
            x: torch.Tensor,
            params: dict[str, Any],
            bad_rows_out: torch.Tensor | None = None,
        ) -> Any:
            row_w = params.get("capture_row_w")
            if isinstance(row_w, torch.Tensor):
                patched_params = dict(params)
                patched_params["capture_row_w"] = winsorized_quadratic_weights(row_w)
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            aff = params.get("moe_affinity")
            if isinstance(aff, dict) and aff:
                patched_params = dict(params)
                patched_params["moe_affinity"] = {
                    k: (winsorized_quadratic_weights(v) if isinstance(v, torch.Tensor) else v)
                    for k, v in aff.items()
                }
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            return orig_cap(self, x, params, bad_rows_out)

        _patch(exl3_linear_mod.Linear, "capture_H", _pl_capture_H)

    if hasattr(exl3_quant_mod, "prepare_H_out"):
        orig_prep_hout = exl3_quant_mod.prepare_H_out

        def _pl_prepare_H_out(
            H_out: torch.Tensor,
            sv: torch.Tensor,
            quant_args: dict[str, Any],
            verbose: bool,
            device: Any,
        ) -> Any:
            qa = dict(quant_args)
            if float(qa.get("sigma_reg_out", qa.get("sigma_reg", 0.025))) < sigma_reg_out_floor:
                qa["sigma_reg_out"] = sigma_reg_out_floor
                stats["prepare_hout_damped_calls"] += 1
            tls.H_out = H_out
            _ENCODE_TLS.H_out = H_out
            return orig_prep_hout(H_out, sv, qa, verbose, device)

        _patch(exl3_quant_mod, "prepare_H_out", _pl_prepare_H_out)

    if hasattr(exl3_quant_mod, "prepare_H_out_batch"):
        orig_prep_hout_batch = exl3_quant_mod.prepare_H_out_batch

        def _pl_prepare_H_out_batch(
            H_out_list: list[torch.Tensor],
            sv_list: list[torch.Tensor],
            quant_args_list: list[dict[str, Any]],
            device: Any,
            *,
            shared_H_out: bool = False,
        ) -> Any:
            patched_qas: list[dict[str, Any]] = []
            for qa_in in quant_args_list:
                qa = dict(qa_in)
                if float(qa.get("sigma_reg_out", qa.get("sigma_reg", 0.025))) < sigma_reg_out_floor:
                    qa["sigma_reg_out"] = sigma_reg_out_floor
                    stats["prepare_hout_damped_calls"] += 1
                patched_qas.append(qa)
            if H_out_list:
                tls.H_out = H_out_list[0]
                _ENCODE_TLS.H_out = H_out_list[0]
            return orig_prep_hout_batch(
                H_out_list, sv_list, patched_qas, device, shared_H_out=shared_H_out
            )

        _patch(exl3_quant_mod, "prepare_H_out_batch", _pl_prepare_H_out_batch)

    if enable_fp16_gauge_balance and hasattr(exl3_quant_mod, "refit_scales"):
        orig_refit = exl3_quant_mod.refit_scales

        def _pl_refit_scales(
            weight: torch.Tensor,
            weight_q: torch.Tensor,
            H: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            x_max = getattr(tls, "x_max_abs", None) or getattr(_ENCODE_TLS, "x_max_abs", None)
            tls.x_max_abs = None
            res = orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)
            if (
                getattr(orig_refit, "__name__", "") != "_wrapped_refit_scales"
                and isinstance(res, tuple)
                and len(res) >= 3
            ):
                wq_r, su_r, sv_r = res[0], res[1], res[2]
                su_b, sv_b = _balance_gauge(su_r, sv_r)
                su_b = _clamp_su_overflow(su_b, x_max)
                stats["fp16_gauge_balance_calls"] += 1
                return (wq_r, su_b.view(su_r.shape), sv_b.view(sv_r.shape), *res[3:])
            return res

        _patch(exl3_quant_mod, "refit_scales", _pl_refit_scales)

    if (
        enable_ungated_moe_affinity
        and exl3_moe_aff_mod is not None
        and hasattr(exl3_moe_aff_mod, "quantize_gate_up")
    ):
        pl_gate_up = build_ungated_moe_affinity_hook(exl3_quant_mod, exl3_moe_aff_mod, stats)
        _patch(exl3_moe_aff_mod, "quantize_gate_up", pl_gate_up)
        if exl3_convert_mod is not None and hasattr(exl3_convert_mod, "quantize_affinity_gate_up"):
            _patch(exl3_convert_mod, "quantize_affinity_gate_up", pl_gate_up)

    if (
        enable_moe_down_lw_qis
        and exl3_convert_mod is not None
        and hasattr(exl3_convert_mod, "get_H_data")
    ):
        orig_get_h_data = exl3_convert_mod.get_H_data
        stats["moe_down_lw_qis_applied"] = 0
        stats["moe_down_lw_qis_skipped_hot"] = 0

        def _pl_get_h_data_lw(
            args: Any,
            linear: Any,
            capture_H: Any,
            state: Any,
            _orig: Any = orig_get_h_data,
        ) -> Any:
            hd, hout = _orig(args, linear, capture_H, state)
            key = str(getattr(linear, "key", "") or "")
            if ".experts." not in key or not key.endswith(".down_proj") or not isinstance(hd, dict):
                return hd, hout
            h_in = hd.get("H")
            if not isinstance(h_in, torch.Tensor) or h_in.ndim != 2:
                return hd, hout
            d_dim = int(h_in.shape[0])
            if d_dim != int(h_in.shape[1]) or d_dim < 64 or d_dim > 2048:
                return hd, hout
            n_tok = int(hd.get("num_total", 0) or 0)
            if n_tok <= 0:
                return hd, hout
            if n_tok >= 10 * d_dim:
                stats["moe_down_lw_qis_skipped_hot"] += 1
                return hd, hout
            n_eff = max(8.0, float(n_tok) / 26.8)
            try:
                orig_dt = h_in.dtype
                h_shrunk = shrink_lw_qis(h_in, n_eff)
                if (
                    isinstance(h_shrunk, torch.Tensor)
                    and h_shrunk.shape == h_in.shape
                    and bool(torch.isfinite(h_shrunk).all().item())
                ):
                    hd["H"] = h_shrunk.to(device=h_in.device, dtype=orig_dt)
                    stats["moe_down_lw_qis_applied"] += 1
            except Exception:  # ignore: keep unshrunk Hessian if LW-QIS fails on degenerate input
                pass
            return hd, hout

        _patch(exl3_convert_mod, "get_H_data", _pl_get_h_data_lw)

    try:
        yield stats
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
        if enable_viterbi_v2:
            if prev_viterbi_env is None:
                os.environ.pop("PACK_LLAMA_VITERBI_V2", None)
            else:
                os.environ["PACK_LLAMA_VITERBI_V2"] = prev_viterbi_env


__all__ = [
    "DISABLE_PTQ_HOOKS_ENV",
    "clamp_slab_scales",
    "install_ptq_hooks",
    "partition_gpu_pairs",
    "quantize_with_pre_ldl_order",
    "winsorized_quadratic_weights",
]
