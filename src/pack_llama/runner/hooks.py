"""QuantJobConfig, fallback math helpers, and reversible exllamav3 runner hooks."""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..contract import (
    METHOD_ID,
)

PACK_LLAMA_METHOD_ID = METHOD_ID
POLISH_MAX_BPW = 3.5
_DECODER_LINEAR_SUFFIXES = (
    "_proj.weight",
    ".w1.weight",
    ".w2.weight",
    ".w3.weight",
)
_DFLASH_DRAFT_TOP_LINEAR_KEYS = ("fc.weight", "encoder.fc.weight")
_DFLASH_DRAFT_LAYER_LINEAR_SUFFIXES = (".kernel_projection.weight",)


def _optional_import(module_name: str) -> Any | None:
    """Import a sibling pack_llama module defensively for CPU-only or staged builds."""
    try:
        return importlib.import_module(f".{module_name}", package="pack_llama")
    except Exception:
        return None


@dataclass(frozen=True, slots=True)
class QuantJobConfig:
    in_dir: Path
    work_dir: Path
    out_dir: Path
    target_bpw: float
    head_bits: float | None = None
    vision_bits: int = 6
    mtp_bits: float = 3.0
    ngram_bits: int | None = None
    ngram_file: Path | None = None
    embed_bits: int = 16
    cal_rows: int = 250
    cal_cols: int = 2048
    cal_data: Path | None = None
    polish_val_data: Path | None = None
    stock_cal: bool = False
    hessians_dir: Path | None = None
    hessians_one_sided: bool = False
    out_scales: str = "auto"
    hessians_reg: float | None = 0.10
    recipe_path: Path | None = None
    prep_dir: Path | None = None
    devices: str = "0"
    shard_size_mb: int = 8192
    moe_affinity_eps: float = 0.01
    moe_affinity_rows: int = 262144
    no_swap: bool = False
    checkpoint_interval: int | None = None
    resume: bool = False
    effort: str = "standard"
    polish_mode: str = "auto"
    enable_salience_suh: bool = False
    enable_slab_out_scales: bool = True
    enable_quadratic_moe_h: bool = True
    enable_hot_first: bool = True
    enable_two_sided_refit: bool = True
    enable_fp16_gauge_balance: bool = True
    enable_viterbi_v2: bool = True
    enable_ungated_moe_affinity: bool = True
    enable_adjoint_alloc: bool = False
    enable_sinkhorn_fisher: bool = True
    enable_sign_search: bool = False
    sign_search_trials: int = 0
    kron_refit_rounds: int = 2
    enable_cholesky_cache: bool = True
    enable_eptp: bool = False
    eptp_max_tensors: int = 48
    polish_norms: bool = True
    polish_huber_delta: float = -1.0
    polish_conf_gamma: float = 0.5
    polish_ulp_snap: bool = True
    auto_polish_mix: bool = True
    feed_cold_experts: bool = True
    polish_onpolicy_frac: float | None = None
    disable_onq: bool = False
    sigma_reg_out_floor: float = 0.05
    probe_bpw: float = 2.5
    alloc_mode: str = "auto"
    dry_run: bool = False
    explicit_bits: bool = True
    sc_general_mix: float = 0.15
    config_path: Path | None = None


ConvertConfig = QuantJobConfig


def parse_bits_spec(raw: str | float | int | Sequence[float]) -> list[float]:
    """Parse a single bitrate (e.g. '4.0') or comma-separated batch list (e.g. '2.5,3.0,3.5,4.0')."""
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        vals = [float(v) for v in raw]
        if not vals:
            raise ValueError("bits list must not be empty")
        return vals
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"invalid --bits value: {raw!r}")
    out: list[float] = []
    for p in parts:
        v = float(p)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"invalid bitrate {p!r} in {raw!r}")
        out.append(v)
    return out


def partition_gpu_pairs(devices: str, *, pair_size: int = 2) -> list[str]:
    """Partition a CUDA device string into non-overlapping GPU groups (pairs for >= 4 GPUs)."""
    idxs = parse_device_indices(devices)
    if len(idxs) < pair_size * 2:
        return [",".join(str(i) for i in idxs)]
    groups: list[str] = []
    for i in range(0, len(idxs), pair_size):
        chunk = idxs[i : i + pair_size]
        if len(chunk) == pair_size:
            groups.append(",".join(str(g) for g in chunk))
        elif groups:
            groups[-1] += "," + ",".join(str(g) for g in chunk)
        else:
            groups.append(",".join(str(g) for g in chunk))
    return groups


def _clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
    """Per-128-column-slab dynamic-range clamp preserving inter-slab / inter-head YAQA scaling."""
    flat = scales.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    if n == 0:
        return scales.clone()
    out = torch.empty_like(flat)
    n_full = (n // slab_size) * slab_size
    if n_full > 0:
        blocks = flat[:n_full].view(-1, slab_size)
        rms = torch.sqrt((blocks * blocks).mean(dim=1, keepdim=True)).clamp(min=1e-12)
        out[:n_full] = (torch.clamp(blocks / rms, min=0.25, max=4.0) * rms).reshape(-1)
    if n_full < n:
        tail = flat[n_full:]
        rms_t = torch.sqrt((tail * tail).mean()).clamp(min=1e-12)
        out[n_full:] = torch.clamp(tail / rms_t, min=0.25, max=4.0) * rms_t
    live = out > 1e-12
    if bool(live.any()):
        geom_mean = torch.exp(torch.log(out[live]).mean()).clamp(min=1e-12)
        out[live] = torch.clamp(out[live] / geom_mean, min=0.25, max=4.0)
    return out.reshape(scales.shape).to(scales.dtype)


def _winsorized_quadratic_weights(rw: torch.Tensor, winsor_q: float = 0.99) -> torch.Tensor:
    """Clip extreme router weights at p99 before squaring with zero host-device syncs."""
    rw32 = rw.detach().to(torch.float32).clamp(min=0.0)
    if rw32.numel() >= 8 and 0.0 < winsor_q < 1.0:
        flat = rw32.reshape(-1)
        n_tot = flat.numel()
        sorted_w = torch.sort(flat).values
        n_nz = (flat > 0.0).sum()
        n_zero = n_tot - n_nz
        pos = (n_nz - 1).clamp(min=0).to(torch.float32) * float(winsor_q)
        lo_off = torch.floor(pos).to(torch.long)
        hi_off = torch.ceil(pos).to(torch.long)
        frac = pos - lo_off.to(torch.float32)
        idx_lo = (n_zero + lo_off).clamp(0, n_tot - 1)
        idx_hi = (n_zero + hi_off).clamp(0, n_tot - 1)
        q_val = sorted_w[idx_lo] * (1.0 - frac) + sorted_w[idx_hi] * frac
        max_val = sorted_w[-1].clamp(min=1e-12)
        cap = torch.where(n_nz >= 8, q_val.clamp(min=1e-12), max_val)
        rw32 = torch.minimum(rw32, cap)
    return (rw32 * rw32).to(rw.dtype)


def _fallback_balance_su_sv(
    su: torch.Tensor, sv: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric RMS gauge balance without hard min-normal clamping."""
    su64 = su.detach().to(torch.float64)
    sv64 = sv.detach().to(torch.float64)
    rms_u = max(float(torch.sqrt((su64 * su64).mean()).item()), 1e-12)
    rms_v = max(float(torch.sqrt((sv64 * sv64).mean()).item()), 1e-12)
    g = math.sqrt(rms_v / rms_u)
    return (su64 * g).to(su.dtype), (sv64 / g).to(sv.dtype)


def _fallback_salience_suh(
    weight: torch.Tensor, h_diag: torch.Tensor, slab_size: int = 128
) -> tuple[torch.Tensor, float]:
    """Global (e/h)^(1/4) Cauchy-Schwarz suh fallback when encode module is absent."""
    w64 = weight.detach().to(torch.float64)
    hd = h_diag.detach().to(torch.float64).reshape(-1).clamp(min=1e-12)
    e = (w64 * w64).mean(dim=-1).clamp(min=1e-12)
    u_opt = (e / hd).pow(0.25)
    return u_opt.to(weight.dtype), 1.0


def _fallback_hot_first_order(
    h_mat: torch.Tensor, *, slab_size: int = 128, block_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-16 hot-first ordering fallback based on Hessian diagonal energy."""
    n = h_mat.shape[0]
    diag = torch.diagonal(h_mat.detach().to(torch.float32)).abs()
    n_blocks = n // block_size
    if n_blocks <= 1 or n % block_size != 0:
        idx = torch.arange(n, device=h_mat.device, dtype=torch.long)
        return idx, idx
    blk_scores = diag.view(n_blocks, block_size).mean(dim=1)
    # Backward LDLQ processes high-index blocks first, so place hot blocks at the tail.
    order_blocks = torch.argsort(blk_scores, descending=False)
    offsets = torch.arange(block_size, device=h_mat.device, dtype=torch.long)
    perm = (order_blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=h_mat.device, dtype=torch.long)
    return perm, inv


def _fallback_refit_scales_2hess(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-round alternating least-squares 2-sided scale refit fallback."""
    w = weight.detach().to(torch.float64)
    wq = weight_q.detach().to(torch.float64)
    d_in = torch.diagonal(h_in.detach().to(torch.float64)).clamp(min=1e-12)
    d_out = torch.diagonal(h_out.detach().to(torch.float64)).clamp(min=1e-12)
    r = torch.ones((w.shape[0],), dtype=torch.float64, device=w.device)
    c = torch.ones((w.shape[1],), dtype=torch.float64, device=w.device)
    for _ in range(2):
        q_c = wq * c.unsqueeze(0)
        num_r = ((w * q_c) * d_out.unsqueeze(0)).sum(dim=1)
        den_r = ((q_c * q_c) * d_out.unsqueeze(0)).sum(dim=1).clamp(min=1e-12)
        r = torch.where(den_r > 1e-12, (num_r / den_r).clamp(0.25, 4.0), torch.ones_like(r))
        q_r = wq * r.unsqueeze(1)
        num_c = ((w * q_r) * d_in.unsqueeze(1)).sum(dim=0)
        den_c = ((q_r * q_r) * d_in.unsqueeze(1)).sum(dim=0).clamp(min=1e-12)
        c = torch.where(den_c > 1e-12, (num_c / den_c).clamp(0.25, 4.0), torch.ones_like(c))
    return r.to(weight.dtype), c.to(weight.dtype)


def _fallback_moe_eb_shared_hessian(
    x_cat: torch.Tensor,
    rw: torch.Tensor,
    h_shared: torch.Tensor,
    *,
    tau: float = 128.0,
) -> tuple[torch.Tensor, float, float]:
    """EB_Shared shrinkage toward layer-pooled H_shared for MoE gate_proj/up_proj ONLY."""
    x32 = x_cat.detach().to(torch.float32)
    w = rw.detach().to(torch.float32).clamp(min=0.0)
    nz = w > 0.0
    n_e = int(nz.sum().item())
    if n_e == 0:
        return h_shared.to(torch.float32), 0.0, 0.0
    x_sel = x32[nz]
    w_sel = w[nz]
    d_in = x32.shape[-1]
    if n_e < 2 * d_in:
        h_e = (x_sel.T @ x_sel) / float(n_e)
        n_eff = float(n_e)
    else:
        w2 = _winsorized_quadratic_weights(w_sel)
        w2_sum = float(w2.sum().item())
        w4_sum = float((w2 * w2).sum().item())
        n_eff = (w2_sum * w2_sum) / max(w4_sum, 1e-12)
        xw = x_sel * w2.sqrt().unsqueeze(1)
        h_e = (xw.T @ xw) / max(w2_sum, 1e-12)
    lam = n_eff / (n_eff + tau)
    h_eb = lam * h_e + (1.0 - lam) * h_shared.to(x32.device, torch.float32)
    return h_eb, n_eff, lam


def quantize_with_pre_ldl_order(
    weight_r: torch.Tensor,
    h_in_r: torch.Tensor,
    block_ldl_fn: Any,
    ldlq_fn: Any,
    *,
    h_out_r: torch.Tensor | None = None,
    ldlq_2hess_fn: Any | None = None,
    block_size: int = 16,
    slab_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute H_in_r (and H_out_r) BEFORE block_ldl, run LDLQ, then unpermute weight_q and encoded.

    Never permute post-LDL factor L directly because L is lower-triangular with zero diagonal.
    Permuting H_r before block_ldl preserves exact objective invariance.
    """

    def _order(h_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _fallback_hot_first_order(h_mat, slab_size=slab_size, block_size=block_size)

    _, n_dim = weight_r.shape
    perm_in, inv_in = _order(h_in_r)
    blk_inv_in = torch.div(inv_in[::block_size], block_size, rounding_mode="floor")
    h_in_p = h_in_r.index_select(0, perm_in).index_select(1, perm_in)
    l_in_p = block_ldl_fn(h_in_p)

    if (
        h_out_r is not None
        and ldlq_2hess_fn is not None
        and n_dim >= 2 * slab_size
        and n_dim % slab_size == 0
    ):
        perm_out, inv_out = _order(h_out_r)
        blk_inv_out = torch.div(inv_out[::block_size], block_size, rounding_mode="floor")
        h_out_p = h_out_r.index_select(0, perm_out).index_select(1, perm_out)
        l_out_p = block_ldl_fn(h_out_p)
        w_p = weight_r.index_select(0, perm_in).index_select(1, perm_out)
        wq_p, enc_p = ldlq_2hess_fn(w_p, l_in_p, l_out_p)
        wq = wq_p.index_select(0, inv_in).index_select(1, inv_out)
        enc = enc_p.index_select(0, blk_inv_in).index_select(1, blk_inv_out)
        return wq, enc

    w_p = weight_r.index_select(0, perm_in)
    wq_p, enc_p = ldlq_fn(w_p, l_in_p)
    wq = wq_p.index_select(0, inv_in)
    enc = enc_p.index_select(0, blk_inv_in)
    return wq, enc


@contextmanager
def install_pack_llama_hooks(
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
) -> Iterator[dict[str, int]]:
    """Reversibly install pack-llama v2 PTQ hooks into stock exllamav3 in-process."""
    if exl3_quant_mod is None:
        from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod  # type: ignore[no-redef]
    if exl3_linear_mod is None:
        from exllamav3.modules import linear as exl3_linear_mod  # type: ignore[no-redef]
    if exl3_moe_aff_mod is None:
        try:
            from exllamav3.conversion import moe_affinity as exl3_moe_aff_mod  # type: ignore[no-redef]
        except Exception:
            exl3_moe_aff_mod = None
    if exl3_convert_mod is None:
        try:
            from exllamav3.conversion import convert_model as exl3_convert_mod  # type: ignore[no-redef]
        except Exception:
            exl3_convert_mod = None

    hessian_mod = _optional_import("hessian")
    salience_fn = _fallback_salience_suh
    refit_2hess_fn = _fallback_refit_scales_2hess
    balance_fn = _fallback_balance_su_sv
    eb_shared_fn = (
        getattr(hessian_mod, "moe_eb_shared_hessian", None) or _fallback_moe_eb_shared_hessian
    )
    eb_shared_fast_fn = getattr(hessian_mod, "moe_eb_shared_hessian_fast", None)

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
    saved: list[tuple[Any, str, Any]] = []
    tls = threading.local()
    prev_viterbi_env = os.environ.get("PACK_LLAMA_VITERBI_V2")

    if enable_viterbi_v2:
        os.environ["PACK_LLAMA_VITERBI_V2"] = "1"

    def _patch(obj: Any, attr: str, new_fn: Any) -> None:
        if hasattr(obj, attr):
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, new_fn)

    if (
        enable_slab_out_scales
        and exl3_quant_mod is not None
        and hasattr(exl3_quant_mod, "sensitivity_out_scales")
    ):
        orig_sens = exl3_quant_mod.sensitivity_out_scales

        def _pl_sensitivity_out_scales(
            out_channel_scales: torch.Tensor, out_sensitivity: torch.Tensor
        ) -> torch.Tensor | None:
            res = orig_sens(out_channel_scales, out_sensitivity)
            if res is None:
                return None
            stats["slab_out_scales_calls"] += 1
            return _clamp_slab_scales(res, slab_size=128)

        _patch(exl3_quant_mod, "sensitivity_out_scales", _pl_sensitivity_out_scales)

    if enable_salience_suh and exl3_quant_mod is not None and hasattr(exl3_quant_mod, "regularize"):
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
                    sigma = torch.sqrt(
                        (weight.detach().to(torch.float64) ** 2).mean(dim=-1).clamp(min=1e-12)
                    )
                    u_opt, best_gamma = salience_fn(weight, hd, slab_size=128)
                    if best_gamma > 0.0:
                        ratio = (u_opt.to(torch.float64) / sigma).to(su.dtype).reshape(su.shape)
                        su_in = su * ratio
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
        and exl3_linear_mod is not None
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
                patched_params["capture_row_w"] = _winsorized_quadratic_weights(row_w)
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            aff = params.get("moe_affinity")
            if isinstance(aff, dict) and aff:
                patched_params = dict(params)
                patched_params["moe_affinity"] = {
                    k: (_winsorized_quadratic_weights(v) if isinstance(v, torch.Tensor) else v)
                    for k, v in aff.items()
                }
                stats["quadratic_moe_calls"] += 1
                return orig_cap(self, x, patched_params, bad_rows_out)
            return orig_cap(self, x, params, bad_rows_out)

        _patch(exl3_linear_mod.Linear, "capture_H", _pl_capture_H)

    if exl3_quant_mod is not None and hasattr(exl3_quant_mod, "prepare_H_out"):
        orig_prep_hout = exl3_quant_mod.prepare_H_out

        def _pl_prepare_H_out(
            H_out: torch.Tensor,
            sv: torch.Tensor,
            quant_args: dict[str, Any],
            verbose: bool,
            device: Any,
        ) -> Any:
            qa = dict(quant_args)
            cur_sro = float(qa.get("sigma_reg_out", qa.get("sigma_reg", 0.025)))
            if cur_sro < sigma_reg_out_floor:
                qa["sigma_reg_out"] = sigma_reg_out_floor
                stats["prepare_hout_damped_calls"] += 1
            tls.H_out = H_out
            enc_mod = _optional_import("encode")
            if enc_mod is not None and hasattr(enc_mod, "_TLS"):
                enc_mod._TLS.H_out = H_out
            return orig_prep_hout(H_out, sv, qa, verbose, device)

        _patch(exl3_quant_mod, "prepare_H_out", _pl_prepare_H_out)

    if exl3_quant_mod is not None and hasattr(exl3_quant_mod, "prepare_H_out_batch"):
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
                cur_sro = float(qa.get("sigma_reg_out", qa.get("sigma_reg", 0.025)))
                if cur_sro < sigma_reg_out_floor:
                    qa["sigma_reg_out"] = sigma_reg_out_floor
                    stats["prepare_hout_damped_calls"] += 1
                patched_qas.append(qa)
            if H_out_list:
                tls.H_out = H_out_list[0]
                enc_mod = _optional_import("encode")
                if enc_mod is not None and hasattr(enc_mod, "_TLS"):
                    enc_mod._TLS.H_out = H_out_list[0]
            return orig_prep_hout_batch(
                H_out_list,
                sv_list,
                patched_qas,
                device,
                shared_H_out=shared_H_out,
            )

        _patch(exl3_quant_mod, "prepare_H_out_batch", _pl_prepare_H_out_batch)

    if (
        (enable_two_sided_refit or enable_fp16_gauge_balance)
        and exl3_quant_mod is not None
        and hasattr(exl3_quant_mod, "refit_scales")
    ):
        orig_refit = exl3_quant_mod.refit_scales

        def _clamp_su_overflow(su_t: torch.Tensor, x_max: Any) -> torch.Tensor:
            if not isinstance(x_max, torch.Tensor) or x_max.numel() != su_t.numel():
                return su_t
            lim = (16376.0 * 0.995) / x_max.detach().to(
                device=su_t.device, dtype=torch.float32
            ).abs().clamp(min=1e-12).reshape(su_t.shape)
            return torch.clamp(su_t.to(torch.float32), min=-lim, max=lim).to(su_t.dtype)

        def _pl_refit_scales(
            weight: torch.Tensor,
            weight_q: torch.Tensor,
            H: torch.Tensor,
            su: torch.Tensor,
            sv: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            ho = getattr(tls, "H_out", None)
            if ho is None:
                ho = getattr(tls, "out_hessian_diag", None)
            x_max = getattr(tls, "x_max_abs", None)
            if x_max is None:
                enc_mod = _optional_import("encode")
                if enc_mod is not None and hasattr(enc_mod, "_TLS"):
                    x_max = getattr(enc_mod._TLS, "x_max_abs", None)
            tls.H_out = None
            tls.out_hessian_diag = None
            tls.x_max_abs = None
            if (
                enable_two_sided_refit
                and isinstance(ho, torch.Tensor)
                and ho.ndim == 2
                and ho.shape[0] == weight.shape[1]
            ):
                ho_dev = ho.to(device=weight.device, dtype=weight.dtype)
                r_f, c_f = refit_2hess_fn(weight, weight_q, H, ho_dev)
                wq_new = weight_q * r_f.view(-1, 1) * c_f.view(1, -1)
                su_f = su.reshape(-1) * r_f.reshape(-1)
                sv_f = sv.reshape(-1) * c_f.reshape(-1)
                if enable_fp16_gauge_balance:
                    su_f, sv_f = balance_fn(su_f, sv_f)
                    su_f = _clamp_su_overflow(su_f, x_max)
                    stats["fp16_gauge_balance_calls"] += 1
                stats["two_sided_refit_calls"] += 1
                den_e = max(
                    float(((H @ weight) * (weight @ ho_dev)).sum().item()),
                    1e-30,
                )
                e_b = (
                    float(((H @ (weight - weight_q)) * ((weight - weight_q) @ ho_dev)).sum().item())
                    / den_e
                )
                e_a = (
                    float(((H @ (weight - wq_new)) * ((weight - wq_new) @ ho_dev)).sum().item())
                    / den_e
                )
                return wq_new, su_f.view(su.shape), sv_f.view(sv.shape), e_b, e_a

            res = orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)
            if (
                enable_fp16_gauge_balance
                and getattr(orig_refit, "__name__", "") != "_wrapped_refit_scales"
                and isinstance(res, tuple)
                and len(res) >= 3
            ):
                wq_r, su_r, sv_r = res[0], res[1], res[2]
                su_b, sv_b = balance_fn(su_r, sv_r)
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

        def _pl_quantize_gate_up(
            module: Any,
            linears: list[Any],
            capture_H: dict[str, Any],
            store: dict[str, Any],
            quantize_fn: Any,
            device: Any,
        ) -> list[Any]:
            """Apply EB_Shared shrinkage strictly to MoE gate_proj/up_proj (and ungated w1)."""
            done: set[int] = set()
            exp_batch = int(getattr(exl3_moe_aff_mod, "EXPERT_BATCH", 16))
            no_swap = bool(getattr(exl3_quant_mod, "NO_SWAP", True))
            moe_batch_mod = _optional_import("moe_batch")

            for m in module:
                m_key = getattr(m, "key", None)
                if m_key is None or m_key not in store.get("layers", {}):
                    continue
                if not hasattr(m, "ups"):
                    continue
                st = store["layers"].pop(m_key)
                if not st.get("x"):
                    continue
                pending = {id(lin) for lin in linears}
                is_gated = bool(getattr(m, "gated", False)) and hasattr(m, "gates")
                if is_gated:
                    experts = [
                        (e, [g, u])
                        for e, (g, u) in enumerate(zip(m.gates, m.ups, strict=True))
                        if id(g) in pending and id(u) in pending
                    ]
                else:
                    experts = [(e, [u]) for e, u in enumerate(m.ups) if id(u) in pending]
                if not experts:
                    continue

                shared_qmap = experts[0][1][0].qmap
                shared = capture_H[shared_qmap]
                h_shared = shared["H"].to(device, torch.float32)
                if shared.get("packed") and hasattr(exl3_moe_aff_mod, "unpack"):
                    h_shared = exl3_moe_aff_mod.unpack(h_shared, shared["n"])
                if not shared.get("finalized"):
                    h_shared = h_shared / max(float(shared["count"]), 1.0)
                k_dim = int(h_shared.shape[0])
                eff_batch = exp_batch
                keep_h_on_dev = no_swap
                if moe_batch_mod is not None and hasattr(moe_batch_mod, "_cuda_free_bytes"):
                    free_vram = int(moe_batch_mod._cuda_free_bytes(device))
                    if free_vram > 0:
                        h_bytes_each = max(1, k_dim * k_dim * 4)
                        budget = min(512 << 20, max(64 << 20, free_vram // 8))
                        fit = budget // h_bytes_each
                        if fit >= exp_batch:
                            eff_batch = max(exp_batch, int(min(64, (fit // 16) * 16)))
                            keep_h_on_dev = True

                x_cat = torch.cat(st["x"]).to(device)
                s_cat = torch.cat(st["sel"]).to(device)
                w_cat = torch.cat(st["w"]).to(device)
                n_tok = int(x_cat.shape[0])
                s_2d = s_cat.view(n_tok, -1).to(torch.long)
                w_2d = w_cat.view(n_tok, -1).to(torch.float32)
                k_top = int(s_2d.shape[1]) if n_tok > 0 else 0
                max_eid = max((e_id for e_id, _ in experts), default=-1)
                has_dup_slots = False
                if n_tok > 0 and k_top > 1:
                    s_row_sorted = s_2d.sort(dim=1).values
                    has_dup_slots = bool((s_row_sorted[:, 1:] == s_row_sorted[:, :-1]).any().item())
                flat_s = s_2d.reshape(-1)
                flat_w = w_2d.reshape(-1)
                tok_ids = (
                    torch.arange(n_tok, device=device, dtype=torch.long).repeat_interleave(k_top)
                    if k_top > 0
                    else torch.empty((0,), device=device, dtype=torch.long)
                )
                valid_mask = (flat_s >= 0) & (flat_s <= max_eid)
                if flat_s.numel() > 0 and not bool(valid_mask.all().item()):
                    flat_s = flat_s[valid_mask]
                    flat_w = flat_w[valid_mask]
                    tok_ids = tok_ids[valid_mask]
                if flat_s.numel() > 0:
                    order = torch.argsort(flat_s, stable=True)
                    s_sorted = flat_s.index_select(0, order)
                    w_sorted = flat_w.index_select(0, order)
                    t_sorted = tok_ids.index_select(0, order)
                    counts = torch.bincount(s_sorted, minlength=max_eid + 1).cpu().tolist()
                else:
                    w_sorted = flat_w
                    t_sorted = tok_ids
                    counts = [0] * (max_eid + 1)
                offsets = [0] * (max_eid + 2)
                for ei in range(max_eid + 1):
                    offsets[ei + 1] = offsets[ei] + counts[ei]

                for b0 in range(0, len(experts), eff_batch):
                    batch = experts[b0 : b0 + eff_batch]
                    local: dict[str, Any] = {}
                    sub: list[Any] = []
                    saved_q: list[tuple[Any, Any]] = []
                    for e_id, proj_list in batch:
                        a_off, b_off = offsets[e_id], offsets[e_id + 1]
                        if a_off == b_off:
                            x_e = x_cat[:0]
                            w_e = w_sorted[:0]
                        else:
                            t_e = t_sorted[a_off:b_off]
                            w_e = w_sorted[a_off:b_off]
                            if has_dup_slots and t_e.numel() > 1:
                                uniq_t, inv_t = torch.unique_consecutive(t_e, return_inverse=True)
                                if uniq_t.numel() != t_e.numel():
                                    w_acc = torch.zeros(
                                        uniq_t.numel(), dtype=w_e.dtype, device=device
                                    )
                                    w_acc.index_add_(0, inv_t, w_e)
                                    t_e, w_e = uniq_t, w_acc
                            x_e = x_cat.index_select(0, t_e)
                        if eb_shared_fast_fn is not None:
                            h_eb = eb_shared_fast_fn(x_e, w_e, h_shared)
                        else:
                            res_eb = eb_shared_fn(x_e, w_e, h_shared)
                            h_eb = res_eb[0] if isinstance(res_eb, tuple) else res_eb
                        stats["eb_shared_hessian_calls"] += 1
                        h_eb32 = h_eb.to(device=device, dtype=torch.float32)
                        qmap = f"{shared_qmap}.aff{e_id}"
                        local[qmap] = {
                            "H": h_eb32 if keep_h_on_dev else h_eb32.cpu(),
                            "H_swap_device": device,
                            "first_key": proj_list[0].key,
                            "count": 1,
                            "finalized": False,
                            "num_total": 0,
                            "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
                            "device": device,
                        }
                        for proj in proj_list:
                            saved_q.append((proj, proj.qmap))
                            proj.qmap = qmap
                            sub.append(proj)
                        stats["ungated_moe_affinity_experts"] += 1
                    try:
                        quantize_fn(sub, local)
                    finally:
                        for proj, old_q in saved_q:
                            proj.qmap = old_q
                    done.update(id(lin) for lin in sub)
            return [lin for lin in linears if id(lin) not in done]

        _patch(exl3_moe_aff_mod, "quantize_gate_up", _pl_quantize_gate_up)
        if exl3_convert_mod is not None and hasattr(exl3_convert_mod, "quantize_affinity_gate_up"):
            _patch(exl3_convert_mod, "quantize_affinity_gate_up", _pl_quantize_gate_up)

    shrink_lw_fn = getattr(hessian_mod, "shrink_lw_qis", None) if hessian_mod is not None else None
    if (
        enable_moe_down_lw_qis
        and shrink_lw_fn is not None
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
            _shrink: Any = shrink_lw_fn,
        ) -> Any:
            hd, hout = _orig(args, linear, capture_H, state)
            key = str(getattr(linear, "key", "") or "")
            if ".experts." not in key or not key.endswith(".down_proj"):
                return hd, hout
            if not isinstance(hd, dict):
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
                h_shrunk = _shrink(h_in, n_eff)
                if (
                    isinstance(h_shrunk, torch.Tensor)
                    and h_shrunk.shape == h_in.shape
                    and bool(torch.isfinite(h_shrunk).all().item())
                ):
                    hd["H"] = h_shrunk.to(device=h_in.device, dtype=orig_dt)
                    stats["moe_down_lw_qis_applied"] += 1
            except Exception:
                pass
            return hd, hout

        _patch(exl3_convert_mod, "get_H_data", _pl_get_h_data_lw)

    if (
        enable_hot_first
        and hasattr(exl3_quant_mod, "block_ldl")
        and hasattr(exl3_quant_mod, "ldlq")
    ):
        stats["hot_first_calls"] = 0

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


def parse_device_indices(devices: str | None) -> list[int]:
    """Parse a comma-separated CUDA device list like '0,1' into integer indices."""
    if not devices:
        return [0]
    out: list[int] = []
    for tok in str(devices).split(","):
        s = tok.strip()
        if not s:
            continue
        try:
            out.append(int(s))
        except ValueError:
            continue
    return out or [0]
