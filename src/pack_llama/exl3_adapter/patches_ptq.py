"""Supplementary PTQ hooks delegating directly to encode/ and ldlq/ with exact main parity."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

from ..core.specs import parse_device_indices
from ..encode import _TLS as _ENCODE_TLS
from ..encode.kron import compute_block16_hot_first_order, refit_scales_2hess_als
from ..encode.scales import compute_salience_suh
from ..ldlq.hessian import moe_eb_shared_hessian_fast, shrink_lw_qis
from .contract_check import env_disabled, require_symbols
from .patches_moe import build_ungated_moe_affinity_hook

DISABLE_PTQ_HOOKS_ENV = "PACK_LLAMA_DISABLE_PTQ_HOOKS"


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


def clamp_slab_scales(scales: torch.Tensor, slab_size: int = 128) -> torch.Tensor:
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


def winsorized_quadratic_weights(rw: torch.Tensor, winsor_q: float = 0.99) -> torch.Tensor:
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


def _hot_first_order(
    h_mat: torch.Tensor, *, slab_size: int = 128, block_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-hot-first ordering based on Hessian diagonal energy."""
    if block_size == 16:
        return compute_block16_hot_first_order(h_mat)
    n = h_mat.shape[0]
    if n < block_size or n % block_size != 0:
        ident = torch.arange(n, device=h_mat.device, dtype=torch.long)
        return ident, ident
    del slab_size
    n_blocks = n // block_size
    diag = torch.diagonal(h_mat.detach().to(torch.float64)).clamp(min=0.0)
    energy = diag.view(n_blocks, block_size).mean(dim=1)
    order_blocks = torch.argsort(energy, descending=True, stable=True)
    offsets = torch.arange(block_size, device=h_mat.device, dtype=torch.long)
    perm = (order_blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n, device=h_mat.device, dtype=torch.long)
    return perm, inv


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
        return _hot_first_order(h_mat, slab_size=slab_size, block_size=block_size)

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


def _clamp_su_overflow(su_t: torch.Tensor, x_max: Any) -> torch.Tensor:
    if not isinstance(x_max, torch.Tensor) or x_max.numel() != su_t.numel():
        return su_t
    lim = (16376.0 * 0.995) / x_max.detach().to(
        device=su_t.device, dtype=torch.float32
    ).abs().clamp(min=1e-12).reshape(su_t.shape)
    return torch.clamp(su_t.to(torch.float32), min=-lim, max=lim).to(su_t.dtype)


def _balance_gauge(su: torch.Tensor, sv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric RMS gauge balance without hard min-normal clamping."""
    su64 = su.detach().to(torch.float64)
    sv64 = sv.detach().to(torch.float64)
    rms_u = max(float(torch.sqrt((su64 * su64).mean()).item()), 1e-12)
    rms_v = max(float(torch.sqrt((sv64 * sv64).mean()).item()), 1e-12)
    g = math.sqrt(rms_v / rms_u)
    return (su64 * g).to(su.dtype), (sv64 / g).to(sv.dtype)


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
    cal_input_ids: torch.Tensor | None = None,
    cal_token_weights: torch.Tensor | None = None,
    cal_lengths: torch.Tensor | None = None,
    hout_diag_cap: float = 16.0,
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
        "capture_tmask_calls": 0,
        "viterbi_v2_enabled": 1 if enable_viterbi_v2 else 0,
    }
    if env_disabled(DISABLE_PTQ_HOOKS_ENV):
        yield stats
        return

    q_mod: Any = exl3_quant_mod
    if q_mod is None:
        from exllamav3.modules.quant.exl3_lib import quantize as _exl3_q

        q_mod = _exl3_q
    lin_mod: Any = exl3_linear_mod
    if lin_mod is None:
        try:
            from exllamav3.modules import linear as _exl3_lin

            lin_mod = _exl3_lin
        except ModuleNotFoundError:
            if exl3_quant_mod is None:
                raise
            lin_mod = None
    moe_aff_mod: Any = exl3_moe_aff_mod
    if moe_aff_mod is None:
        try:
            from exllamav3.conversion import moe_affinity as _exl3_aff

            moe_aff_mod = _exl3_aff
        except ModuleNotFoundError:
            moe_aff_mod = None
    conv_mod: Any = exl3_convert_mod
    if conv_mod is None:
        try:
            from exllamav3.conversion import convert_model as _exl3_conv

            conv_mod = _exl3_conv
        except ModuleNotFoundError:
            conv_mod = None

    if strict:
        require_symbols(
            q_mod,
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

    if enable_slab_out_scales and q_mod is not None and hasattr(q_mod, "sensitivity_out_scales"):
        orig_sens = q_mod.sensitivity_out_scales

        def _pl_sensitivity_out_scales(
            out_channel_scales: torch.Tensor, out_sensitivity: torch.Tensor
        ) -> torch.Tensor | None:
            eff_sens = out_sensitivity
            if hout_diag_cap > 0.0 and isinstance(out_sensitivity, torch.Tensor):
                from ..ldlq.hessian import cap_hout_diag

                eff_sens = cap_hout_diag(out_sensitivity, max_ratio=hout_diag_cap)
            res = orig_sens(out_channel_scales, eff_sens)
            if res is None:
                return None
            stats["slab_out_scales_calls"] += 1
            return clamp_slab_scales(res, slab_size=128)

        _patch(q_mod, "sensitivity_out_scales", _pl_sensitivity_out_scales)

    if enable_salience_suh and q_mod is not None and hasattr(q_mod, "regularize"):
        orig_reg = q_mod.regularize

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
                    u_opt, best_gamma = compute_salience_suh(weight, hd, slab_size=128)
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

        _patch(q_mod, "regularize", _pl_regularize)

    if (
        (enable_quadratic_moe_h or cal_token_weights is not None)
        and lin_mod is not None
        and hasattr(lin_mod, "Linear")
        and hasattr(lin_mod.Linear, "capture_H")
    ):
        orig_cap = lin_mod.Linear.capture_H
        w_div = (
            float(
                2.0
                ** math.ceil(
                    math.log2(max(1.0, float(cal_token_weights.detach().float().max().item())))
                )
            )
            if isinstance(cal_token_weights, torch.Tensor) and cal_token_weights.numel() > 0
            else 1.0
        )
        weight_by_sig: dict[tuple[Any, ...], list[tuple[bytes, torch.Tensor]]] = {}
        if (
            isinstance(cal_input_ids, torch.Tensor)
            and isinstance(cal_token_weights, torch.Tensor)
            and cal_input_ids.ndim == 2
            and cal_token_weights.ndim == 2
        ):
            n_idx_rows = min(int(cal_input_ids.shape[0]), int(cal_token_weights.shape[0]))
            for r_i in range(n_idx_rows):
                r_len = int(cal_input_ids.shape[1])
                if isinstance(cal_lengths, torch.Tensor) and r_i < int(cal_lengths.numel()):
                    r_len = min(r_len, int(cal_lengths[r_i].item()))
                if r_len <= 0:
                    continue
                row_id_t = cal_input_ids[r_i, :r_len].detach().cpu().to(torch.int64)
                head_k = tuple(row_id_t[: min(16, r_len)].tolist())
                tail_k = tuple(row_id_t[max(0, r_len - 16) :].tolist())
                sig = (r_len, head_k, tail_k)
                weight_by_sig.setdefault(sig, []).append(
                    (row_id_t.numpy().tobytes(), cal_token_weights[r_i, :r_len].detach().cpu())
                )

        def _pl_capture_H(
            self: Any,
            x: torch.Tensor,
            params: dict[str, Any],
            bad_rows_out: torch.Tensor | None = None,
        ) -> Any:
            patched_params = params
            x_eff = x
            if enable_quadratic_moe_h:
                row_w = params.get("capture_row_w")
                if isinstance(row_w, torch.Tensor):
                    patched_params = dict(params)
                    patched_params["capture_row_w"] = winsorized_quadratic_weights(row_w)
                    stats["quadratic_moe_calls"] += 1
                else:
                    aff = params.get("moe_affinity")
                    if isinstance(aff, dict) and aff:
                        patched_params = dict(params)
                        patched_params["moe_affinity"] = {
                            k: (
                                winsorized_quadratic_weights(v)
                                if isinstance(v, torch.Tensor)
                                else v
                            )
                            for k, v in aff.items()
                        }
                        stats["quadratic_moe_calls"] += 1

            tok_w_in = patched_params.get("token_weights")
            if tok_w_in is None and weight_by_sig:
                p_ids = patched_params.get("input_ids")
                if isinstance(p_ids, torch.Tensor) and p_ids.numel() > 0:
                    p2 = p_ids.unsqueeze(0) if p_ids.ndim == 1 else p_ids
                    if p2.ndim == 2:
                        matched_rows: list[torch.Tensor] = []
                        all_hit = True
                        seq_p = int(p2.shape[1])
                        for b_i in range(int(p2.shape[0])):
                            row_cpu = p2[b_i].detach().cpu().to(torch.int64)
                            sig = (
                                seq_p,
                                tuple(row_cpu[: min(16, seq_p)].tolist()),
                                tuple(row_cpu[max(0, seq_p - 16) :].tolist()),
                            )
                            cands = weight_by_sig.get(sig)
                            if not cands:
                                all_hit = False
                                break
                            if len(cands) == 1:
                                matched_rows.append(cands[0][1])
                            else:
                                raw_b = row_cpu.numpy().tobytes()
                                hit_w = next((w for kb, w in cands if kb == raw_b), None)
                                if hit_w is None:
                                    all_hit = False
                                    break
                                matched_rows.append(hit_w)
                        if all_hit and matched_rows:
                            tok_w_in = (
                                matched_rows[0]
                                if len(matched_rows) == 1
                                else torch.stack(matched_rows, dim=0)
                            )
            if tok_w_in is None and isinstance(cal_token_weights, torch.Tensor):
                row_idx = patched_params.get("cal_row_idx")
                if row_idx is not None and 0 <= int(row_idx) < int(cal_token_weights.shape[0]):
                    r_len = int(x.shape[0] if x.ndim == 2 else x.shape[1])
                    if isinstance(cal_lengths, torch.Tensor) and int(row_idx) < int(
                        cal_lengths.numel()
                    ):
                        r_len = min(r_len, int(cal_lengths[int(row_idx)].item()))
                    tok_w_in = cal_token_weights[int(row_idx), :r_len]

            prev_count: float | None = None
            cap_entry: dict[str, Any] | None = None
            eff_w_sum: float | None = None
            if isinstance(tok_w_in, torch.Tensor) and tok_w_in.numel() > 0:
                if x.ndim == 2:
                    raw_tok_cnt = int(x.shape[0])
                    w_flat = tok_w_in.reshape(-1)[:raw_tok_cnt]
                    if int(w_flat.numel()) == raw_tok_cnt:
                        eff_w = w_flat.to(device=x.device, dtype=torch.float32).clamp(min=0.0)
                        scale = torch.sqrt(eff_w / w_div).to(x.dtype).unsqueeze(-1)
                        x_eff = x * scale
                        eff_w_sum = float((eff_w.sum() / w_div).item())
                elif x.ndim == 3:
                    bsz, seq = int(x.shape[0]), int(x.shape[1])
                    raw_tok_cnt = bsz * seq
                    w_flat = tok_w_in.reshape(-1)[:raw_tok_cnt]
                    if int(w_flat.numel()) == raw_tok_cnt:
                        eff_w = w_flat.to(device=x.device, dtype=torch.float32).clamp(min=0.0)
                        scale = torch.sqrt(eff_w / w_div).to(x.dtype).view(bsz, seq, 1)
                        x_eff = x * scale
                        eff_w_sum = float((eff_w.sum() / w_div).item())
                if eff_w_sum is not None:
                    stats["capture_tmask_calls"] += 1
                    capture_map = patched_params.get("capture")
                    qmap = getattr(self, "qmap", None)
                    if (
                        isinstance(capture_map, dict)
                        and qmap in capture_map
                        and isinstance(capture_map[qmap], dict)
                    ):
                        cap_entry = capture_map[qmap]
                        prev_count = float(cap_entry.get("count", 0.0))

            res = orig_cap(self, x_eff, patched_params, bad_rows_out)
            if cap_entry is not None and prev_count is not None and eff_w_sum is not None:
                cur_count = float(cap_entry.get("count", prev_count))
                if cur_count > prev_count:
                    cap_entry["count"] = prev_count + eff_w_sum
            return res

        _patch(lin_mod.Linear, "capture_H", _pl_capture_H)

    if q_mod is not None and hasattr(q_mod, "prepare_H_out"):
        orig_prep_hout = q_mod.prepare_H_out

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

        _patch(q_mod, "prepare_H_out", _pl_prepare_H_out)

    if q_mod is not None and hasattr(q_mod, "prepare_H_out_batch"):
        orig_prep_hout_batch = q_mod.prepare_H_out_batch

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

        _patch(q_mod, "prepare_H_out_batch", _pl_prepare_H_out_batch)

    if (
        (enable_two_sided_refit or enable_fp16_gauge_balance)
        and q_mod is not None
        and hasattr(q_mod, "refit_scales")
    ):
        orig_refit = q_mod.refit_scales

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
                x_max = getattr(_ENCODE_TLS, "x_max_abs", None)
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
                r_f, c_f = refit_scales_2hess_als(weight, weight_q, H, ho_dev)
                wq_new = weight_q * r_f.view(-1, 1) * c_f.view(1, -1)
                su_f = su.reshape(-1) * r_f.reshape(-1)
                sv_f = sv.reshape(-1) * c_f.reshape(-1)
                if enable_fp16_gauge_balance:
                    su_f, sv_f = _balance_gauge(su_f, sv_f)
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
                su_b, sv_b = _balance_gauge(su_r, sv_r)
                su_b = _clamp_su_overflow(su_b, x_max)
                stats["fp16_gauge_balance_calls"] += 1
                return (wq_r, su_b.view(su_r.shape), sv_b.view(sv_r.shape), *res[3:])
            return res

        _patch(q_mod, "refit_scales", _pl_refit_scales)

    if (
        enable_ungated_moe_affinity
        and moe_aff_mod is not None
        and hasattr(moe_aff_mod, "quantize_gate_up")
    ):
        pl_gate_up = build_ungated_moe_affinity_hook(
            q_mod,
            moe_aff_mod,
            stats,
            eb_shared_fast_fn=moe_eb_shared_hessian_fast,
        )
        _patch(moe_aff_mod, "quantize_gate_up", pl_gate_up)
        if conv_mod is not None and hasattr(conv_mod, "quantize_affinity_gate_up"):
            _patch(conv_mod, "quantize_affinity_gate_up", pl_gate_up)

    if enable_moe_down_lw_qis and conv_mod is not None and hasattr(conv_mod, "get_H_data"):
        orig_get_h_data = conv_mod.get_H_data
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

        _patch(conv_mod, "get_H_data", _pl_get_h_data_lw)

    if enable_hot_first and hasattr(q_mod, "block_ldl") and hasattr(q_mod, "ldlq"):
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


__all__ = [
    "DISABLE_PTQ_HOOKS_ENV",
    "clamp_slab_scales",
    "install_ptq_hooks",
    "partition_gpu_pairs",
    "quantize_with_pre_ldl_order",
    "winsorized_quadratic_weights",
]
