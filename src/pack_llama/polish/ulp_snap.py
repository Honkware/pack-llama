"""2nd-Order Fisher ULP snapping and coupled suh/svh ULP coordinate descent for FP16/BF16 scales."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from .alpha_blend import is_dual_domain_feasible
from .surgery_hf import snap_fp16_with_grad


def _bracketing_grid_points(
    x: torch.Tensor,
    target_dtype: torch.dtype,
    grad: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return `(y_nearest, y_lo, y_hi)` in `target_dtype` bracketing FP32 tensor `x`."""
    y0 = x.to(target_dtype)
    y0_f32 = y0.to(torch.float32)
    inf_neg = torch.full_like(y0, float("-inf"))
    inf_pos = torch.full_like(y0, float("inf"))
    y_down = torch.nextafter(y0, inf_neg)
    y_up = torch.nextafter(y0, inf_pos)

    if grad is not None:
        g = grad.detach().to(device=x.device, dtype=torch.float32)
        eq_mask = y0_f32 == x
        y_lo = torch.where(y0_f32 <= x, y0, y_down)
        y_hi = torch.where(y0_f32 >= x, y0, y_up)
        # When x lands exactly on a grid point, offer the 1-ULP descent neighbor.
        y_lo = torch.where(eq_mask & (g > 0.0), y_down, y_lo)
        y_hi = torch.where(eq_mask & (g < 0.0), y_up, y_hi)
    else:
        y_lo = torch.where(y0_f32 <= x, y0, y_down)
        y_hi = torch.where(y0_f32 >= x, y0, y_up)
    return y0, y_lo, y_hi


def fisher_ulp_snap(
    param: torch.Tensor,
    grad: torch.Tensor | None,
    fisher_diag: torch.Tensor | None = None,
    *,
    target_dtype: torch.dtype = torch.float16,
    midpoint_band: float = 0.5,
    coupling_bias: float = 0.0,
    coupling_weight: float = 0.0,
) -> torch.Tensor:
    """2nd-Order Fisher ULP snap minimizing g*(y-x) + 0.5*h*(y-x)^2 over FP16/BF16 grid points.

    Optionally includes a coupled relative-scale term `0.5 * lambda * h * x^2 * ((y-x)/x + bias)^2`
    used by alternating `suh`/`svh` ULP coordinate descent.
    """
    x = param.detach().to(torch.float32)
    if target_dtype not in (torch.float16, torch.bfloat16):
        return x.to(target_dtype)
    if grad is None and fisher_diag is None and coupling_weight <= 0.0:
        return x.to(target_dtype)

    y0, y_lo, y_hi = _bracketing_grid_points(x, target_dtype, grad=grad)
    if midpoint_band <= 0.0 and coupling_weight <= 0.0:
        return y0

    g = (
        grad.detach().to(device=x.device, dtype=torch.float32)
        if grad is not None
        else torch.zeros_like(x)
    )
    if fisher_diag is not None:
        h = fisher_diag.detach().to(device=x.device, dtype=torch.float32).clamp(min=0.0)
    else:
        h = (g * g).clamp(min=0.0)

    def _obj(cand: torch.Tensor) -> torch.Tensor:
        y = cand.to(torch.float32)
        dx = y - x
        val = g * dx + 0.5 * h * (dx * dx)
        if coupling_weight > 0.0 and abs(coupling_bias) > 0.0:
            safe_x = torch.where(x.abs() > 1e-12, x, torch.ones_like(x))
            rel = torch.where(x.abs() > 1e-12, dx / safe_x, torch.zeros_like(dx))
            h_eff = torch.where(h > 0.0, h, torch.ones_like(h))
            val = val + 0.5 * float(coupling_weight) * h_eff * (x * x) * (
                (rel + float(coupling_bias)) ** 2
            )
        return torch.where(torch.isfinite(y), val, torch.full_like(val, float("inf")))

    obj0 = _obj(y0)
    obj_lo = _obj(y_lo)
    obj_hi = _obj(y_hi)

    ulp = (y_hi.to(torch.float32) - y_lo.to(torch.float32)).abs()
    max_dist = (0.5 + 0.5 * max(0.0, float(midpoint_band))) * ulp
    valid_lo = (
        torch.isfinite(x)
        & torch.isfinite(g)
        & torch.isfinite(y_lo.to(torch.float32))
        & ((y_lo.to(torch.float32) - x).abs() <= max_dist + 1e-12)
    )
    valid_hi = (
        torch.isfinite(x)
        & torch.isfinite(g)
        & torch.isfinite(y_hi.to(torch.float32))
        & ((y_hi.to(torch.float32) - x).abs() <= max_dist + 1e-12)
    )

    obj_lo = torch.where(valid_lo, obj_lo, torch.full_like(obj_lo, float("inf")))
    obj_hi = torch.where(valid_hi, obj_hi, torch.full_like(obj_hi, float("inf")))

    best = y0
    best_obj = obj0
    take_lo = obj_lo < best_obj
    best = torch.where(take_lo, y_lo, best)
    best_obj = torch.where(take_lo, obj_lo, best_obj)
    take_hi = obj_hi < best_obj
    best = torch.where(take_hi, y_hi, best)
    return best


def _weighted_rel_quant_drift(
    quant_t: torch.Tensor,
    cont_t: torch.Tensor,
    fisher_diag: torch.Tensor | None,
) -> float:
    """Compute Fisher-weighted mean relative quantization error E[(q - x) / x]."""
    x = cont_t.detach().to(torch.float32)
    q = quant_t.detach().to(torch.float32)
    valid = torch.isfinite(x) & torch.isfinite(q) & (x.abs() > 1e-12)
    if not bool(valid.any().item()):
        return 0.0
    rel = torch.where(valid, (q - x) / torch.where(valid, x, torch.ones_like(x)), torch.zeros_like(x))
    if fisher_diag is not None:
        h = fisher_diag.detach().to(device=x.device, dtype=torch.float32).clamp(min=0.0)
        w = torch.where(valid, (h * x * x).clamp(min=1e-12), torch.zeros_like(x))
    else:
        w = torch.where(valid, (x * x).clamp(min=1e-12), torch.zeros_like(x))
    denom = float(w.sum().item())
    if denom <= 1e-18:
        return 0.0
    return float((w * rel).sum().item() / denom)


def coupled_su_ulp_cd(
    suh: torch.Tensor,
    svh: torch.Tensor,
    grad_suh: torch.Tensor | None = None,
    grad_svh: torch.Tensor | None = None,
    fisher_suh: torch.Tensor | None = None,
    fisher_svh: torch.Tensor | None = None,
    *,
    suh_dtype: torch.dtype = torch.float16,
    svh_dtype: torch.dtype = torch.float16,
    cd_rounds: int = 2,
    coupling_weight: float = 1.0,
    midpoint_band: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coupled alternating ULP coordinate descent on a layer's bilinear (suh, svh) scale pair.

    First snaps `suh` via 2nd-order Fisher ULP snap, absorbs its Fisher-weighted relative rounding
    drift into `svh`'s continuous target, and then alternates `cd_rounds` coupled 2nd-order
    coordinate-descent passes between `suh` and `svh` so their FP16/BF16 rounding errors cancel.
    """
    su_f32 = suh.detach().to(torch.float32)
    sv_f32 = svh.detach().to(torch.float32)

    su_q = fisher_ulp_snap(
        su_f32,
        grad_suh,
        fisher_suh,
        target_dtype=suh_dtype,
        midpoint_band=midpoint_band,
    )
    drift_u = _weighted_rel_quant_drift(su_q, su_f32, fisher_suh)
    # Bilinear gauge compensation: (1 + drift_u) * sv_comp ~= sv_f32.
    comp = 1.0 / max(0.5, min(2.0, 1.0 + drift_u))
    sv_target = sv_f32 * comp if coupling_weight > 0.0 else sv_f32
    sv_q = fisher_ulp_snap(
        sv_target,
        grad_svh,
        fisher_svh,
        target_dtype=svh_dtype,
        midpoint_band=midpoint_band,
        coupling_bias=drift_u,
        coupling_weight=coupling_weight,
    )

    for _ in range(max(0, int(cd_rounds))):
        drift_v = _weighted_rel_quant_drift(sv_q, sv_f32, fisher_svh)
        su_new = fisher_ulp_snap(
            su_f32,
            grad_suh,
            fisher_suh,
            target_dtype=suh_dtype,
            midpoint_band=midpoint_band,
            coupling_bias=drift_v,
            coupling_weight=coupling_weight,
        )
        drift_u = _weighted_rel_quant_drift(su_new, su_f32, fisher_suh)
        sv_new = fisher_ulp_snap(
            sv_f32,
            grad_svh,
            fisher_svh,
            target_dtype=svh_dtype,
            midpoint_band=midpoint_band,
            coupling_bias=drift_u,
            coupling_weight=coupling_weight,
        )
        changed = not (torch.equal(su_new, su_q) and torch.equal(sv_new, sv_q))
        su_q, sv_q = su_new, sv_new
        if not changed:
            break
    return su_q, sv_q


def _write_back_log_delta(
    param: torch.nn.Parameter,
    base_t: torch.Tensor,
    snapped: torch.Tensor,
) -> None:
    """Inverse-map a snapped FP16/BF16 effective scale back into log-delta parameter coordinates."""
    safe_base = torch.where(base_t.abs() > 1e-12, base_t, torch.ones_like(base_t))
    ratio = snapped.to(device=base_t.device, dtype=torch.float32) / safe_base
    same_sign = (base_t.abs() > 1e-12) & (ratio > 1e-6)
    param.copy_(torch.where(same_sign, torch.log(ratio.clamp(min=1e-6)), param))


def apply_post_polish_ulp_snap(
    *,
    trainable: Sequence[tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]],
    best_state: dict[str, torch.Tensor],
    snap_grads: dict[str, torch.Tensor],
    snap_fisher: dict[str, torch.Tensor],
    after_kld: dict[str, float],
    general_before_kld: dict[str, float] | None,
    general_after_kld: dict[str, float] | None,
    eval_val_fn: Callable[[], dict[str, float]],
    eval_general_fn: Callable[[], dict[str, float]] | None,
    ulp_snap_mode: str = "fisher_cd",
    max_p99_regress: float = 0.03,
    max_general_regress: float = 0.002,
    cd_rounds: int = 2,
    coupling_weight: float = 1.0,
) -> tuple[bool, dict[str, torch.Tensor], dict[str, float], dict[str, float] | None]:
    """Apply post-polish ULP snapping (coupled su/sv CD + 2nd-order Fisher) with dual-domain gate."""
    mode = str(ulp_snap_mode).strip().lower()
    if mode in ("off", "none", "false"):
        return False, {}, after_kld, general_after_kld

    by_key = {entry[0]: entry for entry in trainable}
    snapped_export: dict[str, torch.Tensor] = {}
    handled: set[str] = set()

    def _effective_grad_and_fisher(
        key: str,
        base_t: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        g_raw = snap_grads.get(key)
        f_raw = snap_fisher.get(key)
        sign_b = torch.where(base_t.detach().float() >= 0.0, 1.0, -1.0)
        g_eff = (
            g_raw.to(device=base_t.device, dtype=torch.float32) * sign_b
            if g_raw is not None
            else None
        )
        f_eff = (
            f_raw.to(device=base_t.device, dtype=torch.float32).clamp(min=0.0)
            if f_raw is not None
            else None
        )
        return g_eff, f_eff

    with torch.no_grad():
        # 1. Coupled (suh, svh) ULP Coordinate Descent for paired EXL3 projections.
        if mode == "fisher_cd":
            for key, p_u, export_u, dt_u, is_rel_u, _, base_u in trainable:
                if not (is_rel_u and key.endswith(".suh") and dt_u in (torch.float16, torch.bfloat16)):
                    continue
                if base_u is None:
                    continue
                sv_key = f"{key[:-4]}.svh"
                sv_entry = by_key.get(sv_key)
                if sv_entry is None:
                    continue
                _, p_v, export_v, dt_v, is_rel_v, _, base_v = sv_entry
                if not (is_rel_v and dt_v in (torch.float16, torch.bfloat16) and base_v is not None):
                    continue
                g_u, f_u = _effective_grad_and_fisher(key, base_u)
                g_v, f_v = _effective_grad_and_fisher(sv_key, base_v)
                if g_u is None and g_v is None and f_u is None and f_v is None:
                    continue
                eff_u = export_u().detach().float()
                eff_v = export_v().detach().float()
                su_q, sv_q = coupled_su_ulp_cd(
                    eff_u,
                    eff_v,
                    grad_suh=g_u,
                    grad_svh=g_v,
                    fisher_suh=f_u,
                    fisher_svh=f_v,
                    suh_dtype=dt_u,
                    svh_dtype=dt_v,
                    cd_rounds=cd_rounds,
                    coupling_weight=coupling_weight,
                )
                snapped_export[key] = su_q
                snapped_export[sv_key] = sv_q
                _write_back_log_delta(p_u, base_u, su_q)
                _write_back_log_delta(p_v, base_v, sv_q)
                handled.add(key)
                handled.add(sv_key)

        # 2. Remaining unpaired FP16/BF16 relative parameters (norms, svh-only, or grad/fisher modes).
        for key, p, export_fn, dt, is_rel, _, base_t in trainable:
            if key in handled or not is_rel or base_t is None:
                continue
            if dt not in (torch.float16, torch.bfloat16):
                continue
            g_eff, f_eff = _effective_grad_and_fisher(key, base_t)
            if g_eff is None and f_eff is None:
                continue
            eff = export_fn().detach().float()
            if mode == "grad" and dt == torch.float16:
                cand = snap_fp16_with_grad(eff, g_eff, midpoint_band=0.5)
            else:
                cand = fisher_ulp_snap(eff, g_eff, f_eff, target_dtype=dt, midpoint_band=0.5)
            snapped_export[key] = cand
            _write_back_log_delta(p, base_t, cand)

        if not snapped_export:
            return False, {}, after_kld, general_after_kld

        snap_kld = eval_val_fn()
        snap_gen_kld = eval_general_fn() if eval_general_fn is not None else None
        ok_snap = is_dual_domain_feasible(
            snap_kld,
            after_kld,
            snap_gen_kld,
            general_before_kld,
            max_p99_regress=max_p99_regress,
            max_general_regress=max_general_regress,
        )
        if ok_snap and snap_kld["mean"] < after_kld["mean"]:
            return (
                True,
                snapped_export,
                snap_kld,
                snap_gen_kld if snap_gen_kld is not None else general_after_kld,
            )

        snapped_export.clear()
        for key, p, *_ in trainable:
            p.copy_(best_state[key])
        return False, {}, after_kld, general_after_kld


__all__ = [
    "apply_post_polish_ulp_snap",
    "coupled_su_ulp_cd",
    "fisher_ulp_snap",
]
