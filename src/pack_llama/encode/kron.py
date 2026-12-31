"""EH14 scale initialization, block-16 hot-first ordering, and Kronecker FP16 scale refit."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from ..core.specs import ArchTrait
from .scales import (
    FP16_OVERFLOW_LIMIT,
    _is_gdn_out_role,
    _select_optimal_fp16_ulp_1d,
)


def compute_eh14_scales_with_guards(
    W: torch.Tensor,
    H_damped: torch.Tensor,
    H_out: torch.Tensor | None,
    su_sign: torch.Tensor,
    sv_sign: torch.Tensor,
    had_r_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    x_max_abs: torch.Tensor | None = None,
    role: str = "",
    traits: ArchTrait = ArchTrait.NONE,
    block_energy_ratio: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute FP16 (su, sv) scales with (e/h)^(1/4), GDN RMS-equalize, ViT SINQ, and guards.

    Branches:
      - GDN out_proj: native FP16 suh RMS-equalize + out_scales="always".
      - ViT Damped SINQ (alpha=0.85, max_scale=32): gated STRICTLY on SPIKY_VIT and
        block_energy_ratio >= 2.0 (never applied to SPARSE_MOE).
      - Default: global Cauchy-Schwarz (e/h)^(1/4).

    Universal guards (all branches):
      - FP16 activation overflow clamp: |suh| * max|x| < 16376.
      - Dead-column/row 0.10 floor, and exact sv=0 on exact zero weight columns.
      - Symmetric RMS gauge balance without hard min-normal clamping.
      - Cast to FP16 before encoding.
    """
    w64 = W.detach().to(torch.float64)
    in_dim, out_dim = w64.shape
    device = w64.device
    eps = 1e-12

    if H_damped.ndim == 2:
        h_diag = (
            torch.diagonal(H_damped).detach().to(device=device, dtype=torch.float64).clamp(min=0.0)
        )
    else:
        h_diag = (
            H_damped.detach().to(device=device, dtype=torch.float64).reshape(in_dim).clamp(min=0.0)
        )

    if H_out is not None:
        if H_out.ndim == 2:
            ho_diag = (
                torch.diagonal(H_out).detach().to(device=device, dtype=torch.float64).clamp(min=eps)
            )
        else:
            ho_diag = (
                H_out.detach()
                .to(device=device, dtype=torch.float64)
                .reshape(out_dim)
                .clamp(min=eps)
            )
        ho_diag = ho_diag / ho_diag.mean().clamp(min=eps)
    else:
        ho_diag = torch.ones(out_dim, dtype=torch.float64, device=device)

    e_row = ((w64 * w64) * ho_diag.unsqueeze(0)).mean(dim=1)
    zero_col = w64.abs().amax(dim=0) == 0.0
    dead_row = (h_diag <= eps) | (e_row <= eps)

    is_gdn_out = _is_gdn_out_role(role)
    use_vit_sinq = (
        (ArchTrait.SPIKY_VIT in traits)
        and (ArchTrait.SPARSE_MOE not in traits)
        and (float(block_energy_ratio) >= 2.0)
        and (not is_gdn_out)
    )

    if is_gdn_out:
        branch = "gdn_out_rms_equalize"
        out_scales_mode = "always"
        su_mag = torch.rsqrt(h_diag.clamp(min=eps))
        alive = ~dead_row
        if bool(alive.any()):
            rms_u = torch.sqrt((su_mag[alive] * su_mag[alive]).mean().clamp(min=eps))
            su_mag = su_mag / rms_u
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    elif use_vit_sinq:
        branch = "vit_damped_sinq"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        alpha = 0.85
        max_scale = 32.0
        su_mag = torch.ones(in_dim, dtype=torch.float64, device=device)
        sv_mag = torch.ones(out_dim, dtype=torch.float64, device=device)
        alive_col = ~zero_col
        for _ in range(5):
            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            r_rms = torch.sqrt((w_cur * w_cur).mean(dim=1).clamp(min=eps))
            r_geom = torch.exp(torch.log(r_rms).mean())
            su_mag = (su_mag * (r_rms / r_geom.clamp(min=eps)).pow(alpha)).clamp(
                1.0 / max_scale, max_scale
            )

            w_cur = w64 / (su_mag.unsqueeze(1) * sv_mag.clamp(min=eps).unsqueeze(0))
            c_rms = torch.sqrt((w_cur * w_cur).mean(dim=0).clamp(min=eps))
            if bool(alive_col.any()):
                c_geom = torch.exp(torch.log(c_rms[alive_col]).mean())
                sv_mag = (sv_mag * (c_rms / c_geom.clamp(min=eps)).pow(alpha)).clamp(
                    1.0 / max_scale, max_scale
                )
        # Scale sv_mag to match residual weight magnitude.
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))
    else:
        branch = "eh14_global"
        out_scales_mode = "yaqa" if H_out is not None else "auto"
        su_mag = (e_row.clamp(min=eps) / h_diag.clamp(min=eps)).pow(0.25)
        alive = ~dead_row
        if bool(alive.any()):
            geom_u = torch.exp(torch.log(su_mag[alive].clamp(min=eps)).mean())
            su_mag = su_mag / geom_u.clamp(min=eps)
        w_scaled = w64 / su_mag.clamp(min=eps).unsqueeze(1)
        sv_mag = torch.sqrt((w_scaled * w_scaled).mean(dim=0))

    # Universal guard 1: dead-row / dead-col 0.10 relative floor (NO hard min-normal clamp),
    # and exact sv = 0 on exact zero columns.
    alive_row = ~dead_row
    if bool(alive_row.any()):
        u_floor = 0.10 * float(torch.median(su_mag[alive_row]).item())
        su_mag = torch.where(
            dead_row,
            torch.full_like(su_mag, max(u_floor, eps)),
            su_mag.clamp(min=max(u_floor, eps)),
        )
    else:
        su_mag = torch.ones_like(su_mag)

    alive_col = ~zero_col
    if bool(alive_col.any()):
        v_med = float(torch.median(sv_mag[alive_col]).item())
        v_floor = 0.10 * v_med
        sv_mag = torch.where(
            alive_col, sv_mag.clamp(min=max(v_floor, eps)), torch.zeros_like(sv_mag)
        )
    else:
        sv_mag = torch.zeros_like(sv_mag)

    # Universal guard 2: symmetric RMS gauge balance (without hard min-normal clamp).
    if bool(alive_col.any()):
        rms_u_f = max(float(torch.sqrt((su_mag * su_mag).mean()).item()), eps)
        rms_v_f = max(float(torch.sqrt((sv_mag[alive_col] * sv_mag[alive_col]).mean()).item()), eps)
        g = math.sqrt(rms_v_f / rms_u_f)
        su_mag = su_mag * g
        sv_mag = torch.where(alive_col, sv_mag / g, torch.zeros_like(sv_mag))

    # Universal guard 3: FP16 activation overflow clamp |suh| * max|x| < 16376.
    overflow_clamped = 0
    if x_max_abs is not None:
        xmax = x_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()
        # Leave small FP16 rounding margin below 16376.0 so post-cast |suh| * max|x| < 16376.
        max_allowed = (FP16_OVERFLOW_LIMIT * 0.999) / xmax.clamp(min=eps)
        clamped_mask = su_mag > max_allowed
        overflow_clamped = int(clamped_mask.sum().item())
        if overflow_clamped > 0:
            su_mag = torch.minimum(su_mag, max_allowed)

    had_applied = bool(had_r_fn is not None)

    s_u = torch.where(su_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    s_v = torch.where(sv_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)

    su_fp16 = (su_mag * s_u).to(torch.float16)
    sv_fp16 = (sv_mag * s_v).to(torch.float16)
    if bool(zero_col.any()):
        sv_fp16[zero_col] = 0.0

    # Re-verify strict FP16 overflow guard after float16 rounding.
    if x_max_abs is not None:
        xmax32 = x_max_abs.detach().to(device=device, dtype=torch.float32).reshape(in_dim).abs()
        prod = su_fp16.abs().to(torch.float32) * xmax32
        over = prod >= FP16_OVERFLOW_LIMIT
        if bool(over.any()):
            safe_mag = (
                torch.floor((FP16_OVERFLOW_LIMIT * 0.995) / xmax32[over].clamp(min=1e-12) * 1024.0)
                / 1024.0
            )
            su_fp16[over] = (safe_mag * s_u[over].to(torch.float32)).to(torch.float16)

    meta = {
        "branch": branch,
        "out_scales_mode": out_scales_mode,
        "overflow_clamped_count": overflow_clamped,
        "dead_row_count": int(dead_row.sum().item()),
        "zero_col_count": int(zero_col.sum().item()),
        "had_applied": had_applied,
    }
    return su_fp16, sv_fp16, meta


def compute_block16_hot_first_order(
    H_damped: torch.Tensor,
    role: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-LDL block-16 hot-first permutation (descending diagonal block-16 energy).

    Synergy X1 saturation rule: returns identity permutation on `gdn_out`.
    Returns `(perm, inv_perm)` of length `n`.
    """
    n = H_damped.shape[0]
    device = H_damped.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if _is_gdn_out_role(role) or n < 16:
        return ident, ident.clone()

    diag = (
        torch.diagonal(H_damped.detach().to(torch.float64)).abs()
        if H_damped.ndim == 2
        else H_damped.detach().to(torch.float64).reshape(n).abs()
    )
    n_blocks = n // 16
    n_full = n_blocks * 16
    block_e = diag[:n_full].reshape(n_blocks, 16).sum(dim=1)
    block_order = torch.argsort(block_e, descending=True, stable=True)
    offsets = torch.arange(16, dtype=torch.long, device=device)
    perm_full = (block_order.unsqueeze(1) * 16 + offsets.unsqueeze(0)).reshape(-1)
    if n_full < n:
        perm = torch.cat(
            [perm_full, torch.arange(n_full, n, dtype=torch.long, device=device)], dim=0
        )
    else:
        perm = perm_full
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def _kronecker_loss(
    w_tgt: torch.Tensor,
    q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
) -> float:
    e = (su.unsqueeze(1) * q) * sv.unsqueeze(0) - w_tgt
    he = h_in @ e
    if h_out is None:
        return float((e * he).sum().item())
    if h_out.ndim == 1:
        return float(((e * he) * h_out.unsqueeze(0)).sum().item())
    return float((he * (e @ h_out)).sum().item())


def refit_scales_kronecker_fp16(
    W_tgt: torch.Tensor,
    Q: torch.Tensor,
    H_in: torch.Tensor,
    H_out: torch.Tensor | None,
    su: torch.Tensor,
    sv: torch.Tensor,
    rounds: int = 2,
    su_max_abs: torch.Tensor | float | None = None,
    zero_v: torch.Tensor | None = None,
    enable_ulp_quadratic_refit: bool = True,
    return_losses: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Exact multi-round H_out-coupled FP16 scale refit (one-way post-LDLQ boundary).

    Minimizes tr((diag(su) Q diag(sv) - W_tgt)^T H_in (diag(su) Q diag(sv) - W_tgt) H_out)
    in FP64/FP32, enforces `su_max_abs` and `zero_v`, casts to FP16, and guarantees monotonic
    non-increase of the exact Kronecker objective.
    """
    device = W_tgt.device
    in_dim, out_dim = W_tgt.shape
    work_dtype = torch.float32 if device.type == "cuda" else torch.float64

    w_w = W_tgt.detach().to(work_dtype)
    q_w = Q.detach().to(device=device, dtype=work_dtype)

    hin_w = H_in.detach().to(device=device, dtype=work_dtype)
    if hin_w.ndim == 1:
        hin_w = torch.diag(hin_w)
    hin_w = 0.5 * (hin_w + hin_w.T)

    hout_sqrt: torch.Tensor | None = None
    if H_out is None:
        hout_w = None
    else:
        hout_w = H_out.detach().to(device=device, dtype=work_dtype)
        if hout_w.ndim == 2:
            hout_w = 0.5 * (hout_w + hout_w.T)
        elif hout_w.ndim == 1:
            hout_sqrt = hout_w.clamp(min=0.0).sqrt()

    if su_max_abs is None:
        su_cap = None
    elif isinstance(su_max_abs, (int, float)):
        su_cap = torch.full((in_dim,), float(su_max_abs), dtype=work_dtype, device=device)
    else:
        su_cap = su_max_abs.detach().to(device=device, dtype=work_dtype).reshape(in_dim).abs()

    zv_mask = (
        None
        if zero_v is None
        else zero_v.detach().to(device=device, dtype=torch.bool).reshape(out_dim)
    )

    def _project_u_fp16(u_vec: torch.Tensor) -> torch.Tensor:
        u_c = u_vec if su_cap is None else torch.clamp(u_vec, min=-su_cap, max=su_cap)
        u16 = u_c.to(torch.float16)
        if su_cap is not None:
            over = u16.abs().to(work_dtype) > su_cap
            if bool(over.any()):
                clipped = torch.sign(u_c[over]) * (su_cap[over] * 0.999)
                u16[over] = clipped.to(torch.float16)
        return u16

    def _project_v_fp16(v_vec: torch.Tensor) -> torch.Tensor:
        v_c = torch.where(zv_mask, torch.zeros_like(v_vec), v_vec) if zv_mask is not None else v_vec
        v16 = v_c.to(torch.float16)
        if zv_mask is not None:
            v16[zv_mask] = 0.0
        return v16

    best_su16 = _project_u_fp16(su.detach().to(device=device, dtype=work_dtype).reshape(in_dim))
    best_sv16 = _project_v_fp16(sv.detach().to(device=device, dtype=work_dtype).reshape(out_dim))
    hw = hin_w @ w_w
    if hout_w is None:
        den_loss = float((w_w * hw).sum(dtype=torch.float64).item())
    elif hout_w.ndim == 1:
        den_loss = float(((w_w * hw) * hout_w.unsqueeze(0)).sum(dtype=torch.float64).item())
    else:
        den_loss = float((hw * (w_w @ hout_w)).sum(dtype=torch.float64).item())
    init_loss = _kronecker_loss(
        w_w, q_w, hin_w, hout_w, best_su16.to(work_dtype), best_sv16.to(work_dtype)
    )
    best_loss = init_loss

    cur_su = best_su16.to(work_dtype)
    cur_sv = best_sv16.to(work_dtype)

    for _ in range(max(0, int(rounds))):
        # Step A: exact closed-form su update given cur_sv.
        if hout_w is None:
            b_ho = q_w * cur_sv.unsqueeze(0)
            g_b = b_ho @ b_ho.T
        elif hout_sqrt is not None:
            b_s = q_w * (cur_sv * hout_sqrt).unsqueeze(0)
            g_b = b_s @ b_s.T
            b_ho = b_s * hout_sqrt.unsqueeze(0)
            del b_s
        else:
            b_mat = q_w * cur_sv.unsqueeze(0)
            b_ho = b_mat @ hout_w
            g_b = b_ho @ b_mat.T
            del b_mat
        a_u = hin_w * g_b
        del g_b
        a_u = 0.5 * (a_u + a_u.T)
        rhs_u = (b_ho * hw).sum(dim=1)
        del b_ho
        ridge_u = max(1e-6 * float(a_u.diagonal().abs().mean().item()), 1e-12)
        a_u.diagonal().add_(ridge_u)
        try:
            l_u, info_u = torch.linalg.cholesky_ex(a_u)
            if int(info_u.item()) == 0:
                su_next = torch.cholesky_solve(rhs_u.unsqueeze(-1), l_u).squeeze(-1)
            else:
                su_next = torch.linalg.solve(a_u, rhs_u)
            del l_u, info_u
        except RuntimeError:
            su_next = cur_su
        del a_u, rhs_u
        # Snap su to FP16 right after Step A so Step B optimizes sv for the stored FP16 su.
        cand_su16 = _project_u_fp16(su_next)
        cur_su = cand_su16.to(work_dtype)

        # Step B: exact closed-form sv update given FP16-snapped cur_su.
        c_mat = cur_su.unsqueeze(1) * q_w
        hc = hin_w @ c_mat
        if hout_w is not None and hout_w.ndim == 2:
            try:
                g_c = c_mat.T @ hc
                m_cw = hc.T @ w_w
                a_v = hout_w * g_c
                a_v = 0.5 * (a_v + a_v.T)
                rhs_v = (hout_w * m_cw).sum(dim=1)
                del g_c, m_cw
                ridge_v = max(1e-6 * float(a_v.diagonal().abs().mean().item()), 1e-12)
                a_v.diagonal().add_(ridge_v)
                try:
                    l_v, info_v = torch.linalg.cholesky_ex(a_v)
                    if int(info_v.item()) == 0:
                        sv_next = torch.cholesky_solve(rhs_v.unsqueeze(-1), l_v).squeeze(-1)
                    else:
                        sv_next = torch.linalg.solve(a_v, rhs_v)
                    del l_v, info_v
                except RuntimeError:
                    sv_next = cur_sv
                if zv_mask is not None:
                    sv_next = torch.where(zv_mask, torch.zeros_like(sv_next), sv_next)
                cand_sv16 = _project_v_fp16(sv_next)
                v_w = cand_sv16.to(work_dtype)
                cand_loss = (
                    float((v_w * (a_v @ v_w)).sum(dtype=torch.float64).item())
                    - ridge_v * float((v_w * v_w).sum(dtype=torch.float64).item())
                    - 2.0 * float((v_w * rhs_v).sum(dtype=torch.float64).item())
                    + den_loss
                )
                del a_v, rhs_v
            except RuntimeError:
                # Memory-bounded block-diagonal 2D solve (never silently drop to H_out = I).
                blk = 4096
                sv_next = cur_sv.clone()
                for b0 in range(0, out_dim, blk):
                    b1 = min(out_dim, b0 + blk)
                    c_b = c_mat[:, b0:b1]
                    hc_b = hc[:, b0:b1]
                    w_b = w_w[:, b0:b1]
                    ho_b = hout_w[b0:b1, b0:b1]
                    a_b = ho_b * (c_b.T @ hc_b)
                    a_b = 0.5 * (a_b + a_b.T)
                    rhs_b = (ho_b * (hc_b.T @ w_b)).sum(dim=1)
                    ridge_b = max(1e-6 * float(a_b.diagonal().abs().mean().item()), 1e-12)
                    a_b.diagonal().add_(ridge_b)
                    try:
                        l_b, info_b = torch.linalg.cholesky_ex(a_b)
                        if int(info_b.item()) == 0:
                            sv_next[b0:b1] = torch.cholesky_solve(rhs_b.unsqueeze(-1), l_b).squeeze(
                                -1
                            )
                        else:
                            sv_next[b0:b1] = torch.linalg.solve(a_b, rhs_b)
                        del l_b, info_b
                    except RuntimeError:
                        pass
                    del a_b, rhs_b
                if zv_mask is not None:
                    sv_next = torch.where(zv_mask, torch.zeros_like(sv_next), sv_next)
                cand_sv16 = _project_v_fp16(sv_next)
                cand_loss = _kronecker_loss(w_w, q_w, hin_w, hout_w, cur_su, cand_sv16.to(work_dtype))
            sv_ulp_cand = None
        else:
            # Diagonal H_out (or identity) decouples output columns exactly.
            num_v = (c_mat * hw).sum(dim=0)
            den_v = (c_mat * hc).sum(dim=0)
            sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)
            sv_ulp_cand = (
                _select_optimal_fp16_ulp_1d(sv_next, den_v, num_v)
                if enable_ulp_quadratic_refit
                else None
            )
            if sv_ulp_cand is not None and zv_mask is not None:
                sv_ulp_cand = torch.where(zv_mask, torch.zeros_like(sv_ulp_cand), sv_ulp_cand)
            if zv_mask is not None:
                sv_next = torch.where(zv_mask, torch.zeros_like(sv_next), sv_next)
            cand_sv16 = _project_v_fp16(sv_next)

            # Exact O(N) 1D quadratic loss identity reusing den_v, num_v, den_loss.
            num_v64 = num_v.to(torch.float64)
            den_v64 = den_v.to(torch.float64)
            ho64 = hout_w.to(torch.float64) if hout_w is not None else None

            v64 = cand_sv16.to(torch.float64)
            quad = v64 * v64 * den_v64 - 2.0 * v64 * num_v64
            if ho64 is not None:
                quad = quad * ho64
            cand_loss = float(quad.sum().item()) + den_loss
            if sv_ulp_cand is not None:
                vu64 = sv_ulp_cand.to(torch.float64)
                quad_u = vu64 * vu64 * den_v64 - 2.0 * vu64 * num_v64
                if ho64 is not None:
                    quad_u = quad_u * ho64
                ulp_loss = float(quad_u.sum().item()) + den_loss
                if ulp_loss < cand_loss:
                    cand_sv16 = sv_ulp_cand
                    cand_loss = ulp_loss

        cur_sv = sv_next
        del c_mat, hc
        if cand_loss <= best_loss:
            best_loss = cand_loss
            best_su16 = cand_su16
            best_sv16 = cand_sv16
            cur_su = best_su16.to(work_dtype)
            cur_sv = best_sv16.to(work_dtype)

    if return_losses:
        return best_su16, best_sv16, float(init_loss), float(best_loss), float(den_loss)
    return best_su16, best_sv16


def refit_scales_kronecker_batch_fp16(
    W_batch: torch.Tensor,
    Q_batch: torch.Tensor,
    H_in_batch: torch.Tensor,
    H_out_diag_batch: torch.Tensor,
    su_batch: torch.Tensor,
    sv_batch: torch.Tensor,
    *,
    rounds: int = 2,
    su_max_abs_batch: torch.Tensor | None = None,
    enable_ulp_quadratic_refit: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, list[float], list[float], list[float]]:
    """Batched exact 1D-H_out FP16 Kronecker scale refit using batched bmm + batched cholesky_ex.

    Algebraically identical to calling `refit_scales_kronecker_fp16` per tensor for 1D `out_hessian_diag`.
    Accepts `W_batch, Q_batch: [B, K, N]`, `H_in_batch: [B, K, K]` or `[1, K, K]`,
    `H_out_diag_batch: [B, N]`, `su_batch: [B, K]`, `sv_batch: [B, N]`.
    Returns `(best_su16 [B, K], best_sv16 [B, N], init_losses, best_losses, den_losses)`.
    """
    device = W_batch.device
    bsz, in_dim, out_dim = W_batch.shape
    work_dtype = torch.float32 if device.type == "cuda" else torch.float64

    w_b = W_batch.detach().to(device=device, dtype=work_dtype)
    q_b = Q_batch.detach().to(device=device, dtype=work_dtype)
    h_b = H_in_batch.detach().to(device=device, dtype=work_dtype)
    if h_b.ndim == 2:
        h_b = h_b.unsqueeze(0)
    h_b = 0.5 * (h_b + h_b.transpose(-1, -2))
    ho_b = H_out_diag_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, out_dim)
    ho_sqrt = ho_b.clamp(min=0.0).sqrt()

    su_cap = (
        None
        if su_max_abs_batch is None
        else su_max_abs_batch.detach()
        .to(device=device, dtype=work_dtype)
        .reshape(bsz, in_dim)
        .abs()
    )

    def _project_u_fp16_b(u_vec: torch.Tensor) -> torch.Tensor:
        u_c = u_vec if su_cap is None else torch.clamp(u_vec, min=-su_cap, max=su_cap)
        u16 = u_c.to(torch.float16)
        if su_cap is not None:
            over = u16.abs().to(work_dtype) > su_cap
            if bool(over.any()):
                clipped = (torch.sign(u_c) * (su_cap * 0.999)).to(torch.float16)
                u16 = torch.where(over, clipped, u16)
        return u16

    def _batch_loss(u_w: torch.Tensor, v_w: torch.Tensor) -> torch.Tensor:
        e = (u_w.unsqueeze(2) * q_b) * v_w.unsqueeze(1) - w_b
        he = torch.matmul(h_b, e)
        return ((e * he) * ho_b.unsqueeze(1)).sum(dim=(1, 2), dtype=torch.float64)

    best_su16 = _project_u_fp16_b(
        su_batch.detach().to(device=device, dtype=work_dtype).reshape(bsz, in_dim)
    )
    best_sv16 = (
        sv_batch.detach()
        .to(device=device, dtype=work_dtype)
        .reshape(bsz, out_dim)
        .to(torch.float16)
    )
    hw_b = torch.matmul(h_b, w_b)
    den_loss_b = ((w_b * hw_b) * ho_b.unsqueeze(1)).sum(dim=(1, 2), dtype=torch.float64)
    init_loss_b = _batch_loss(best_su16.to(work_dtype), best_sv16.to(work_dtype))
    best_loss_b = init_loss_b.clone()
    ho_b64 = ho_b.to(torch.float64)

    cur_su = best_su16.to(work_dtype)
    cur_sv = best_sv16.to(work_dtype)

    for _ in range(max(0, int(rounds))):
        # Step A: batched exact closed-form su update.
        b_s = q_b * (cur_sv * ho_sqrt).unsqueeze(1)
        g_b = torch.bmm(b_s, b_s.transpose(1, 2))
        b_ho = b_s * ho_sqrt.unsqueeze(1)
        del b_s
        a_u = h_b * g_b
        del g_b
        a_u = 0.5 * (a_u + a_u.transpose(1, 2))
        rhs_u = (b_ho * hw_b).sum(dim=2)
        del b_ho
        ridge_u = (1e-6 * a_u.diagonal(dim1=1, dim2=2).abs().mean(dim=1)).clamp(min=1e-12)
        a_u.diagonal(dim1=1, dim2=2).add_(ridge_u.unsqueeze(1))

        l_u, info_u = torch.linalg.cholesky_ex(a_u)
        su_next = torch.cholesky_solve(rhs_u.unsqueeze(-1), l_u).squeeze(-1)
        if bool((info_u != 0).any()):
            bad_idxs = torch.nonzero(info_u != 0, as_tuple=False).reshape(-1).tolist()
            for bi in bad_idxs:
                try:
                    su_next[bi] = torch.linalg.solve(a_u[bi], rhs_u[bi])
                except RuntimeError:
                    su_next[bi] = cur_su[bi]
        del l_u, info_u, a_u, rhs_u
        # Snap su to FP16 right after Step A so Step B optimizes sv for stored FP16 su.
        cand_su16 = _project_u_fp16_b(su_next)
        cur_su = cand_su16.to(work_dtype)

        # Step B: exact decoupled closed-form sv update + FP16 ULP snap.
        c_mat = cur_su.unsqueeze(2) * q_b
        hc = torch.matmul(h_b, c_mat)
        num_v = (c_mat * hw_b).sum(dim=1)
        den_v = (c_mat * hc).sum(dim=1)
        sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)
        sv_ulp_cand = (
            _select_optimal_fp16_ulp_1d(sv_next, den_v, num_v)
            if enable_ulp_quadratic_refit
            else None
        )
        cur_sv = sv_next
        cand_sv16 = sv_next.to(torch.float16)

        # Exact O(N) 1D quadratic loss identity reusing den_v, num_v, den_loss_b.
        num_v64 = num_v.to(torch.float64)
        den_v64 = den_v.to(torch.float64)
        v64 = cand_sv16.to(torch.float64)
        cand_loss = ((v64 * v64 * den_v64 - 2.0 * v64 * num_v64) * ho_b64).sum(dim=1) + den_loss_b
        if sv_ulp_cand is not None:
            vu64 = sv_ulp_cand.to(torch.float64)
            ulp_loss = ((vu64 * vu64 * den_v64 - 2.0 * vu64 * num_v64) * ho_b64).sum(
                dim=1
            ) + den_loss_b
            use_ulp = ulp_loss < cand_loss
            cand_sv16 = torch.where(use_ulp.unsqueeze(1), sv_ulp_cand, cand_sv16)
            cand_loss = torch.where(use_ulp, ulp_loss, cand_loss)
        del c_mat, hc

        improved = cand_loss <= best_loss_b
        best_loss_b = torch.where(improved, cand_loss, best_loss_b)
        best_su16 = torch.where(improved.unsqueeze(1), cand_su16, best_su16)
        best_sv16 = torch.where(improved.unsqueeze(1), cand_sv16, best_sv16)
        cur_su = torch.where(improved.unsqueeze(1), best_su16.to(work_dtype), cur_su)
        cur_sv = torch.where(improved.unsqueeze(1), best_sv16.to(work_dtype), cur_sv)

    # Single host sync for all B loss triples.
    packed_losses = torch.stack((init_loss_b, best_loss_b, den_loss_b), dim=0).tolist()
    return (
        best_su16,
        best_sv16,
        [float(v) for v in packed_losses[0]],
        [float(v) for v in packed_losses[1]],
        [float(v) for v in packed_losses[2]],
    )


def refit_scales_2hess_als(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-round alternating least-squares 2-sided diagonal scale refit."""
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
