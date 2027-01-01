"""Adaptive backtracking trust-region EPTP step search, dual-domain guard, and tile_cd hook."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import torch

from ..ldlq.hessian import shrink_lw_qis
from ..ldlq.tile_cd import tile_cd_requant


def _left_mul_h(h: torch.Tensor | None, mat: torch.Tensor) -> torch.Tensor:
    if h is None:
        return mat
    if h.ndim == 1:
        return h.unsqueeze(1) * mat
    return h @ mat


def _right_mul_h(mat: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
    if h is None:
        return mat
    if h.ndim == 1:
        return mat * h.unsqueeze(0)
    return mat @ h


def _left_solve_h(h_reg: torch.Tensor | None, mat: torch.Tensor) -> torch.Tensor:
    if h_reg is None:
        return mat
    if h_reg.ndim == 1:
        return mat / h_reg.clamp(min=1e-12).unsqueeze(1)
    return torch.linalg.solve(h_reg, mat)


def _right_solve_h(mat: torch.Tensor, h_reg: torch.Tensor | None) -> torch.Tensor:
    if h_reg is None:
        return mat
    if h_reg.ndim == 1:
        return mat / h_reg.clamp(min=1e-12).unsqueeze(0)
    # Solve X @ H_reg = mat  <=>  H_reg^T @ X^T = mat^T
    return torch.linalg.solve(h_reg.T, mat.T).T


def _damped_h(
    h: torch.Tensor | None, lam: float, dim: int, device: torch.device
) -> torch.Tensor | None:
    if h is None:
        return None
    if h.ndim == 1:
        h_pos = h.clamp(min=0.0)
        mean_d = float(h_pos.mean().item())
        ridge = max(float(lam) * max(mean_d, 1e-12), 1e-12)
        return h_pos + ridge
    h_sym = 0.5 * (h + h.T)
    mean_d = float(torch.diagonal(h_sym).mean().item())
    ridge = max(float(lam) * max(mean_d, 1e-12), 1e-12)
    return h_sym + ridge * torch.eye(dim, dtype=torch.float64, device=device)


def _kron_norm(mat: torch.Tensor, h_in: torch.Tensor | None, h_out: torch.Tensor | None) -> float:
    hm = _right_mul_h(_left_mul_h(h_in, mat), h_out)
    val = float((mat * hm).sum().item())
    return math.sqrt(max(val, 0.0))


def compute_eptp_target_weight(
    w_orig: torch.Tensor,
    w_hat: torch.Tensor,
    grad_e2e: torch.Tensor,
    h_in: torch.Tensor | None,
    h_out: torch.Tensor | None = None,
    *,
    eta: float = 1.0,
    lambda_in: float = 0.05,
    lambda_out: float = 0.05,
    trust_ratio: float = 0.75,
    clip_ratio: float | None = None,
    step_scale: float = 1.0,
    n_eff_in: float | None = None,
    n_eff_out: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute Kronecker-preconditioned proximal target weight W* for selective trellis re-packing.

    Subtracts the local quadratic PTQ gradient G_loc = H_in (W_hat - W_orig) H_out from grad_e2e
    so well-fit layers receive zero drift, then applies a trust-region-bounded Newton step scaled
    by `step_scale` (for adaptive backtracking):
        W* = W_orig - step_scale * clip(eta * (H_in + lam_in I)^-1 G_res (H_out + lam_out I)^-1).
    """
    if w_orig.ndim != 2 or w_hat.shape != w_orig.shape or grad_e2e.shape != w_orig.shape:
        raise ValueError(
            f"Expected matching 2D tensors; got w_orig={tuple(w_orig.shape)}, "
            f"w_hat={tuple(w_hat.shape)}, grad_e2e={tuple(grad_e2e.shape)}"
        )

    eff_clip = float(trust_ratio if clip_ratio is None else clip_ratio)
    eff_scale = max(0.0, float(step_scale))

    device = w_orig.device
    d_in, d_out = w_orig.shape
    w0 = w_orig.detach().to(torch.float64)
    wh = w_hat.detach().to(device=device, dtype=torch.float64)
    g_e2e = grad_e2e.detach().to(device=device, dtype=torch.float64)

    hi64: torch.Tensor | None = None
    if h_in is not None:
        hi64 = h_in.detach().to(device=device, dtype=torch.float64)
        if hi64.ndim == 2:
            if hi64.shape != (d_in, d_in):
                raise ValueError(f"h_in shape {tuple(hi64.shape)} != ({d_in}, {d_in})")
            if n_eff_in is not None:
                hi64 = shrink_lw_qis(hi64, float(n_eff_in), rank_guard=1e-4)
            else:
                hi64 = 0.5 * (hi64 + hi64.T)
        elif hi64.ndim == 1 and hi64.shape[0] != d_in:
            raise ValueError(f"1D h_in length {hi64.shape[0]} != {d_in}")

    ho64: torch.Tensor | None = None
    if h_out is not None:
        ho64 = h_out.detach().to(device=device, dtype=torch.float64)
        if ho64.ndim == 2:
            if ho64.shape != (d_out, d_out):
                raise ValueError(f"h_out shape {tuple(ho64.shape)} != ({d_out}, {d_out})")
            if n_eff_out is not None:
                ho64 = shrink_lw_qis(ho64, float(n_eff_out), rank_guard=1e-4)
            else:
                ho64 = 0.5 * (ho64 + ho64.T)
        elif ho64.ndim == 1 and ho64.shape[0] != d_out:
            raise ValueError(f"1D h_out length {ho64.shape[0]} != {d_out}")

    err = wh - w0
    g_loc = _right_mul_h(_left_mul_h(hi64, err), ho64)
    g_res = g_e2e - g_loc
    res_grad_norm = float(torch.linalg.norm(g_res).item())

    err_norm_h = _kron_norm(err, hi64, ho64)
    if res_grad_norm <= 1e-15 or float(eta) == 0.0 or eff_scale <= 0.0:
        return w_orig.detach().clone(), {
            "clipped": False,
            "step_norm_h": 0.0,
            "unclipped_step_norm_h": 0.0,
            "err_norm_h": err_norm_h,
            "res_grad_norm": res_grad_norm,
            "clip_ratio": eff_clip,
            "step_scale": eff_scale,
        }

    hi_reg = _damped_h(hi64, lambda_in, d_in, device)
    ho_reg = _damped_h(ho64, lambda_out, d_out, device)
    delta_w = -float(eta) * _right_solve_h(_left_solve_h(hi_reg, g_res), ho_reg)
    unclipped_norm_h = _kron_norm(delta_w, hi64, ho64)
    step_norm_h = unclipped_norm_h

    clipped = False
    if err_norm_h > 1e-12 and eff_clip > 0.0:
        cap = eff_clip * err_norm_h
        if step_norm_h > cap:
            delta_w = delta_w * (cap / max(step_norm_h, 1e-18))
            step_norm_h = cap
            clipped = True

    if eff_scale != 1.0:
        delta_w = delta_w * eff_scale
        step_norm_h = step_norm_h * eff_scale

    w_star = (w0 + delta_w).to(w_orig.dtype)
    return w_star, {
        "clipped": clipped,
        "step_norm_h": step_norm_h,
        "unclipped_step_norm_h": unclipped_norm_h,
        "err_norm_h": err_norm_h,
        "res_grad_norm": res_grad_norm,
        "clip_ratio": eff_clip,
        "step_scale": eff_scale,
    }


def run_tile_cd_post_repack(
    weight_target: torch.Tensor,
    weight_q: torch.Tensor,
    encoded: torch.Tensor,
    k_bits: int,
    *,
    h_in: torch.Tensor | None = None,
    h_out: torch.Tensor | None = None,
    top_frac: float = 0.10,
    mcg: bool = False,
    mul1: bool = True,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run one monotone `tile_cd_requant` wave after an accepted EPTP repack."""
    return tile_cd_requant(
        weight_target,
        weight_q,
        encoded,
        int(k_bits),
        h_in=h_in,
        h_out=h_out,
        top_frac=top_frac,
        mcg=mcg,
        mul1=mul1,
        force_fallback=force_fallback,
    )


def run_selective_eptp_repack(
    selected_keys: list[str],
    *,
    get_state_fn: Callable[
        [str],
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ],
    repack_fn: Callable[[str, torch.Tensor], Any],
    eval_val_kld_fn: Callable[[], float],
    eta: float = 1.0,
    lambda_in: float = 0.05,
    lambda_out: float = 0.05,
    trust_ratio: float = 0.75,
    clip_ratio: float | None = None,
    backtrack_scales: Sequence[float] = (1.0, 0.5, 0.25),
    patience: int = 8,
    eval_general_kld_fn: Callable[[], float] | None = None,
    general_val_guard: bool = True,
    max_general_regress: float = 0.002,
    tile_cd_fn: Callable[[str, torch.Tensor], tuple[Callable[[], None] | None, dict[str, Any]]]
    | None = None,
    zero_step: bool = False,
) -> dict[str, Any]:
    """Selectively re-pack `selected_keys` with adaptive backtracking, dual-domain guard, and patience.

    For each key, tries `backtrack_scales` (default `(1.0, 0.5, 0.25)`) under trust-region
    `clip_ratio` (default `0.75`), keeping the scale with the lowest primary val KLD among those that
    strictly improve it without violating `general_val_guard` (`cand_gen <= initial_gen * (1 + tol)`).
    Equal KLDs keep the smaller scale. `repack_fn` returns a callable that undoes only its own call.
    Stops early after `patience` consecutive rejections. Optionally runs `tile_cd_fn` on accepted
    keys under strict monotone val + general-val KLD rollback.

    `zero_step` is a diagnostic: each key gets one attempt at scale 0, the re-encode of `w_orig`.
    """
    eff_clip = float(trust_ratio if clip_ratio is None else clip_ratio)
    scales = (
        (0.0,)
        if zero_step
        else tuple(float(s) for s in backtrack_scales if float(s) > 0.0) or (1.0,)
    )
    eff_patience = int(patience)
    guard_active = bool(general_val_guard) and (eval_general_kld_fn is not None)

    best_kld = float(eval_val_kld_fn())
    initial_kld = best_kld
    initial_general_kld: float | None = (
        float(eval_general_kld_fn()) if (guard_active and eval_general_kld_fn is not None) else None
    )
    best_general_kld: float | None = initial_general_kld
    gen_limit: float | None = (
        initial_general_kld * (1.0 + max(0.0, float(max_general_regress)))
        if initial_general_kld is not None
        else None
    )

    accepted_keys: list[str] = []
    rejected_keys: list[str] = []
    skipped_keys: list[str] = []
    tile_cd_accepted_keys: list[str] = []
    meta_by_key: dict[str, dict[str, Any]] = {}
    consecutive_rejects = 0
    early_stopped = False
    early_stop_reason = ""

    for idx, key in enumerate(selected_keys):
        if eff_patience > 0 and consecutive_rejects >= eff_patience:
            early_stopped = True
            early_stop_reason = f"patience({eff_patience})"
            skipped_keys = list(selected_keys[idx:])
            break

        w_orig, w_hat, grad_e2e, h_in, h_out = get_state_fn(key)
        attempts: list[dict[str, Any]] = []
        accepted_w_star: torch.Tensor | None = None
        accepted_scale: float | None = None
        accepted_kld = math.inf
        accepted_general_kld: float | None = None
        key_step_meta: dict[str, Any] = {}
        general_guard_blocked = False

        for scale in scales:
            w_star, meta = compute_eptp_target_weight(
                w_orig,
                w_hat,
                grad_e2e,
                h_in,
                h_out,
                eta=eta,
                lambda_in=lambda_in,
                lambda_out=lambda_out,
                clip_ratio=eff_clip,
                step_scale=scale,
            )
            if accepted_scale is None:
                key_step_meta = meta
            if meta["step_norm_h"] <= 1e-15 and not zero_step:
                attempts.append(
                    {
                        "scale": scale,
                        "skipped": True,
                        "reason": "zero_step",
                        "step_norm_h": 0.0,
                    }
                )
                break

            backup = repack_fn(key, w_star)
            cand_kld = float(eval_val_kld_fn())
            cand_gen: float | None = (
                float(eval_general_kld_fn())
                if (guard_active and eval_general_kld_fn is not None)
                else None
            )
            val_ok = math.isfinite(cand_kld) and (cand_kld < best_kld)
            gen_ok = True
            if cand_gen is not None and gen_limit is not None:
                gen_ok = math.isfinite(cand_gen) and (cand_gen <= gen_limit)
            if val_ok and not gen_ok:
                general_guard_blocked = True

            attempts.append(
                {
                    "scale": scale,
                    "val_kld": cand_kld,
                    "general_kld": cand_gen,
                    "val_ok": val_ok,
                    "general_ok": gen_ok,
                    "clipped": bool(meta["clipped"]),
                    "step_norm_h": float(meta["step_norm_h"]),
                }
            )
            if (
                val_ok
                and gen_ok
                and (
                    accepted_scale is None
                    or (cand_kld, scale) < (accepted_kld, accepted_scale)
                )
            ):
                accepted_kld, accepted_scale = cand_kld, scale
                accepted_general_kld = cand_gen
                accepted_w_star = w_star
                key_step_meta = meta
            elif callable(backup):
                # Undoing this attempt leaves the best passing one, if any, in place.
                backup()

        key_meta: dict[str, Any] = {
            **key_step_meta,
            "accepted": accepted_scale is not None,
            "selected_scale": accepted_scale,
            "general_guard_blocked": general_guard_blocked,
            "attempts": attempts,
        }

        if accepted_scale is not None:
            best_kld = accepted_kld
            if accepted_general_kld is not None:
                best_general_kld = accepted_general_kld
            accepted_keys.append(key)
            consecutive_rejects = 0
            if tile_cd_fn is not None and accepted_w_star is not None:
                cd_restore, cd_stats = tile_cd_fn(key, accepted_w_star)
                cd_accepted = False
                if int(cd_stats.get("accepted_tiles", 0)) > 0:
                    cd_val = float(eval_val_kld_fn())
                    cd_gen: float | None = (
                        float(eval_general_kld_fn())
                        if (guard_active and eval_general_kld_fn is not None)
                        else None
                    )
                    cd_val_ok = math.isfinite(cd_val) and (cd_val <= best_kld)
                    cd_gen_ok = (
                        True
                        if (cd_gen is None or gen_limit is None)
                        else (math.isfinite(cd_gen) and cd_gen <= gen_limit)
                    )
                    if cd_val_ok and cd_gen_ok:
                        best_kld = cd_val
                        if cd_gen is not None:
                            best_general_kld = cd_gen
                        cd_accepted = True
                        tile_cd_accepted_keys.append(key)
                    elif callable(cd_restore):
                        cd_restore()
                    cd_stats = {
                        **cd_stats,
                        "val_kld": cd_val,
                        "general_kld": cd_gen,
                        "kld_accepted": cd_accepted,
                    }
                key_meta["tile_cd"] = cd_stats
        else:
            rejected_keys.append(key)
            consecutive_rejects += 1

        meta_by_key[key] = key_meta

    return {
        "initial_kld": initial_kld,
        "final_kld": best_kld,
        "initial_general_kld": initial_general_kld,
        "final_general_kld": best_general_kld,
        "accepted_keys": accepted_keys,
        "rejected_keys": rejected_keys,
        "skipped_keys": skipped_keys,
        "tile_cd_accepted_keys": tile_cd_accepted_keys,
        "early_stopped": early_stopped,
        "early_stop_reason": early_stop_reason,
        "clip_ratio": eff_clip,
        "backtrack_scales": list(scales),
        "patience": eff_patience,
        "zero_step": bool(zero_step),
        "general_val_guard": guard_active,
        "meta_by_key": meta_by_key,
    }


__all__ = [
    "compute_eptp_target_weight",
    "run_selective_eptp_repack",
    "run_tile_cd_post_repack",
]
