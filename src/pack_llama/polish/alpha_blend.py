"""Bitrate-aware Stage-5 polish schedules and Pareto general-domain alpha-blend rollback guard."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

_SCHEDULE_POINTS: tuple[tuple[float, dict[str, float]], ...] = (
    (
        2.5,
        {
            "lr": 1.0e-3,
            "norm_lr_mult": 0.35,
            "steps": 96.0,
            "warmup_steps": 12.0,
            "eval_every": 16.0,
            "l2_anchor": 0.01,
            "max_scale_delta": 0.16,
            "max_norm_delta": 0.08,
            "onq_frac": 0.30,
            "max_general_regress": 0.003,
        },
    ),
    (
        3.0,
        {
            "lr": 7.5e-4,
            "norm_lr_mult": 0.30,
            "steps": 80.0,
            "warmup_steps": 10.0,
            "eval_every": 16.0,
            "l2_anchor": 0.02,
            "max_scale_delta": 0.12,
            "max_norm_delta": 0.06,
            "onq_frac": 0.25,
            "max_general_regress": 0.002,
        },
    ),
    (
        3.5,
        {
            "lr": 5.0e-4,
            "norm_lr_mult": 0.25,
            "steps": 64.0,
            "warmup_steps": 8.0,
            "eval_every": 16.0,
            "l2_anchor": 0.03,
            "max_scale_delta": 0.08,
            "max_norm_delta": 0.04,
            "onq_frac": 0.0,
            "max_general_regress": 0.001,
        },
    ),
    (
        4.0,
        {
            "lr": 3.5e-4,
            "norm_lr_mult": 0.25,
            "steps": 48.0,
            "warmup_steps": 6.0,
            "eval_every": 12.0,
            "l2_anchor": 0.05,
            "max_scale_delta": 0.06,
            "max_norm_delta": 0.03,
            "onq_frac": 0.0,
            "max_general_regress": 0.0,
        },
    ),
)


def resolve_bitrate_polish_hparams(bits: float) -> dict[str, float | int]:
    """Interpolate bitrate-calibrated Stage-5 polish hyperparameters across 2.5 to 4.0 bpw."""
    b = float(bits)
    if b <= _SCHEDULE_POINTS[0][0]:
        raw = dict(_SCHEDULE_POINTS[0][1])
    elif b >= _SCHEDULE_POINTS[-1][0]:
        raw = dict(_SCHEDULE_POINTS[-1][1])
    else:
        raw = {}
        for idx in range(len(_SCHEDULE_POINTS) - 1):
            b0, d0 = _SCHEDULE_POINTS[idx]
            b1, d1 = _SCHEDULE_POINTS[idx + 1]
            if b0 <= b <= b1:
                t = (b - b0) / max(b1 - b0, 1e-12)
                for k in d0:
                    raw[k] = d0[k] + t * (d1[k] - d0[k])
                break
    return {
        "lr": float(raw["lr"]),
        "norm_lr_mult": float(raw["norm_lr_mult"]),
        "steps": int(round(raw["steps"])),
        "warmup_steps": int(round(raw["warmup_steps"])),
        "eval_every": int(round(raw["eval_every"])),
        "l2_anchor": float(raw["l2_anchor"]),
        "max_scale_delta": float(raw["max_scale_delta"]),
        "max_norm_delta": float(raw["max_norm_delta"]),
        "onq_frac": float(raw["onq_frac"]),
        "max_general_regress": float(raw["max_general_regress"]),
    }


def apply_alpha_blend_state(
    trainable_params: Sequence[tuple[str, torch.Tensor]],
    originals: dict[str, torch.Tensor],
    polished: dict[str, torch.Tensor],
    alpha: float,
) -> None:
    """Write ``(1 - alpha) * theta_0 + alpha * theta_polished`` in-place (exact geometric blend in log-delta coords)."""
    a = float(alpha)
    with torch.no_grad():
        for key, param in trainable_params:
            o = originals[key].to(device=param.device, dtype=param.dtype)
            b = polished[key].to(device=param.device, dtype=param.dtype)
            param.data.copy_(o * (1.0 - a) + b * a)


def is_dual_domain_feasible(
    val_kld: dict[str, float],
    before_kld: dict[str, float],
    gen_kld: dict[str, float] | None,
    gen_before_kld: dict[str, float] | None,
    *,
    max_p99_regress: float = 0.03,
    max_general_regress: float = 0.002,
) -> bool:
    """Return True iff primary val improves and both val p99 and general-domain KLD stay within tolerance."""
    if float(val_kld["mean"]) >= float(before_kld["mean"]):
        return False
    if float(val_kld["p99"]) > float(before_kld["p99"]) * (1.0 + float(max_p99_regress)):
        return False
    if gen_kld is not None and gen_before_kld is not None:
        if float(gen_kld["mean"]) > float(gen_before_kld["mean"]) * (
            1.0 + float(max_general_regress)
        ):
            return False
        if float(gen_kld["p99"]) > float(gen_before_kld["p99"]) * (1.0 + float(max_p99_regress)):
            return False
    return True


def select_pareto_alpha_blend(
    trainable_params: Sequence[tuple[str, torch.Tensor]],
    originals: dict[str, torch.Tensor],
    polished: dict[str, torch.Tensor],
    *,
    before_kld: dict[str, float],
    best_val_kld: dict[str, float],
    eval_val_fn: Callable[[], dict[str, float]],
    eval_general_fn: Callable[[], dict[str, float]] | None,
    general_before_kld: dict[str, float] | None,
    alpha_grid: Sequence[float] = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.0),
    max_p99_regress: float = 0.03,
    max_general_regress: float = 0.002,
    bisect_once: bool = True,
) -> dict[str, Any]:
    """Select the Pareto-optimal ``alpha* in [0, 1]`` maximizing primary gain without general-domain regression."""
    grid = [float(a) for a in alpha_grid if 0.0 < float(a) <= 1.0]
    grid = sorted(set(grid), reverse=True)
    if 1.0 not in grid:
        grid.insert(0, 1.0)

    history: list[dict[str, Any]] = []
    if eval_general_fn is None or general_before_kld is None:
        apply_alpha_blend_state(trainable_params, originals, polished, 1.0)
        ok_one = is_dual_domain_feasible(
            best_val_kld,
            before_kld,
            None,
            None,
            max_p99_regress=max_p99_regress,
            max_general_regress=max_general_regress,
        )
        history.append(
            {"alpha": 1.0, "val_kld": best_val_kld, "general_kld": None, "feasible": ok_one}
        )
        if ok_one:
            return {
                "selected_alpha": 1.0,
                "accepted": True,
                "val_kld": best_val_kld,
                "general_kld": None,
                "history": history,
            }
        apply_alpha_blend_state(trainable_params, originals, polished, 0.0)
        return {
            "selected_alpha": 0.0,
            "accepted": False,
            "val_kld": before_kld,
            "general_kld": None,
            "history": history,
        }

    feasible: list[tuple[float, dict[str, float], dict[str, float]]] = []
    alpha_hi_infeas: float | None = None
    alpha_lo_feas: float | None = None

    for idx, alpha in enumerate(grid):
        apply_alpha_blend_state(trainable_params, originals, polished, alpha)
        val_k = best_val_kld if (idx == 0 and alpha == 1.0) else eval_val_fn()
        gen_k = eval_general_fn()
        ok = is_dual_domain_feasible(
            val_k,
            before_kld,
            gen_k,
            general_before_kld,
            max_p99_regress=max_p99_regress,
            max_general_regress=max_general_regress,
        )
        history.append({"alpha": alpha, "val_kld": val_k, "general_kld": gen_k, "feasible": ok})
        if ok:
            feasible.append((alpha, val_k, gen_k))
            if alpha_lo_feas is None or alpha > alpha_lo_feas:
                alpha_lo_feas = alpha
            if idx == 0 and alpha == 1.0:
                return {
                    "selected_alpha": 1.0,
                    "accepted": True,
                    "val_kld": val_k,
                    "general_kld": gen_k,
                    "history": history,
                }
        else:
            if alpha_hi_infeas is None or alpha < alpha_hi_infeas:
                alpha_hi_infeas = alpha

    if (
        bisect_once
        and alpha_lo_feas is not None
        and alpha_hi_infeas is not None
        and alpha_hi_infeas > alpha_lo_feas
    ):
        a_mid = round(0.5 * (alpha_lo_feas + alpha_hi_infeas), 4)
        if a_mid not in {float(h["alpha"]) for h in history}:
            apply_alpha_blend_state(trainable_params, originals, polished, a_mid)
            val_k = eval_val_fn()
            gen_k = eval_general_fn()
            ok = is_dual_domain_feasible(
                val_k,
                before_kld,
                gen_k,
                general_before_kld,
                max_p99_regress=max_p99_regress,
                max_general_regress=max_general_regress,
            )
            history.append({"alpha": a_mid, "val_kld": val_k, "general_kld": gen_k, "feasible": ok})
            if ok:
                feasible.append((a_mid, val_k, gen_k))

    if not feasible:
        apply_alpha_blend_state(trainable_params, originals, polished, 0.0)
        return {
            "selected_alpha": 0.0,
            "accepted": False,
            "val_kld": before_kld,
            "general_kld": general_before_kld,
            "history": history,
        }

    best_a, best_v, best_g = min(
        feasible, key=lambda item: (float(item[1]["mean"]), float(item[2]["mean"]))
    )
    apply_alpha_blend_state(trainable_params, originals, polished, best_a)
    return {
        "selected_alpha": best_a,
        "accepted": True,
        "val_kld": best_v,
        "general_kld": best_g,
        "history": history,
    }


def apply_decoupled_anchor_and_clamp(
    opt: torch.optim.Optimizer,
    trainable: Sequence[tuple[Any, ...]],
    originals: dict[str, torch.Tensor],
    *,
    anchor_wd: float,
    max_scale_delta: float,
    max_norm_delta: float,
) -> None:
    """Apply decoupled proximal L2 shrinkage toward ``originals`` and clamp relative log-deltas."""
    if anchor_wd <= 0.0 and max_scale_delta <= 0.0 and max_norm_delta <= 0.0:
        return
    with torch.no_grad():
        for grp in opt.param_groups:
            grp_lr = float(grp.get("lr", 0.0))
            shrink = 1.0 / (1.0 + grp_lr * anchor_wd) if anchor_wd > 0.0 else 1.0
            grp_ids = {id(gp) for gp in grp["params"]}
            for key, p, _, _, is_rel, _, _ in trainable:
                if id(p) not in grp_ids:
                    continue
                if anchor_wd > 0.0:
                    orig_p = originals[key]
                    p.data.copy_(orig_p + (p.data - orig_p) * shrink)
                if is_rel:
                    box = max_norm_delta if "norm" in key.lower() else max_scale_delta
                    if box > 0.0:
                        p.data.clamp_(-box, box)


__all__ = [
    "apply_alpha_blend_state",
    "apply_decoupled_anchor_and_clamp",
    "is_dual_domain_feasible",
    "resolve_bitrate_polish_hparams",
    "select_pareto_alpha_blend",
]
