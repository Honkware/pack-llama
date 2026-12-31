"""Statistical sensitivity calibration, GA-EB anchoring, NatScale, and pruned HiGHS MCKP."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, milp

_STANDARD_EXL3_BITS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)


def exl3_adjoint_kl_second_order(
    mse_scale: float,
    gamma_refit: float,
    trace_d: float,
    sv_sq: np.ndarray,
    g_out_diag: np.ndarray,
) -> float:
    """Exact 2nd-order E2E KL of stock EXL3 where L^-T, H_k, diag(su) cancel identically."""
    out_term = float(np.dot(sv_sq.astype(np.float64), g_out_diag.astype(np.float64)))
    return 0.5 * float(mse_scale) * float(gamma_refit) * float(trace_d) * max(0.0, out_term)


def antithetic_cv_estimate(
    kl_pos: np.ndarray,
    kl_neg: np.ndarray,
    q_vals: np.ndarray | None = None,
    mu_q: float = 0.0,
) -> tuple[float, float, float]:
    """Return (mean_kl, rel_sem_var, cliff_asymmetry) using antithetic W +- dW + control variate."""
    pos = np.asarray(kl_pos, dtype=np.float64)
    neg = np.asarray(kl_neg, dtype=np.float64)
    av = 0.5 * (pos + neg)
    if q_vals is not None and av.size > 1:
        q = np.asarray(q_vals, dtype=np.float64)
        var_q = float(np.var(q, ddof=1))
        if var_q > 1e-18:
            cov_aq = float(np.cov(av, q, ddof=1)[0, 1])
            beta_star = cov_aq / var_q
            av = av - beta_star * (q - mu_q)

    mean_kl = max(float(np.mean(av)), 1e-15)
    if av.size > 1:
        sem_var = float(np.var(av, ddof=1)) / av.size
        rel_sem_var = sem_var / (mean_kl * mean_kl)
    else:
        rel_sem_var = 0.0
    denom = float(np.sum(np.abs(pos) + np.abs(neg)))
    asymmetry = float(np.sum(np.abs(pos - neg)) / denom) if denom > 1e-18 else 0.0
    return mean_kl, rel_sem_var, asymmetry


def james_stein_shrink(
    sens_density: np.ndarray,
    rel_var: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Empirical-Bayes shrinkage in log-sensitivity space; returns (shrunk_density, snr_sc)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.sum(w)), 1e-15)
    y = np.log(np.maximum(np.asarray(sens_density, dtype=np.float64), 1e-15))
    v = np.maximum(np.asarray(rel_var, dtype=np.float64), 0.0)

    y_bar = float(np.sum(w * y))
    obs_var = float(np.sum(w * (y - y_bar) ** 2))
    noise_var = float(np.sum(w * v))
    sig_var = max(0.0, obs_var - noise_var)
    snr = (sig_var / noise_var) if noise_var > 1e-15 else (float("inf") if sig_var > 0 else 0.0)

    if obs_var <= 1e-15:
        return np.full_like(sens_density, math.exp(y_bar), dtype=np.float64), 0.0

    kappa = np.clip(1.0 - v / obs_var, 0.0, 1.0)
    y_shrunk = y_bar + kappa * (y - y_bar)
    return np.exp(y_shrunk), snr


def ga_eb_anchor(
    sc_kl: np.ndarray,
    geom_prior: np.ndarray,
    layer_indices: np.ndarray,
    *,
    interior_min_layer: int = 5,
    huber_delta: float = 0.85,
) -> np.ndarray:
    """Huber-Clipped Geometry-Anchored Empirical Bayes (GA-EB).

    Fits log-scale offset via interior-layer median (layer >= 5) and clips log-residuals
    to [-huber_delta, +huber_delta], killing front-heavy prompt-KL illusions.
    """
    sc = np.maximum(np.asarray(sc_kl, dtype=np.float64), 1e-15)
    gp = np.maximum(np.asarray(geom_prior, dtype=np.float64), 1e-15)
    layers = np.asarray(layer_indices, dtype=np.int64)
    if sc.shape != gp.shape or sc.shape != layers.shape:
        raise ValueError("sc_kl, geom_prior, and layer_indices must have identical shapes")

    log_sc = np.log(sc)
    log_gp = np.log(gp)
    diff = log_sc - log_gp

    interior_mask = layers >= interior_min_layer
    offset = (
        float(np.median(diff[interior_mask])) if np.any(interior_mask) else float(np.median(diff))
    )
    residual = diff - offset
    clipped = np.clip(residual, -abs(huber_delta), abs(huber_delta))
    return np.exp(log_gp + offset + clipped)


def _jeffreys_to_uniform(log_g: np.ndarray, p: float) -> float:
    scaled = p * log_g
    scaled = scaled - float(np.max(scaled))
    w = np.exp(scaled)
    q = w / float(np.sum(w))
    n = q.size
    u = 1.0 / n
    log_q = np.log(np.maximum(q, 1e-300))
    log_u = -math.log(n)
    return float(np.sum((q - u) * (log_q - log_u)))


def natscale_calibrate_weights(
    g: np.ndarray,
    tau: float = 1.0,
    *,
    is_exact_kl: bool = False,
) -> tuple[np.ndarray, float]:
    """Jeffreys contrast calibration (NatScale) for warped analytical proxies; bypassed for exact KL."""
    arr = np.maximum(np.asarray(g, dtype=np.float64), 1e-15)
    if is_exact_kl or arr.size <= 1 or tau <= 0.0:
        return arr.copy(), 1.0

    log_g = np.log(arr)
    log_g_centered = log_g - float(np.mean(log_g))
    if float(np.var(log_g_centered)) < 1e-12:
        return arr.copy(), 1.0

    p_lo, p_hi = 1e-4, 8.0
    j_lo = _jeffreys_to_uniform(log_g_centered, p_lo)
    j_hi = _jeffreys_to_uniform(log_g_centered, p_hi)

    if tau <= j_lo:
        p_star = p_lo
    elif tau >= j_hi:
        p_star = p_hi
    else:
        p_star = float(
            brentq(lambda p: _jeffreys_to_uniform(log_g_centered, p) - tau, p_lo, p_hi, xtol=1e-9)
        )

    # Preserve geometric mean so calibrated weights stay on the same numerical scale as g.
    geo_mean = math.exp(float(np.mean(log_g)))
    calibrated = geo_mean * np.exp(p_star * log_g_centered)
    return calibrated, p_star


def af_qcontext_alpha(
    target_bpw: float,
    *,
    high_bpw: float = 3.0,
    low_bpw: float = 1.5,
    max_alpha: float = 0.35,
) -> float:
    """Bitrate-adaptive AF-QContext adjoint weight: strictly 0.0 for bpw >= 3.0, C1 smoothstep below."""
    if target_bpw >= high_bpw:
        return 0.0
    span = max(high_bpw - low_bpw, 1e-6)
    t = min(max((high_bpw - target_bpw) / span, 0.0), 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    return float(max_alpha * smooth)


def apply_af_qcontext_adjoint(
    base_sens: np.ndarray,
    layer_indices: np.ndarray,
    num_layers: int,
    target_bpw: float,
    *,
    max_alpha: float = 0.35,
) -> np.ndarray:
    """Apply reverse-mode AF-QContext depth adjoint (identity for target_bpw >= 3.0)."""
    sens = np.asarray(base_sens, dtype=np.float64)
    alpha = af_qcontext_alpha(target_bpw, max_alpha=max_alpha)
    if alpha == 0.0 or sens.size == 0:
        return sens.copy()

    layers = np.asarray(layer_indices, dtype=np.float64)
    denom = float(max(1, num_layers - 1))
    depth_frac = 1.0 - np.clip(layers / denom, 0.0, 1.0)
    mult = 1.0 + alpha * depth_frac
    mean_mult = float(np.mean(mult))
    if mean_mult > 1e-12:
        mult = mult / mean_mult
    return sens * mult


def _prune_group_dominance(
    costs_i: np.ndarray,
    sizes_i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove strictly dominated choices (larger or equal size with worse or equal cost)."""
    order = np.lexsort((costs_i, sizes_i))
    kept_orig: list[int] = []
    kept_c: list[float] = []
    kept_s: list[float] = []
    best_cost = float("inf")

    for idx in order:
        s = float(sizes_i[idx])
        c = float(costs_i[idx])
        if kept_s and abs(s - kept_s[-1]) <= 1e-12:
            if c < kept_c[-1]:
                kept_orig[-1] = int(idx)
                kept_c[-1] = c
                best_cost = min(best_cost, c)
            continue
        if c < best_cost - 1e-15:
            kept_orig.append(int(idx))
            kept_c.append(c)
            kept_s.append(s)
            best_cost = c

    return (
        np.asarray(kept_orig, dtype=np.int64),
        np.asarray(kept_c, dtype=np.float64),
        np.asarray(kept_s, dtype=np.float64),
    )


def _lower_convex_hull(
    costs_i: np.ndarray,
    sizes_i: np.ndarray,
) -> list[int]:
    """Indices into already-pruned (increasing size, decreasing cost) arrays forming lower convex hull."""
    hull: list[int] = []
    for j in range(len(sizes_i)):
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            # Slope (c2 - c1)/(s2 - s1) must be strictly increasing (less negative).
            lhs = (costs_i[i2] - costs_i[i1]) * (sizes_i[j] - sizes_i[i2])
            rhs = (costs_i[j] - costs_i[i2]) * (sizes_i[i2] - sizes_i[i1])
            if lhs >= rhs - 1e-15:
                hull.pop()
            else:
                break
        hull.append(j)
    return hull


def _solve_mckp_milp_core(
    pruned_costs: list[np.ndarray],
    pruned_sizes: list[np.ndarray],
    budget: float,
    free_groups: list[int],
    fixed_choices: np.ndarray,
) -> np.ndarray | None:
    """Solve MCKP over free_groups via HiGHS MILP (presolve=False) with remaining groups fixed."""
    fixed_size = 0.0
    free_set = set(free_groups)
    for gi in range(len(pruned_costs)):
        if gi not in free_set:
            fixed_size += float(pruned_sizes[gi][fixed_choices[gi]])
    rem_budget = budget - fixed_size
    if rem_budget < -1e-9:
        return None

    c_list: list[float] = []
    s_list: list[float] = []
    slices: list[tuple[int, int]] = []
    for gi in free_groups:
        start = len(c_list)
        c_list.extend(pruned_costs[gi].tolist())
        s_list.extend(pruned_sizes[gi].tolist())
        slices.append((start, len(c_list)))

    n_vars = len(c_list)
    n_free = len(free_groups)
    A = np.zeros((n_free + 1, n_vars), dtype=np.float64)
    lb = np.full(n_free + 1, -np.inf, dtype=np.float64)
    ub = np.full(n_free + 1, np.inf, dtype=np.float64)
    for k, (st, en) in enumerate(slices):
        A[k, st:en] = 1.0
        lb[k] = 1.0
        ub[k] = 1.0
    A[n_free, :] = np.asarray(s_list, dtype=np.float64)
    ub[n_free] = rem_budget * (1.0 + 1e-9) + 1e-12

    res = milp(
        c=np.asarray(c_list, dtype=np.float64),
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars)),
        constraints=LinearConstraint(A, lb, ub),
        options={"presolve": False},
    )
    if not res.success or res.x is None:
        return None

    out = fixed_choices.copy()
    for k, gi in enumerate(free_groups):
        st, en = slices[k]
        out[gi] = int(np.argmax(res.x[st:en]))
    return out


def solve_mckp_highs_pruned(
    costs: Sequence[np.ndarray] | np.ndarray,
    sizes: Sequence[np.ndarray] | np.ndarray,
    budget: float,
    *,
    core_radius: int = 12,
) -> np.ndarray:
    """Dominance-pruned Balas-Zemel core-reduced HiGHS MILP for Multiple-Choice Knapsack."""
    n_groups = len(costs)
    if n_groups == 0:
        return np.empty((0,), dtype=np.int64)
    if len(sizes) != n_groups:
        raise ValueError("costs and sizes must have the same number of groups")

    orig_maps: list[np.ndarray] = []
    p_costs: list[np.ndarray] = []
    p_sizes: list[np.ndarray] = []

    min_possible_size = 0.0
    for gi in range(n_groups):
        ci = np.asarray(costs[gi], dtype=np.float64)
        si = np.asarray(sizes[gi], dtype=np.float64)
        if ci.size == 0 or ci.shape != si.shape:
            raise ValueError(f"group {gi} has invalid cost/size arrays")
        omap, pc, ps = _prune_group_dominance(ci, si)
        orig_maps.append(omap)
        p_costs.append(pc)
        p_sizes.append(ps)
        min_possible_size += float(ps[0])

    if min_possible_size > budget * (1.0 + 1e-9) + 1e-12:
        raise ValueError(
            f"MCKP budget {budget} is smaller than minimum feasible size {min_possible_size}"
        )

    # Fractional LP relaxation via lower convex hull incremental slopes (Balas-Zemel).
    lp_choice = np.zeros(n_groups, dtype=np.int64)
    increments: list[tuple[float, int, int, float]] = []
    for gi in range(n_groups):
        hull = _lower_convex_hull(p_costs[gi], p_sizes[gi])
        lp_choice[gi] = hull[0]
        for h_idx in range(len(hull) - 1):
            a, b = hull[h_idx], hull[h_idx + 1]
            ds = float(p_sizes[gi][b] - p_sizes[gi][a])
            dc = float(p_costs[gi][a] - p_costs[gi][b])
            if ds > 1e-15:
                increments.append((dc / ds, gi, b, ds))

    increments.sort(key=lambda item: -item[0])
    used = min_possible_size
    critical_slope = 0.0
    for slope, gi, next_idx, ds in increments:
        if used + ds <= budget * (1.0 + 1e-9):
            lp_choice[gi] = next_idx
            used += ds
            critical_slope = slope
        else:
            critical_slope = slope
            break

    # Compute marginal slope distance to critical_slope for each group to build the core.
    if n_groups <= 2 * core_radius:
        free_groups = list(range(n_groups))
    else:
        group_dist: list[tuple[float, int]] = []
        for gi in range(n_groups):
            cur = int(lp_choice[gi])
            best_d = float("inf")
            if cur > 0:
                ds = float(p_sizes[gi][cur] - p_sizes[gi][cur - 1])
                dc = float(p_costs[gi][cur - 1] - p_costs[gi][cur])
                if ds > 1e-15:
                    best_d = min(best_d, abs(dc / ds - critical_slope))
            if cur + 1 < len(p_sizes[gi]):
                ds = float(p_sizes[gi][cur + 1] - p_sizes[gi][cur])
                dc = float(p_costs[gi][cur] - p_costs[gi][cur + 1])
                if ds > 1e-15:
                    best_d = min(best_d, abs(dc / ds - critical_slope))
            group_dist.append((best_d, gi))
        group_dist.sort(key=lambda item: item[0])
        free_groups = sorted(gi for _, gi in group_dist[: 2 * core_radius])

    sol_pruned = _solve_mckp_milp_core(p_costs, p_sizes, budget, free_groups, lp_choice)
    if sol_pruned is None:
        # Fallback to full non-dominated HiGHS MILP if core reduction was infeasible.
        sol_pruned = _solve_mckp_milp_core(
            p_costs, p_sizes, budget, list(range(n_groups)), lp_choice
        )
    if sol_pruned is None:
        raise RuntimeError("HiGHS MCKP MILP failed to find a feasible solution")

    return np.asarray([orig_maps[gi][sol_pruned[gi]] for gi in range(n_groups)], dtype=np.int64)


def build_swiglu_2d_candidates(
    gate_kl: dict[float, float],
    up_kl: dict[float, float],
    down_kl: dict[float, float],
    numel_gate: int,
    numel_up: int,
    numel_down: int,
    allowed_bits: tuple[float, ...] = _STANDARD_EXL3_BITS,
) -> tuple[list[tuple[float, float]], np.ndarray, np.ndarray]:
    """Construct exact 2D SwiGLU (K_gu, K_down) choices enforcing hard K_gate == K_up (Issue #502)."""
    valid_gu = [b for b in allowed_bits if b in gate_kl and b in up_kl]
    valid_down = [b for b in allowed_bits if b in down_kl]
    if not valid_gu or not valid_down:
        raise ValueError("SwiGLU projections must share at least one valid bitrate")

    pairs: list[tuple[float, float]] = []
    costs: list[float] = []
    sizes: list[float] = []
    for k_gu in valid_gu:
        gu_cost = float(gate_kl[k_gu]) + float(up_kl[k_gu])
        gu_size = float(numel_gate + numel_up) * k_gu
        for k_down in valid_down:
            pairs.append((k_gu, k_down))
            costs.append(gu_cost + float(down_kl[k_down]))
            sizes.append(gu_size + float(numel_down) * k_down)
    return pairs, np.asarray(costs, dtype=np.float64), np.asarray(sizes, dtype=np.float64)


def _pack_upper_tri_f32(mat: Any) -> Any:
    from ..core.sym_ops import pack_upper_tri

    return pack_upper_tri(mat).cpu()


def _move_tensor_tree(obj: Any, device: Any, *, clone: bool = False) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        t = obj.detach().to(device=device)
        return t.clone() if clone else t
    if isinstance(obj, tuple):
        return tuple(_move_tensor_tree(v, device, clone=clone) for v in obj)
    if isinstance(obj, list):
        return [_move_tensor_tree(v, device, clone=clone) for v in obj]
    if isinstance(obj, dict):
        return {k: _move_tensor_tree(v, device, clone=clone) for k, v in obj.items()}
    return obj
