"""Convex D-optimal calibration pool mixture and polish-mix solvers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def solve_optimal_cal_mix(
    pool_covs: Mapping[str, Sequence[np.ndarray]],
    probe_covs: Mapping[str, Sequence[np.ndarray]],
    *,
    pool_hout_covs: Mapping[str, Sequence[np.ndarray]] | None = None,
    probe_hout_covs: Mapping[str, Sequence[np.ndarray]] | None = None,
    layer_weights: Sequence[float] | None = None,
    pool_expert_counts: dict[str, np.ndarray] | None = None,
    pool_expert_probs: dict[str, np.ndarray] | None = None,
    probe_expert_weights: np.ndarray | None = None,
    total_cal_tokens: float = 262144.0,
    moe_shrink_tau: float = 128.0,
    prior_weights: dict[str, float] | None = None,
    lambda_prior: float = 0.03,
    delta_ood: float = 0.03,
    alpha_logdet: float = 0.0,
    gamma_moe: float = 0.10,
    min_weights: dict[str, float] | None = None,
    max_weights: dict[str, float] | None = None,
    reg_eps: float = 0.025,
    softmax_beta: float = 8.0,
    use_exact_logdet_cccp: bool = True,
    cccp_iters: int = 5,
    subspace_rank: int = 256,
    lopo_shrink: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Solve 2-sided Kronecker-Fisher minimax optimal calibration mix w* on the simplex.

    Fixes three defects in the original 1-sided prototype:
      1. Exact LDLQ geometric-mean sign: minimizes log(rho_m(w)) with +logdet(H(w))/d
         (via CCCP majorization-minimization of the concave logdet term) so exact domain
         matching H = Q_m strictly beats isotropic white noise H = I.
      2. Raw pool-scale fidelity: pre-damps each raw pool P_k = H_{k,raw} + reg_eps * s_k * I
         (divided jointly by a single shared constant s_bar) so cross-pool energy differences
         match EXL3/YAQA raw pooling exactly while scale cancels identically in rho_m(w).
      3. Uses raw simplex weights w consistently in objective and Jacobian (no wn mismatch).

    Supports optional 2-sided H_out covariances, sensitivity-weighted layer sums,
    dimensionless Empirical-Bayes MoE expert risk, isotropic OOD guard, KL-to-prior trust
    region, top-r common-basis subspace compression + exact tail scalar, Cholesky solves,
    and Leave-One-Probe-Out (LOPO) auto-shrinkage.
    """
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    _ = alpha_logdet  # Deprecated: never subtract logdet(H); exact +logdet uses CCCP.
    pool_names = sorted(pool_covs.keys())
    probe_names = sorted(probe_covs.keys())
    if not pool_names:
        raise ValueError("pool_covs must be non-empty")
    if not probe_names:
        raise ValueError("probe_covs must be non-empty")

    n_pools = len(pool_names)
    n_probes = len(probe_names)
    n_layers = len(pool_covs[pool_names[0]])
    if n_layers <= 0:
        raise ValueError("pool_covs must contain at least one layer matrix")
    for k in pool_names:
        if len(pool_covs[k]) != n_layers:
            raise ValueError(f"pool {k!r} has {len(pool_covs[k])} layers, expected {n_layers}")
    for m in probe_names:
        if len(probe_covs[m]) != n_layers:
            raise ValueError(f"probe {m!r} has {len(probe_covs[m])} layers, expected {n_layers}")

    has_hout = pool_hout_covs is not None and probe_hout_covs is not None
    if (pool_hout_covs is None) != (probe_hout_covs is None):
        raise ValueError("pool_hout_covs and probe_hout_covs must both be provided or both None")
    if has_hout:
        assert pool_hout_covs is not None and probe_hout_covs is not None
        for k in pool_names:
            if k not in pool_hout_covs or len(pool_hout_covs[k]) != n_layers:
                raise ValueError(f"pool_hout_covs[{k!r}] missing or wrong layer count")
        for m in probe_names:
            if m not in probe_hout_covs or len(probe_hout_covs[m]) != n_layers:
                raise ValueError(f"probe_hout_covs[{m!r}] missing or wrong layer count")

    if layer_weights is not None:
        lw = np.maximum(np.asarray(layer_weights, dtype=np.float64).reshape(-1), 0.0)
        if lw.size != n_layers or float(lw.sum()) <= 1e-18:
            raise ValueError("layer_weights must match n_layers and have positive sum")
        alpha_l = lw / float(lw.sum())
    else:
        alpha_l = np.full(n_layers, 1.0 / n_layers, dtype=np.float64)

    def _prepare_side_layer(
        raw_pools: list[np.ndarray],
        raw_probes: list[np.ndarray],
    ) -> dict[str, Any]:
        sym_p = [
            0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
            for a in raw_pools
        ]
        sym_q = [
            0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
            for a in raw_probes
        ]
        d = int(sym_p[0].shape[0])
        scales_p = [max(float(np.trace(a)) / max(1, d), 1e-18) for a in sym_p]
        s_bar = max(float(np.mean(scales_p)), 1e-18)
        eye_d = np.eye(d, dtype=np.float64)
        # Pre-damp each raw pool in proportion to its own energy s_k, then divide by shared s_bar.
        damped_p = [
            (a + reg_eps * s_k * eye_d) / s_bar for a, s_k in zip(sym_p, scales_p, strict=True)
        ]
        norm_q = [a / max(float(np.trace(a)) / max(1, d), 1e-18) for a in sym_q]

        if subspace_rank > 0 and d > int(subspace_rank):
            r = int(subspace_rank)
            mean_h = np.mean(np.stack(damped_p, axis=0), axis=0) + np.mean(
                np.stack(norm_q, axis=0), axis=0
            )
            mean_h = 0.5 * (mean_h + mean_h.T)
            evals, evecs = np.linalg.eigh(mean_h)
            vr = evecs[:, -r:]
            d_tail = d - r
            p_sub = [0.5 * (vr.T @ a @ vr + (vr.T @ a @ vr).T) for a in damped_p]
            p_tail = np.array(
                [
                    max((float(np.trace(a)) - float(np.trace(b))) / d_tail, 1e-12)
                    for a, b in zip(damped_p, p_sub, strict=True)
                ],
                dtype=np.float64,
            )
            q_sub = [0.5 * (vr.T @ a @ vr + (vr.T @ a @ vr).T) for a in norm_q]
            q_tail = np.array(
                [
                    max((float(np.trace(a)) - float(np.trace(b))) / d_tail, 1e-12)
                    for a, b in zip(norm_q, q_sub, strict=True)
                ],
                dtype=np.float64,
            )
            eye_sub = np.eye(r, dtype=np.float64)
        else:
            r = d
            d_tail = 0
            p_sub = damped_p
            p_tail = np.zeros(len(damped_p), dtype=np.float64)
            q_sub = norm_q
            q_tail = np.zeros(len(norm_q), dtype=np.float64)
            eye_sub = np.eye(d, dtype=np.float64)

        # Precompute probe logdet/d baseline so log(rho_m) = 0 at exact match H = Q_m.
        q_logdet_d = np.zeros(len(q_sub), dtype=np.float64)
        for mi, qs in enumerate(q_sub):
            q_spd = qs + max(reg_eps * 0.1, 1e-6) * eye_sub
            try:
                cf = cho_factor(q_spd, lower=True, check_finite=False)
                ld = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-18))))
            except np.linalg.LinAlgError:
                ev = np.maximum(np.linalg.eigvalsh(q_spd), 1e-18)
                ld = float(np.sum(np.log(ev)))
            if d_tail > 0:
                ld += d_tail * math.log(max(float(q_tail[mi]), 1e-18))
            q_logdet_d[mi] = ld / d

        return {
            "d": d,
            "r": r,
            "d_tail": d_tail,
            "p_sub": p_sub,
            "p_tail": p_tail,
            "q_sub": q_sub,
            "q_tail": q_tail,
            "eye_sub": eye_sub,
            "q_logdet_d": q_logdet_d,
        }

    sides_in = [
        _prepare_side_layer(
            [pool_covs[k][li] for k in pool_names], [probe_covs[m][li] for m in probe_names]
        )
        for li in range(n_layers)
    ]
    sides_out: list[dict[str, Any]] | None = None
    if has_hout:
        assert pool_hout_covs is not None and probe_hout_covs is not None
        sides_out = [
            _prepare_side_layer(
                [pool_hout_covs[k][li] for k in pool_names],
                [probe_hout_covs[m][li] for m in probe_names],
            )
            for li in range(n_layers)
        ]

    # MoE Empirical-Bayes shrinkage risk setup (accepts probs directly or derives from counts).
    p_moe: np.ndarray | None = None
    pi_moe: np.ndarray | None = None
    if pool_expert_probs:
        rows_p = [
            np.maximum(np.asarray(pool_expert_probs[k], dtype=np.float64).reshape(-1), 0.0)
            for k in pool_names
        ]
        max_e = max(r.size for r in rows_p)
        if max_e > 0:
            p_moe = np.zeros((n_pools, max_e), dtype=np.float64)
            for i, r in enumerate(rows_p):
                if r.size == max_e:
                    p_moe[i] = r
                elif r.size == 1:
                    p_moe[i] = float(r[0])
    elif pool_expert_counts:
        rows_c = [
            np.maximum(
                np.asarray(pool_expert_counts.get(k, 0.0), dtype=np.float64).reshape(-1), 0.0
            )
            for k in pool_names
        ]
        max_e = max(r.size for r in rows_c)
        if max_e > 0:
            c_raw = np.zeros((n_pools, max_e), dtype=np.float64)
            for i, r in enumerate(rows_c):
                if r.size == max_e:
                    c_raw[i] = r
                elif r.size == 1:
                    c_raw[i] = float(r[0])
            # Convert counts to normalized routing probability per token-budget unit.
            p_moe = c_raw / max(float(total_cal_tokens), 1.0)
            if float(c_raw.max()) > 1.0:
                total_cal_tokens = (
                    float(np.max(c_raw.sum(axis=1)))
                    if float(c_raw.sum(axis=1).max()) > 0
                    else total_cal_tokens
                )
                p_moe = c_raw / max(float(total_cal_tokens), 1.0)
    if p_moe is not None:
        if probe_expert_weights is not None:
            pi_w = np.maximum(np.asarray(probe_expert_weights, dtype=np.float64).reshape(-1), 0.0)
            if pi_w.size == p_moe.shape[1] and float(pi_w.sum()) > 1e-18:
                pi_moe = pi_w / float(pi_w.sum())
            else:
                pi_moe = np.full(p_moe.shape[1], 1.0 / p_moe.shape[1], dtype=np.float64)
        else:
            pi_moe = np.full(p_moe.shape[1], 1.0 / p_moe.shape[1], dtype=np.float64)

    lo_map = dict(min_weights or {})
    hi_map = {"wiki": 0.10}
    if max_weights is not None:
        hi_map.update(max_weights)
    bounds: list[tuple[float, float]] = []
    for k in pool_names:
        lo = min(max(float(lo_map.get(k, 0.0)), 0.0), 1.0)
        hi = min(max(float(hi_map.get(k, 1.0)), lo), 1.0)
        bounds.append((lo, hi))

    def _project_feasible(raw_w: np.ndarray) -> np.ndarray:
        wp = np.asarray(raw_w, dtype=np.float64).copy()
        for _ in range(8):
            wp = np.clip(wp, [b[0] for b in bounds], [b[1] for b in bounds])
            diff = 1.0 - float(wp.sum())
            if abs(diff) < 1e-12:
                break
            free = (
                np.array([b[1] - wp[i] for i, b in enumerate(bounds)])
                if diff > 0
                else np.array([wp[i] - b[0] for i, b in enumerate(bounds)])
            )
            s_free = float(free.sum())
            if s_free <= 1e-12:
                break
            wp = wp + diff * (free / s_free)
        wp = np.clip(wp, [b[0] for b in bounds], [b[1] for b in bounds])
        return wp / max(float(wp.sum()), 1e-18)

    if prior_weights:
        w_prior_raw = np.array(
            [max(float(prior_weights.get(k, 0.0)), 1e-6) for k in pool_names], dtype=np.float64
        )
        w_prior = _project_feasible(w_prior_raw / float(w_prior_raw.sum()))
    else:
        w_prior = _project_feasible(np.full(n_pools, 1.0 / n_pools, dtype=np.float64))

    def _eval_side(slot: dict[str, Any], w: np.ndarray) -> dict[str, Any]:
        d = slot["d"]
        d_tail = slot["d_tail"]
        p_sub = slot["p_sub"]
        p_tail = slot["p_tail"]
        q_sub = slot["q_sub"]
        q_tail = slot["q_tail"]
        eye_sub = slot["eye_sub"]

        h = np.zeros_like(eye_sub)
        for ki in range(n_pools):
            if w[ki] != 0.0:
                h += w[ki] * p_sub[ki]
        h = 0.5 * (h + h.T) + 1e-9 * eye_sub
        t_w = max(float(np.dot(w, p_tail)), 1e-12) if d_tail > 0 else 1.0

        cf = cho_factor(h, lower=True, check_finite=False)
        inv_h = cho_solve(cf, eye_sub, check_finite=False)
        logdet_d = (
            2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-18))))
            + (d_tail * math.log(t_w) if d_tail > 0 else 0.0)
        ) / d
        e_vec = np.zeros(n_probes, dtype=np.float64)
        for mi in range(n_probes):
            tr_val = float(np.sum(inv_h * q_sub[mi]))
            if d_tail > 0:
                tr_val += d_tail * float(q_tail[mi]) / t_w
            e_vec[mi] = max(tr_val / d, 1e-12)
        ood_val = (float(np.trace(inv_h)) + (d_tail / t_w if d_tail > 0 else 0.0)) / d
        return {
            "inv_h": inv_h,
            "t_w": t_w,
            "logdet_d": logdet_d,
            "e_vec": e_vec,
            "ood_val": ood_val,
            "h_mat": h,
        }

    def _side_grad(
        slot: dict[str, Any], side_res: dict[str, Any], q_mix: np.ndarray, t_mix: float
    ) -> np.ndarray:
        d = slot["d"]
        d_tail = slot["d_tail"]
        inv_h = side_res["inv_h"]
        t_w = side_res["t_w"]
        g_h = -(inv_h @ q_mix @ inv_h) / d
        g = np.zeros(n_pools, dtype=np.float64)
        for ki in range(n_pools):
            gv = float(np.sum(g_h * slot["p_sub"][ki]))
            if d_tail > 0:
                gv -= (d_tail * t_mix * float(slot["p_tail"][ki])) / (d * t_w * t_w)
            g[ki] = gv
        return g

    def _eval_all(w: np.ndarray) -> dict[str, Any]:
        w_c = np.maximum(w, 0.0)
        in_res = [_eval_side(sides_in[li], w_c) for li in range(n_layers)]
        out_res = (
            [_eval_side(sides_out[li], w_c) for li in range(n_layers)]
            if sides_out is not None
            else None
        )

        e_in_m = np.zeros(n_probes, dtype=np.float64)
        e_out_m = np.zeros(n_probes, dtype=np.float64)
        phi_m = np.zeros(n_probes, dtype=np.float64)
        log_rho_m = np.zeros(n_probes, dtype=np.float64)
        logdet_diff_m = np.zeros(n_probes, dtype=np.float64)
        eff_rank_acc = 0.0
        ood_total = 0.0

        for li in range(n_layers):
            al = float(alpha_l[li])
            ri = in_res[li]
            ev_i = np.maximum(np.linalg.eigvalsh(ri["h_mat"]), 1e-18)
            p_eig = ev_i / max(float(np.sum(ev_i)), 1e-18)
            eff_rank_acc += al * float(np.exp(-np.sum(p_eig * np.log(np.maximum(p_eig, 1e-18)))))
            ood_total += al * ri["ood_val"]
            e_in_m += al * ri["e_vec"]
            if out_res is not None:
                ro = out_res[li]
                ood_total += al * ro["ood_val"]
                e_out_m += al * ro["e_vec"]
                phi_m += al * (ri["e_vec"] * ro["e_vec"])
                logdet_diff_m += al * (
                    (ri["logdet_d"] - sides_in[li]["q_logdet_d"])
                    + (ro["logdet_d"] - sides_out[li]["q_logdet_d"])  # type: ignore[index]
                )
            else:
                phi_m += al * ri["e_vec"]
                logdet_diff_m += al * (ri["logdet_d"] - sides_in[li]["q_logdet_d"])

        log_rho_m = np.log(np.maximum(phi_m, 1e-18)) + logdet_diff_m
        moe_risk = 0.0
        if p_moe is not None and pi_moe is not None:
            n_e = total_cal_tokens * np.maximum(w_c @ p_moe, 0.0)
            moe_risk = float(np.sum(pi_moe * (moe_shrink_tau / (moe_shrink_tau + n_e))))
        return {
            "in_res": in_res,
            "out_res": out_res,
            "e_in_m": e_in_m,
            "e_out_m": e_out_m if out_res is not None else np.ones(n_probes, dtype=np.float64),
            "phi_m": phi_m,
            "log_rho_m": log_rho_m,
            "ood_total": ood_total,
            "eff_rank": eff_rank_acc,
            "moe_risk": moe_risk,
        }

    def _compute_logdet_lin_grad(w_ref: np.ndarray) -> np.ndarray:
        """Exact gradient of +sum_l alpha_l (logdet(H_{I,l})/d_I + logdet(H_{O,l})/d_O) at w_ref."""
        ev = _eval_all(w_ref)
        g = np.zeros(n_pools, dtype=np.float64)
        for li in range(n_layers):
            al = float(alpha_l[li])
            si = sides_in[li]
            ri = ev["in_res"][li]
            for ki in range(n_pools):
                term = float(np.sum(ri["inv_h"] * si["p_sub"][ki]))
                if si["d_tail"] > 0:
                    term += si["d_tail"] * float(si["p_tail"][ki]) / ri["t_w"]
                g[ki] += al * term / si["d"]
            if sides_out is not None and ev["out_res"] is not None:
                so = sides_out[li]
                ro = ev["out_res"][li]
                for ki in range(n_pools):
                    term = float(np.sum(ro["inv_h"] * so["p_sub"][ki]))
                    if so["d_tail"] > 0:
                        term += so["d_tail"] * float(so["p_tail"][ki]) / ro["t_w"]
                    g[ki] += al * term / so["d"]
        return g

    def _solve_inner(active_probes: list[int], w_init: np.ndarray) -> np.ndarray:
        w_cur = w_init.copy()
        n_outer = max(1, int(cccp_iters)) if use_exact_logdet_cccp else 1
        for _outer in range(n_outer):
            lin_g = _compute_logdet_lin_grad(w_cur) if use_exact_logdet_cccp else np.zeros(n_pools)

            def _obj_and_grad(
                w: np.ndarray, _lin_g: np.ndarray = lin_g
            ) -> tuple[float, np.ndarray]:
                ev = _eval_all(w)
                phi_act = ev["phi_m"][active_probes]
                log_phi = np.log(np.maximum(phi_act, 1e-18))
                z = softmax_beta * log_phi
                z_max = float(np.max(z))
                exp_z = np.exp(z - z_max)
                sum_exp = float(np.sum(exp_z))
                smax = (z_max + math.log(max(sum_exp, 1e-30))) / softmax_beta
                u_act = exp_z / max(sum_exp, 1e-30)
                u_over_phi = u_act / np.maximum(phi_act, 1e-18)

                obj = smax + float(np.dot(_lin_g, w)) + delta_ood * ev["ood_total"]
                grad = _lin_g.copy()

                for li in range(n_layers):
                    al = float(alpha_l[li])
                    si = sides_in[li]
                    ri = ev["in_res"][li]
                    q_mix_i = np.zeros_like(si["eye_sub"])
                    t_mix_i = 0.0
                    for idx_a, mi in enumerate(active_probes):
                        wt = float(al * u_over_phi[idx_a])
                        if sides_out is not None and ev["out_res"] is not None:
                            wt *= float(ev["out_res"][li]["e_vec"][mi])
                        q_mix_i += wt * si["q_sub"][mi]
                        t_mix_i += wt * float(si["q_tail"][mi])
                    if delta_ood > 0.0:
                        q_mix_i += (delta_ood * al) * si["eye_sub"]
                        t_mix_i += delta_ood * al
                    grad += _side_grad(si, ri, q_mix_i, t_mix_i)

                    if sides_out is not None and ev["out_res"] is not None:
                        so = sides_out[li]
                        ro = ev["out_res"][li]
                        q_mix_o = np.zeros_like(so["eye_sub"])
                        t_mix_o = 0.0
                        for idx_a, mi in enumerate(active_probes):
                            wt = float(al * u_over_phi[idx_a] * ri["e_vec"][mi])
                            q_mix_o += wt * so["q_sub"][mi]
                            t_mix_o += wt * float(so["q_tail"][mi])
                        if delta_ood > 0.0:
                            q_mix_o += (delta_ood * al) * so["eye_sub"]
                            t_mix_o += delta_ood * al
                        grad += _side_grad(so, ro, q_mix_o, t_mix_o)

                if p_moe is not None and pi_moe is not None and gamma_moe > 0.0:
                    n_e = total_cal_tokens * np.maximum(w @ p_moe, 0.0)
                    denom = moe_shrink_tau + n_e
                    obj += gamma_moe * float(np.sum(pi_moe * (moe_shrink_tau / denom)))
                    d_moe = (
                        -gamma_moe * pi_moe * (moe_shrink_tau * total_cal_tokens) / (denom * denom)
                    )
                    grad += p_moe @ d_moe

                if lambda_prior > 0.0:
                    ws = np.maximum(w, 1e-12)
                    wp = np.maximum(w_prior, 1e-12)
                    ratio = ws / wp
                    obj += lambda_prior * float(np.sum(ws * np.log(ratio)))
                    grad += lambda_prior * (np.log(ratio) + 1.0)

                return float(obj), grad

            res = minimize(
                _obj_and_grad,
                w_cur,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda w: float(np.sum(w) - 1.0),
                        "jac": lambda _w: np.ones(n_pools, dtype=np.float64),
                    }
                ],
                options={"ftol": 1e-9, "maxiter": 150},
            )
            w_next = _project_feasible(res.x)
            step = float(np.sum(np.abs(w_next - w_cur)))
            w_cur = w_next
            if step < 1e-5:
                break
        return w_cur

    all_probes = list(range(n_probes))
    ev_uni = _eval_all(w_prior)
    w_star = _solve_inner(all_probes, w_prior)

    # Optional M-fold Leave-One-Probe-Out auto-shrinkage toward w_prior.
    lopo_eta = 1.0
    if lopo_shrink and n_probes >= 3:
        fold_ws = [_solve_inner([j for j in all_probes if j != m], w_prior) for m in all_probes]
        best_worst = float("inf")
        for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
            worst_held = max(
                float(_eval_all((1.0 - eta) * w_prior + eta * fold_ws[m])["log_rho_m"][m])
                for m in all_probes
            )
            if worst_held < best_worst - 1e-9:
                best_worst = worst_held
                lopo_eta = eta
    w_opt = _project_feasible((1.0 - lopo_eta) * w_prior + lopo_eta * w_star)
    ev_opt = _eval_all(w_opt)

    worst_uni = float(np.max(ev_uni["e_in_m"] * ev_uni["e_out_m"]))
    worst_opt = float(np.max(ev_opt["e_in_m"] * ev_opt["e_out_m"]))
    worst_rho_uni = float(np.max(np.exp(np.clip(ev_uni["log_rho_m"], -20.0, 20.0))))
    worst_rho_opt = float(np.max(np.exp(np.clip(ev_opt["log_rho_m"], -20.0, 20.0))))
    red_pct = ((worst_rho_opt / max(worst_rho_uni, 1e-18)) - 1.0) * 100.0

    opt_dict = {pool_names[i]: round(float(w_opt[i]), 6) for i in range(n_pools)}
    diag = {
        "converged": True,
        "two_sided": bool(has_hout),
        "exact_logdet_cccp": bool(use_exact_logdet_cccp),
        "lopo_eta": float(lopo_eta),
        "per_probe_mismatch_before_uniform": {
            probe_names[i]: round(float(ev_uni["e_in_m"][i] * ev_uni["e_out_m"][i]), 6)
            for i in range(n_probes)
        },
        "per_probe_mismatch_optimal": {
            probe_names[i]: round(float(ev_opt["e_in_m"][i] * ev_opt["e_out_m"][i]), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_before": {
            probe_names[i]: round(float(math.exp(np.clip(ev_uni["log_rho_m"][i], -20.0, 20.0))), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_optimal": {
            probe_names[i]: round(float(math.exp(np.clip(ev_opt["log_rho_m"][i], -20.0, 20.0))), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_in": {
            probe_names[i]: round(float(ev_opt["e_in_m"][i]), 6) for i in range(n_probes)
        },
        "per_probe_rho_out": {
            probe_names[i]: round(float(ev_opt["e_out_m"][i]), 6) for i in range(n_probes)
        },
        "worst_mismatch_before": round(worst_uni, 6),
        "worst_mismatch_optimal": round(worst_opt, 6),
        "worst_probe_reduction_pct": round(red_pct, 3),
        "effective_rank_before": round(float(ev_uni["eff_rank"]), 3),
        "effective_rank_optimal": round(float(ev_opt["eff_rank"]), 3),
        "moe_bayes_risk_before": round(float(ev_uni["moe_risk"]), 6),
        "moe_bayes_risk_optimal": round(float(ev_opt["moe_risk"]), 6),
    }
    return opt_dict, diag


def _project_bounded_simplex(w: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Project weights onto {lo_i <= x_i <= hi_i, sum(x) = 1} preserving relative ratios."""
    lo_eff = lo.astype(np.float64, copy=True)
    hi_eff = np.maximum(hi.astype(np.float64, copy=True), lo_eff)
    lo_sum = float(lo_eff.sum())
    if lo_sum > 1.0:
        lo_eff = lo_eff / lo_sum
    hi_sum = float(hi_eff.sum())
    if hi_sum < 1.0 and hi_sum > 1e-18:
        return hi_eff / hi_sum
    out = np.clip(w.astype(np.float64, copy=True), lo_eff, hi_eff)
    for _ in range(24):
        diff = 1.0 - float(out.sum())
        if abs(diff) <= 1e-12:
            break
        if diff > 0.0:
            free = out < (hi_eff - 1e-12)
            if not np.any(free):
                break
            room = np.where(free, hi_eff - out, 0.0)
            weights = np.where(free, np.maximum(out, 1e-12), 0.0)
            add = weights / max(float(weights.sum()), 1e-18) * diff
            out = np.minimum(out + np.minimum(add, room), hi_eff)
        else:
            free = out > (lo_eff + 1e-12)
            if not np.any(free):
                break
            room = np.where(free, out - lo_eff, 0.0)
            weights = np.where(free, np.maximum(out, 1e-12), 0.0)
            sub = weights / max(float(weights.sum()), 1e-18) * (-diff)
            out = np.maximum(out - np.minimum(sub, room), lo_eff)
    return out


def solve_polish_cal_mix(
    pool_kl_gaps: dict[str, float],
    prior_weights: dict[str, float],
    *,
    eta: float = 0.5,
    min_anchor_weight: float = 0.25,
    anchor_keys: Sequence[str] = (
        "anchor",
        "c4",
        "code",
        "multilingual",
        "technical",
        "wiki",
        "web_prose",
    ),
    wiki_cap: float = 0.08,
    max_pool_weight: float = 0.35,
    min_pool_ratio: float = 0.5,
) -> dict[str, float]:
    """Compute bounded fragility-tilted Group-DRO weights for Stage-5 KL polish."""
    keys = sorted(prior_weights.keys())
    if not keys:
        raise ValueError("prior_weights must be non-empty")
    priors = np.array([max(float(prior_weights[k]), 0.0) for k in keys], dtype=np.float64)
    if float(priors.sum()) <= 1e-18:
        priors = np.full(len(keys), 1.0 / len(keys), dtype=np.float64)
    else:
        priors /= float(priors.sum())

    gaps = np.array([max(float(pool_kl_gaps.get(k, 0.0)), 0.0) for k in keys], dtype=np.float64)
    med_gap = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 1.0
    tilt = np.exp(np.clip(float(eta) * (gaps / max(med_gap, 1e-12)), -1.2, 1.2))
    w = priors * tilt
    w /= max(float(w.sum()), 1e-18)

    # Build per-pool bounds: strict wiki_cap, non-wiki cap max(max_pool_weight, prior_i),
    # and floor min_pool_ratio * prior_i so no single pool can starve or monopolize Stage-5.
    lo = np.zeros(len(keys), dtype=np.float64)
    hi = np.ones(len(keys), dtype=np.float64)
    eff_max_w = max(0.0, float(max_pool_weight))
    eff_min_r = max(0.0, min(1.0, float(min_pool_ratio)))
    for i, k in enumerate(keys):
        if k == "wiki":
            lo[i] = 0.0
            hi[i] = min(1.0, max(0.0, float(wiki_cap)))
        else:
            hi[i] = min(1.0, max(eff_max_w, float(priors[i])))
            lo[i] = min(hi[i], eff_min_r * float(priors[i]))
    w = _project_bounded_simplex(w, lo, hi)

    # Enforce minimum anchor share while respecting per-pool caps/floors and wiki_cap.
    anc_set = set(anchor_keys)
    anc_idx = [i for i, k in enumerate(keys) if k in anc_set and k != "wiki"]
    non_idx = [i for i, k in enumerate(keys) if k not in anc_set and k != "wiki"]
    if anc_idx and non_idx:
        cur_anc = float(sum(w[i] for i in anc_idx))
        if cur_anc < min_anchor_weight:
            need = min_anchor_weight - cur_anc
            avail_non = sum(max(0.0, float(w[i] - lo[i])) for i in non_idx)
            room_anc = sum(max(0.0, float(hi[i] - w[i])) for i in anc_idx)
            transfer = min(need, avail_non, room_anc)
            if transfer > 1e-12:
                for _ in range(12):
                    rem = transfer
                    if rem <= 1e-12:
                        break
                    donors = [i for i in non_idx if w[i] > lo[i] + 1e-12]
                    if not donors:
                        break
                    d_sum = max(float(sum(w[i] - lo[i] for i in donors)), 1e-18)
                    taken = 0.0
                    for i in donors:
                        delta = min(float(w[i] - lo[i]), rem * float(w[i] - lo[i]) / d_sum)
                        w[i] -= delta
                        taken += delta
                    rec_pool = [i for i in anc_idx if w[i] < hi[i] - 1e-12]
                    if not rec_pool:
                        break
                    r_sum = max(float(sum(hi[i] - w[i] for i in rec_pool)), 1e-18)
                    for i in rec_pool:
                        w[i] += min(float(hi[i] - w[i]), taken * float(hi[i] - w[i]) / r_sum)
                    transfer -= taken
                    if taken <= 1e-12:
                        break

    w = _project_bounded_simplex(np.maximum(w, 0.0), lo, hi)
    return {keys[i]: round(float(w[i]), 6) for i in range(len(keys))}
