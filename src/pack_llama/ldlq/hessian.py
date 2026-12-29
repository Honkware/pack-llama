"""Stage 3: Packed FP32 Hessian capture, EAQuant cold-expert supplement, shrinkage, and CoreQ.

Tier 1 module: imports only `specs` and stdlib/numpy/torch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from ..core.specs import ArchTrait
from ..core.sym_ops import pack_upper_tri, unpack_upper_tri

_EB_SHARED_ALLOWED_ROLES = frozenset(
    {
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "w1",
        "w3",
        "gate",
        "up",
    }
)

_KV_ROLE_TOKENS = ("k_proj", "v_proj", "kv_a", "kv_b", "k_a", "k_b", "k_norm", "v_norm")
_MASKABLE_ROLE_TOKENS = (
    "q_proj",
    "q_a",
    "q_b",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up",
    "mlp",
    "fc1",
    "fc2",
    "ffn",
    "w1",
    "w2",
    "w3",
)


def _adaptive_neff_quadratic_weights(
    router_w: torch.Tensor, min_neff_frac: float = 0.5
) -> torch.Tensor:
    """Compute winsorized p_{t,e}^2 weights preserving Kish n_eff >= min_neff_frac * n_e."""
    n = router_w.numel()
    orig_dev = router_w.device
    if n == 0:
        return torch.empty(0, dtype=torch.float64, device=orig_dev)
    # Run the tiny 1D binary search on CPU to avoid 48 GPU-CPU syncs per expert.
    p = router_w.detach().to(device="cpu", dtype=torch.float64).clamp(min=0.0)
    w = p * p
    w_sum = float(w.sum().item())
    if w_sum <= 1e-18:
        return torch.ones(n, dtype=torch.float64, device=orig_dev)
    w_sq_sum = float((w * w).sum().item())
    neff = (w_sum * w_sum) / max(w_sq_sum, 1e-30)
    target = min_neff_frac * float(n)
    if neff >= target:
        return w.to(device=orig_dev)

    # Binary search winsorization cap c so Kish n_eff(clamp(w, max=c)) >= target.
    lo = float(w.min().item())
    hi = float(w.max().item())
    if hi <= lo + 1e-18:
        return torch.ones(n, dtype=torch.float64, device=orig_dev)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        wc = w.clamp(max=mid)
        s1 = float(wc.sum().item())
        s2 = float((wc * wc).sum().item())
        neff_mid = (s1 * s1) / max(s2, 1e-30)
        if neff_mid >= target:
            lo = mid
        else:
            hi = mid
    return w.clamp(max=lo).to(device=orig_dev)


def _unpack_router_output(
    router_out: Any,
    n_tok: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(router_out, tuple) and len(router_out) == 2:
        topk_ids, router_w = router_out
        topk_ids = topk_ids.detach().to(device=device, dtype=torch.long).reshape(n_tok, -1)
        router_w = router_w.detach().to(device=device, dtype=torch.float64).reshape(n_tok, -1)
        return topk_ids, router_w
    topk_ids = router_out.detach().to(device=device, dtype=torch.long).reshape(n_tok, -1)
    router_w = torch.ones_like(topk_ids, dtype=torch.float64)
    return topk_ids, router_w


def _apply_rmsnorm(
    x: torch.Tensor,
    rms_gamma: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply RMSNorm to the last dimension with optional per-channel gamma."""
    rms = torch.sqrt(x.square().mean(dim=-1, keepdim=True) + float(eps))
    out = x / rms
    if rms_gamma is not None:
        g = rms_gamma.detach().to(device=x.device, dtype=x.dtype).reshape(1, -1)
        out = out * g
    return out


def generate_feed_boundary_vectors(
    router_weight: torch.Tensor,
    rms_gamma: torch.Tensor | None,
    expert_idx: int,
    *,
    top_k: int = 8,
    n_needed: int = 64,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Generate router-verified RMSNorm boundary-normal vectors for a cold MoE expert.

    Constructs candidate directions ``v_ij = RMSNorm(w_i - w_j; g)`` (plus inverse-gamma
    and locally perturbed directions when ``E - 1 < n_needed`` or when ``g`` skews raw
    differences) and retains only vectors for which ``expert_idx in TopK(v @ W.T)``.
    """
    if router_weight.ndim != 2:
        raise ValueError(
            f"Expected 2D router_weight [E, D], got shape {tuple(router_weight.shape)}"
        )
    num_experts, d_model = int(router_weight.shape[0]), int(router_weight.shape[1])
    if num_experts <= 0 or d_model <= 0:
        raise ValueError(f"router_weight must be non-empty, got shape {tuple(router_weight.shape)}")
    if not (0 <= int(expert_idx) < num_experts):
        raise ValueError(f"expert_idx {expert_idx} out of range [0, {num_experts})")
    need = int(n_needed)
    if need < 0:
        raise ValueError(f"n_needed must be non-negative, got {n_needed}")

    out_dtype = router_weight.dtype if router_weight.is_floating_point() else torch.float32
    device = router_weight.device
    if need == 0:
        return torch.empty((0, d_model), dtype=out_dtype, device=device)

    work_dtype = torch.float32 if device.type == "cuda" else torch.float64
    w = router_weight.detach().to(device=device, dtype=work_dtype)
    gamma: torch.Tensor | None = None
    if rms_gamma is not None:
        gamma = rms_gamma.detach().to(device=device, dtype=work_dtype).reshape(-1)
        if gamma.numel() != d_model:
            raise ValueError(f"rms_gamma length {gamma.numel()} != router hidden dim {d_model}")
        g_safe = torch.where(gamma.abs() > 1e-6, gamma, torch.ones_like(gamma))
    else:
        g_safe = None

    k_eff = min(max(1, int(top_k)), num_experts)
    target = int(expert_idx)
    w_i = w[target]

    def _filter_verified(cands: torch.Tensor) -> torch.Tensor:
        if cands.shape[0] == 0:
            return cands
        logits = cands @ w.T
        topk_ids = torch.topk(logits, k=k_eff, dim=-1).indices
        ok = (topk_ids == target).any(dim=-1)
        return cands[ok]

    collected: list[torch.Tensor] = []
    n_got = 0

    def _append(valid: torch.Tensor) -> None:
        nonlocal n_got
        if valid.shape[0] == 0 or n_got >= need:
            return
        take = valid[: need - n_got]
        collected.append(take)
        n_got += int(take.shape[0])

    # Stage 1: Exact pairwise boundary-normal vectors v_ij = RMSNorm(w_i - w_j; g).
    other_idx = [j for j in range(num_experts) if j != target]
    if other_idx:
        w_others = w[other_idx]
        # Prioritize nearest competing experts (highest cosine similarity with w_i).
        wi_norm = torch.linalg.vector_norm(w_i).clamp(min=1e-12)
        wo_norms = torch.linalg.vector_norm(w_others, dim=-1).clamp(min=1e-12)
        cos_sim = (w_others @ w_i) / (wo_norms * wi_norm)
        order = torch.argsort(cos_sim, descending=True)
        w_others = w_others[order]

        diffs = w_i.unsqueeze(0) - w_others
        v_raw = _apply_rmsnorm(diffs, gamma, eps=eps)
        _append(_filter_verified(v_raw))

        # Stage 2: Inverse-gamma pre-compensated boundary normals so RMSNorm(u; g) hits w_i - w_j.
        if n_got < need and g_safe is not None:
            v_inv = _apply_rmsnorm(diffs / g_safe.unsqueeze(0), gamma, eps=eps)
            _append(_filter_verified(v_inv))

        # Stage 3: Weighted boundary/interior sweeps RMSNorm(w_i - t * w_j; g).
        for t in (0.5, 0.25, 0.0, -0.25):
            if n_got >= need:
                break
            blends = w_i.unsqueeze(0) - float(t) * w_others
            if g_safe is not None:
                v_blend = _apply_rmsnorm(blends, gamma, eps=eps)
                _append(_filter_verified(v_blend))
                if n_got < need:
                    v_blend_inv = _apply_rmsnorm(blends / g_safe.unsqueeze(0), gamma, eps=eps)
                    _append(_filter_verified(v_blend_inv))
            else:
                v_blend = _apply_rmsnorm(blends, None, eps=eps)
                _append(_filter_verified(v_blend))

    # Direct prototype vector fallback (also serves num_experts == 1).
    if n_got < need:
        proto_raw = w_i.unsqueeze(0)
        _append(_filter_verified(_apply_rmsnorm(proto_raw, gamma, eps=eps)))
        if n_got < need and g_safe is not None:
            _append(
                _filter_verified(_apply_rmsnorm(proto_raw / g_safe.unsqueeze(0), gamma, eps=eps))
            )

    # Stage 4: Deterministic diverse perturbations around verified anchors (or pre-compensated w_i)
    # to restore full subspace rank when E - 1 < n_needed.
    if n_got < need:
        gen = torch.Generator(device="cpu").manual_seed(1337 + target)
        anchor_base = (w_i / g_safe) if g_safe is not None else w_i
        base_rms = float(torch.sqrt(anchor_base.square().mean() + eps).item())
        if base_rms <= 1e-12:
            anchor_base = torch.ones((d_model,), dtype=work_dtype, device=device)
            base_rms = 1.0
        for scale in (0.35, 0.20, 0.60, 0.10, 1.0, 0.03):
            if n_got >= need:
                break
            batch = max(64, (need - n_got) * 4)
            noise = torch.randn((batch, d_model), generator=gen, dtype=work_dtype).to(device)
            if other_idx and scale >= 0.20:
                base_pick = torch.cat(collected, dim=0) if collected else anchor_base.unsqueeze(0)
                idx = torch.arange(batch, device=device) % int(base_pick.shape[0])
                seeds = base_pick[idx]
                if g_safe is not None:
                    seeds = seeds / g_safe.unsqueeze(0)
                seed_rms = torch.sqrt(seeds.square().mean(dim=-1, keepdim=True) + eps)
                raw = seeds + (float(scale) * seed_rms) * noise
            else:
                raw = anchor_base.unsqueeze(0) + (float(scale) * base_rms) * noise
            cands = _apply_rmsnorm(raw, gamma, eps=eps)
            _append(_filter_verified(cands))

    # Last-resort exact pre-compensated prototype copies only if noise sampling somehow found none.
    if n_got == 0:
        proto = _apply_rmsnorm(
            ((w_i / g_safe) if g_safe is not None else w_i).unsqueeze(0),
            gamma,
            eps=eps,
        )
        return proto.to(out_dtype)

    return torch.cat(collected, dim=0).to(out_dtype)


def accumulate_moe_hessians_with_cold_supplement(
    router_fn: Callable[[torch.Tensor], Any],
    X_base: torch.Tensor,
    X_supp: torch.Tensor | None,
    num_experts: int,
    tau_min: int = 128,
    *,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    router_weight: torch.Tensor | None = None,
    rms_gamma: torch.Tensor | None = None,
    feed_top_k: int = 8,
) -> dict[str, Any]:
    """Synergy X4 EAQuant decoupled cold-expert supplemental Hessian pass.

    Pass 1 accumulates base Hessians using n_eff-gated hybrid routing weights:
    unweighted for n_e < 2 * d_in, and winsorized p_{t,e}^2 (Kish n_eff >= 0.5 * n_e)
    for n_e >= 2 * d_in.

    Pass 2 routes `X_supp` and streams tokens STRICTLY into cold experts with
    `base_counts[e] < tau_min` without modifying any hot expert's Hessian.

    Pass 3 (FEED, when ``feed_cold_experts=True`` and ``router_weight`` is given)
    supplements any expert with ``base_counts[e] + supp_counts[e] < cold_tau`` using
    router-verified RMSNorm boundary-normal vectors from
    :func:`generate_feed_boundary_vectors`.

    Returns:
        Dict with keys `hessians` (list of [d_in, d_in] FP32 tensors), `h_shared`
        ([d_in, d_in] FP32 pooled layer Hessian), `n_eff` (list of float),
        `base_counts`, `supp_counts`, `feed_counts`, `total_counts`, and `cold_experts`.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    xb = X_base.detach().reshape(-1, X_base.shape[-1])
    t_base, d_in = xb.shape
    device = xb.device
    xb64 = xb.to(torch.float64)

    h_sum = [
        torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)
    ]
    w_sum = [0.0] * num_experts
    w_sq_sum = [0.0] * num_experts
    base_counts = [0] * num_experts
    supp_counts = [0] * num_experts
    feed_counts = [0] * num_experts

    h_shared = (xb64.T @ xb64) / max(1, t_base)

    # Pass 1: primary base calibration pack.
    if t_base > 0:
        topk_ids, router_w = _unpack_router_output(router_fn(xb), t_base, device)
        for e in range(num_experts):
            mask = topk_ids == e
            if not bool(mask.any()):
                continue
            tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
            n_e = int(tok_idx.numel())
            base_counts[e] = n_e
            xe = xb64[tok_idx]
            if n_e >= 2 * d_in:
                we = _adaptive_neff_quadratic_weights(
                    router_w[tok_idx, slot_idx], min_neff_frac=0.5
                )
            else:
                we = torch.ones(n_e, dtype=torch.float64, device=device)
            xw = xe * torch.sqrt(we).unsqueeze(-1)
            h_sum[e] = h_sum[e] + (xw.T @ xw)
            w_sum[e] += float(we.sum().item())
            w_sq_sum[e] += float((we * we).sum().item())

    cold_experts = [e for e in range(num_experts) if base_counts[e] < tau_min]

    # Pass 2: decoupled supplemental static tokens strictly for cold experts.
    if cold_experts and X_supp is not None and X_supp.numel() > 0:
        xs = X_supp.detach().reshape(-1, d_in).to(device=device)
        t_supp = xs.shape[0]
        xs64 = xs.to(torch.float64)
        supp_ids, _ = _unpack_router_output(router_fn(xs), t_supp, device)
        for e in cold_experts:
            need = tau_min - base_counts[e]
            if need <= 0:
                continue
            mask = supp_ids == e
            if not bool(mask.any()):
                continue
            tok_idx, _ = torch.nonzero(mask, as_tuple=True)
            if tok_idx.numel() > need:
                tok_idx = tok_idx[:need]
            n_add = int(tok_idx.numel())
            supp_counts[e] = n_add
            xe = xs64[tok_idx]
            h_sum[e] = h_sum[e] + (xe.T @ xe)
            w_sum[e] += float(n_add)
            w_sq_sum[e] += float(n_add)

    # Pass 3: FEED router-verified boundary-normal vectors strictly for cold experts (< cold_tau).
    if feed_cold_experts and router_weight is not None and cold_tau > 0:
        for e in range(num_experts):
            cur_cnt = base_counts[e] + supp_counts[e]
            if cur_cnt >= int(cold_tau):
                continue
            n_need = int(cold_tau) - cur_cnt
            v_e = generate_feed_boundary_vectors(
                router_weight,
                rms_gamma,
                e,
                top_k=feed_top_k,
                n_needed=n_need,
            )
            if v_e.numel() == 0:
                continue
            ve64 = v_e.detach().to(device=device, dtype=torch.float64).reshape(-1, d_in)
            n_feed = int(ve64.shape[0])
            feed_counts[e] = n_feed
            h_sum[e] = h_sum[e] + (ve64.T @ ve64)
            w_sum[e] += float(n_feed)
            w_sq_sum[e] += float(n_feed)

    hessians: list[torch.Tensor] = []
    n_eff: list[float] = []
    total_counts: list[int] = []
    for e in range(num_experts):
        total_counts.append(base_counts[e] + supp_counts[e] + feed_counts[e])
        if w_sum[e] > 1e-18:
            he = h_sum[e] / w_sum[e]
            he = 0.5 * (he + he.T)
            hessians.append(he.to(torch.float32))
            n_eff.append((w_sum[e] * w_sum[e]) / max(w_sq_sum[e], 1e-30))
        else:
            hessians.append(torch.zeros((d_in, d_in), dtype=torch.float32, device=device))
            n_eff.append(0.0)

    h_shared_sym = 0.5 * (h_shared + h_shared.T)
    return {
        "hessians": hessians,
        "h_shared": h_shared_sym.to(torch.float32),
        "n_eff": n_eff,
        "base_counts": base_counts,
        "supp_counts": supp_counts,
        "feed_counts": feed_counts,
        "total_counts": total_counts,
        "cold_experts": cold_experts,
    }


def shrink_eb_shared(
    H_expert: torch.Tensor,
    H_shared: torch.Tensor,
    n_eff: float,
    tau: float = 128.0,
    role: str = "gate_proj",
) -> torch.Tensor:
    """Empirical-Bayes shrinkage of an MoE expert Hessian toward layer-pooled H_shared.

    STRICTLY restricted to MoE gate_proj / up_proj (shared input hidden basis).
    Raises ValueError for down_proj or any non-gate/up role, where expert intermediate
    neuron bases are independent and shrink_lw_qis must be used instead.
    """
    role_norm = role.strip().lower()
    if "down" in role_norm or role_norm == "w2" or role_norm not in _EB_SHARED_ALLOWED_ROLES:
        raise ValueError(
            f"EB_Shared is strictly restricted to MoE gate_proj/up_proj (got role={role!r}); "
            "use shrink_lw_qis for down_proj."
        )
    if (
        H_expert.shape != H_shared.shape
        or H_expert.ndim != 2
        or H_expert.shape[0] != H_expert.shape[1]
    ):
        raise ValueError(
            f"H_expert {tuple(H_expert.shape)} and H_shared {tuple(H_shared.shape)} must be matching square matrices"
        )

    n_val = max(0.0, float(n_eff))
    tau_val = max(1e-12, float(tau))
    lam = n_val / (n_val + tau_val)

    he64 = H_expert.detach().to(torch.float64)
    hs64 = H_shared.detach().to(device=he64.device, dtype=torch.float64)
    he64 = 0.5 * (he64 + he64.T)
    hs64 = 0.5 * (hs64 + hs64.T)

    h_eb = lam * he64 + (1.0 - lam) * hs64
    h_eb = 0.5 * (h_eb + h_eb.T)
    return h_eb.to(H_expert.dtype)


def shrink_lw_qis(
    H: torch.Tensor,
    n_eff: float,
    rank_guard: float = 1e-5,
) -> torch.Tensor:
    """FP64 symmetrized Ledoit-Wolf QIS with 1e-5 * lam_max rank guard + Kish-OAS fallback.

    Uses Ledoit-Wolf Quadratic-Inverse Shrinkage (QIS) for n_eff >= 20 and Kish-OAS
    fallback for n_eff < 20. Guarantees 0% FP32 Cholesky failure via the spectral
    rank_guard * lam_max eigenvalue floor.
    """
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {tuple(H.shape)}")
    p = H.shape[0]
    device = H.device
    out_dtype = H.dtype if H.is_floating_point() else torch.float32
    if p == 0:
        return torch.empty((0, 0), dtype=out_dtype, device=device)

    h64 = H.detach().to(torch.float64)
    h64 = 0.5 * (h64 + h64.T)
    eigvals, eigvecs = torch.linalg.eigh(h64)
    lam = eigvals.clamp(min=0.0)
    lam_max = float(lam[-1].item())
    if lam_max <= 1e-15:
        eye = torch.eye(p, dtype=torch.float64, device=device) * max(float(rank_guard), 1e-12)
        return eye.to(out_dtype)

    n = max(1.0, float(n_eff))
    rg = max(float(rank_guard), 1e-7)

    if n < 20.0:
        # Kish-OAS linear shrinkage fallback for low effective sample size.
        tr = float(lam.sum().item())
        mu = tr / float(p)
        tr_h2 = float((lam * lam).sum().item())
        num = (1.0 - 2.0 / p) * tr_h2 + tr * tr
        den = (n + 1.0 - 2.0 / p) * max(tr_h2 - (tr * tr) / p, 1e-18)
        rho = max(0.0, min(1.0, num / den))
        delta = (1.0 - rho) * lam + rho * mu
    else:
        # Ledoit-Wolf (2022) Quadratic-Inverse Shrinkage (QIS) in FP64.
        c = float(p) / n
        h_bw = (min(c * c, 1.0 / (c * c)) ** 0.35) / (float(p) ** 0.35)
        h_bw = max(1e-3, min(1.0, h_bw))

        def _chunked_qis_theta(
            inv_l_vec: torch.Tensor, bw: float, chunk: int = 512
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m = inv_l_vec.numel()
            lj = inv_l_vec.unsqueeze(0)
            h2 = (bw * lj) * (bw * lj)
            theta_out = torch.empty((m,), dtype=inv_l_vec.dtype, device=inv_l_vec.device)
            htheta_out = torch.empty((m,), dtype=inv_l_vec.dtype, device=inv_l_vec.device)
            for s in range(0, m, chunk):
                e = min(s + chunk, m)
                li = inv_l_vec[s:e].unsqueeze(1)
                diff = lj - li
                denom = diff * diff + h2
                theta_out[s:e] = (lj * diff / denom).mean(dim=1)
                htheta_out[s:e] = (bw * lj * lj / denom).mean(dim=1)
            return theta_out, htheta_out

        if c < 1.0:
            lam_pos = lam.clamp(min=rg * lam_max)
            inv_l = 1.0 / lam_pos
            theta, htheta = _chunked_qis_theta(inv_l, h_bw)
            a_theta2 = theta * theta + htheta * htheta
            inv_delta = (
                ((1.0 - c) ** 2) * inv_l
                + 2.0 * c * (1.0 - c) * inv_l * theta
                + (c * c) * inv_l * a_theta2
            )
            delta = 1.0 / inv_delta.clamp(min=1e-18)
        else:
            k = min(p, max(1, int(math.floor(n))))
            lam_pos = lam[p - k :].clamp(min=rg * lam_max)
            inv_l = 1.0 / lam_pos
            theta, htheta = _chunked_qis_theta(inv_l, h_bw)
            a_theta2 = theta * theta + htheta * htheta
            delta_pos = 1.0 / (inv_l * a_theta2).clamp(min=1e-18)
            if p > k:
                delta_0_val = 1.0 / max((c - 1.0) * float(inv_l.mean().item()), 1e-18)
                delta_0_val = min(delta_0_val, float(delta_pos[0].item()))
                delta_null = torch.full((p - k,), delta_0_val, dtype=torch.float64, device=device)
                delta = torch.cat([delta_null, delta_pos], dim=0)
            else:
                delta = delta_pos

        # Trace-preserving rescaling (Ledoit-Wolf QIS Eq. 4.8).
        delta_sum = float(delta.sum().item())
        lam_sum = float(lam.sum().item())
        if delta_sum > 1e-18:
            delta = delta * (lam_sum / delta_sum)

    # Critical FP32 Cholesky rank guard: lam_min >= rank_guard * lam_max.
    d_max = float(delta.max().item())
    lam_floor = max(rg * d_max, 1e-12)
    delta = delta.clamp(min=lam_floor)

    h_qis = (eigvecs * delta.unsqueeze(0)) @ eigvecs.T
    h_qis = 0.5 * (h_qis + h_qis.T)
    return h_qis.to(out_dtype)


def apply_gdn_diag_damping(H: torch.Tensor, sigma_reg: float = 0.025) -> torch.Tensor:
    """Apply multiplicative diagonal damping diag(H) *= (1 + sigma_reg) for GDN out_proj."""
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError(f"Expected square 2D Hessian, got shape {tuple(H.shape)}")
    out = 0.5 * (H.detach() + H.detach().T)
    out = out.clone()
    out.diagonal().mul_(1.0 + float(sigma_reg))
    return out


def pr_targeted_shrink_hout(
    H: torch.Tensor,
    *,
    pr_target: float = 0.05,
    rho_max: float = 0.95,
    in_place: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | float, torch.Tensor | float, torch.Tensor | float]:
    """Closed-form trace-preserving convex shrinkage ``(1 - rho) I + rho (H / mean_diag)`` targeting ``PR/M >= pr_target``.

    Supports both 2D ``(M, M)`` and batched 3D ``(B, M, M)`` symmetric PSD matrices.
    Returns ``(A_rho, rho, pr_frac_before, pr_frac_after)``.
    """
    if H.ndim not in (2, 3) or H.shape[-1] != H.shape[-2]:
        raise ValueError(f"Expected (M, M) or (B, M, M) Hessian, got shape {tuple(H.shape)}")
    m_dim = int(H.shape[-1])
    if m_dim == 0:
        return H, 0.0, 1.0, 1.0
    out = H if in_place else H.clone()
    if out.dtype not in (torch.float32, torch.float64):
        out = out.to(torch.float32)

    rm = max(0.0, min(1.0, float(rho_max)))
    tau = float(pr_target)
    if H.ndim == 2:
        mean_d = out.diagonal().to(torch.float64).mean().clamp_min(1e-30)
        out.div_(mean_d.to(out.dtype))
        frob_sq = (
            float(out.to(torch.float64).square().sum().item())
            if m_dim <= 2048
            else float((out * out).sum(dtype=torch.float64).item())
        )
        v_var = max(0.0, frob_sq / float(m_dim) - 1.0)
        pr_before = 1.0 / (1.0 + v_var)
        if tau >= 1.0:
            rho = 0.0
        elif tau <= 0.0 or v_var <= 0.0:
            rho = rm
        else:
            rho = min(rm, math.sqrt(max(0.0, (1.0 / tau) - 1.0) / v_var))
        out.mul_(rho)
        out.diagonal().add_(1.0 - rho)
        pr_after = 1.0 / (1.0 + (rho * rho) * v_var)
        return out, float(rho), float(pr_before), float(pr_after)

    diag = out.diagonal(dim1=-2, dim2=-1)
    mean_d = diag.to(torch.float64).mean(dim=-1).clamp_min(1e-30)
    out.div_(mean_d.to(out.dtype).view(-1, 1, 1))
    frob_sq_t = (out * out).sum(dim=(-2, -1), dtype=torch.float64)
    v_var_t = (frob_sq_t / float(m_dim) - 1.0).clamp_min(0.0)
    pr_before_t = 1.0 / (1.0 + v_var_t)
    if tau >= 1.0:
        rho_t = torch.zeros_like(v_var_t)
    elif tau <= 0.0:
        rho_t = torch.full_like(v_var_t, rm)
    else:
        num = max(0.0, (1.0 / tau) - 1.0)
        raw_rho = torch.where(
            v_var_t > 0.0,
            torch.sqrt(num / v_var_t.clamp_min(1e-30)),
            torch.full_like(v_var_t, rm),
        )
        rho_t = raw_rho.clamp(max=rm)
    out.mul_(rho_t.to(out.dtype).view(-1, 1, 1))
    diag.add_((1.0 - rho_t).to(out.dtype).unsqueeze(-1))
    pr_after_t = 1.0 / (1.0 + rho_t.square() * v_var_t)
    return out, rho_t, pr_before_t, pr_after_t


def cap_hout_diag(diag: torch.Tensor, *, max_ratio: float = 16.0) -> torch.Tensor:
    """Cap upper tail of positive ``hout_diag`` at ``max_ratio * median`` preserving scale."""
    cap_r = float(max_ratio)
    if cap_r <= 0.0 or diag.numel() == 0:
        return diag
    d32 = diag.detach().to(torch.float32)
    pos = d32.clamp(min=0.0)
    pos_nz = pos[pos > 0.0]
    ref_v = pos_nz.median() if pos_nz.numel() > 0 else pos.mean()
    if not bool(torch.isfinite(ref_v)) or float(ref_v.item()) <= 1e-30:
        return diag
    capped = torch.minimum(pos, ref_v * cap_r)
    return capped.to(dtype=diag.dtype, device=diag.device)


def apply_q_mask_k_keep(token_weights: torch.Tensor, role: str) -> torch.Tensor:
    """Mask BOS position 0 ONLY on q_proj / MLP roles, NEVER on k_proj / v_proj."""
    out = token_weights.detach().clone()
    if out.numel() == 0:
        return out
    role_norm = role.strip().lower()
    if role_norm in ("k", "v") or any(tok in role_norm for tok in _KV_ROLE_TOKENS):
        return out
    should_mask = role_norm == "q" or any(tok in role_norm for tok in _MASKABLE_ROLE_TOKENS)
    if not should_mask:
        return out
    if out.ndim == 1:
        out[0] = 0.0
    elif out.ndim == 2:
        out[:, 0] = 0.0
    else:
        out[..., 0] = 0.0
    return out


def compute_kronecker_coreq(
    X_q_cal: torch.Tensor,
    X_n_cal: torch.Tensor,
    W: torch.Tensor,
    H_out: torch.Tensor | None,
    sigma_reg: float = 0.025,
) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Synergy X1 exact asymmetric upstream error cancellation (Kronecker-CoreQ).

    Given quantized upstream activations `X_q_cal`, clean reference activations `X_n_cal`,
    weight `W` ([d_in, d_out]), and output Hessian `H_out`, computes the closed-form
    asymmetric target `W_corr = W + alpha_kl * Delta_W` minimizing H_out-weighted
    downstream distortion, returning `(W_corr, alpha_kl, H_qq)`.
    """
    xq = X_q_cal.detach().to(torch.float64).reshape(-1, X_q_cal.shape[-1])
    xn = X_n_cal.detach().to(torch.float64).reshape(-1, X_n_cal.shape[-1])
    w64 = W.detach().to(torch.float64)
    if xq.shape != xn.shape:
        raise ValueError(f"X_q_cal {tuple(xq.shape)} and X_n_cal {tuple(xn.shape)} must match")
    t_count, d_in = xq.shape
    if w64.ndim != 2 or w64.shape[0] != d_in:
        raise ValueError(f"W shape {tuple(w64.shape)} incompatible with d_in={d_in}")
    d_out = w64.shape[1]

    inv_t = 1.0 / max(1, t_count)
    h_qq = (xq.T @ xq) * inv_t
    h_qq = 0.5 * (h_qq + h_qq.T)
    e_x = xn - xq
    h_qe = (xq.T @ e_x) * inv_t

    diag_mean = float(torch.diagonal(h_qq).mean().item())
    damp = max(float(sigma_reg) * max(diag_mean, 1e-12), 1e-12)
    h_qq_reg = h_qq + damp * torch.eye(d_in, dtype=torch.float64, device=xq.device)

    rhs = h_qe @ w64
    delta_w = torch.linalg.solve(h_qq_reg, rhs)

    # Optimal KL-weighted shrinkage alpha_kl in [0, 1] under H_out metric.
    r0 = e_x @ w64  # [T, d_out]
    d_corr = xq @ delta_w  # [T, d_out]
    if H_out is None:
        num = float((d_corr * r0).sum().item())
        den = float((d_corr * d_corr).sum().item())
    else:
        ho64 = H_out.detach().to(device=xq.device, dtype=torch.float64)
        if ho64.ndim == 1:
            if ho64.shape[0] != d_out:
                raise ValueError(f"1D H_out length {ho64.shape[0]} != d_out {d_out}")
            num = float((d_corr * r0 * ho64.unsqueeze(0)).sum().item())
            den = float((d_corr * d_corr * ho64.unsqueeze(0)).sum().item())
        elif ho64.ndim == 2:
            if ho64.shape != (d_out, d_out):
                raise ValueError(f"2D H_out shape {tuple(ho64.shape)} != ({d_out}, {d_out})")
            ho_sym = 0.5 * (ho64 + ho64.T)
            num = float((d_corr * (r0 @ ho_sym)).sum().item())
            den = float((d_corr * (d_corr @ ho_sym)).sum().item())
        else:
            raise ValueError(f"H_out must be 1D or 2D, got ndim={ho64.ndim}")

    alpha_kl = max(0.0, min(1.0, num / den)) if den > 1e-18 else 0.0
    w_corr = (w64 + alpha_kl * delta_w).to(W.dtype)
    return w_corr, float(alpha_kl), h_qq.to(torch.float32)


def concisequant_stage2_target(
    W: torch.Tensor,
    H: torch.Tensor,
    X_cal: torch.Tensor,
    delta_cal: torch.Tensor,
    v_refl: torch.Tensor,
    damp_frac: float = 0.01,
    traits: ArchTrait = ArchTrait.HAS_THINK_TOKENS,
) -> torch.Tensor:
    """Synergy X2 ConciseQuant Stage 2 (Eqs. 7-10) rank-1 down_proj shift.

    Gated strictly on `ArchTrait.HAS_THINK_TOKENS`: if absent, returns `W.clone()` unchanged.
    Computes the minimum-H-norm rank-1 shift `-u v_refl^T` eliminating systematic
    reflection-direction drift `delta_cal` along unit vector `v_refl`.
    """
    if ArchTrait.HAS_THINK_TOKENS not in traits:
        return W.detach().clone()

    w64 = W.detach().to(torch.float64)
    d_in, d_out = w64.shape
    h64 = H.detach().to(device=w64.device, dtype=torch.float64)
    h64 = 0.5 * (h64 + h64.T)
    x64 = X_cal.detach().to(device=w64.device, dtype=torch.float64).reshape(-1, d_in)
    t_count = x64.shape[0]
    v64 = v_refl.detach().to(device=w64.device, dtype=torch.float64).reshape(-1)
    if v64.shape[0] != d_out:
        raise ValueError(f"v_refl length {v64.shape[0]} != d_out {d_out}")

    v_norm = float(torch.linalg.vector_norm(v64).item())
    if v_norm <= 1e-12 or t_count == 0:
        return W.detach().clone()
    v_unit = v64 / v_norm

    dcal = delta_cal.detach().to(device=w64.device, dtype=torch.float64)
    if dcal.ndim == 2:
        r_t = dcal.reshape(t_count, d_out) @ v_unit
    elif dcal.ndim == 1 and dcal.shape[0] == t_count:
        r_t = dcal
    elif dcal.ndim == 1 and dcal.shape[0] == d_out:
        r_t = torch.full(
            (t_count,),
            float(torch.dot(dcal, v_unit).item()),
            dtype=torch.float64,
            device=w64.device,
        )
    else:
        raise ValueError(
            f"delta_cal shape {tuple(dcal.shape)} incompatible with T={t_count}, d_out={d_out}"
        )

    diag_mean = float(torch.diagonal(h64).mean().item())
    damp = max(float(damp_frac) * max(diag_mean, 1e-12), 1e-12)
    h_damped = h64 + damp * torch.eye(d_in, dtype=torch.float64, device=w64.device)
    rhs = (x64.T @ r_t) / float(t_count)
    u = torch.linalg.solve(h_damped, rhs)

    w_target = w64 - torch.outer(u, v_unit)
    return w_target.to(W.dtype)


def moe_eb_shared_hessian(
    x_cat: torch.Tensor,
    router_w: torch.Tensor,
    H_shared: torch.Tensor,
    *,
    tau: float = 128.0,
    role: str = "gate_proj",
    winsor_q: float = 0.99,
) -> tuple[torch.Tensor, float]:
    """Compute empirical-Bayes MoE expert Hessian shrunk toward H_shared.

    Uses winsorized quadratic routing weights (with adaptive N_eff protection),
    computes the weighted empirical covariance H_exp, and delegates strictly to
    shrink_eb_shared (gate_proj/up_proj only). Zero-token experts return H_shared.
    """
    n_rows = int(router_w.numel())
    x_2d_raw = x_cat.detach().reshape(-1, x_cat.shape[-1])
    rw_raw = router_w.detach().reshape(-1)
    if x_2d_raw.shape[0] != n_rows:
        raise ValueError(f"x_cat rows ({x_2d_raw.shape[0]}) must match router_w length ({n_rows})")
    if (
        x_2d_raw.shape[1] != H_shared.shape[0]
        or H_shared.ndim != 2
        or H_shared.shape[0] != H_shared.shape[1]
    ):
        raise ValueError(
            f"x_cat dim ({x_2d_raw.shape[1]}) incompatible with H_shared shape {tuple(H_shared.shape)}"
        )

    rw_abs = rw_raw.to(torch.float32).abs()
    pos_mask = rw_abs > 1e-12
    if not bool(pos_mask.any()):
        # Validate role constraint even for zero-token cold experts.
        _ = shrink_eb_shared(H_shared, H_shared, n_eff=0.0, tau=tau, role=role)
        return H_shared.detach().clone(), 0.0

    # Filter BEFORE casting to working precision so giant [262k, D] activation matrices stay small.
    work_dt = torch.float32 if x_cat.is_cuda else torch.float64
    x_act = x_2d_raw[pos_mask].to(dtype=work_dt)
    w_pos = rw_abs[pos_mask].to(device=x_act.device, dtype=torch.float64)
    q_val = min(max(float(winsor_q), 0.5), 1.0)
    if q_val < 1.0 and w_pos.numel() > 1:
        cap = torch.quantile(w_pos, q_val)
        rw_clip = torch.clamp(w_pos, max=cap)
    else:
        rw_clip = w_pos

    w2 = _adaptive_neff_quadratic_weights(rw_clip)
    w_sum = float(w2.sum().item())
    if w_sum <= 1e-12:
        _ = shrink_eb_shared(H_shared, H_shared, n_eff=0.0, tau=tau, role=role)
        return H_shared.detach().clone(), 0.0

    w_sq_sum = float(w2.square().sum().item())
    n_eff = (w_sum * w_sum) / max(w_sq_sum, 1e-24)
    weights = (w2 / w_sum).to(device=x_act.device, dtype=work_dt).unsqueeze(1)
    x_w = x_act * weights
    h_exp = x_act.T @ x_w
    h_exp = 0.5 * (h_exp + h_exp.T)
    h_eb = shrink_eb_shared(
        h_exp.to(H_shared.dtype),
        H_shared,
        n_eff=n_eff,
        tau=tau,
        role=role,
    )
    return h_eb, float(n_eff)


def moe_eb_shared_hessian_fast(
    x_act: torch.Tensor,
    rw_act: torch.Tensor,
    H_shared: torch.Tensor,
    *,
    tau: float = 128.0,
    role: str = "gate_proj",
    winsor_q: float = 0.99,
) -> torch.Tensor:
    """Zero-sync EB_Shared MoE expert Hessian for pre-filtered routed tokens (x_act, rw_act).

    Matches moe_eb_shared_hessian role validation and shrinkage formula without any
    .item() host-device syncs, keeping GPU accumulation fully asynchronous.
    """
    role_norm = role.strip().lower()
    if "down" in role_norm or role_norm == "w2" or role_norm not in _EB_SHARED_ALLOWED_ROLES:
        raise ValueError(
            f"EB_Shared is strictly restricted to MoE gate_proj/up_proj (got role={role!r}); "
            "use shrink_lw_qis for down_proj."
        )
    if H_shared.ndim != 2 or H_shared.shape[0] != H_shared.shape[1]:
        raise ValueError(f"H_shared must be a square 2D matrix, got shape {tuple(H_shared.shape)}")
    x_2d = x_act.detach().reshape(-1, x_act.shape[-1])
    rw_1d = rw_act.detach().reshape(-1)
    if x_2d.shape[0] != rw_1d.numel():
        raise ValueError(f"x_act rows ({x_2d.shape[0]}) must match rw_act length ({rw_1d.numel()})")
    if x_2d.shape[1] != H_shared.shape[0]:
        raise ValueError(
            f"x_act dim ({x_2d.shape[1]}) incompatible with H_shared shape {tuple(H_shared.shape)}"
        )
    if x_2d.shape[0] == 0:
        return H_shared.detach().clone()

    work_dt = torch.float32 if x_2d.is_cuda else torch.float64
    x_w_src = x_2d.to(dtype=work_dt)
    w_pos = rw_1d.to(device=x_w_src.device, dtype=work_dt).abs()

    q_val = min(max(float(winsor_q), 0.5), 1.0)
    if q_val < 1.0 and w_pos.numel() >= 8:
        sorted_w = torch.sort(w_pos).values
        n_tot = sorted_w.numel()
        n_nz = (w_pos > 0.0).sum()
        n_zero = n_tot - n_nz
        pos = (n_nz - 1).clamp(min=0).to(torch.float32) * float(q_val)
        lo_off = torch.floor(pos).to(torch.long)
        hi_off = torch.ceil(pos).to(torch.long)
        frac = (pos - lo_off.to(torch.float32)).to(work_dt)
        idx_lo = (n_zero + lo_off).clamp(0, n_tot - 1)
        idx_hi = (n_zero + hi_off).clamp(0, n_tot - 1)
        cap_q = sorted_w[idx_lo] * (1.0 - frac) + sorted_w[idx_hi] * frac
        cap = torch.where(n_nz >= 8, cap_q.clamp(min=1e-12), sorted_w[-1].clamp(min=1e-12))
        w_pos = torch.minimum(w_pos, cap)

    w2 = w_pos * w_pos
    w_sum = w2.sum()
    w_sq_sum = (w2 * w2).sum().clamp(min=1e-24)
    n_eff = (w_sum * w_sum) / w_sq_sum
    tau_val = max(1e-12, float(tau))
    lam = torch.where(w_sum > 1e-12, n_eff / (n_eff + tau_val), torch.zeros_like(n_eff))

    weights = (w2 / w_sum.clamp(min=1e-12)).unsqueeze(1)
    h_exp = x_w_src.T @ (x_w_src * weights)
    h_exp = 0.5 * (h_exp + h_exp.T)
    h_sh = H_shared.detach().to(device=h_exp.device, dtype=work_dt)
    h_sh = 0.5 * (h_sh + h_sh.T)
    h_eb = lam * h_exp + (1.0 - lam) * h_sh
    h_eb = 0.5 * (h_eb + h_eb.T)
    return h_eb.to(H_shared.dtype)


__all__ = [
    "accumulate_moe_hessians_with_cold_supplement",
    "apply_gdn_diag_damping",
    "apply_q_mask_k_keep",
    "compute_kronecker_coreq",
    "concisequant_stage2_target",
    "generate_feed_boundary_vectors",
    "moe_eb_shared_hessian",
    "moe_eb_shared_hessian_fast",
    "pack_upper_tri",
    "shrink_eb_shared",
    "shrink_lw_qis",
    "unpack_upper_tri",
]
