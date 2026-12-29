"""Hadamard sign search, Cholesky cache, Sinkhorn-Fisher scales, V<->O equivalence, and LPT ordering."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import torch

from ..core.specs import ArchTrait

FP16_OVERFLOW_LIMIT = 16376.0
_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_normalized_hadamard(
    block_size: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Return cached orthonormal Sylvester Walsh-Hadamard matrix [B, B] (FP16-overflow-free)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    key = (int(block_size), str(device), dtype)
    cached = _HAD_CACHE.get(key)
    if cached is not None:
        return cached
    h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while h.shape[0] < block_size:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (block_size**-0.5)).to(device=device, dtype=dtype).contiguous()
    _HAD_CACHE[key] = h
    return h


def _block_fwht(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Normalized power-of-2 block Walsh-Hadamard transform via cached orthonormal matmul."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if d % block_size != 0:
        raise ValueError(f"last dim {d} must be divisible by block_size={block_size}")
    h_mat = _get_normalized_hadamard(block_size, x.device, x.dtype)
    return (x.reshape(-1, block_size) @ h_mat).reshape(orig_shape)


def select_low_kurtosis_hadamard_signs(
    weight: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    *,
    had_k: int = 128,
    had_n: int = 128,
    num_trials: int = 6,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Pick Hadamard sign flips minimizing rotated weight tail crest and kurtosis.

    Trial 0 evaluates the unchanged (su, sv). Trials 1..num_trials-1 apply deterministic
    Rademacher +-1 sign vectors while preserving exact shapes, dtypes, and magnitudes.
    Guarantees score_after <= score_before.
    """
    if (
        weight.ndim != 2
        or num_trials <= 1
        or weight.numel() >= 500_000_000
        or weight.shape[0] % had_k != 0
        or weight.shape[1] % had_n != 0
    ):
        return su, sv, {"improved": 0.0, "score_before": 0.0, "score_after": 0.0, "best_trial": 0.0}

    k_dim, n_dim = weight.shape
    work_dt = torch.float16 if weight.is_cuda else torch.float32
    w_w = weight.detach().to(dtype=work_dt)
    su_orig_shape = su.shape
    sv_orig_shape = sv.shape
    su_base = su.detach().to(device=weight.device, dtype=work_dt).reshape(k_dim)
    sv_base = sv.detach().to(device=weight.device, dtype=work_dt).reshape(n_dim)

    # Pre-multiply base scales once and reuse cached Hadamard blocks without .T copies.
    w_base = (su_base.view(-1, 1) * w_w) * sv_base.view(1, -1)
    h_n = _get_normalized_hadamard(had_n, weight.device, work_dt)
    h_k_t = _get_normalized_hadamard(had_k, weight.device, work_dt).T.contiguous()
    n_blocks_k = k_dim // had_k
    inf_t = torch.tensor(float("inf"), dtype=torch.float32, device=weight.device)

    def _score_tensor(w_scaled: torch.Tensor) -> torch.Tensor:
        w_r = (w_scaled.reshape(-1, had_n) @ h_n).view(n_blocks_k, had_k, n_dim)
        w_rot = (h_k_t @ w_r).view(k_dim, n_dim)
        wf = w_rot.float()
        w2 = wf * wf
        rms = w2.mean().sqrt().clamp(min=1e-12)
        crest = wf.abs().max() / rms
        kurt_root = ((w2 * w2).mean() / (rms * rms * rms * rms)).pow(0.25)
        score_t = crest + 0.25 * kurt_root
        return torch.where(torch.isfinite(score_t), score_t, inf_t)

    n_trials = int(num_trials)
    scores = torch.empty((n_trials,), dtype=torch.float32, device=weight.device)
    scores[0] = _score_tensor(w_base)

    cand_signs: list[tuple[torch.Tensor, torch.Tensor]] = []
    rng_dev = weight.device if weight.is_cuda else "cpu"
    for t in range(1, n_trials):
        gen = torch.Generator(device=rng_dev).manual_seed(int(seed) + t * 1009)
        sg_u = (
            torch.randint(0, 2, (k_dim,), generator=gen, device=rng_dev, dtype=torch.int8) * 2 - 1
        ).to(device=weight.device, dtype=work_dt)
        sg_v = (
            torch.randint(0, 2, (n_dim,), generator=gen, device=rng_dev, dtype=torch.int8) * 2 - 1
        ).to(device=weight.device, dtype=work_dt)
        cand_signs.append((sg_u, sg_v))
        w_cand = (sg_u.view(-1, 1) * w_base) * sg_v.view(1, -1)
        scores[t] = _score_tensor(w_cand)

    # Single GPU-CPU sync for all trials.
    scores_list = scores.tolist()
    score_before = float(scores_list[0])
    best_score = score_before
    best_trial = 0
    for t in range(1, n_trials):
        sc = float(scores_list[t])
        if sc < best_score:
            best_score = sc
            best_trial = t

    if best_trial == 0:
        return (
            su,
            sv,
            {
                "improved": 0.0,
                "score_before": score_before,
                "score_after": score_before,
                "best_trial": 0.0,
            },
        )

    best_sign_u, best_sign_v = cand_signs[best_trial - 1]
    su_out = (su.detach().reshape(k_dim) * best_sign_u.to(dtype=su.dtype)).reshape(su_orig_shape)
    sv_out = (sv.detach().reshape(n_dim) * best_sign_v.to(dtype=sv.dtype)).reshape(sv_orig_shape)
    return (
        su_out,
        sv_out,
        {
            "improved": 1.0,
            "score_before": score_before,
            "score_after": best_score,
            "best_trial": float(best_trial),
        },
    )


def _select_optimal_fp16_ulp_1d(
    opt_val: torch.Tensor,
    quad_a: torch.Tensor,
    lin_b: torch.Tensor,
) -> torch.Tensor:
    """Choose the exact FP16 value among {prev_ulp, nearest, next_ulp} minimizing a*s^2 - 2*b*s."""
    s0 = opt_val.to(torch.float16)
    neg_inf = torch.full_like(s0, float("-inf"))
    pos_inf = torch.full_like(s0, float("inf"))
    s_lo = torch.nextafter(s0, neg_inf)
    s_hi = torch.nextafter(s0, pos_inf)

    calc_dt = opt_val.dtype
    a = quad_a.to(calc_dt)
    b = lin_b.to(calc_dt)
    inf_val = torch.full_like(a, float("inf"))

    def _loss(s16: torch.Tensor) -> torch.Tensor:
        sf = s16.to(calc_dt)
        ok = torch.isfinite(sf)
        safe = torch.where(ok, sf, torch.zeros_like(sf))
        return torch.where(ok, a * safe * safe - 2.0 * b * safe, inf_val)

    l_lo = _loss(s_lo)
    l_0 = _loss(s0)
    l_hi = _loss(s_hi)

    best = torch.where(l_lo < l_0, s_lo, s0)
    best_l = torch.minimum(l_lo, l_0)
    best = torch.where(l_hi < best_l, s_hi, best)
    return best


class CholeskyCache:
    """Thread-safe byte-bounded LRU cache for Hessian Cholesky factorizations."""

    def __init__(self, maxsize: int = 8, max_bytes: int = 2 * 1024**3) -> None:
        self.maxsize = max(1, int(maxsize))
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.RLock()
        self._store: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._used_bytes = 0
        self._hits = 0
        self._misses = 0

    def _estimate_bytes(self, val: Any) -> int:
        if isinstance(val, torch.Tensor):
            return int(val.numel() * val.element_size())
        if isinstance(val, tuple):
            return sum(self._estimate_bytes(v) for v in val)
        return 0

    def _make_key(
        self, H: torch.Tensor, sigma_reg: float, extra_key: Any = None
    ) -> tuple[Any, ...]:
        diag = torch.diagonal(H)
        stats = (
            torch.stack((diag.sum(), diag.square().sum(), H[0, 0], H[-1, -1]))
            .to(torch.float64)
            .tolist()
        )
        return (
            H.data_ptr(),
            tuple(H.shape),
            str(H.dtype),
            str(H.device),
            round(float(sigma_reg), 12),
            float(stats[0]),
            float(stats[1]),
            float(stats[2]),
            float(stats[3]),
            extra_key,
        )

    def get_or_compute(
        self,
        H: torch.Tensor,
        sigma_reg: float,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
        *,
        extra_key: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] == 0:
            return compute_fn()
        key = self._make_key(H, sigma_reg, extra_key=extra_key)
        with self._lock:
            hit = self._store.get(key)
            if hit is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return hit[0]
        val = compute_fn()
        nbytes = self._estimate_bytes(val)
        with self._lock:
            self._misses += 1
            if nbytes <= self.max_bytes:
                old = self._store.pop(key, None)
                if old is not None:
                    self._used_bytes -= old[1]
                self._store[key] = (val, nbytes)
                self._used_bytes += nbytes
                self._store.move_to_end(key)
                while len(self._store) > self.maxsize or self._used_bytes > self.max_bytes:
                    _k, (_v, ev_b) = self._store.popitem(last=False)
                    self._used_bytes -= ev_b
        return val

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._used_bytes = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "size": len(self._store),
                "used_bytes": self._used_bytes,
            }


def cached_cholesky_ex(
    H: torch.Tensor,
    *,
    sigma_reg: float = 0.0,
    cache: CholeskyCache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (and optionally cache) Cholesky factorization of a symmetrized damped Hessian."""

    def _compute() -> tuple[torch.Tensor, torch.Tensor]:
        h_work = 0.5 * (H + H.T)
        if sigma_reg > 0.0 and h_work.shape[0] > 0:
            damp = max(float(sigma_reg) * float(torch.diagonal(h_work).mean().item()), 1e-12)
            h_work.diagonal().add_(damp)
        return torch.linalg.cholesky_ex(h_work)

    if cache is None:
        return _compute()
    return cache.get_or_compute(H, sigma_reg, _compute)


def _clamp_slab_1d(
    vec: torch.Tensor, slab_size: int = 128, vmin: float = 0.25, vmax: float = 4.0
) -> torch.Tensor:
    """Normalize each contiguous slab by its RMS and clamp to [vmin, vmax]."""
    out = vec.clone()
    n = int(out.numel())
    step = max(1, int(slab_size))
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        blk = out[i0:i1]
        rms = float(torch.sqrt((blk * blk).mean()).item())
        if rms > 1e-12:
            out[i0:i1] = (blk / rms).clamp(min=vmin, max=vmax) * rms
    return out


def compute_joint_sinkhorn_fisher_scales(
    W: torch.Tensor,
    H_in_diag: torch.Tensor,
    H_out_diag: torch.Tensor,
    su_sign: torch.Tensor,
    sv_sign: torch.Tensor,
    *,
    rounds: int = 3,
    slab_size: int = 128,
    slab_min: float = 0.25,
    slab_max: float = 4.0,
    x_max_abs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Joint 2-sided damped Sinkhorn-Fisher (su, sv) pre-LDLQ gauge with monotonic proxy check.

    Minimizes isotropic Hadamard trellis proxy (sum_i su_i^2 H_in_i) * (sum_j sv_j^2 H_out_j)
    subject to fixed per-element normalized weight energy, with [slab_min, slab_max] slab clamping,
    dead-row/col 0.10 floor, exact sv=0 on zero columns, and strict FP16 overflow clamp.
    """
    w64 = W.detach().to(torch.float64)
    in_dim, out_dim = w64.shape
    device = w64.device
    eps = 1e-12

    h_in = H_in_diag.detach().to(device=device, dtype=torch.float64).reshape(in_dim).clamp(min=eps)
    h_out = (
        H_out_diag.detach().to(device=device, dtype=torch.float64).reshape(out_dim).clamp(min=eps)
    )
    h_in_n = h_in / h_in.mean().clamp(min=eps)
    h_out_n = h_out / h_out.mean().clamp(min=eps)

    w2 = w64 * w64
    zero_col = w64.abs().amax(dim=0) == 0.0
    alive_col = ~zero_col
    e_row0 = (w2 * h_out_n.unsqueeze(0)).mean(dim=1)
    dead_row = (
        H_in_diag.detach().to(device=device, dtype=torch.float64).reshape(in_dim) <= eps
    ) | (e_row0 <= eps)
    alive_row = ~dead_row

    def _proxy(u: torch.Tensor, v: torch.Tensor) -> float:
        safe_u = torch.where(alive_row, u.clamp(min=eps), torch.ones_like(u))
        safe_v = torch.where(alive_col, v.clamp(min=eps), torch.ones_like(v))
        scaled = (w2 / (safe_u * safe_u).unsqueeze(1)) / (safe_v * safe_v).unsqueeze(0)
        e_cell = float(scaled.mean().item())
        return e_cell * float((u * u * h_in_n).sum().item()) * float((v * v * h_out_n).sum().item())

    # Baseline (e/h)^(1/4) gauge
    su0 = (e_row0.clamp(min=eps) / h_in_n).pow(0.25)
    if bool(alive_row.any()):
        su0 = su0 / torch.exp(torch.log(su0[alive_row].clamp(min=eps)).mean()).clamp(min=eps)
    sv0 = torch.sqrt((w2 / su0.clamp(min=eps).square().unsqueeze(1)).mean(dim=0).clamp(min=eps))
    sv0 = torch.where(alive_col, sv0, torch.zeros_like(sv0))
    proxy_base = _proxy(su0, sv0)

    su_mag = su0.clone()
    sv_mag = torch.where(alive_col, sv0.clamp(min=eps), torch.ones_like(sv0))
    if bool(alive_col.any()):
        g0 = torch.exp(torch.log(sv_mag[alive_col]).mean()).clamp(min=eps)
        sv_mag = torch.where(alive_col, sv_mag / g0, torch.ones_like(sv_mag))

    for _ in range(max(1, int(rounds))):
        # Update su given sv
        row_e = (w2 / sv_mag.square().clamp(min=eps).unsqueeze(0)).mean(dim=1).clamp(min=eps)
        su_next = (row_e / h_in_n).pow(0.25)
        if bool(alive_row.any()):
            su_next = su_next / torch.exp(
                torch.log(su_next[alive_row].clamp(min=eps)).mean()
            ).clamp(min=eps)
        su_mag = _clamp_slab_1d(su_next, slab_size=slab_size, vmin=slab_min, vmax=slab_max)

        # Update sv given su
        col_e = (w2 / su_mag.square().clamp(min=eps).unsqueeze(1)).mean(dim=0).clamp(min=eps)
        sv_next = (col_e / h_out_n).pow(0.25)
        if bool(alive_col.any()):
            sv_next = sv_next / torch.exp(
                torch.log(sv_next[alive_col].clamp(min=eps)).mean()
            ).clamp(min=eps)
        sv_next = _clamp_slab_1d(sv_next, slab_size=slab_size, vmin=slab_min, vmax=slab_max)
        sv_mag = torch.where(alive_col, sv_next, torch.ones_like(sv_next))

    sv_mag = torch.where(alive_col, sv_mag, torch.zeros_like(sv_mag))
    proxy_sf = _proxy(su_mag, sv_mag)

    used_sinkhorn = proxy_sf <= proxy_base * 1.0001
    if not used_sinkhorn:
        su_mag = su0
        sv_mag = sv0

    # Dead-row / dead-col 0.10 relative floor & exact zero-col sv = 0
    if bool(alive_row.any()):
        u_floor = 0.10 * float(torch.median(su_mag[alive_row]).item())
        su_mag = torch.where(
            dead_row,
            torch.full_like(su_mag, max(u_floor, eps)),
            su_mag.clamp(min=max(u_floor, eps)),
        )
    else:
        su_mag = torch.ones_like(su_mag)

    if bool(alive_col.any()):
        v_floor = 0.10 * float(torch.median(sv_mag[alive_col]).item())
        sv_mag = torch.where(
            alive_col, sv_mag.clamp(min=max(v_floor, eps)), torch.zeros_like(sv_mag)
        )
        rms_u = max(float(torch.sqrt((su_mag * su_mag).mean()).item()), eps)
        rms_v = max(float(torch.sqrt((sv_mag[alive_col] * sv_mag[alive_col]).mean()).item()), eps)
        g = math.sqrt(rms_v / rms_u)
        su_mag = su_mag * g
        sv_mag = torch.where(alive_col, sv_mag / g, torch.zeros_like(sv_mag))
    else:
        sv_mag = torch.zeros_like(sv_mag)

    overflow_clamped = 0
    if x_max_abs is not None:
        xmax = x_max_abs.detach().to(device=device, dtype=torch.float64).reshape(in_dim).abs()
        max_allowed = (FP16_OVERFLOW_LIMIT * 0.999) / xmax.clamp(min=eps)
        over = su_mag > max_allowed
        overflow_clamped = int(over.sum().item())
        if overflow_clamped > 0:
            su_mag = torch.minimum(su_mag, max_allowed)

    s_u = torch.where(su_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    s_v = torch.where(sv_sign.detach().to(device=device, dtype=torch.float64) < 0, -1.0, 1.0)
    su_fp16 = (su_mag * s_u).to(torch.float16)
    sv_fp16 = (sv_mag * s_v).to(torch.float16)
    if bool(zero_col.any()):
        sv_fp16[zero_col] = 0.0

    if x_max_abs is not None:
        xmax32 = x_max_abs.detach().to(device=device, dtype=torch.float32).reshape(in_dim).abs()
        over16 = su_fp16.abs().to(torch.float32) * xmax32 >= FP16_OVERFLOW_LIMIT
        if bool(over16.any()):
            safe_mag = (
                torch.floor(
                    (FP16_OVERFLOW_LIMIT * 0.995) / xmax32[over16].clamp(min=1e-12) * 1024.0
                )
                / 1024.0
            )
            su_fp16[over16] = (safe_mag * s_u[over16].to(torch.float32)).to(torch.float16)

    meta = {
        "used_sinkhorn": used_sinkhorn,
        "proxy_base": proxy_base,
        "proxy_after": min(proxy_sf, proxy_base),
        "overflow_clamped_count": overflow_clamped,
    }
    return su_fp16, sv_fp16, meta


def _is_gdn_out_role(role: str) -> bool:
    r = role.strip().lower()
    return r == "gdn_out" or "gdn_out" in r or ("gdn" in r and "out_proj" in r)


def _walsh_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized n x n Walsh-Hadamard orthogonal matrix when n is a power of 2, else identity."""
    if n <= 0 or (n & (n - 1)) != 0:
        return torch.eye(max(n, 0), device=device, dtype=dtype)
    h = torch.ones((1, 1), device=device, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def _resolve_orth_matrix(
    h_mat: torch.Tensor | None, d_h: int, device: torch.device
) -> torch.Tensor:
    if h_mat is None:
        return _walsh_hadamard(d_h, device=device, dtype=torch.float64)
    r64 = h_mat.detach().to(device=device, dtype=torch.float64)
    if r64.shape == (d_h, d_h):
        # Ensure exact orthogonality via polar/QR only if off-unitary; otherwise normalize scale.
        col_norm = torch.linalg.vector_norm(r64[:, 0])
        if abs(float(col_norm.item()) - 1.0) > 1e-3 and float(col_norm.item()) > 1e-12:
            r64 = r64 / col_norm
        gram_err = float(
            (r64.T @ r64 - torch.eye(d_h, dtype=torch.float64, device=device)).abs().max().item()
        )
        if gram_err > 1e-4:
            q, _ = torch.linalg.qr(r64)
            return q
        return r64
    return _walsh_hadamard(d_h, device=device, dtype=torch.float64)


def _compute_head_o_sensitivity(
    w_o: torch.Tensor,
    h_out: torch.Tensor | None,
    head_start: int,
    head_end: int,
    d_h: int,
) -> torch.Tensor:
    """Per-channel output sensitivity sum_{h in group} diag(W_O[h] H_out W_O[h]^T)."""
    device = w_o.device
    sens = torch.zeros(d_h, dtype=torch.float64, device=device)
    ho64 = None if h_out is None else h_out.detach().to(device=device, dtype=torch.float64)
    for h in range(head_start, head_end):
        wo_h = w_o[h * d_h : (h + 1) * d_h, :]
        if ho64 is None:
            sens = sens + (wo_h * wo_h).sum(dim=1)
        elif ho64.ndim == 1:
            sens = sens + ((wo_h * wo_h) * ho64.unsqueeze(0)).sum(dim=1)
        else:
            sens = sens + ((wo_h @ ho64) * wo_h).sum(dim=1)
    return sens


def compute_vo_equivalence_transform(
    W_V: torch.Tensor,
    W_O: torch.Tensor,
    V_cal_heads: torch.Tensor,
    H_out: torch.Tensor | None,
    n_q: int,
    n_kv: int,
    d_h: int,
    H128: torch.Tensor | None,
    traits: ArchTrait,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """3-way V <-> O equivalence transform (Synergy X1 Order A).

    MUST run BEFORE quantizing V and BEFORE Kronecker-CoreQ on O:
      1. HAS_V_NORM -> skip (per-head V RMSNorm breaks linear V <-> O equivalence).
      2. HAS_ATTN_GATE -> per-head diagonal M = diag(d) commuting with elementwise gate.
      3. Default -> Spectral Whitening M = D U lam^{-1/4} R with exact inverse on W_O.

    W_V has shape [d_in, n_kv * d_h], W_O has shape [n_q * d_h, d_out].
    V_cal_heads has shape [T, n_kv, d_h] (or [T, n_kv * d_h]).
    """
    if n_kv <= 0 or n_q <= 0 or n_q % n_kv != 0:
        raise ValueError(f"Invalid GQA head counts: n_q={n_q}, n_kv={n_kv}")
    if W_V.shape[1] != n_kv * d_h:
        raise ValueError(f"W_V out_dim {W_V.shape[1]} != n_kv * d_h ({n_kv * d_h})")
    if W_O.shape[0] != n_q * d_h:
        raise ValueError(f"W_O in_dim {W_O.shape[0]} != n_q * d_h ({n_q * d_h})")

    if ArchTrait.HAS_V_NORM in traits:
        return (
            W_V.detach().clone(),
            W_O.detach().clone(),
            {"mode": "skip_v_norm", "transforms": None},
        )

    device = W_V.device
    wv64 = W_V.detach().to(torch.float64).clone()
    wo64 = W_O.detach().to(device=device, dtype=torch.float64).clone()
    v_cal = V_cal_heads.detach().to(device=device, dtype=torch.float64)
    if v_cal.ndim in (2, 3):
        v_cal = v_cal.reshape(-1, n_kv, d_h)
    else:
        raise ValueError(f"V_cal_heads must be 2D or 3D, got shape {tuple(v_cal.shape)}")

    gqa = n_q // n_kv
    eps = 1e-12

    if ArchTrait.HAS_ATTN_GATE in traits:
        scales: list[torch.Tensor] = []
        for g in range(n_kv):
            vg = v_cal[:, g, :]  # [T, d_h]
            v_var = (vg * vg).mean(dim=0).clamp(min=eps)
            o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(
                min=eps
            )
            d_g = (o_sens / v_var).pow(0.25)
            d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
            d_g = d_g.clamp(min=1.0 / 32.0, max=32.0)

            wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] * d_g.unsqueeze(0)
            inv_d = 1.0 / d_g
            for h in range(g * gqa, (g + 1) * gqa):
                wo64[h * d_h : (h + 1) * d_h, :] = wo64[
                    h * d_h : (h + 1) * d_h, :
                ] * inv_d.unsqueeze(1)
            scales.append(d_g.to(torch.float32))
        return (
            wv64.to(W_V.dtype),
            wo64.to(W_O.dtype),
            {"mode": "diagonal_attn_gate", "scales": scales},
        )

    # Default: Spectral Whitening M_g = D_g U_g lam_g^{-1/4} R, M_g^{-1} = R^T lam_g^{1/4} U_g^T D_g^{-1}.
    r_mat = _resolve_orth_matrix(H128, d_h, device)
    transforms: list[torch.Tensor] = []
    t_count = max(1, v_cal.shape[0])
    eye = torch.eye(d_h, dtype=torch.float64, device=device)

    for g in range(n_kv):
        vg = v_cal[:, g, :]  # [T, d_h]
        cov = (vg.T @ vg) / float(t_count)
        cov = 0.5 * (cov + cov.T)
        c_diag = torch.diagonal(cov).clamp(min=eps)
        ridge = max(1e-5 * float(c_diag.mean().item()), eps)
        cov_reg = cov + ridge * eye

        o_sens = _compute_head_o_sensitivity(wo64, H_out, g * gqa, (g + 1) * gqa, d_h).clamp(
            min=eps
        )
        d_g = (o_sens / c_diag).pow(0.25)
        d_g = d_g / torch.exp(torch.log(d_g.clamp(min=eps)).mean())
        d_g = d_g.clamp(min=1.0 / 16.0, max=16.0)
        inv_d = 1.0 / d_g

        # Eigendecompose D^{-1} Cov D^{-1} so M = D U lam^{-1/4} R whitens V_g accurately.
        cov_bal = (cov_reg * inv_d.unsqueeze(1)) * inv_d.unsqueeze(0)
        cov_bal = 0.5 * (cov_bal + cov_bal.T)
        eigvals, u_mat = torch.linalg.eigh(cov_bal)
        lam = eigvals.clamp(min=eps)
        lam_geom = torch.exp(torch.log(lam).mean())
        lam_norm = (lam / lam_geom.clamp(min=eps)).clamp(min=1e-4, max=1e4)
        lam_m14 = lam_norm.pow(-0.25)
        lam_p14 = lam_norm.pow(0.25)

        m_g = (d_g.unsqueeze(1) * u_mat) * lam_m14.unsqueeze(0) @ r_mat
        m_g_inv = (r_mat.T * lam_p14.unsqueeze(0)) @ (u_mat.T * inv_d.unsqueeze(0))

        wv64[:, g * d_h : (g + 1) * d_h] = wv64[:, g * d_h : (g + 1) * d_h] @ m_g
        for h in range(g * gqa, (g + 1) * gqa):
            wo64[h * d_h : (h + 1) * d_h, :] = m_g_inv @ wo64[h * d_h : (h + 1) * d_h, :]
        transforms.append(m_g.to(torch.float32))

    return (
        wv64.to(W_V.dtype),
        wo64.to(W_O.dtype),
        {"mode": "spectral_whitening", "transforms": transforms},
    )


def compute_lpt_permutation(
    W: torch.Tensor,
    block_energy_ratio: float,
    *,
    block_size: int = 128,
    threshold: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated LPT log(E_i) neuron permutation ONLY when block_energy_ratio > threshold (2.0).

    Returns `(perm, inv_perm)` of length `W.shape[0]`.
    """
    n = W.shape[0]
    device = W.device
    ident = torch.arange(n, dtype=torch.long, device=device)
    if float(block_energy_ratio) <= float(threshold) or n <= block_size:
        return ident, ident.clone()

    w64 = W.detach().to(torch.float64)
    energy = (w64 * w64).sum(dim=1)
    log_e = torch.log(energy.clamp(min=1e-12))
    scores = (log_e - log_e.min() + 1.0).cpu().tolist()

    num_blocks = (n + block_size - 1) // block_size
    capacities = [block_size] * num_blocks
    rem = n % block_size
    if rem != 0:
        capacities[-1] = rem

    order = sorted(range(n), key=lambda idx: scores[idx], reverse=True)
    bins: list[list[int]] = [[] for _ in range(num_blocks)]
    loads = [0.0] * num_blocks

    for idx in order:
        best_b = -1
        best_load = float("inf")
        for b in range(num_blocks):
            if len(bins[b]) < capacities[b] and loads[b] < best_load:
                best_load = loads[b]
                best_b = b
        bins[best_b].append(idx)
        loads[best_b] += scores[idx]

    perm_list = [idx for grp in bins for idx in grp]
    perm = torch.tensor(perm_list, dtype=torch.long, device=device)
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


def compute_salience_suh(
    weight: torch.Tensor, h_diag: torch.Tensor, slab_size: int = 128
) -> tuple[torch.Tensor, float]:
    """Compute global (e/h)^(1/4) Cauchy-Schwarz input salience scale."""
    del slab_size
    w64 = weight.detach().to(torch.float64)
    hd = h_diag.detach().to(torch.float64).reshape(-1).clamp(min=1e-12)
    e = (w64 * w64).mean(dim=-1).clamp(min=1e-12)
    u_opt = (e / hd).pow(0.25)
    return u_opt.to(weight.dtype), 1.0
