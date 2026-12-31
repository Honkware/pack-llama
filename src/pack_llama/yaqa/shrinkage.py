"""Ledoit-Wolf Hessian shrinkage, exact lm_head Fisher diagonal, and dead-neuron nullspace harvesting."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _packed_diag_indices(n: int, device: torch.device) -> torch.Tensor:
    """Return 1D indices of diagonal entries in row-major upper-triangular packed storage."""
    idx = torch.arange(n, dtype=torch.long, device=device)
    return idx * n - (idx * (idx - 1)) // 2


def ledoit_wolf_shrink_dense(
    h_mat: torch.Tensor,
    *,
    n_samples: int,
    min_alpha: float = 0.0,
    max_alpha: float = 1.0,
) -> tuple[torch.Tensor, float]:
    """Apply trace-preserving OAS / Ledoit-Wolf shrinkage toward `(tr(S)/n) * I` on a dense matrix.

    Uses the closed-form Oracle Approximating Shrinkage intensity:
        alpha = ((1 - 2/n) * tr(S^2) + tr(S)^2) / ((N + 1 - 2/n) * (tr(S^2) - tr(S)^2 / n))
    clamped to `[min_alpha, max_alpha]`. Preserves trace and PSD property exactly.
    """
    if h_mat.ndim != 2 or h_mat.shape[0] != h_mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {tuple(h_mat.shape)}")
    n = int(h_mat.shape[0])
    if n <= 1:
        return h_mat.clone(), 0.0
    n_eff = max(1, int(n_samples))
    lo = max(0.0, min(1.0, float(min_alpha)))
    hi = max(lo, min(1.0, float(max_alpha)))

    s64 = 0.5 * (h_mat.detach().to(torch.float64) + h_mat.detach().to(torch.float64).T)
    tr1 = float(torch.diagonal(s64).sum().item())
    tr2 = float((s64 * s64).sum().item())
    denom = (float(n_eff) + 1.0 - 2.0 / float(n)) * (tr2 - (tr1 * tr1) / float(n))
    if denom <= 1e-30:
        alpha = lo
    else:
        num = (1.0 - 2.0 / float(n)) * tr2 + tr1 * tr1
        alpha = max(lo, min(hi, float(num / denom)))

    if alpha <= 0.0:
        return h_mat.clone(), 0.0
    mu = tr1 / float(n)
    out = s64 * (1.0 - alpha)
    out.diagonal().add_(alpha * mu)
    return out.to(dtype=h_mat.dtype).contiguous(), float(alpha)


def ledoit_wolf_shrink_packed(
    hout_packed: torch.Tensor,
    hout_diag: torch.Tensor,
    *,
    n_samples: int,
    min_alpha: float = 0.0,
    max_alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Apply exact trace-preserving OAS / Ledoit-Wolf shrinkage directly on packed upper-tri storage.

    Computes `tr(S)` and `tr(S^2) = 2 * sum(p^2) - sum(d^2)` in O(n^2) without dense unpacking.
    Returns `(shrunk_packed, shrunk_diag, alpha)`.
    """
    n = int(hout_diag.shape[0])
    expected_len = n * (n + 1) // 2
    if hout_packed.numel() != expected_len:
        raise ValueError(
            f"Packed length {hout_packed.numel()} does not match diag size {n} (expected {expected_len})"
        )
    if n <= 1:
        return hout_packed.clone(), hout_diag.clone(), 0.0

    n_eff = max(1, int(n_samples))
    lo = max(0.0, min(1.0, float(min_alpha)))
    hi = max(lo, min(1.0, float(max_alpha)))

    p64 = hout_packed.detach().to(torch.float64)
    d64 = hout_diag.detach().to(torch.float64)
    tr1 = float(d64.sum().item())
    tr2 = max(0.0, float(2.0 * (p64 * p64).sum().item() - (d64 * d64).sum().item()))
    denom = (float(n_eff) + 1.0 - 2.0 / float(n)) * (tr2 - (tr1 * tr1) / float(n))
    if denom <= 1e-30:
        alpha = lo
    else:
        num = (1.0 - 2.0 / float(n)) * tr2 + tr1 * tr1
        alpha = max(lo, min(hi, float(num / denom)))

    if alpha <= 0.0:
        return hout_packed.clone(), hout_diag.clone(), 0.0

    mu = tr1 / float(n)
    p_out = (p64 * (1.0 - alpha)).to(dtype=hout_packed.dtype)
    diag_idx = _packed_diag_indices(n, p_out.device)
    p_out.index_add_(0, diag_idx, torch.full((n,), alpha * mu, dtype=p_out.dtype, device=p_out.device))
    d_out = ((d64 * (1.0 - alpha)) + (alpha * mu)).to(dtype=hout_diag.dtype)
    return p_out.contiguous(), d_out.contiguous(), float(alpha)


def accumulate_lm_head_exact_diag(
    probs: torch.Tensor,
    out_diag: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
) -> float:
    """Accumulate exact O(T * V) Fisher diagonal `sum_t w_t * p_{t,v} * (1 - p_{t,v})` for `lm_head`.

    `probs` has shape `(T, V)` (softmax probabilities for a token chunk).
    `out_diag` has shape `(V,)` (recommended FP64 accumulator).
    Returns the scalar weight sum `sum_t w_t` accumulated for this chunk.
    """
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D (T, V), got shape {tuple(probs.shape)}")
    t_len, vocab = int(probs.shape[0]), int(probs.shape[1])
    if t_len == 0 or vocab == 0:
        return 0.0
    if out_diag.numel() != vocab:
        raise ValueError(f"out_diag length {out_diag.numel()} != vocab {vocab}")

    p = probs.detach().to(dtype=torch.float32)
    var = p * (1.0 - p)
    if token_weights is not None and token_weights.numel() > 0:
        w = (
            token_weights.detach()
            .reshape(-1)[:t_len]
            .to(device=p.device, dtype=torch.float32)
            .clamp(min=0.0)
        )
        if w.numel() == t_len:
            chunk_acc = (var * w.unsqueeze(-1)).sum(dim=0, dtype=out_diag.dtype)
            out_diag.add_(chunk_acc.to(device=out_diag.device))
            return float(w.sum(dtype=torch.float64).item())

    chunk_acc = var.sum(dim=0, dtype=out_diag.dtype)
    out_diag.add_(chunk_acc.to(device=out_diag.device))
    return float(t_len)


def compute_hz_token_weights(
    grad_z: torch.Tensor,
    *,
    gamma: float = 0.5,
    min_w: float = 0.1,
    max_w: float = 10.0,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute HZ-PTQ per-token output-gradient weights `w_t = (||g_{z,t}||_2^2 + 1e-12)^gamma`.

    Normalizes to unit mean and clamps to `[min_w, max_w]`, optionally multiplying by
    per-token calibration weights `token_weights`. Returns 1D FP32 tensor of shape `(T,)`.
    """
    g2 = grad_z.detach().reshape(-1, int(grad_z.shape[-1])).to(torch.float32)
    t_len = int(g2.shape[0])
    if t_len == 0:
        return torch.empty((0,), dtype=torch.float32, device=g2.device)
    energy = g2.square().sum(dim=-1)
    w_raw = (energy + 1e-12).pow(float(gamma))
    w_norm = w_raw / w_raw.mean().clamp(min=1e-12)
    w_tilde = w_norm.clamp(min=float(min_w), max=float(max_w))
    if token_weights is not None and token_weights.numel() > 0:
        tw = (
            token_weights.detach()
            .reshape(-1)[:t_len]
            .to(device=w_tilde.device, dtype=torch.float32)
            .clamp(min=0.0)
        )
        if tw.numel() == t_len:
            w_tilde = w_tilde * tw
    return w_tilde


def detect_dead_neurons(
    act_max_abs: torch.Tensor,
    *,
    threshold: float = 1e-6,
    hout_diag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Identify dead intermediate neurons with `max_t |a_{t,j}| <= threshold` (and zero grad if given)."""
    thr = max(0.0, float(threshold))
    dead = act_max_abs.detach().abs().to(torch.float32) <= thr
    if hout_diag is not None and hout_diag.numel() == dead.numel():
        h_d = hout_diag.detach().to(device=dead.device, dtype=torch.float32).reshape(dead.shape)
        dead = dead & (h_d.abs() <= thr)
    return dead


def harvest_dead_neuron_nullspace(
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    *,
    dead_mask: torch.Tensor,
    w_gate: torch.Tensor | None = None,
    verify_x: torch.Tensor | None = None,
    act_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    max_lossless_diff: float = 1e-4,
) -> dict[str, Any]:
    """Zero out certified dead intermediate neurons in `relu^2` / sparse-gated MLPs with lossless check.

    Conventions (PyTorch `nn.Linear` weight layout):
      - `w_down`: `(d_model, d_ff)` -> dead columns `[:, dead_mask]` zeroed
      - `w_up`: `(d_ff, d_model)` -> dead rows `[dead_mask, :]` zeroed
      - `w_gate` (optional): `(d_ff, d_model)` -> dead rows `[dead_mask, :]` zeroed

    When `verify_x` and `act_fn` are supplied, checks that
    `max |y_harvested(verify_x) - y_orig(verify_x)| < max_lossless_diff`; if violated,
    rejects the harvest and returns the unmodified weights with `accepted=False`.
    """
    d_ff = int(w_down.shape[1])
    if int(w_up.shape[0]) != d_ff:
        raise ValueError(f"w_up rows ({w_up.shape[0]}) != w_down cols ({d_ff})")
    if w_gate is not None and int(w_gate.shape[0]) != d_ff:
        raise ValueError(f"w_gate rows ({w_gate.shape[0]}) != w_down cols ({d_ff})")

    mask = dead_mask.detach().to(device=w_down.device, dtype=torch.bool).reshape(d_ff)
    dead_count = int(mask.sum().item())
    if dead_count == 0:
        return {
            "accepted": True,
            "dead_count": 0,
            "dead_fraction": 0.0,
            "max_abs_diff": 0.0,
            "dead_mask": mask,
            "w_down": w_down,
            "w_up": w_up,
            "w_gate": w_gate,
        }

    alive = ~mask
    w_down_m = w_down * alive.to(dtype=w_down.dtype).unsqueeze(0)
    w_up_m = w_up * alive.to(device=w_up.device, dtype=w_up.dtype).unsqueeze(1)
    w_gate_m = (
        w_gate * alive.to(device=w_gate.device, dtype=w_gate.dtype).unsqueeze(1)
        if w_gate is not None
        else None
    )

    max_diff = 0.0
    if verify_x is not None and act_fn is not None:
        x32 = verify_x.detach().to(device=w_down.device, dtype=torch.float32)
        if w_gate is not None and w_gate_m is not None:
            h_orig = act_fn(x32 @ w_gate.detach().to(torch.float32).T) * (
                x32 @ w_up.detach().to(torch.float32).T
            )
            h_new = act_fn(x32 @ w_gate_m.detach().to(torch.float32).T) * (
                x32 @ w_up_m.detach().to(torch.float32).T
            )
        else:
            h_orig = act_fn(x32 @ w_up.detach().to(torch.float32).T)
            h_new = act_fn(x32 @ w_up_m.detach().to(torch.float32).T)
        y_orig = h_orig @ w_down.detach().to(torch.float32).T
        y_new = h_new @ w_down_m.detach().to(torch.float32).T
        max_diff = float((y_new - y_orig).abs().max().item())
        if max_diff >= float(max_lossless_diff):
            return {
                "accepted": False,
                "dead_count": 0,
                "dead_fraction": 0.0,
                "max_abs_diff": max_diff,
                "dead_mask": torch.zeros_like(mask),
                "w_down": w_down,
                "w_up": w_up,
                "w_gate": w_gate,
            }

    return {
        "accepted": True,
        "dead_count": dead_count,
        "dead_fraction": float(dead_count) / float(max(1, d_ff)),
        "max_abs_diff": max_diff,
        "dead_mask": mask,
        "w_down": w_down_m,
        "w_up": w_up_m,
        "w_gate": w_gate_m,
    }
