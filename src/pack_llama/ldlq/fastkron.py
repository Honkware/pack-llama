"""FastKron: Recursive Cubic Two-Sided Kronecker LDLQ (arXiv:2608.06291, Theorem 2.1).

Computes the exact two-sided Kronecker LDLQ solution for weight matrix `W [m, n]`
under Kronecker Hessian `H = H_in (x) H_out = (L_in (x) L_out)(D_in (x) D_out)(L_in (x) L_out)^T`:

    W_hat[i, j] = Q( W[i, j] + (L_in^T @ E @ L_out - E)[i, j] ),   E = W - W_hat

using recursive 2x2 divide-and-conquer anti-diagonal traversal:
  1. Solve bottom-right quadrant (1, 1) recursively.
  2. Push E_11 to (1, 0), (0, 1), and (0, 0) via BLAS-3 GEMMs.
  3. Solve independent quadrants (1, 0) and (0, 1) recursively.
  4. Push E_10 and E_01 to (0, 0) via BLAS-3 GEMMs.
  5. Solve top-left quadrant (0, 0) recursively.

Complexity:
  - Total work: T(m, n) = 4 T(m/2, n/2) + O(mn(m + n)) = O(mn(m + n)) (strictly cubic
    instead of quartic O(m^2 n^2) naive Kronecker LDLQ).
  - Sequential depth: O(m + n) anti-diagonal leaf steps.
  - Numerics: Theorem 2.1 bit-exact (< 1e-11 FP64, < 1e-5 FP32 vs naive Kronecker LDLQ).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, overload

import torch

ENV_FASTKRON = "PACK_LLAMA_FASTKRON"


def fastkron_env_enabled(default: bool = False) -> bool:
    """Return True iff `PACK_LLAMA_FASTKRON` is explicitly enabled (default OFF)."""
    raw = os.environ.get(ENV_FASTKRON)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class FastKronStats:
    """Operation-count and recursion telemetry for FastKron two-sided LDLQ."""

    m: int = 0
    n: int = 0
    tile_size: int = 1
    leaf_calls: int = 0
    gemm_flops: int = 0
    max_depth: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "m": self.m,
            "n": self.n,
            "tile_size": self.tile_size,
            "leaf_calls": self.leaf_calls,
            "gemm_flops": self.gemm_flops,
            "max_depth": self.max_depth,
        }


def _default_scalar_quant(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x)


def _prepare_unit_lower(L: torch.Tensor) -> torch.Tensor:
    """Ensure `L` is strictly lower-triangular with unit diagonal (cloned to avoid mutating caller)."""
    out = torch.tril(L.clone())
    out.diagonal().fill_(1.0)
    return out


def naive_kron_ldlq_2sided(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_fn: Callable[[torch.Tensor], torch.Tensor] = _default_scalar_quant,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact reference O(m^2 n^2) Kronecker LDLQ for Theorem 2.1 verification.

    Forms explicit feedback `(L_in^T @ E @ L_out - E)[i, j]` over all `(i' >= i, j' >= j)`
    in reverse lexicographic order, returning `(W_hat, E, total_flops)`.
    """
    m, n = int(weight.shape[0]), int(weight.shape[1])
    L1 = _prepare_unit_lower(L_in)
    L2 = _prepare_unit_lower(L_out)

    # Explicit Kronecker upper-triangular factor U = (L1 (x) L2)^T - I of shape [mn, mn].
    # Row (i*n + j) accesses all (i'*n + j') with i' >= i, j' >= j, (i', j') != (i, j).
    U1 = L1.T
    U2 = L2.T
    w_vec = weight.reshape(m * n)
    w_hat = torch.zeros_like(w_vec)
    err = torch.zeros_like(w_vec)

    # Naive Kronecker matvec work: sum_{idx=0}^{mn-1} (m - i) * (n - j) * 2 flops.
    total_flops = 0
    for i in range(m - 1, -1, -1):
        u1_row = U1[i, i:]  # [m - i]
        for j in range(n - 1, -1, -1):
            u2_row = U2[j, j:]  # [n - j]
            e_sub = err.view(m, n)[i:, j:]
            # Explicit Kronecker inner product: sum_{i'>=i, j'>=j} U1[i,i'] * U2[j,j'] * E[i',j']
            # Since E[i, j] == 0 before quantization, the (i, j) term is 0.
            kron_weights = torch.outer(u1_row, u2_row)
            fb = (kron_weights * e_sub).sum()
            total_flops += 2 * (m - i) * (n - j)
            idx = i * n + j
            q_val = quant_fn(w_vec[idx] + fb)
            w_hat[idx] = q_val
            err[idx] = w_vec[idx] - q_val

    return w_hat.view(m, n), err.view(m, n), total_flops


def _base_ldlq_2sided_scalar(
    W_orig: torch.Tensor,
    F_ext: torch.Tensor,
    L1: torch.Tensor,
    L2: torch.Tensor,
    quant_fn: Callable[[torch.Tensor], torch.Tensor],
    stats: FastKronStats,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact leaf solver for small `(m, n)` sub-blocks (`tile_size == 1`)."""
    m, n = int(W_orig.shape[0]), int(W_orig.shape[1])
    W_hat = torch.zeros_like(W_orig)
    E = torch.zeros_like(W_orig)
    G = torch.zeros_like(W_orig)  # G = E @ L2 (strictly causal: G[i, j] uses E[i, j':>=j])
    stats.leaf_calls += 1

    for i in range(m - 1, -1, -1):
        # Precompute feedback from rows i' > i into row i: f_row = L1[i+1:, i]^T @ G[i+1:, :]
        if i < m - 1:
            f_row = L1[i + 1 :, i] @ G[i + 1 :, :]
            stats.gemm_flops += 2 * (m - 1 - i) * n
        else:
            f_row = torch.zeros((n,), dtype=W_orig.dtype, device=W_orig.device)

        for j in range(n - 1, -1, -1):
            # Within-row feedback from columns j' > j: sum_{j' > j} E[i, j'] * L2[j', j]
            if j < n - 1:
                row_fb = torch.dot(E[i, j + 1 :], L2[j + 1 :, j])
                stats.gemm_flops += 2 * (n - 1 - j)
            else:
                row_fb = torch.zeros((), dtype=W_orig.dtype, device=W_orig.device)
            target = W_orig[i, j] + F_ext[i, j] + f_row[j] + row_fb
            q_val = quant_fn(target)
            W_hat[i, j] = q_val
            e_ij = W_orig[i, j] - q_val
            E[i, j] = e_ij
            G[i, j] = e_ij + row_fb

    return W_hat, E


def _align_split(dim: int, tile_size: int) -> int:
    """Split `dim` into roughly half, aligned to `tile_size`."""
    tiles = dim // tile_size
    return max(1, tiles // 2) * tile_size


@overload
def fastkron_ldlq_2sided(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_fn: Callable[[torch.Tensor], torch.Tensor] = _default_scalar_quant,
    *,
    leaf_size: int = 8,
    return_stats: Literal[False] = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def fastkron_ldlq_2sided(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_fn: Callable[[torch.Tensor], torch.Tensor] = _default_scalar_quant,
    *,
    leaf_size: int = 8,
    return_stats: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, FastKronStats]: ...


def fastkron_ldlq_2sided(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_fn: Callable[[torch.Tensor], torch.Tensor] = _default_scalar_quant,
    *,
    leaf_size: int = 8,
    return_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, FastKronStats]:
    """Recursive divide-and-conquer cubic O(mn(m+n)) two-sided Kronecker LDLQ (Theorem 2.1).

    Algebraically bit-exact to `naive_kron_ldlq_2sided` (`< 1e-11` FP64, `< 1e-5` FP32)
    on arbitrary rectangular `(m, n)` shapes.
    """
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D [m, n], got {tuple(weight.shape)}")
    m, n = int(weight.shape[0]), int(weight.shape[1])
    if L_in.shape != (m, m) or L_out.shape != (n, n):
        raise ValueError(
            f"Factor shape mismatch: L_in={tuple(L_in.shape)}, L_out={tuple(L_out.shape)} for {(m, n)}"
        )

    L1 = _prepare_unit_lower(L_in)
    L2 = _prepare_unit_lower(L_out)
    F_work = torch.zeros_like(weight)
    leaf = max(1, int(leaf_size))
    stats = FastKronStats(m=m, n=n, tile_size=1)

    def _rec(
        W_blk: torch.Tensor,
        F_blk: torch.Tensor,
        L1_blk: torch.Tensor,
        L2_blk: torch.Tensor,
        depth: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stats.max_depth = max(stats.max_depth, depth)
        bm, bn = int(W_blk.shape[0]), int(W_blk.shape[1])
        if bm <= leaf and bn <= leaf:
            return _base_ldlq_2sided_scalar(W_blk, F_blk, L1_blk, L2_blk, quant_fn, stats)

        if bm > leaf and bn > leaf:
            m0 = bm // 2
            n0 = bn // 2
            m1 = bm - m0
            n1 = bn - n0

            L1_00, L1_10, L1_11 = L1_blk[:m0, :m0], L1_blk[m0:, :m0], L1_blk[m0:, m0:]
            L2_00, L2_10, L2_11 = L2_blk[:n0, :n0], L2_blk[n0:, :n0], L2_blk[n0:, n0:]

            # 1. Solve bottom-right quadrant (1, 1).
            Wh_11, E_11 = _rec(W_blk[m0:, n0:], F_blk[m0:, n0:], L1_11, L2_11, depth + 1)

            # 2. Push E_11 to (1, 0), (0, 1), and (0, 0) via BLAS-3 GEMMs.
            G_10 = E_11 @ L2_10  # [m1, n0]
            stats.gemm_flops += 2 * m1 * n1 * n0
            F_blk[m0:, :n0].addmm_(L1_11.T, G_10)
            stats.gemm_flops += 2 * m1 * m1 * n0

            F_01 = L1_10.T @ E_11  # [m0, n1]
            stats.gemm_flops += 2 * m0 * m1 * n1
            F_blk[:m0, n0:].addmm_(F_01, L2_11)
            stats.gemm_flops += 2 * m0 * n1 * n1

            # Push into (0, 0): L1_10^T @ E_11 @ L2_10 (pick cheaper contraction order).
            if m0 * m1 * n0 <= m0 * n1 * n0:
                F_blk[:m0, :n0].addmm_(L1_10.T, G_10)
                stats.gemm_flops += 2 * m0 * m1 * n0
            else:
                F_blk[:m0, :n0].addmm_(F_01, L2_10)
                stats.gemm_flops += 2 * m0 * n1 * n0

            # 3. Solve independent quadrants (1, 0) and (0, 1).
            Wh_10, E_10 = _rec(W_blk[m0:, :n0], F_blk[m0:, :n0], L1_11, L2_00, depth + 1)
            Wh_01, E_01 = _rec(W_blk[:m0, n0:], F_blk[:m0, n0:], L1_00, L2_11, depth + 1)

            # 4. Push E_10 and E_01 into (0, 0): L1_10^T @ E_10 @ L2_00 + L1_00^T @ E_01 @ L2_10.
            T_10 = L1_10.T @ E_10  # [m0, n0]
            stats.gemm_flops += 2 * m0 * m1 * n0
            F_blk[:m0, :n0].addmm_(T_10, L2_00)
            stats.gemm_flops += 2 * m0 * n0 * n0

            T_01 = E_01 @ L2_10  # [m0, n0]
            stats.gemm_flops += 2 * m0 * n1 * n0
            F_blk[:m0, :n0].addmm_(L1_00.T, T_01)
            stats.gemm_flops += 2 * m0 * m0 * n0

            # 5. Solve top-left quadrant (0, 0).
            Wh_00, E_00 = _rec(W_blk[:m0, :n0], F_blk[:m0, :n0], L1_00, L2_00, depth + 1)

            W_hat = torch.empty_like(W_blk)
            W_hat[:m0, :n0] = Wh_00
            W_hat[:m0, n0:] = Wh_01
            W_hat[m0:, :n0] = Wh_10
            W_hat[m0:, n0:] = Wh_11
            E_out = torch.empty_like(W_blk)
            E_out[:m0, :n0] = E_00
            E_out[:m0, n0:] = E_01
            E_out[m0:, :n0] = E_10
            E_out[m0:, n0:] = E_11
            return W_hat, E_out

        if bm > leaf:
            # 2-way vertical split (bottom -> push -> top).
            m0 = bm // 2
            m1 = bm - m0
            L1_00, L1_10, L1_11 = L1_blk[:m0, :m0], L1_blk[m0:, :m0], L1_blk[m0:, m0:]
            Wh_1, E_1 = _rec(W_blk[m0:, :], F_blk[m0:, :], L1_11, L2_blk, depth + 1)
            T = L1_10.T @ E_1
            stats.gemm_flops += 2 * m0 * m1 * bn
            F_blk[:m0, :].addmm_(T, L2_blk)
            stats.gemm_flops += 2 * m0 * bn * bn
            Wh_0, E_0 = _rec(W_blk[:m0, :], F_blk[:m0, :], L1_00, L2_blk, depth + 1)
            return torch.cat((Wh_0, Wh_1), dim=0), torch.cat((E_0, E_1), dim=0)

        # 2-way horizontal split (right -> push -> left).
        n0 = bn // 2
        n1 = bn - n0
        L2_00, L2_10, L2_11 = L2_blk[:n0, :n0], L2_blk[n0:, :n0], L2_blk[n0:, n0:]
        Wh_1, E_1 = _rec(W_blk[:, n0:], F_blk[:, n0:], L1_blk, L2_11, depth + 1)
        T = E_1 @ L2_10
        stats.gemm_flops += 2 * bm * n1 * n0
        F_blk[:, :n0].addmm_(L1_blk.T, T)
        stats.gemm_flops += 2 * bm * bm * n0
        Wh_0, E_0 = _rec(W_blk[:, :n0], F_blk[:, :n0], L1_blk, L2_00, depth + 1)
        return torch.cat((Wh_0, Wh_1), dim=1), torch.cat((E_0, E_1), dim=1)

    W_hat, E = _rec(weight, F_work, L1, L2, 0)
    if return_stats:
        return W_hat, E, stats
    return W_hat, E


def fastkron_ldlq_2hess_blocked(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_args: dict[str, Any],
    pb: Any = None,
    *,
    quant_mod: Any,
    tile_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocked 16x16 EXL3 trellis-compatible FastKron two-sided LDLQ (`qmod.ldlq_2hess` signature).

    Uses recursive cubic `O(mn(m+n))` divide-and-conquer down to `16x16` EXL3 trellis tiles,
    calling `quant_mod.quantize_tiles_multigpu` at each `16x16` tile leaf and preserving
    100% stock `exllamav3` `tensor_core_perm` wire format (`weight_q`, `encoded`).
    """
    size_k, size_n = int(weight.shape[0]), int(weight.shape[1])
    ts = int(tile_size)
    if size_k % ts != 0 or size_n % ts != 0:
        raise ValueError(f"weight dims must be multiples of {ts}, got {(size_k, size_n)}")
    tiles_k, tiles_n = size_k // ts, size_n // ts
    dev = L_in.device

    W_orig = weight.to(device=dev, dtype=torch.float32)
    F_work = torch.zeros_like(W_orig)
    L1 = _prepare_unit_lower(L_in.to(device=dev, dtype=torch.float32))
    L2 = _prepare_unit_lower(L_out.to(device=dev, dtype=torch.float32))
    weight_q = torch.zeros((size_k, size_n), dtype=weight.dtype, device=dev)
    encoded = torch.zeros((tiles_k, tiles_n, ts * ts), dtype=torch.short, device=dev)

    perm = quant_mod.tensor_core_perm(dev).contiguous()
    perm_i = quant_mod.tensor_core_perm_i(dev).contiguous()
    done_tiles = 0

    def _quant_leaf(r0: int, c0: int) -> torch.Tensor:
        nonlocal done_tiles
        w_tile = W_orig[r0 : r0 + ts, c0 : c0 + ts]
        target_tile = w_tile + F_work[r0 : r0 + ts, c0 : c0 + ts]
        tile_flat = target_tile.reshape(1, ts * ts)
        tile_perm = torch.index_select(tile_flat, 1, perm)
        qw_perm, qi = quant_mod.quantize_tiles_multigpu(tile_perm, quant_args)
        qw_2d = torch.index_select(qw_perm.contiguous(), 1, perm_i).reshape(ts, ts)
        weight_q[r0 : r0 + ts, c0 : c0 + ts] = qw_2d.to(dtype=weight.dtype)
        encoded[r0 // ts, c0 // ts] = qi[0]
        done_tiles += 1
        if pb is not None and (done_tiles % 16 == 0):
            pb.update(min(tiles_k + tiles_n - 1, done_tiles))
        return w_tile - qw_2d.to(dtype=torch.float32)

    def _rec(r0: int, r1: int, c0: int, c1: int) -> torch.Tensor:
        bm, bn = r1 - r0, c1 - c0
        if bm == ts and bn == ts:
            return _quant_leaf(r0, c0)

        if bm > ts and bn > ts:
            rm = r0 + _align_split(bm, ts)
            cm = c0 + _align_split(bn, ts)
            L1_00, L1_10, L1_11 = L1[r0:rm, r0:rm], L1[rm:r1, r0:rm], L1[rm:r1, rm:r1]
            L2_00, L2_10, L2_11 = L2[c0:cm, c0:cm], L2[cm:c1, c0:cm], L2[cm:c1, cm:c1]

            E_11 = _rec(rm, r1, cm, c1)
            G_10 = E_11 @ L2_10
            F_work[rm:r1, c0:cm].addmm_(L1_11.T, G_10)
            F_01 = L1_10.T @ E_11
            F_work[r0:rm, cm:c1].addmm_(F_01, L2_11)
            if (rm - r0) * (r1 - rm) * (cm - c0) <= (rm - r0) * (c1 - cm) * (cm - c0):
                F_work[r0:rm, c0:cm].addmm_(L1_10.T, G_10)
            else:
                F_work[r0:rm, c0:cm].addmm_(F_01, L2_10)

            E_10 = _rec(rm, r1, c0, cm)
            E_01 = _rec(r0, rm, cm, c1)

            F_work[r0:rm, c0:cm].addmm_(L1_10.T @ E_10, L2_00)
            F_work[r0:rm, c0:cm].addmm_(L1_00.T, E_01 @ L2_10)

            E_00 = _rec(r0, rm, c0, cm)
            E_all = torch.empty((bm, bn), dtype=torch.float32, device=dev)
            E_all[: rm - r0, : cm - c0] = E_00
            E_all[: rm - r0, cm - c0 :] = E_01
            E_all[rm - r0 :, : cm - c0] = E_10
            E_all[rm - r0 :, cm - c0 :] = E_11
            return E_all

        if bm > ts:
            rm = r0 + _align_split(bm, ts)
            L1_10 = L1[rm:r1, r0:rm]
            L2_sub = L2[c0:c1, c0:c1]
            E_1 = _rec(rm, r1, c0, c1)
            F_work[r0:rm, c0:c1].addmm_(L1_10.T @ E_1, L2_sub)
            E_0 = _rec(r0, rm, c0, c1)
            return torch.cat((E_0, E_1), dim=0)

        cm = c0 + _align_split(bn, ts)
        L1_sub = L1[r0:r1, r0:r1]
        L2_10 = L2[cm:c1, c0:cm]
        E_1 = _rec(r0, r1, cm, c1)
        F_work[r0:r1, c0:cm].addmm_(L1_sub.T, E_1 @ L2_10)
        E_0 = _rec(r0, r1, c0, cm)
        return torch.cat((E_0, E_1), dim=1)

    _rec(0, size_k, 0, size_n)
    return weight_q, encoded


__all__ = [
    "ENV_FASTKRON",
    "FastKronStats",
    "fastkron_env_enabled",
    "fastkron_ldlq_2hess_blocked",
    "fastkron_ldlq_2sided",
    "naive_kron_ldlq_2sided",
]
