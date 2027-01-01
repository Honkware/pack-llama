"""Compact single-pass HZ-PTQ Gram accumulation and shared forward-input snapshot cache."""

from __future__ import annotations

import weakref

import torch

from .shrinkage import compute_hz_token_weights
from .syrk import pack_sym_gpu, syrk_upper_cublas_add_


def should_collect_hz_for_dim(in_features: int, hz_max_in_dim: int = 8192) -> bool:
    """Return True when full 2D HZ input Gram should be collected for `in_features`.

    `hz_max_in_dim <= 0` disables the width cap (collect for all dims). Default `8192`
    excludes ultra-wide MLP `down_proj` layers (e.g. 19968-wide) from full 2D `hin_hz`.
    """
    cap = int(hz_max_in_dim)
    return cap <= 0 or int(in_features) <= cap


class SharedInputSnapshotCache:
    """Deduplicate detached forward input snapshots sharing the same storage/layout.

    Projections fed by the same RMSNorm output (`q/k/v/attn_gate` or `gate/up`) share
    one detached tensor reference instead of holding 4-6 separate snapshots until backward.
    Entries are held weakly so snapshots free layer-by-layer as backward hooks finish.
    """

    def __init__(self) -> None:
        self._entries: weakref.WeakValueDictionary[
            tuple[int, tuple[int, ...], tuple[int, ...], str, str], torch.Tensor
        ] = weakref.WeakValueDictionary()
        self.hits: int = 0
        self.misses: int = 0

    @property
    def size(self) -> int:
        return len(self._entries)

    def capture(self, x: torch.Tensor) -> torch.Tensor:
        """Return a deduplicated detached snapshot of `x` keyed by `(data_ptr, shape, stride)`."""
        key = (
            int(x.data_ptr()),
            tuple(int(s) for s in x.shape),
            tuple(int(s) for s in x.stride()),
            str(x.dtype),
            str(x.device),
        )
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        snap = x.detach()
        self._entries[key] = snap
        self.misses += 1
        return snap

    def clear(self) -> None:
        """Release all cached input snapshots."""
        self._entries.clear()


def accumulate_hz_gram_inplace(
    packed_acc: torch.Tensor,
    diag_acc: torch.Tensor,
    x2: torch.Tensor,
    g2: torch.Tensor,
    *,
    gamma: float = 0.5,
    token_weights: torch.Tensor | None = None,
    token_chunk: int = 2048,
) -> int:
    """Accumulate HZ-weighted `X_hz^T X_hz` immediately into packed upper-tri + diag accumulators.

    Eliminates multi-GB `[seq, d_in]` CPU token staging (`x_hz_buffers`) by computing
    `X_hz = sqrt(w_tilde) * X` and updating `packed_acc` and `diag_acc` in place on the
    fast compute device before transferring only the compact upper-triangular delta.
    Returns the number of tokens accumulated.
    """
    x_flat = x2.detach().reshape(-1, int(x2.shape[-1]))
    g_flat = g2.detach().reshape(-1, int(g2.shape[-1]))
    n_tok = int(x_flat.shape[0])
    k_in = int(x_flat.shape[1])
    if n_tok == 0 or k_in == 0 or int(g_flat.shape[0]) != n_tok:
        return 0

    w_hz = compute_hz_token_weights(g_flat, gamma=gamma, token_weights=token_weights)
    w_sqrt = torch.sqrt(w_hz).to(device=x_flat.device, dtype=torch.float32)

    compute_dev = x_flat.device
    mat = torch.zeros((k_in, k_in), dtype=torch.float32, device=compute_dev)
    chunk = max(1, int(token_chunk))
    for t0 in range(0, n_tok, chunk):
        t1 = min(n_tok, t0 + chunk)
        x_c = x_flat[t0:t1].to(torch.float32) * w_sqrt[t0:t1].unsqueeze(-1)
        if compute_dev.type == "cuda":
            syrk_upper_cublas_add_(x_c, mat)
        else:
            mat.addmm_(x_c.T, x_c)
        del x_c

    packed_delta = pack_sym_gpu(mat)
    diag_delta = mat.diagonal().contiguous()
    if packed_delta.device != packed_acc.device:
        packed_delta = packed_delta.to(device=packed_acc.device)
    if diag_delta.device != diag_acc.device:
        diag_delta = diag_delta.to(device=diag_acc.device)
    packed_acc.add_(packed_delta)
    diag_acc.add_(diag_delta)
    return n_tok


def accumulate_hz_diag_inplace(
    diag_acc: torch.Tensor,
    x2: torch.Tensor,
    g2: torch.Tensor,
    *,
    gamma: float = 0.5,
    token_weights: torch.Tensor | None = None,
    token_chunk: int = 2048,
) -> int:
    """Accumulate 1D diagonal of HZ-weighted `X_hz^T X_hz` immediately into `diag_acc`.

    Used as a compact O(K) fallback for wide projections (`in_features > hz_max_in_dim`),
    requiring ~4.1 MB total across 52 layers of 19,968-wide `down_proj`.
    Returns the number of tokens accumulated.
    """
    x_flat = x2.detach().reshape(-1, int(x2.shape[-1]))
    g_flat = g2.detach().reshape(-1, int(g2.shape[-1]))
    n_tok = int(x_flat.shape[0])
    k_in = int(x_flat.shape[1])
    if n_tok == 0 or k_in == 0 or int(g_flat.shape[0]) != n_tok:
        return 0

    w_hz = compute_hz_token_weights(g_flat, gamma=gamma, token_weights=token_weights).to(
        device=x_flat.device, dtype=torch.float32
    )
    diag_delta = torch.zeros((k_in,), dtype=torch.float32, device=x_flat.device)
    chunk = max(1, int(token_chunk))
    for t0 in range(0, n_tok, chunk):
        t1 = min(n_tok, t0 + chunk)
        diag_delta.add_(
            (w_hz[t0:t1].unsqueeze(-1) * x_flat[t0:t1].to(torch.float32).square()).sum(dim=0)
        )
    if diag_delta.device != diag_acc.device:
        diag_delta = diag_delta.to(device=diag_acc.device)
    diag_acc.add_(diag_delta)
    return n_tok


__all__ = [
    "SharedInputSnapshotCache",
    "accumulate_hz_diag_inplace",
    "accumulate_hz_gram_inplace",
    "should_collect_hz_for_dim",
]
