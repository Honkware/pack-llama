"""Canonical symmetric matrix packing, unpacking, and damped Cholesky primitives."""

from __future__ import annotations

import torch


def symmetrize(mat: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return 0.5 * (mat + mat^T) detached in target dtype."""
    work = mat.detach()
    if dtype is not None and work.dtype != dtype:
        work = work.to(dtype=dtype)
    return 0.5 * (work + work.transpose(-1, -2))


def pack_upper_tri(mat: torch.Tensor) -> torch.Tensor:
    """Pack a symmetric [N, N] matrix into row-major 1D FP32 upper triangle [N*(N+1)//2]."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {tuple(mat.shape)}")
    dim = int(mat.shape[0])
    h32 = mat.detach().to(torch.float32)
    out = torch.empty((dim * (dim + 1) // 2,), dtype=torch.float32, device=h32.device)
    offset = 0
    for i in range(dim):
        n_rem = dim - i
        out[offset : offset + n_rem] = 0.5 * (h32[i, i:] + h32[i:, i])
        offset += n_rem
    return out


def unpack_upper_tri(packed: torch.Tensor, dim: int) -> torch.Tensor:
    """Unpack a row-major 1D FP32 upper triangle [dim*(dim+1)//2] into symmetric [dim, dim]."""
    if dim < 0:
        raise ValueError(f"dim must be non-negative, got {dim}")
    expected = dim * (dim + 1) // 2
    if packed.ndim != 1 or packed.numel() != expected:
        raise ValueError(
            f"Expected 1D tensor of length {expected} for dim={dim}, got shape {tuple(packed.shape)}"
        )
    p32 = packed.detach().to(torch.float32)
    out = torch.empty((dim, dim), dtype=torch.float32, device=p32.device)
    if dim == 0:
        return out
    offset = 0
    for i in range(dim):
        n_rem = dim - i
        row = p32[offset : offset + n_rem]
        out[i, i:] = row
        out[i:, i] = row
        offset += n_rem
    return out


def unpack_upper_tri_maybe(t: torch.Tensor, dim: int) -> torch.Tensor | None:
    """Unpack a 1D upper-tri tensor or clone a 2D [dim, dim] matrix to CPU float32; return None on mismatch."""
    if dim <= 0:
        return None
    if t.ndim == 2 and tuple(t.shape) == (dim, dim):
        return t.detach().to(dtype=torch.float32, device="cpu").clone()
    if t.ndim == 1 and t.numel() == dim * (dim + 1) // 2:
        return unpack_upper_tri(t.detach().to(dtype=torch.float32, device="cpu"), dim)
    return None


def batched_cholesky_ex(
    h_stack: torch.Tensor,
    *,
    sigma_reg: float = 0.025,
    rank_guard: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Cholesky factorization for [B, K, K] Hessians with escalating damping fallback."""
    if h_stack.ndim != 3 or h_stack.shape[1] != h_stack.shape[2]:
        raise ValueError(f"Expected 3D square batch [B, K, K], got shape {tuple(h_stack.shape)}")
    b_size, k_dim, _ = h_stack.shape
    work_dt = torch.float32 if h_stack.is_cuda else torch.float64
    h_sym = symmetrize(h_stack, dtype=work_dt)
    if b_size == 0 or k_dim == 0:
        return torch.linalg.cholesky_ex(h_sym)

    diag = torch.diagonal(h_sym, dim1=-2, dim2=-1)
    mean_diag = diag.mean(dim=-1).clamp(min=0.0)
    damp = torch.clamp(mean_diag * float(sigma_reg), min=float(rank_guard))
    eye = torch.eye(k_dim, dtype=work_dt, device=h_sym.device)
    h_damped = h_sym + damp.view(b_size, 1, 1) * eye.unsqueeze(0)

    l_out, info = torch.linalg.cholesky_ex(h_damped)
    bad_idx = torch.nonzero(info != 0, as_tuple=False).reshape(-1)
    if bad_idx.numel() > 0:
        l_out = l_out.clone()
        info = info.clone()
        for scale in (10.0, 100.0, 1000.0):
            if bad_idx.numel() == 0:
                break
            d_retry = damp[bad_idx] * scale
            h_retry = h_sym[bad_idx] + d_retry.view(-1, 1, 1) * eye.unsqueeze(0)
            l_retry, i_retry = torch.linalg.cholesky_ex(h_retry)
            l_out[bad_idx] = l_retry
            info[bad_idx] = i_retry
            bad_idx = bad_idx[i_retry != 0]

    return l_out.to(dtype=h_stack.dtype), info


__all__ = [
    "batched_cholesky_ex",
    "pack_upper_tri",
    "symmetrize",
    "unpack_upper_tri",
    "unpack_upper_tri_maybe",
]
