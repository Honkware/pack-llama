"""Canonical symmetric matrix packing, unpacking, Triton kernels, and batched Cholesky."""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # ignore: optional triton acceleration
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpack_sym_scaled_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n,
        has_scale: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_i > pid_j:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid_tri = mask_i[:, None] & mask_j[None, :] & (ii <= jj)
        # Row-major upper-triangular packed offset: i*n - i*(i-1)/2 + (j - i)
        idx = ii * n64 - (ii * (ii - 1)) // 2 + (jj - ii)
        vals = tl.load(packed_ptr + idx, mask=valid_tri, other=0.0).to(tl.float32)
        if has_scale:
            si = tl.load(scale_ptr + offs_i, mask=mask_i, other=1.0).to(tl.float32)
            sj = tl.load(scale_ptr + offs_j, mask=mask_j, other=1.0).to(tl.float32)
            vals = vals * si[:, None] * sj[None, :]
        # Write upper tile
        tl.store(out_ptr + ii * n64 + jj, vals, mask=valid_tri)
        # Mirror strict upper triangle to lower tile (transposed for coalesced writes)
        valid_mirror = mask_i[:, None] & mask_j[None, :] & (ii < jj)
        tl.store(
            out_ptr + offs_j[:, None].to(tl.int64) * n64 + offs_i[None, :].to(tl.int64),
            tl.trans(vals),
            mask=tl.trans(valid_mirror),
        )

    @triton.jit
    def _pack_tril_kernel(
        mat_ptr,
        packed_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_j > pid_i:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (jj <= ii)
        vals = tl.load(mat_ptr + ii * n64 + jj, mask=valid, other=0.0).to(tl.float32)
        idx = (ii * (ii + 1)) // 2 + jj
        tl.store(packed_ptr + idx, vals, mask=valid)

    @triton.jit
    def _unpack_tril_kernel(
        packed_ptr,
        mat_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_j > pid_i:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (jj <= ii)
        idx = (ii * (ii + 1)) // 2 + jj
        vals = tl.load(packed_ptr + idx, mask=valid, other=0.0).to(tl.float32)
        tl.store(mat_ptr + ii * n64 + jj, vals, mask=valid)

    @triton.jit
    def _pack_sym_kernel(
        mat_ptr,
        packed_ptr,
        n,
        BLOCK: tl.constexpr,
    ):
        """Pack upper triangle of `(n, n)` FP32 symmetric matrix into 1D row-major vector."""
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        if pid_i > pid_j:
            return
        offs_i = pid_i * BLOCK + tl.arange(0, BLOCK)
        offs_j = pid_j * BLOCK + tl.arange(0, BLOCK)
        mask_i = offs_i < n
        mask_j = offs_j < n
        ii = offs_i[:, None].to(tl.int64)
        jj = offs_j[None, :].to(tl.int64)
        n64 = tl.cast(n, tl.int64)
        valid = mask_i[:, None] & mask_j[None, :] & (ii <= jj)
        vals = tl.load(mat_ptr + ii * n64 + jj, mask=valid, other=0.0).to(tl.float32)
        idx = ii * n64 - (ii * (ii - 1)) // 2 + (jj - ii)
        tl.store(packed_ptr + idx, vals, mask=valid)


else:
    _unpack_sym_scaled_kernel = None
    _pack_tril_kernel = None
    _unpack_tril_kernel = None
    _pack_sym_kernel = None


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


class _PackedSymHandle:
    """Deferred packed upper-triangular Hessian holder for GPU-direct unpacking."""

    def __init__(
        self,
        packed_1d: torch.Tensor,
        n: int,
        key: str = "",
        diag_1d: torch.Tensor | None = None,
        diag_scale: torch.Tensor | None = None,
        source_path: str | None = None,
    ) -> None:
        self.packed_1d = packed_1d
        self.n = int(n)
        self.key = key
        self.shape = (self.n, self.n)
        self.dtype = torch.float32
        self._dense_cache: torch.Tensor | None = None
        self._diag_cache: torch.Tensor | None = diag_1d
        self._diag_scale: torch.Tensor | None = diag_scale
        self.source_path = source_path

    def with_diag_div(self, div_sq: torch.Tensor) -> _PackedSymHandle:
        """Return a shallow handle scaling H_out by diag(div_sq)^{-1/2} on both sides."""
        inv_d = (
            div_sq.detach().flatten().to(device="cpu", dtype=torch.float32).clamp(min=1e-12).rsqrt()
        )
        new_scale = inv_d if self._diag_scale is None else (self._diag_scale * inv_d)
        new_diag = (
            (
                self._diag_cache.float()
                / div_sq.to(device=self._diag_cache.device, dtype=torch.float32).clamp(min=1e-12)
            )
            if self._diag_cache is not None
            else None
        )
        return _PackedSymHandle(
            self.packed_1d,
            self.n,
            key=self.key,
            diag_1d=new_diag,
            diag_scale=new_scale,
            source_path=self.source_path,
        )

    def dim(self) -> int:
        return 2

    def numel(self) -> int:
        return self.n * self.n

    def diag(self) -> torch.Tensor:
        """Return 1D diagonal of the symmetric matrix without dense unpacking."""
        if self._diag_cache is not None:
            return self._diag_cache
        if self.packed_1d.dim() == 2:
            raw = torch.diagonal(self.packed_1d).to(torch.float32).contiguous()
        else:
            idx = torch.arange(self.n, device=self.packed_1d.device, dtype=torch.long)
            offsets = idx * self.n - (idx * (idx - 1)) // 2
            raw = self.packed_1d.index_select(0, offsets).to(torch.float32).contiguous()
        if self._diag_scale is not None:
            ds = self._diag_scale.to(device=raw.device, dtype=torch.float32)
            raw = raw * ds * ds
        self._diag_cache = raw
        return self._diag_cache

    def to(self, device: Any = None, dtype: Any = None) -> torch.Tensor:
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        out = unpack_sym_fast(self.packed_1d, self.n, target_dev, scale=self._diag_scale)
        if dtype is not None and out.dtype != dtype:
            out = out.to(dtype)
        return out

    def unpack_scaled(self, device: torch.device, scale: torch.Tensor | None) -> torch.Tensor:
        eff: torch.Tensor | None
        if self._diag_scale is not None:
            ds = self._diag_scale.to(device=device, dtype=torch.float32)
            eff = (
                ds
                if scale is None
                else (scale.flatten().to(device=device, dtype=torch.float32) * ds)
            )
        else:
            eff = scale
        return unpack_sym_fast(self.packed_1d, self.n, device, scale=eff)


def unpack_sym_fast(
    packed_1d: torch.Tensor,
    n: int,
    device: torch.device,
    *,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack row-major upper triangle `packed_1d` into symmetric `(n, n)` FP32 on `device`."""
    if packed_1d.dim() == 2:
        out = packed_1d.to(device=device, dtype=torch.float32)
        if out.data_ptr() == packed_1d.data_ptr():
            out = out.clone()
        if scale is not None:
            s = scale.flatten().to(device=device, dtype=torch.float32)
            out *= s.unsqueeze(0)
            out *= s.unsqueeze(1)
        return out

    assert packed_1d.dim() == 1 and packed_1d.numel() == n * (n + 1) // 2, "packed Hessian size"
    p_dev = packed_1d.to(device=device, non_blocking=False)
    out = torch.empty((n, n), dtype=torch.float32, device=device)

    if _HAS_TRITON and device.type == "cuda":
        with torch.cuda.device(p_dev.device):
            s_dev = (
                scale.flatten().to(device=p_dev.device, dtype=torch.float32).contiguous()
                if scale is not None
                else p_dev
            )
            grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
            _unpack_sym_scaled_kernel[grid](
                p_dev,
                s_dev,
                out,
                n=n,
                has_scale=scale is not None,
                BLOCK=32,
            )
        return out

    # Pure PyTorch fallback (row-chunked to avoid O(n^2) int64 index blowup)
    out.zero_()
    p_f = p_dev.float()
    offset = 0
    row_block = 256
    for i0 in range(0, n, row_block):
        i1 = min(n, i0 + row_block)
        m = i1 - i0
        # Number of packed elements in rows [i0, i1): sum_{i=i0}^{i1-1} (n - i)
        cnt = m * n - (i0 + i1 - 1) * m // 2
        chunk = p_f[offset : offset + cnt]
        offset += cnt
        cols_width = n - i0
        mask = torch.ones((m, cols_width), dtype=torch.bool, device=device).triu_()
        sub = torch.zeros((m, cols_width), dtype=torch.float32, device=device)
        sub[mask] = chunk
        out[i0:i1, i0:n] = sub
    # Mirror upper triangle to lower triangle
    out.copy_(out + out.triu(1).T)
    if scale is not None:
        s = scale.flatten().to(device=device, dtype=torch.float32)
        out *= s.unsqueeze(0)
        out *= s.unsqueeze(1)
    return out


def pack_tril_fast(mat: torch.Tensor) -> torch.Tensor:
    """Pack lower triangle of `(n, n)` FP32 tensor into 1D vector on same device."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.device.type == "cuda":
        with torch.cuda.device(mat.device):
            packed = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
            grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
            _pack_tril_kernel[grid](mat.contiguous(), packed, n=n, BLOCK=32)
        return packed
    idx = torch.tril_indices(n, n, device=mat.device)
    return mat[idx[0], idx[1]].contiguous()


def unpack_tril_fast(packed_1d: torch.Tensor, n: int, device: torch.device) -> torch.Tensor:
    """Unpack 1D lower triangle into `(n, n)` FP32 tensor on `device` (strictly upper = 0)."""
    p_dev = packed_1d.to(device=device, dtype=torch.float32)
    out = torch.zeros((n, n), dtype=torch.float32, device=device)
    if _HAS_TRITON and device.type == "cuda":
        with torch.cuda.device(p_dev.device):
            grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
            _unpack_tril_kernel[grid](p_dev.contiguous(), out, n=n, BLOCK=32)
        return out
    idx = torch.tril_indices(n, n, device=device)
    out[idx[0], idx[1]] = p_dev
    return out


def block_tri_diag(packed: torch.Tensor, dim: int, block: int = 64) -> torch.Tensor:
    """Extract the diagonal of a 1D PACK_BLOCK upper-triangular packed matrix."""
    nb = (dim + block - 1) // block
    blocks = packed.view(nb * (nb + 1) // 2, block, block)
    diag_parts: list[torch.Tensor] = []
    start = 0
    for bi in range(nb):
        diag_parts.append(torch.diagonal(blocks[start]))
        start += nb - bi
    return torch.cat(diag_parts, dim=0)[:dim]


def block_tri_scale_diag(
    packed: torch.Tensor, dim: int, scale: torch.Tensor, block: int = 64
) -> None:
    """Apply diagonal congruence scaling D @ H @ D in-place to a PACK_BLOCK upper-tri tensor."""
    nb = (dim + block - 1) // block
    blocks = packed.view(nb * (nb + 1) // 2, block, block)
    b_idx = 0
    for bi in range(nb):
        r0, r1 = bi * block, min(dim, (bi + 1) * block)
        mr = r1 - r0
        s_r = scale[r0:r1].view(mr, 1)
        for bj in range(bi, nb):
            c0, c1 = bj * block, min(dim, (bj + 1) * block)
            mc = c1 - c0
            s_c = scale[c0:c1].view(1, mc)
            blocks[b_idx, :mr, :mc].mul_(s_r).mul_(s_c)
            b_idx += 1


__all__ = [
    "_HAS_TRITON",
    "_PackedSymHandle",
    "_pack_sym_kernel",
    "_pack_tril_kernel",
    "_unpack_sym_scaled_kernel",
    "_unpack_tril_kernel",
    "batched_cholesky_ex",
    "block_tri_diag",
    "block_tri_scale_diag",
    "pack_tril_fast",
    "pack_upper_tri",
    "symmetrize",
    "unpack_sym_fast",
    "unpack_tril_fast",
    "unpack_upper_tri",
    "unpack_upper_tri_maybe",
]
