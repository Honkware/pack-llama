"""EXL3 svh/bilateral autograd, ChunkedSkewedFKL, D-Fisher TR, RoCo, and rollback gating."""

from __future__ import annotations

import math
import os
import threading
import warnings
from collections.abc import Iterable
from typing import Any

import torch

from ..core.contract import VALID_EXL3_BITS
from ..core.specs import POLISH_AUTO_MAX_BPW, POLISH_HARD_DISABLE_BPW
from .loss_stream import (
    _can_use_hgemm,
    prepare_fp16_with_pow2_scale,
    run_unified_chunked_skewed_fkl,
)
from .triton_kernels import _HAS_TRITON, triton_skewed_fkl_chunk_pass2

try:
    import exllamav3_ext

    _HAS_EXLLAMAV3_EXT = hasattr(exllamav3_ext, "reconstruct_had_slice")
    _HAS_HGEMM = hasattr(exllamav3_ext, "hgemm")
    _HAS_HGEMM_RECON = hasattr(exllamav3_ext, "hgemm_recon")
except ImportError:
    exllamav3_ext = None
    _HAS_EXLLAMAV3_EXT = False
    _HAS_HGEMM = False
    _HAS_HGEMM_RECON = False


def should_run_polish(bpw: float, force: bool = False) -> bool:
    """Synergy X3 hard auto-gate for post-refit scale polish.

    - bpw <= 3.0: enabled by default.
    - 3.0 < bpw < 4.0: disabled by default; allowed only with force=True (emits warning).
    - bpw >= 4.0: hard-disabled even when force=True (empirically flat/regressive).
    """
    if bpw >= POLISH_HARD_DISABLE_BPW:
        if force:
            warnings.warn(
                f"Polish is hard-disabled at bpw={bpw:.2f} (>= {POLISH_HARD_DISABLE_BPW:.1f}); ignoring force=True.",
                UserWarning,
                stacklevel=2,
            )
        return False
    if bpw > POLISH_AUTO_MAX_BPW:
        if force:
            warnings.warn(
                f"Forcing polish at bpw={bpw:.2f} (> {POLISH_AUTO_MAX_BPW:.1f}); "
                "ensure held-out rollback gate is active.",
                UserWarning,
                stacklevel=2,
            )
            return True
        return False
    return True


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through FP16 rounding so polish optimizes exact stored FP16 bit patterns."""
    return x.to(torch.float16).to(x.dtype) + (x - x.detach())


def _fwht_128(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Self-contained normalized block Walsh-Hadamard transform along the last dimension."""
    orig_shape = x.shape
    d = orig_shape[-1]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if d % block_size != 0:
        raise ValueError(f"last dim {d} must be divisible by block_size={block_size}")
    y = x.reshape(-1, d // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    return y.reshape(orig_shape) * (block_size**-0.5)


def validate_reconstruct_slice_args(
    unpacked: torch.Tensor,
    w_or_trellis: torch.Tensor,
    suh: torch.Tensor,
    svh_slice: torch.Tensor,
    n_offset: int,
    n_slice: int,
    *,
    k_dim: int,
    n_dim: int,
    k_bits: int = 0,
) -> None:
    """Enforce all 8 reconstruct.cu TORCH_CHECK invariants before slice reconstruction."""
    # 1. unpacked is 2D [K, N_slice] kHalf contiguous.
    if unpacked.ndim != 2 or unpacked.shape != (k_dim, n_slice):
        raise ValueError(
            f"unpacked must have shape ({k_dim}, {n_slice}), got {tuple(unpacked.shape)}"
        )
    if unpacked.dtype != torch.float16 or not unpacked.is_contiguous():
        raise ValueError(
            f"unpacked must be contiguous float16, got {unpacked.dtype} contiguous={unpacked.is_contiguous()}"
        )

    # 2. K, N, N_slice, and n_offset are multiples of 128.
    if k_dim <= 0 or k_dim % 128 != 0:
        raise ValueError(f"K ({k_dim}) must be a positive multiple of 128")
    if n_dim <= 0 or n_dim % 128 != 0:
        raise ValueError(f"N ({n_dim}) must be a positive multiple of 128")
    if n_slice <= 0 or n_slice % 128 != 0:
        raise ValueError(f"N_slice ({n_slice}) must be a positive multiple of 128")
    if n_offset < 0 or n_offset % 128 != 0 or n_offset + n_slice > n_dim:
        raise ValueError(
            f"n_offset ({n_offset}) must be a multiple of 128 with n_offset + N_slice <= N ({n_dim})"
        )

    # 3. suh is 1D [K] contiguous kHalf.
    if (
        suh.ndim != 1
        or suh.shape[0] != k_dim
        or suh.dtype != torch.float16
        or not suh.is_contiguous()
    ):
        raise ValueError(
            f"suh must be contiguous 1D float16 of length {k_dim}, "
            f"got shape={tuple(suh.shape)} dtype={suh.dtype} contiguous={suh.is_contiguous()}"
        )

    # 4. svh_slice is 1D [N_slice] contiguous kHalf (sliced in Python before kernel call).
    if (
        svh_slice.ndim != 1
        or svh_slice.shape[0] != n_slice
        or svh_slice.dtype != torch.float16
        or not svh_slice.is_contiguous()
    ):
        raise ValueError(
            f"svh_slice must be contiguous 1D float16 of length {n_slice}, "
            f"got shape={tuple(svh_slice.shape)} dtype={svh_slice.dtype} contiguous={svh_slice.is_contiguous()}"
        )

    # 5. All tensors live on the same device.
    dev = unpacked.device
    if w_or_trellis.device != dev or suh.device != dev or svh_slice.device != dev:
        raise ValueError(
            "unpacked, weight/trellis, suh, and svh_slice must reside on the same device"
        )

    # 6. Weight/trellis layout check.
    if w_or_trellis.ndim == 3:
        if w_or_trellis.dtype != torch.int16 or not w_or_trellis.is_contiguous():
            raise ValueError("trellis must be contiguous 3D int16")
        if w_or_trellis.shape[0] * 16 != k_dim or w_or_trellis.shape[1] * 16 != n_dim:
            raise ValueError(
                f"trellis shape {tuple(w_or_trellis.shape)} does not match K={k_dim}, N={n_dim}"
            )
        inferred_bits = round(w_or_trellis.shape[2] / 16.0, 2)
        if inferred_bits not in VALID_EXL3_BITS:
            raise ValueError(f"unsupported trellis bitrate {inferred_bits}")
        if k_bits and float(k_bits) != inferred_bits:
            raise ValueError(f"k_bits={k_bits} mismatches trellis inferred bitrate {inferred_bits}")
    elif w_or_trellis.ndim == 2:
        if w_or_trellis.shape != (k_dim, n_dim):
            raise ValueError(
                f"w_rot must have shape ({k_dim}, {n_dim}), got {tuple(w_or_trellis.shape)}"
            )
    else:
        raise ValueError(
            f"w_or_trellis must be 2D [K, N] or 3D trellis, got ndim={w_or_trellis.ndim}"
        )


class EXL3SvhAutograd(torch.autograd.Function):
    """Native compressed-EXL3 forward/backward with frozen suh and trainable svh.

    Matches all 8 reconstruct.cu TORCH_CHECK invariants:
    - unpacked allocated transposed [K, N_slice] kHalf
    - K, N, N_slice, n_offset all divisible by 128
    - svh sliced in Python as svh[n_offset:n_offset+N_slice].contiguous().half()
    Falls back cleanly to pure-PyTorch FWHT when exllamav3_ext is unavailable (CPU tests).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        svh: torch.Tensor,
        suh: torch.Tensor,
        w_or_trellis: torch.Tensor,
        bias: torch.Tensor | None = None,
        slice_cols: int = 2048,
        k_bits: int = 0,
        exl3_linear: Any = None,
    ) -> torch.Tensor:
        k_dim = x.shape[-1]
        n_dim = svh.shape[0]
        if k_dim % 128 != 0 or n_dim % 128 != 0:
            raise ValueError(
                f"EXL3SvhAutograd requires K ({k_dim}) and N ({n_dim}) divisible by 128"
            )
        if slice_cols <= 0 or slice_cols % 128 != 0:
            raise ValueError(f"slice_cols ({slice_cols}) must be a positive multiple of 128")
        if suh.ndim != 1 or suh.shape[0] != k_dim:
            raise ValueError(f"suh must be 1D of length {k_dim}, got {tuple(suh.shape)}")
        if svh.ndim != 1 or svh.shape[0] != n_dim:
            raise ValueError(f"svh must be 1D of length {n_dim}, got {tuple(svh.shape)}")

        suh_f16 = suh.detach().contiguous().half()
        svh_f16 = svh.detach().contiguous().half()
        use_ext = (
            _HAS_EXLLAMAV3_EXT
            and exl3_linear is not None
            and w_or_trellis.ndim == 3
            and w_or_trellis.dtype == torch.int16
            and x.is_cuda
        )

        if use_ext:
            # Native stock LinearEXL3 forward with current FP16 svh.
            with torch.no_grad():
                xc = x.contiguous()
                try:
                    y = exl3_linear.forward(xc, {})
                except TypeError:
                    y = exl3_linear.forward(xc)
            u_saved = torch.empty(0, device=x.device, dtype=torch.float32)
        else:
            if w_or_trellis.ndim != 2 or w_or_trellis.shape != (k_dim, n_dim):
                raise ValueError(
                    f"Pure-PyTorch fallback requires 2D w_rot of shape ({k_dim}, {n_dim}), "
                    f"got {tuple(w_or_trellis.shape)}"
                )
            x32 = x.detach().to(torch.float32)
            x_h = _fwht_128(x32 * suh_f16.to(torch.float32))
            u_saved = _fwht_128(x_h @ w_or_trellis.detach().to(torch.float32))
            y = u_saved * svh_f16.to(torch.float32)
            if bias is not None:
                y = y + bias.detach().to(torch.float16).to(torch.float32)
            y = y.to(x.dtype)

        ctx.save_for_backward(x, suh_f16, svh_f16, w_or_trellis, u_saved)
        ctx.slice_cols = slice_cols
        ctx.k_bits = (
            float(k_bits)
            if k_bits
            else (float(w_or_trellis.shape[2]) / 16.0 if w_or_trellis.ndim == 3 else 0.0)
        )
        ctx.mcg = bool(getattr(exl3_linear, "mcg", False)) if exl3_linear is not None else False
        ctx.mul1 = bool(getattr(exl3_linear, "mul1", True)) if exl3_linear is not None else True
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.use_ext = use_ext
        ctx.k_dim = k_dim
        ctx.n_dim = n_dim
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x, suh_f16, svh_f16, w_or_trellis, u_saved = ctx.saved_tensors
        k_dim: int = ctx.k_dim
        n_dim: int = ctx.n_dim
        slice_cols: int = ctx.slice_cols

        orig_x_shape = x.shape
        x_flat = x.detach().to(torch.float32).reshape(-1, k_dim)
        dy_flat = dy.detach().to(torch.float32).reshape(-1, n_dim)

        dx_flat = torch.zeros_like(x_flat)
        dsvh = torch.zeros((n_dim,), dtype=torch.float32, device=x.device)
        suh32 = None if ctx.use_ext else suh_f16.to(torch.float32)
        max_slice = min(slice_cols, n_dim)
        unpacked_buf = torch.empty((k_dim * max_slice,), dtype=torch.float16, device=x.device)
        ones_buf = (
            torch.ones((max_slice,), dtype=torch.float16, device=x.device) if ctx.use_ext else None
        )

        for n_offset in range(0, n_dim, slice_cols):
            n_slice = min(slice_cols, n_dim - n_offset)
            # Mandatory Python-side slicing before reconstruct_had_slice.
            svh_slice = svh_f16[n_offset : n_offset + n_slice].contiguous().half()
            unpacked = unpacked_buf[: k_dim * n_slice].view(k_dim, n_slice)
            validate_reconstruct_slice_args(
                unpacked,
                w_or_trellis,
                suh_f16,
                svh_slice,
                n_offset,
                n_slice,
                k_dim=k_dim,
                n_dim=n_dim,
                k_bits=ctx.k_bits,
            )

            dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
            if ctx.use_ext:
                # Reconstruct unit-svh slice ONCE into reused buffer for both dx and dsvh.
                assert ones_buf is not None
                ones_slice = ones_buf[:n_slice]
                exllamav3_ext.reconstruct_had_slice(
                    unpacked,
                    w_or_trellis,
                    suh_f16,
                    ones_slice,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                w_unit32 = unpacked.to(torch.float32)
                svh_slice32 = svh_slice.to(torch.float32)
                dx_flat.add_((dy_slice * svh_slice32) @ w_unit32.T)
                u_slice = x_flat @ w_unit32
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)
            else:
                assert suh32 is not None
                w_rot_slice = w_or_trellis[:, n_offset : n_offset + n_slice].to(torch.float32)
                # H_128 is block-diagonal with block size 128, so it commutes with 128-aligned column slicing.
                w_had = _fwht_128(_fwht_128(w_rot_slice).T).T
                w_unit_slice = suh32.unsqueeze(1) * w_had
                w_full_slice = w_unit_slice * svh_slice.to(torch.float32).unsqueeze(0)
                unpacked.copy_(w_full_slice.to(torch.float16))
                dx_flat.add_(dy_slice @ w_full_slice.T)
                u_slice = u_saved.reshape(-1, n_dim)[:, n_offset : n_offset + n_slice]
                dsvh[n_offset : n_offset + n_slice] = (dy_slice * u_slice).sum(dim=0)

        dx = dx_flat.reshape(orig_x_shape).to(x.dtype)
        dsvh_out = dsvh.to(svh_f16.dtype if svh_f16.dtype == x.dtype else torch.float32)
        dbias = dy_flat.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        # suh is strictly frozen (None gradient).
        return dx, dsvh_out, None, None, dbias, None, None, None


def exl3_svh_linear(
    x: torch.Tensor,
    svh: torch.Tensor,
    suh: torch.Tensor,
    w_or_trellis: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    slice_cols: int = 2048,
    k_bits: int = 0,
    exl3_linear: Any = None,
) -> torch.Tensor:
    """Apply EXL3SvhAutograd with frozen suh and trainable svh."""
    return EXL3SvhAutograd.apply(x, svh, suh, w_or_trellis, bias, slice_cols, k_bits, exl3_linear)


def ste_bf16(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator simulating BF16 storage rounding during forward."""
    return x + (x.to(torch.bfloat16).to(x.dtype) - x).detach()


_EXT_SCRATCH_FWD: dict[tuple[int, int], torch.Tensor] = {}
_EXT_SCRATCH_BWD: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_EXT_SCRATCH_BWD_WORK: dict[tuple[int, int, int, int, int], dict[str, torch.Tensor]] = {}
_CUDA_BF16_OK: bool | None = None
_L2_CACHE_BYTES: dict[int, int] = {}


def clear_autograd_scratch_caches() -> None:
    """Release cached EXL3 autograd scratch tensors after Stage-5 polish finishes."""
    _EXT_SCRATCH_FWD.clear()
    _EXT_SCRATCH_BWD.clear()
    _EXT_SCRATCH_BWD_WORK.clear()


def _cuda_bf16_supported() -> bool:
    global _CUDA_BF16_OK
    if _CUDA_BF16_OK is None:
        _CUDA_BF16_OK = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return _CUDA_BF16_OK


def compute_l2_slice_cols(
    k_dim: int,
    *,
    l2_cache_bytes: int | None = None,
    device: torch.device | None = None,
    max_slice_cols: int = 2048,
    l2_fraction: float = 0.77,
) -> int:
    """Compute L2-cache-aware column slice width aligned to 128 for FP16 [K, slice_cols] weights.

    Respects the PACK_LLAMA_SLICE_COLS environment variable override when set.
    With l2_fraction=0.77, keeps K=6656 at 2048 and K=19968 at 768 (A100 40 MB),
    896 (H100 50 MB), and 2048 (B200 126 MB).
    """
    env_raw = os.environ.get("PACK_LLAMA_SLICE_COLS", "").strip()
    if env_raw:
        try:
            env_val = int(env_raw)
            if env_val > 0:
                return max(128, (env_val // 128) * 128)
        except ValueError:
            pass  # ignore: malformed PACK_LLAMA_SLICE_COLS falls back to L2 auto sizing

    l2_bytes = 0 if l2_cache_bytes is None else int(l2_cache_bytes)
    if (
        l2_cache_bytes is None
        and torch.cuda.is_available()
        and (device is None or device.type == "cuda")
    ):
        dev_idx = (
            device.index
            if (device is not None and device.index is not None)
            else torch.cuda.current_device()
        )
        cached = _L2_CACHE_BYTES.get(dev_idx)
        if cached is None:
            props = torch.cuda.get_device_properties(dev_idx)
            cached = int(getattr(props, "L2_cache_size", 0) or 0)
            _L2_CACHE_BYTES[dev_idx] = cached
        l2_bytes = cached

    if l2_bytes <= 0:
        return max(128, (int(max_slice_cols) // 128) * 128)
    budget = int(l2_bytes * float(l2_fraction))
    raw_cols = (budget // (2 * max(1, int(k_dim)))) // 128 * 128
    return max(128, min(int(max_slice_cols), int(raw_cols)))


def _get_bwd_work_bufs(
    device: torch.device,
    tile_r: int,
    k_dim: int,
    max_slice: int,
) -> dict[str, torch.Tensor]:
    """Pre-allocated reusable FP16/FP32 scratch buffers for EXL3BilateralAutograd backward."""
    dev_idx = device.index if device.index is not None else 0
    tid = threading.get_ident()
    stream_id = (
        int(torch.cuda.current_stream(device).cuda_stream)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0
    )
    key = (dev_idx, tid, stream_id, int(k_dim), int(max_slice))
    bufs = _EXT_SCRATCH_BWD_WORK.get(key)
    if bufs is None or bufs["u_f32"].device != device:
        bufs = {}
        _EXT_SCRATCH_BWD_WORK[key] = bufs
    need_u = int(tile_r) * int(max_slice)
    need_gx = int(tile_r) * int(k_dim)
    if "u_f32" not in bufs or bufs["u_f32"].numel() < need_u:
        bufs["u_f32"] = torch.empty((need_u,), dtype=torch.float32, device=device)
    if "gx_f32" not in bufs or bufs["gx_f32"].numel() < need_gx:
        bufs["gx_f32"] = torch.empty((need_gx,), dtype=torch.float32, device=device)
    if "dy_f16" not in bufs or bufs["dy_f16"].numel() < need_u:
        bufs["dy_f16"] = torch.empty((need_u,), dtype=torch.float16, device=device)
    return bufs


class EXL3BilateralAutograd(torch.autograd.Function):
    """Native compressed-EXL3 forward/backward with trainable suh, svh, and optional bias.

    Forward uses the fused FP16 reconstruct_had_slice + hgemm_recon path (no INT8 prefill
    noise, no mutation of exl3_linear buffers, works for both FP16 suh/svh and packed su/sv).
    Backward performs a single reconstruct_had_slice(ones_k, ones_n) per L2-sized column slice
    with reused scratch buffers and FP16->FP32 hgemm Tensor Cores (zero w_had.to(bf16) copy).
    Falls back cleanly to pure-PyTorch FWHT on CPU.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        w_or_trellis: torch.Tensor,
        bias: torch.Tensor | None = None,
        slice_cols: int = 2048,
        k_bits: float = 0.0,
        exl3_linear: Any = None,
    ) -> torch.Tensor:
        k_dim = x.shape[-1]
        n_dim = svh.shape[0]
        if k_dim % 128 != 0 or n_dim % 128 != 0:
            raise ValueError(
                f"EXL3BilateralAutograd requires K ({k_dim}) and N ({n_dim}) divisible by 128"
            )
        if slice_cols <= 0 or slice_cols % 128 != 0:
            raise ValueError(f"slice_cols ({slice_cols}) must be a positive multiple of 128")
        if suh.ndim != 1 or suh.shape[0] != k_dim:
            raise ValueError(f"suh must be 1D of length {k_dim}, got {tuple(suh.shape)}")
        if svh.ndim != 1 or svh.shape[0] != n_dim:
            raise ValueError(f"svh must be 1D of length {n_dim}, got {tuple(svh.shape)}")

        l2_cols = compute_l2_slice_cols(k_dim, device=x.device)
        if os.environ.get("PACK_LLAMA_SLICE_COLS", "").strip() or slice_cols <= 0:
            eff_slice_cols = l2_cols
        else:
            eff_slice_cols = min(int(slice_cols), l2_cols)
        suh_f16 = suh.detach().contiguous().half()
        svh_f16 = svh.detach().contiguous().half()
        eff_k_bits = (
            float(k_bits)
            if k_bits
            else (float(w_or_trellis.shape[2]) / 16.0 if w_or_trellis.ndim == 3 else 0.0)
        )
        mcg = bool(getattr(exl3_linear, "mcg", False)) if exl3_linear is not None else False
        mul1 = bool(getattr(exl3_linear, "mul1", True)) if exl3_linear is not None else True
        use_ext = (
            _HAS_EXLLAMAV3_EXT
            and w_or_trellis.ndim == 3
            and w_or_trellis.dtype == torch.int16
            and x.is_cuda
        )

        if use_ext:
            # Exact fused FP16 path matching LinearEXL3.reconstruct_hgemm (no INT8 prefill noise,
            # no mutation of exl3_linear buffers, works for both FP16 suh/svh and packed su/sv).
            x_2d = x.detach().to(torch.float16).reshape(-1, k_dim).contiguous()
            y_2d = torch.empty((x_2d.shape[0], n_dim), dtype=torch.float16, device=x.device)
            fwd_numel = k_dim * min(eff_slice_cols, n_dim)
            fwd_key = (x.device.index if x.device.index is not None else 0, fwd_numel)
            w_buf = _EXT_SCRATCH_FWD.get(fwd_key)
            if w_buf is None or w_buf.device != x.device:
                w_buf = torch.empty((fwd_numel,), dtype=torch.float16, device=x.device)
                _EXT_SCRATCH_FWD[fwd_key] = w_buf
            for n_offset in range(0, n_dim, eff_slice_cols):
                n_slice = min(eff_slice_cols, n_dim - n_offset)
                w_slice = w_buf[: k_dim * n_slice].view(k_dim, n_slice)
                svh_slice = svh_f16[n_offset : n_offset + n_slice].contiguous()
                exllamav3_ext.reconstruct_had_slice(
                    w_slice,
                    w_or_trellis,
                    suh_f16,
                    svh_slice,
                    eff_k_bits,
                    mcg,
                    mul1,
                    int(n_offset),
                )
                y_slice = y_2d[:, n_offset : n_offset + n_slice]
                if _HAS_HGEMM_RECON:
                    exllamav3_ext.hgemm_recon(x_2d, w_slice, y_slice)
                else:
                    torch.matmul(x_2d, w_slice, out=y_slice)
            if bias is not None:
                y_2d = y_2d + bias.detach().to(torch.float16)
            y = y_2d.reshape(*x.shape[:-1], n_dim).to(x.dtype)
            u_saved = torch.empty(0, device=x.device, dtype=torch.float32)
        else:
            if w_or_trellis.ndim != 2 or w_or_trellis.shape != (k_dim, n_dim):
                raise ValueError(
                    f"Pure-PyTorch fallback requires 2D w_rot of shape ({k_dim}, {n_dim}), "
                    f"got {tuple(w_or_trellis.shape)}"
                )
            x32 = x.detach().to(torch.float32)
            x_h = _fwht_128(x32 * suh_f16.to(torch.float32))
            u_saved = _fwht_128(x_h @ w_or_trellis.detach().to(torch.float32))
            y = u_saved * svh_f16.to(torch.float32)
            if bias is not None:
                y = y + bias.detach().to(torch.float16).to(torch.float32)
            y = y.to(x.dtype)

        # Keep frozen w_or_trellis outside save_for_backward so inference-mode EXL3 trellis buffers work.
        ctx.save_for_backward(x, suh_f16, svh_f16, u_saved)
        ctx.w_or_trellis = w_or_trellis
        ctx.slice_cols = eff_slice_cols
        ctx.k_bits = eff_k_bits
        ctx.mcg = mcg
        ctx.mul1 = mul1
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.suh_dtype = suh.dtype
        ctx.svh_dtype = svh.dtype
        ctx.use_ext = use_ext
        ctx.k_dim = k_dim
        ctx.n_dim = n_dim
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x, suh_f16, svh_f16, u_saved = ctx.saved_tensors
        w_or_trellis = ctx.w_or_trellis
        k_dim: int = ctx.k_dim
        n_dim: int = ctx.n_dim
        slice_cols: int = ctx.slice_cols

        need_dx = bool(ctx.needs_input_grad[0])
        need_suh = bool(ctx.needs_input_grad[1])
        need_svh = bool(ctx.needs_input_grad[2])
        need_gx = need_dx or need_suh

        orig_x_shape = x.shape
        dy_flat = dy.detach().to(torch.float32).reshape(-1, n_dim)
        dbias = dy_flat.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None
        if not (need_gx or need_svh):
            return (None, None, None, None, dbias, None, None, None)

        x_flat = x.detach().to(torch.float32).reshape(-1, k_dim)
        fuse_suh_bwd = bool(ctx.use_ext and not need_suh)
        suh32 = suh_f16.to(torch.float32) if (not fuse_suh_bwd and (need_svh or need_dx)) else None
        svh32 = svh_f16.to(torch.float32) if need_gx else None
        if fuse_suh_bwd:
            x_s = x_flat if need_svh else None
        else:
            x_s = (x_flat * suh32) if (need_svh and suh32 is not None) else None
        gx_s = torch.zeros_like(x_flat) if need_gx else None
        dsvh = torch.zeros((n_dim,), dtype=torch.float32, device=x.device) if need_svh else None

        if ctx.use_ext:
            max_slice = min(slice_cols, n_dim)
            n_rows_total = int(dy_flat.shape[0])
            tile_r = min(2048, max(1, n_rows_total))
            bwd_key = (x.device.index if x.device.index is not None else 0, k_dim, max_slice)
            bwd_entry = _EXT_SCRATCH_BWD.get(bwd_key)
            if bwd_entry is None or bwd_entry[0].device != x.device:
                bwd_entry = (
                    torch.ones((k_dim,), dtype=torch.float16, device=x.device),
                    torch.ones((max_slice,), dtype=torch.float16, device=x.device),
                    torch.empty((k_dim * max_slice,), dtype=torch.float16, device=x.device),
                )
                _EXT_SCRATCH_BWD[bwd_key] = bwd_entry
            ones_k, ones_buf, w_buf = bwd_entry
            work_bufs = _get_bwd_work_bufs(x.device, tile_r, k_dim, max_slice)
            k_scale_bwd = suh_f16 if fuse_suh_bwd else ones_k
            use_hgemm = _can_use_hgemm(x.device, ext_mod=exllamav3_ext)
            x_s_f16: torch.Tensor | None = None
            x_scale = 1.0
            if x_s is not None and (use_hgemm or _cuda_bf16_supported()):
                x_s_f16, x_scale = prepare_fp16_with_pow2_scale(x_s)
            use_transposed_gx = bool(use_hgemm and need_gx and n_rows_total < k_dim)
            gx_s_t = (
                torch.zeros((k_dim, n_rows_total), dtype=torch.float32, device=x.device)
                if use_transposed_gx
                else None
            )

            for n_offset in range(0, n_dim, slice_cols):
                n_slice = min(slice_cols, n_dim - n_offset)
                ones_n = ones_buf[:n_slice]
                w_had = w_buf[: k_dim * n_slice].view(k_dim, n_slice)
                exllamav3_ext.reconstruct_had_slice(
                    w_had,
                    w_or_trellis,
                    k_scale_bwd,
                    ones_n,
                    float(ctx.k_bits),
                    bool(ctx.mcg),
                    bool(ctx.mul1),
                    int(n_offset),
                )
                dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
                if use_hgemm:
                    # FP16->FP32 Tensor Core hgemm directly on w_had (zero w_had.to(bf16) copy).
                    if need_svh and dsvh is not None and x_s_f16 is not None:
                        dsvh_acc = torch.zeros((n_slice,), dtype=torch.float32, device=x.device)
                        n_rows_x = int(x_s_f16.shape[0])
                        for r0 in range(0, n_rows_x, tile_r):
                            r1 = min(r0 + tile_r, n_rows_x)
                            r_len = r1 - r0
                            u_tile = work_bufs["u_f32"][: r_len * n_slice].view(r_len, n_slice)
                            exllamav3_ext.hgemm(x_s_f16[r0:r1], w_had, u_tile)
                            if x_scale != 1.0:
                                u_tile.mul_(x_scale)
                            dsvh_acc.add_((dy_slice[r0:r1] * u_tile).sum(dim=0))
                        dsvh[n_offset : n_offset + n_slice] = dsvh_acc
                    if need_gx and gx_s is not None and svh32 is not None:
                        dy_s_all = dy_slice * svh32[n_offset : n_offset + n_slice]
                        dy_s_f16_all, dy_scale = prepare_fp16_with_pow2_scale(dy_s_all)
                        if use_transposed_gx and gx_s_t is not None:
                            for r0 in range(0, n_rows_total, tile_r):
                                r1 = min(r0 + tile_r, n_rows_total)
                                r_len = r1 - r0
                                dy_t = work_bufs["dy_f16"][: n_slice * r_len].view(n_slice, r_len)
                                dy_t.copy_(dy_s_f16_all[r0:r1].T)
                                gx_t_tile = work_bufs["gx_f32"][: k_dim * r_len].view(k_dim, r_len)
                                exllamav3_ext.hgemm(w_had, dy_t, gx_t_tile)
                                gx_s_t[:, r0:r1].add_(gx_t_tile, alpha=dy_scale)
                        else:
                            w_had_t = w_had.T.contiguous()
                            for r0 in range(0, n_rows_total, tile_r):
                                r1 = min(r0 + tile_r, n_rows_total)
                                r_len = r1 - r0
                                gx_tile = work_bufs["gx_f32"][: r_len * k_dim].view(r_len, k_dim)
                                exllamav3_ext.hgemm(dy_s_f16_all[r0:r1], w_had_t, gx_tile)
                                gx_s[r0:r1].add_(gx_tile, alpha=dy_scale)
                elif _cuda_bf16_supported():
                    # Fallback when hgemm is absent: use w_had directly in FP16 (no w_had.to(bf16)).
                    if need_svh and dsvh is not None and x_s_f16 is not None:
                        dsvh_acc = torch.zeros((n_slice,), dtype=torch.float32, device=x.device)
                        n_rows_x = int(x_s_f16.shape[0])
                        for r0 in range(0, n_rows_x, tile_r):
                            r1 = min(r0 + tile_r, n_rows_x)
                            u_tile = (x_s_f16[r0:r1] @ w_had).float()
                            if x_scale != 1.0:
                                u_tile.mul_(x_scale)
                            dsvh_acc.add_((dy_slice[r0:r1] * u_tile).sum(dim=0))
                        dsvh[n_offset : n_offset + n_slice] = dsvh_acc
                    if need_gx and gx_s is not None and svh32 is not None:
                        dy_s_all = dy_slice * svh32[n_offset : n_offset + n_slice]
                        dy_s_f16_all, dy_scale = prepare_fp16_with_pow2_scale(dy_s_all)
                        for r0 in range(0, n_rows_total, tile_r):
                            r1 = min(r0 + tile_r, n_rows_total)
                            gx_tile = (dy_s_f16_all[r0:r1] @ w_had.T).float()
                            gx_s[r0:r1].add_(gx_tile, alpha=dy_scale)
                else:
                    w_had32 = w_had.to(torch.float32)
                    if need_svh and dsvh is not None and x_s is not None:
                        dsvh[n_offset : n_offset + n_slice] = (dy_slice * (x_s @ w_had32)).sum(
                            dim=0
                        )
                    if need_gx and gx_s is not None and svh32 is not None:
                        dy_s = dy_slice * svh32[n_offset : n_offset + n_slice]
                        gx_s.add_(dy_s @ w_had32.T)

            if use_transposed_gx and gx_s_t is not None:
                gx_s = gx_s_t.T.contiguous()
        else:
            u_flat = u_saved.reshape(-1, n_dim) if need_svh else None
            for n_offset in range(0, n_dim, slice_cols):
                n_slice = min(slice_cols, n_dim - n_offset)
                dy_slice = dy_flat[:, n_offset : n_offset + n_slice]
                if need_svh and dsvh is not None and u_flat is not None:
                    dsvh[n_offset : n_offset + n_slice] = (
                        dy_slice * u_flat[:, n_offset : n_offset + n_slice]
                    ).sum(dim=0)
                if need_gx and gx_s is not None and svh32 is not None:
                    w_rot_slice = w_or_trellis[:, n_offset : n_offset + n_slice].to(torch.float32)
                    w_had32 = _fwht_128(_fwht_128(w_rot_slice).T).T
                    dy_s = dy_slice * svh32[n_offset : n_offset + n_slice]
                    gx_s = gx_s + dy_s @ w_had32.T

        dsuh_out = (
            (gx_s * x_flat).sum(dim=0).to(ctx.suh_dtype)
            if (need_suh and gx_s is not None)
            else None
        )
        if need_dx and gx_s is not None:
            if fuse_suh_bwd:
                dx_out = gx_s.reshape(orig_x_shape).to(x.dtype)
            elif suh32 is not None:
                dx_out = (gx_s * suh32).reshape(orig_x_shape).to(x.dtype)
            else:
                dx_out = None
        else:
            dx_out = None
        dsvh_out = dsvh.to(ctx.svh_dtype) if (need_svh and dsvh is not None) else None
        return (dx_out, dsuh_out, dsvh_out, None, dbias, None, None, None)


def exl3_bilateral_linear(
    x: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    w_or_trellis: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    slice_cols: int = 2048,
    k_bits: float = 0.0,
    exl3_linear: Any = None,
) -> torch.Tensor:
    """Apply EXL3BilateralAutograd with trainable suh, svh, and optional bias."""
    return EXL3BilateralAutograd.apply(
        x, suh, svh, w_or_trellis, bias, slice_cols, k_bits, exl3_linear
    )


class _ChunkedSkewedFKLFn(torch.autograd.Function):
    """Exact 2-pass vocab-chunked skewed forward KL with softcap, log-Huber, and confidence weighting."""

    @staticmethod
    def forward(
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        alpha: float,
        temperature: float,
        chunk_size: int,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
        huber_delta: float = 0.0,
        conf_gamma: float = 0.0,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        loss, grad_h = run_unified_chunked_skewed_fkl(
            h_student,
            h_teacher,
            lm_head_weight,
            token_weights=None,
            alpha=alpha,
            temperature=temperature,
            chunk_size=chunk_size,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            need_grad=True,
            triton_pass2_fn=triton_skewed_fkl_chunk_pass2 if _HAS_TRITON else None,
            ext_mod=exllamav3_ext,
        )
        assert grad_h is not None
        ctx.save_for_backward(grad_h.reshape(orig_shape).to(h_student.dtype))
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        return (
            grad_h * grad_out.to(grad_h.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked skewed forward KL D_KL(p || a*p + (1-a)*q) with softcap & B-CDMP weighting."""
    return _ChunkedSkewedFKLFn.apply(
        h_student,
        h_teacher,
        lm_head_weight,
        alpha,
        temperature,
        chunk_size,
        output_multiplier,
        final_logit_softcapping,
        huber_delta,
        conf_gamma,
    )


def topk_cakld_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    *,
    topk: int = 1000,
    temperature: float = 1.0,
    mode: str = "cakld",
    target_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-k truncated KL or Contextual Asymmetric KL (CAKLD) on teacher top-k support.

    When `mode == "fkl"`, computes exact renormalized forward KL `D_KL(p_top || q_top)`.
    When `mode == "cakld"`, computes `conf * D_KL(q_top || p_top) + (1 - conf) * D_KL(p_top || q_top)`,
    where `conf` is the teacher probability of the gold token (or max teacher prob if `target_ids` is None).
    """
    t_f = logits_teacher.detach().float() / float(temperature)
    s_f = logits_student.float() / float(temperature)
    vocab = int(t_f.shape[-1])
    k = min(vocab, max(1, int(topk)))
    if k < vocab:
        t_vals, idx = torch.topk(t_f, k, dim=-1)
        s_vals = torch.gather(s_f, -1, idx)
    else:
        t_vals = t_f
        s_vals = s_f

    log_p = torch.log_softmax(t_vals, dim=-1)
    log_q = torch.log_softmax(s_vals, dim=-1)
    p = log_p.exp()
    fkl = (p * (log_p - log_q)).sum(dim=-1)
    if mode == "fkl":
        return fkl.mean()
    if mode != "cakld":
        raise ValueError(f"Unsupported mode {mode!r}; expected 'fkl' or 'cakld'")

    q = log_q.exp()
    rkl = (q * (log_q - log_p)).sum(dim=-1)
    if target_ids is not None:
        # Teacher probability on gold token over full vocab (computed cheaply via logsumexp)
        lse = torch.logsumexp(t_f, dim=-1)
        gold_logit = torch.gather(t_f, -1, target_ids.unsqueeze(-1)).squeeze(-1)
        conf = (gold_logit - lse).exp().clamp(0.0, 1.0)
    else:
        conf = p.max(dim=-1).values.clamp(0.0, 1.0)
    return (conf * rkl + (1.0 - conf) * fkl).mean()


class DiagonalFisherTrustRegion(torch.optim.Optimizer):
    """Synergy X3 Diagonal-Fisher Trust-Region optimizer with STE FP16 rounding.

    Uses EMA diagonal Fisher preconditioning with damping (damp=5e-3), L2 trust-region
    radius clipping (tr_radius=0.03), and FP32 master weights projected to exact FP16 bit patterns.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        *,
        damp: float = 5e-3,
        tr_radius: float = 0.03,
        lr: float = 1.0,
        fisher_beta: float = 0.9,
        ste_fp16_round: bool = True,
    ) -> None:
        if damp <= 0.0:
            raise ValueError(f"damp must be > 0, got {damp}")
        if tr_radius <= 0.0:
            raise ValueError(f"tr_radius must be > 0, got {tr_radius}")
        defaults = {
            "damp": damp,
            "tr_radius": tr_radius,
            "lr": lr,
            "fisher_beta": fisher_beta,
            "ste_fp16_round": ste_fp16_round,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            damp: float = group["damp"]
            tr_radius: float = group["tr_radius"]
            lr: float = group["lr"]
            beta: float = group["fisher_beta"]
            ste_round: bool = group["ste_fp16_round"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(torch.float32)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["fisher"] = torch.zeros_like(g)
                    state["master"] = p.detach().to(torch.float32).clone()

                state["step"] += 1
                f_ema: torch.Tensor = state["fisher"]
                master: torch.Tensor = state["master"]

                if beta > 0.0:
                    f_ema.mul_(beta).addcmul_(g, g, value=1.0 - beta)
                    f_hat = f_ema / (1.0 - beta ** state["step"])
                else:
                    f_ema.copy_(g * g)
                    f_hat = f_ema

                delta = -lr * g / (f_hat + damp)
                ref_norm = max(float(torch.linalg.norm(master).item()), 1e-6)
                step_norm = float(torch.linalg.norm(delta).item())
                max_step = tr_radius * ref_norm
                if step_norm > max_step and step_norm > 0.0:
                    delta.mul_(max_step / step_norm)

                master.add_(delta)
                if ste_round:
                    p.copy_(master.to(torch.float16).to(p.dtype))
                else:
                    p.copy_(master.to(p.dtype))

        return loss


def apply_roco_projection(
    grad: torch.Tensor,
    router_jacobian: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project gradient onto the exact null-space of router_jacobian for 0% direct router flips."""
    orig_shape = grad.shape
    orig_dtype = grad.dtype
    g64 = grad.detach().to(torch.float64)
    j64 = router_jacobian.detach().to(torch.float64)

    if j64.ndim == 1:
        j64 = j64.unsqueeze(0)
    if j64.ndim != 2:
        raise ValueError(f"router_jacobian must be 1D or 2D [E, D], got shape {tuple(j64.shape)}")

    d_dim = j64.shape[1]
    if g64.ndim == 1:
        if g64.shape[0] != d_dim:
            raise ValueError(f"grad length {g64.shape[0]} != router_jacobian dim {d_dim}")
        g_mat = g64.unsqueeze(0)
    else:
        if g64.shape[-1] != d_dim:
            raise ValueError(f"grad last dim {g64.shape[-1]} != router_jacobian dim {d_dim}")
        g_mat = g64.reshape(-1, d_dim)

    if j64.shape[0] == 0 or float(j64.abs().max().item()) == 0.0:
        return grad.clone()

    _, s, vh = torch.linalg.svd(j64, full_matrices=False)
    tol = eps * float(s[0].item())
    basis = vh[s > tol]
    if basis.shape[0] == 0:
        return grad.clone()

    proj = g_mat - (g_mat @ basis.T) @ basis
    return proj.reshape(orig_shape).to(orig_dtype)


def _extract_kld_metric(metrics: dict[str, float], aliases: tuple[str, ...], label: str) -> float:
    for key in aliases:
        if key in metrics:
            return float(metrics[key])
    raise KeyError(f"missing required KLD metric {label!r} (tried {aliases})")


def evaluate_polish_rollback(
    before_kld: dict[str, float],
    after_kld: dict[str, float],
    max_p99_regress: float = 0.03,
    max_med_regress: float = 0.0,
) -> tuple[bool, str]:
    """Strict held-out Mean + Med + p99 rollback gate for post-refit polish."""
    b_mean = _extract_kld_metric(before_kld, ("mean", "kld_mean", "wiki2_mean_kl"), "mean")
    b_med = _extract_kld_metric(before_kld, ("med", "median", "kld_median", "wiki2_med_kl"), "med")
    b_p99 = _extract_kld_metric(before_kld, ("p99", "kld_p99", "chat_p99_kl"), "p99")

    a_mean = _extract_kld_metric(after_kld, ("mean", "kld_mean", "wiki2_mean_kl"), "mean")
    a_med = _extract_kld_metric(after_kld, ("med", "median", "kld_median", "wiki2_med_kl"), "med")
    a_p99 = _extract_kld_metric(after_kld, ("p99", "kld_p99", "chat_p99_kl"), "p99")

    if not all(math.isfinite(v) for v in (a_mean, a_med, a_p99)):
        return False, "rejected: non-finite post-polish KLD metric"

    p99_limit = b_p99 * (1.0 + max_p99_regress)
    if b_p99 > 0.0 and a_p99 > p99_limit:
        pct = 100.0 * (a_p99 / b_p99 - 1.0)
        return (
            False,
            f"rejected: p99 regressed +{pct:.2f}% (> {max_p99_regress * 100.0:.1f}% limit)",
        )

    if a_mean > b_mean:
        return False, f"rejected: mean KLD regressed ({b_mean:.5g} -> {a_mean:.5g})"

    med_tol = max(0.0, float(max_med_regress))
    med_limit = b_med * (1.0 + med_tol) if b_med > 0.0 else b_med
    if a_med > med_limit:
        return False, f"rejected: median KLD regressed ({b_med:.5g} -> {a_med:.5g})"

    return (
        True,
        f"accepted: mean {b_mean:.5g}->{a_mean:.5g}, med {b_med:.5g}->{a_med:.5g}, p99 {b_p99:.5g}->{a_p99:.5g}",
    )
