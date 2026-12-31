"""GPU upper-triangular Hessian packing, SYRK accumulation, and linear blending."""

from __future__ import annotations

import importlib
import os
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ..core.sym_ops import _HAS_TRITON, _pack_sym_kernel, triton

SyrkStreamingFn = Callable[[torch.Tensor, torch.Tensor, int, int], bool | None]
_EXTERNAL_BF16_SYRK_FN: SyrkStreamingFn | None = None
_EXT_SYRK_PROBED: bool = False


def register_bf16_syrk_kernel(fn: SyrkStreamingFn | None) -> None:
    """Register (or clear with None) an external BF16->FP32 on-GPU streaming SYRK kernel."""
    global _EXTERNAL_BF16_SYRK_FN, _EXT_SYRK_PROBED
    _EXTERNAL_BF16_SYRK_FN = fn
    _EXT_SYRK_PROBED = True


def get_bf16_syrk_kernel() -> SyrkStreamingFn | None:
    """Return registered or auto-discovered compiled BF16->FP32 streaming SYRK helper, if available."""
    global _EXTERNAL_BF16_SYRK_FN, _EXT_SYRK_PROBED
    if _EXTERNAL_BF16_SYRK_FN is not None or _EXT_SYRK_PROBED:
        return _EXTERNAL_BF16_SYRK_FN
    _EXT_SYRK_PROBED = True
    try:
        fast_ops = importlib.import_module("pack_llama.ldlq.fast_ops")
        fast_syrk = getattr(fast_ops, "syrk_upper_bf16_f32_add_", None)
        if callable(fast_syrk):

            def _wrapped_fast_syrk(
                d: torch.Tensor, mat: torch.Tensor, block_cols: int, _token_chunk: int
            ) -> bool:
                if not d.is_cuda:
                    return False
                fast_syrk(d, mat, block_cols=int(block_cols))
                return True

            _EXTERNAL_BF16_SYRK_FN = _wrapped_fast_syrk
            return _EXTERNAL_BF16_SYRK_FN
    except ImportError:
        pass
    for mod_name in ("pack_llama_kernels", "exllamav3_ext"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "syrk_upper_bf16_f32_add_", None)
        if callable(fn):
            _EXTERNAL_BF16_SYRK_FN = fn
            return _EXTERNAL_BF16_SYRK_FN
    return None


def pack_sym_gpu(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(n, n)` FP32 tensor into 1D row-major upper triangle."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.is_cuda:
        with torch.cuda.device(mat.device):
            out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
            grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
            _pack_sym_kernel[grid](mat.contiguous(), out, n=n, BLOCK=32)
        return out
    # Pure PyTorch row-chunked fallback
    out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
    offset = 0
    row_block = 512
    for i0 in range(0, n, row_block):
        i1 = min(n, i0 + row_block)
        m = i1 - i0
        cnt = m * n - (i0 + i1 - 1) * m // 2
        cols_width = n - i0
        mask = torch.ones((m, cols_width), dtype=torch.bool, device=mat.device).triu_()
        out[offset : offset + cnt] = mat[i0:i1, i0:n][mask]
        offset += cnt
    return out


def syrk_upper_cublas_add_(
    d_f32: torch.Tensor, mat: torch.Tensor, *, block_cols: int = 2560
) -> None:
    """Accumulate upper-triangular blocks of `d_f32.T @ d_f32` into `mat` using cuBLAS TF32.

    Computes only upper-triangular column blocks `j >= i` (~44% fewer FLOPs than full
    `mat.addmm_(d_f32.T, d_f32)` while keeping 100% cuBLAS Tensor Core utilization).
    """
    n = d_f32.shape[1]
    if n <= block_cols:
        mat.addmm_(d_f32.T, d_f32)
        return
    for i0 in range(0, n, block_cols):
        i1 = min(n, i0 + block_cols)
        di_t = d_f32[:, i0:i1].T
        mat[i0:i1, i0:n].addmm_(di_t, d_f32[:, i0:n])


def mix_hessians(
    dir_a: str | Path,
    weight_a: float,
    dir_b: str | Path,
    weight_b: float,
    out_dir: str | Path,
    *,
    workers: int = 8,
) -> int:
    """Linearly combine two unweighted YAQA Hessian directories: `w_a * A + w_b * B`.

    Both directories must contain matching `<key>.safetensors` files with `hout`
    (packed or dense) and optional `hout_diag`. Runs in parallel across CPU workers.
    """
    from safetensors.torch import load_file, save_file

    pa = Path(dir_a)
    pb = Path(dir_b)
    po = Path(out_dir)
    po.mkdir(parents=True, exist_ok=True)

    files_a = sorted(pa.glob("*.safetensors"))
    if not files_a:
        raise FileNotFoundError(f"No .safetensors files found in {pa}")

    def _blend_one(fa: Path) -> str:
        fb = pb / fa.name
        if not fb.is_file():
            raise FileNotFoundError(f"Missing matching Hessian file in dir_b: {fb}")
        ta = load_file(str(fa), device="cpu")
        tb = load_file(str(fb), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        for k in ta:
            if k in tb:
                out_tensors[k] = (
                    ta[k].float() * float(weight_a) + tb[k].float() * float(weight_b)
                ).contiguous()
            else:
                out_tensors[k] = ta[k]
        tmp = po / f"{fa.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        dst = po / fa.name
        save_file(out_tensors, str(tmp))
        os.replace(tmp, dst)
        return fa.name

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        done = list(pool.map(_blend_one, files_a))
    return len(done)


def _syrk_upper_bf16_to_f32_add_(
    d: torch.Tensor,
    mat: torch.Tensor,
    *,
    block_cols: int = 2560,
    token_chunk: int = 2048,
    f32_stage: torch.Tensor | None = None,
) -> None:
    """Accumulate upper-triangular `d.T @ d` into FP32 `mat` without full-tensor FP32 expansion.

    Dispatches to a registered compiled BF16->FP32 streaming SYRK helper when available,
    otherwise falls back to chunked PyTorch cuBLAS TF32/FP32 SYRK.
    """
    n_tok, n_cols = int(d.shape[0]), int(d.shape[1])
    if n_tok == 0 or n_cols == 0:
        return
    if d.dtype == torch.bfloat16:
        ext_fn = get_bf16_syrk_kernel()
        if ext_fn is not None:
            try:
                handled = ext_fn(d, mat, int(block_cols), int(token_chunk))
                if handled is None or bool(handled):
                    return
            except (RuntimeError, NotImplementedError):
                pass
    if not d.is_cuda:
        d_f32 = d.float() if d.dtype != torch.float32 else d
        mat.addmm_(d_f32.T, d_f32)
        return
    if d.dtype == torch.float32:
        syrk_upper_cublas_add_(d, mat, block_cols=block_cols)
        return

    chunk = max(1, int(token_chunk))
    if d.dtype == torch.bfloat16 and n_tok > chunk:
        stage = f32_stage
        if (
            stage is None
            or stage.device != mat.device
            or stage.dtype != torch.float32
            or stage.shape[0] < chunk
            or stage.shape[1] < n_cols
        ):
            stage = torch.empty((chunk, n_cols), dtype=torch.float32, device=mat.device)
        for t0 in range(0, n_tok, chunk):
            t1 = min(n_tok, t0 + chunk)
            m = t1 - t0
            buf_view = stage[:m, :n_cols]
            buf_view.copy_(d[t0:t1])
            syrk_upper_cublas_add_(buf_view, mat, block_cols=block_cols)
        return

    if (
        f32_stage is not None
        and f32_stage.device == mat.device
        and f32_stage.dtype == torch.float32
        and f32_stage.shape[0] >= n_tok
        and f32_stage.shape[1] >= n_cols
    ):
        buf_view = f32_stage[:n_tok, :n_cols]
        buf_view.copy_(d)
        syrk_upper_cublas_add_(buf_view, mat, block_cols=block_cols)
    else:
        syrk_upper_cublas_add_(d.float(), mat, block_cols=block_cols)


def accumulate_hessian_from_buffers(
    bufs: list[torch.Tensor],
    out_packed: torch.Tensor,
    out_diag: torch.Tensor,
    *,
    scratch: torch.Tensor | None = None,
    f32_stage: torch.Tensor | None = None,
    block_cols: int = 2560,
    token_chunk: int = 2048,
    non_blocking_h2d: bool = True,
) -> int:
    """Accumulate `sum_i (buf_i.T @ buf_i)` directly into packed upper-tri + diag on `out_packed.device`.

    Works identically when `out_packed`/`out_diag` live on CUDA (GPU accumulation with zero
    per-flush `packed_delta` D2H) or on CPU (fallback / parity reference). Returns token count.
    """
    if not bufs:
        return 0
    dev = out_packed.device
    n = int(out_diag.shape[0])
    if (
        scratch is not None
        and scratch.device == dev
        and scratch.dtype == torch.float32
        and scratch.shape[0] >= n
        and scratch.shape[1] >= n
    ):
        mat = scratch[:n, :n]
        mat.zero_()
    else:
        mat = torch.zeros((n, n), dtype=torch.float32, device=dev)

    n_tok = 0
    for buf in bufs:
        if dev.type == "cuda" and buf.device != dev:
            sub = buf.to(dev, non_blocking=non_blocking_h2d)
        elif buf.device != dev:
            sub = buf.to(dev)
        else:
            sub = buf
        n_tok += int(sub.shape[0])
        _syrk_upper_bf16_to_f32_add_(
            sub,
            mat,
            block_cols=block_cols,
            token_chunk=token_chunk,
            f32_stage=f32_stage,
        )
        del sub

    out_packed.add_(pack_sym_gpu(mat))
    out_diag.add_(mat.diagonal().contiguous())
    return n_tok
