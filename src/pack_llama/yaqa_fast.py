"""Fast 1-pass host-RAM d-buffered YAQA Hessian collector and linear Hessian blender.

Eliminates the 9-chunk (~7x wasted forward/backward) bottleneck in stock EXL3
`util/yaqa_hessians.py` on high-RAM multi-GPU nodes by:
1. Buffering BF16 output gradients `d` in host RAM for `flush_rows` rows at a time
   (13.6 GiB/row for 30B vs 178 GiB full FP32 Hout = 13x smaller).
2. Flushing `d^T @ d` on all GPUs in parallel using a single reusable FP32 scratch
   buffer per GPU (~1.6 GB), packing the upper triangle on device, and accumulating
   into packed FP32 upper-triangular host buffers (89 GiB total for 30B).
3. Providing `mix_hessians()` to linearly combine two unweighted YAQA Hessian
   directories (`w_a * H_a + w_b * H_b`) in seconds instead of re-running backward.

Outputs are 100% schema-compatible with `exllamav3/convert.py -hess` (`hout` packed
upper triangle + `hout_diag`, divided by total tokens).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def pack_sym_gpu(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(n, n)` FP32 tensor into 1D row-major upper triangle."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.is_cuda:
        from pack_llama.fast_2sided import _pack_sym_kernel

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


def _detect_available_ram_bytes() -> int:
    """Detect available host RAM in bytes from /proc/meminfo or sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError as exc:
            print(f"[yaqa_fast] /proc/meminfo read failed: {exc}", file=sys.stderr)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError) as exc:
        print(f"[yaqa_fast] sysconf RAM query failed: {exc}", file=sys.stderr)
    return 64 * 1024**3


def plan_yaqa_ram_batches(
    target_dims: list[tuple[str, int]],
    *,
    seq_len: int,
    avail_ram_bytes: int,
    requested_flush_rows: int = 16,
    min_flush_rows: int = 2,
    ram_utilization: float = 0.65,
    gpu_accum_bytes: int = 0,
) -> tuple[list[list[str]], int]:
    """Plan 1-pass or multi-pass YAQA target batches fitting host RAM."""
    req_flush = max(1, int(requested_flush_rows))
    if not target_dims:
        return [], req_flush

    eff_seq = max(1, int(seq_len))
    budget = max(2 * 1024**3, int(avail_ram_bytes * ram_utilization))

    def _acc_bytes(n: int) -> int:
        return (n * (n + 1) // 2 + n) * 4

    def _grad_bytes(n: int) -> int:
        return n * eff_seq * 2

    tot_acc = sum(_acc_bytes(int(n)) for _, n in target_dims)
    host_acc_total = max(0, tot_acc - max(0, int(gpu_accum_bytes)))
    tot_grad = sum(_grad_bytes(int(n)) for _, n in target_dims)

    lo_flush = min(max(1, int(min_flush_rows)), req_flush)
    for f in range(req_flush, lo_flush - 1, -1):
        if host_acc_total + f * tot_grad <= budget:
            return [[name for name, _ in target_dims]], f

    eff_flush = lo_flush
    batches: list[list[str]] = []
    cur_names: list[str] = []
    cur_bytes = 0
    gpu_credit_left = max(0, int(gpu_accum_bytes))
    for name, n_raw in target_dims:
        n = int(n_raw)
        acc_cost = _acc_bytes(n)
        if gpu_credit_left > 0:
            saved = min(acc_cost, gpu_credit_left)
            acc_cost -= saved
            gpu_credit_left -= saved
        cost = acc_cost + eff_flush * _grad_bytes(n)
        if cur_names and cur_bytes + cost > budget:
            batches.append(cur_names)
            cur_names = []
            cur_bytes = 0
        cur_names.append(name)
        cur_bytes += cost
    if cur_names:
        batches.append(cur_names)
    return batches, eff_flush


def estimate_hessian_accum_bytes(target_dims: list[tuple[str, int]]) -> int:
    """Return total FP32 bytes required for packed upper-tri + diag Hessian accumulators."""
    total = 0
    for _name, n_raw in target_dims:
        n = int(n_raw)
        if n > 0:
            total += (n * (n + 1) // 2 + n) * 4
    return total


def can_accumulate_on_gpu(
    target_dims: list[tuple[str, int]],
    *,
    free_vram_bytes: int,
    headroom_bytes: int = 4 * 1024**3,
    token_chunk: int = 2048,
) -> bool:
    """Return True when persistent FP32 Hessian accumulators and flush scratch fit VRAM."""
    if not target_dims:
        return False
    if os.environ.get("PACK_LLAMA_YAQA_CPU_ACCUM", "0") == "1":
        return False
    acc_bytes = estimate_hessian_accum_bytes(target_dims)
    max_n = max(int(n) for _, n in target_dims)
    scratch_bytes = max_n * max_n * 4
    stage_bytes = max(0, int(token_chunk)) * max_n * 4
    needed = acc_bytes + scratch_bytes + stage_bytes + max(0, int(headroom_bytes))
    return int(free_vram_bytes) >= needed


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


class _PinnedSlabPool:
    """Thread-safe reusable bump-allocated slab pool for pinned host gradient buffers.

    Replaces per-hook `torch.empty(..., pin_memory=True)` churn with contiguous
    aligned slices out of reusable 1D `uint8` slabs. Call `reset()` after each
    flush's H2D sync completes so the same backing slabs are reused across flushes
    without releasing/re-pinning OS pages.
    """

    def __init__(
        self,
        *,
        slab_bytes: int = 256 * 1024**2,
        max_total_bytes: int | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        if slab_bytes <= 0:
            raise ValueError(f"slab_bytes must be positive, got {slab_bytes}")
        if max_total_bytes is not None and max_total_bytes < 0:
            raise ValueError(f"max_total_bytes must be non-negative, got {max_total_bytes}")
        self._slab_bytes = int(slab_bytes)
        self._max_total_bytes = int(max_total_bytes) if max_total_bytes is not None else None
        self._pin_memory = (
            bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        )
        self._lock = threading.Lock()
        self._slabs: list[tuple[torch.Tensor, int]] = []
        self._total_bytes = 0
        self._used_bytes = 0
        self._peak_used_bytes = 0
        self._allocs = 0
        self._pool_hits = 0
        self._slab_allocs = 0
        self._overflow_allocs = 0
        self._resets = 0

    def _make_slab(self, nbytes: int) -> torch.Tensor:
        if self._pin_memory:
            try:
                return torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pin_memory = False
        return torch.empty((nbytes,), dtype=torch.uint8)

    def alloc(
        self, shape: tuple[int, ...] | torch.Size, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """Allocate a contiguous tensor view of `(shape, dtype)` from the reusable slab pool."""
        shape_t = tuple(int(s) for s in shape)
        numel = math.prod(shape_t) if shape_t else 1
        if numel == 0:
            return torch.empty(shape_t, dtype=dtype)
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        align = max(16, elem_size)
        raw_bytes = numel * elem_size
        aligned_bytes = _align_up(raw_bytes, align)

        with self._lock:
            self._allocs += 1
            for idx, (slab, off) in enumerate(self._slabs):
                start = _align_up(off, align)
                end = start + raw_bytes
                if end <= slab.numel():
                    self._slabs[idx] = (slab, _align_up(end, align))
                    self._used_bytes += end - off
                    if self._used_bytes > self._peak_used_bytes:
                        self._peak_used_bytes = self._used_bytes
                    self._pool_hits += 1
                    return slab[start:end].view(dtype).view(shape_t)

            # Need a new slab; respect max_total_bytes strictly by overflowing to pageable CPU.
            new_size = max(self._slab_bytes, aligned_bytes)
            if self._max_total_bytes is not None:
                rem = self._max_total_bytes - self._total_bytes
                if new_size > rem:
                    if aligned_bytes <= rem:
                        new_size = aligned_bytes
                    else:
                        self._overflow_allocs += 1
                        return torch.empty(shape_t, dtype=dtype, pin_memory=False)

            slab = self._make_slab(new_size)
            self._slabs.append((slab, aligned_bytes))
            self._total_bytes += int(slab.numel())
            self._used_bytes += raw_bytes
            if self._used_bytes > self._peak_used_bytes:
                self._peak_used_bytes = self._used_bytes
            self._slab_allocs += 1
            return slab[:raw_bytes].view(dtype).view(shape_t)

    def reset(self) -> None:
        """Reset all slab bump cursors to 0 so backing memory is reused without re-pinning."""
        with self._lock:
            for idx, (slab, _off) in enumerate(self._slabs):
                self._slabs[idx] = (slab, 0)
            self._used_bytes = 0
            self._resets += 1

    def close(self) -> None:
        """Release all pooled slabs."""
        with self._lock:
            self._slabs.clear()
            self._total_bytes = 0
            self._used_bytes = 0

    def stats(self) -> dict[str, int]:
        """Return pool telemetry counters."""
        with self._lock:
            return {
                "allocs": self._allocs,
                "pool_hits": self._pool_hits,
                "slab_allocs": self._slab_allocs,
                "overflow_allocs": self._overflow_allocs,
                "resets": self._resets,
                "num_slabs": len(self._slabs),
                "total_bytes": self._total_bytes,
                "used_bytes": self._used_bytes,
                "peak_used_bytes": self._peak_used_bytes,
                "max_total_bytes": -1 if self._max_total_bytes is None else self._max_total_bytes,
            }


def _syrk_upper_bf16_to_f32_add_(
    d: torch.Tensor,
    mat: torch.Tensor,
    *,
    block_cols: int = 2560,
    token_chunk: int = 2048,
    f32_stage: torch.Tensor | None = None,
) -> None:
    """Accumulate upper-triangular `d.T @ d` into FP32 `mat` without full-tensor FP32 expansion.

    Preserves exact BF16->FP32 promotion semantics (zero FP16 subnormal underflow) while
    bounding scratch memory to `token_chunk * N * 4` bytes on CUDA.
    """
    n_tok, n_cols = int(d.shape[0]), int(d.shape[1])
    if n_tok == 0 or n_cols == 0:
        return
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


def _import_yaqa_hessians() -> Any:
    try:
        from exllamav3.util import yaqa_hessians as yh

        return yh
    except ImportError:
        try:
            from util import yaqa_hessians as yh

            return yh
        except ImportError as exc:
            raise ImportError(
                "exllamav3 yaqa_hessians module not found; ensure exllamav3 is installed or on PYTHONPATH"
            ) from exc


def is_gdn_recurrent_in_key(name: str) -> bool:
    """Return True for GDN recurrent input projections that must not get 2-sided hout.

    Matches `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and role `gdn_in`.
    Leaves `linear_attn.out_proj` (`gdn_out`) and all other projections unguarded.
    """
    low = name.strip().lower()
    if low == "gdn_in" or ".gdn_in" in low:
        return True
    if "linear_attn." in low or "gdn" in low:
        for tok in ("in_proj_qkv", "in_proj_z"):
            if (
                low.endswith(tok)
                or f".{tok}." in low
                or low.endswith(f"{tok}.weight")
                or low.endswith(f"{tok}.safetensors")
            ):
                return True
    return False


def _is_routed_moe_expert_key(name: str) -> bool:
    """Return True for routed MoE expert gate/up/down projections handled by collect_routed_moe_hout."""
    low = name.strip().lower()
    if ".experts." not in low:
        return False
    return any(
        tok in low
        for tok in (
            ".down_proj",
            ".gate_proj",
            ".up_proj",
            ".gate_up_proj",
            ".w1",
            ".w2",
            ".w3",
        )
    )


def _extract_layer_idx_and_prefix(name: str) -> tuple[str, int] | None:
    """Extract `(key_prefix, layer_idx)` from a module/key containing `.layers.{L}.`."""
    import re

    m = re.search(r"^(.*?)\.layers\.(\d+)\.", name)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path) -> None:
    """Atomically write safetensors dict to `dst`."""
    from safetensors.torch import save_file

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _replace_relative_symlink(dst: Path, target_name: str) -> None:
    """Create or replace a relative symlink `dst -> target_name`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.linktmp"
    try:
        os.symlink(target_name, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        raise


def _init_moe_accum_state(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    expert_gateup_full_hout: bool = False,
) -> dict[str, Any]:
    """Allocate CPU FP32 accumulation state for one MoE layer's routed expert H_out."""
    full_gu = bool(expert_gateup_full_hout and intermediate_size <= 512)
    state: dict[str, Any] = {
        "num_experts": int(num_experts),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "full_gateup": full_gu,
        "down_packed": torch.zeros(
            (hidden_size * (hidden_size + 1) // 2,), dtype=torch.float32, device="cpu"
        ),
        "down_diag": torch.zeros((hidden_size,), dtype=torch.float32, device="cpu"),
        "down_tokens": 0,
        "gate_diag": torch.zeros(
            (num_experts, intermediate_size), dtype=torch.float32, device="cpu"
        ),
        "up_diag": torch.zeros((num_experts, intermediate_size), dtype=torch.float32, device="cpu"),
        "counts": torch.zeros((num_experts,), dtype=torch.long, device="cpu"),
        "gate_hout": None,
        "up_hout": None,
    }
    if full_gu:
        state["gate_hout"] = torch.zeros(
            (num_experts, intermediate_size, intermediate_size),
            dtype=torch.float32,
            device="cpu",
        )
        state["up_hout"] = torch.zeros(
            (num_experts, intermediate_size, intermediate_size),
            dtype=torch.float32,
            device="cpu",
        )
    return state


def _get_expert_matrix(
    weights: list[torch.Tensor] | torch.Tensor, expert_idx: int, *, layout: str
) -> torch.Tensor:
    """Extract expert `expert_idx` weight matrix oriented as `[hidden_size, intermediate_size]` for down or `[intermediate_size, hidden_size]` for gate/up."""
    w = weights[expert_idx]
    if w.ndim != 2:
        raise ValueError(
            f"Expected 2D expert weight matrix for expert {expert_idx}, got {tuple(w.shape)}"
        )
    return w.T if layout == "in_out" else w


def _finalize_moe_accum_state(
    out_dir: str | Path,
    layer_idx: int,
    key_prefix: str,
    state: dict[str, Any],
    *,
    shrink_tau: float = 32.0,
    save_workers: int = 4,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    router_weight: torch.Tensor | None = None,
    rms_gamma: torch.Tensor | None = None,
    gate_weights: list[torch.Tensor] | torch.Tensor | None = None,
    up_weights: list[torch.Tensor] | torch.Tensor | None = None,
    weight_layout: str = "out_in",
) -> dict[str, Any]:
    """Finalize one MoE layer's accumulated H_out, write shared down file + symlinks + expert gate/up files."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    num_experts = int(state["num_experts"])
    m_dim = int(state["intermediate_size"])
    full_gu = bool(state["full_gateup"])

    feed_counts = [0] * num_experts
    if feed_cold_experts and router_weight is not None and cold_tau > 0:
        from .hessian import generate_feed_boundary_vectors

        base_counts = state["counts"]
        for e in range(num_experts):
            cur_c = int(base_counts[e].item())
            if cur_c >= int(cold_tau):
                continue
            n_need = int(cold_tau) - cur_c
            v_e = generate_feed_boundary_vectors(
                router_weight,
                rms_gamma,
                e,
                n_needed=n_need,
            )
            if v_e.numel() == 0:
                continue
            n_add = int(v_e.shape[0])
            feed_counts[e] = n_add
            ve32 = v_e.detach().to(device="cpu", dtype=torch.float32)
            if gate_weights is not None:
                wg = (
                    _get_expert_matrix(gate_weights, e, layout=weight_layout)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                pg = ve32 @ wg.T
                state["gate_diag"][e].add_(pg.square().sum(dim=0))
                if full_gu and state["gate_hout"] is not None:
                    state["gate_hout"][e].add_(pg.T @ pg)
            if up_weights is not None:
                wu = (
                    _get_expert_matrix(up_weights, e, layout=weight_layout)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                pu = ve32 @ wu.T
                state["up_diag"][e].add_(pu.square().sum(dim=0))
                if full_gu and state["up_hout"] is not None:
                    state["up_hout"][e].add_(pu.T @ pu)
            state["counts"][e] += n_add

    down_toks = max(1, int(state["down_tokens"]))
    shared_name = f"_shared_layer_{int(layer_idx)}_experts_down.safetensors"
    shared_path = out_path / shared_name
    down_packed = (state["down_packed"] / float(down_toks)).contiguous()
    down_diag = (state["down_diag"] / float(down_toks)).contiguous()
    _atomic_save_safetensors({"hout": down_packed, "hout_diag": down_diag}, shared_path)

    prefix = key_prefix.rstrip(".")
    symlinks: list[Path] = []
    for e in range(num_experts):
        link_path = (
            out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.down_proj.safetensors"
        )
        _replace_relative_symlink(link_path, shared_name)
        symlinks.append(link_path)

    counts = state["counts"].to(torch.float32)
    tot_cnt = float(counts.sum().item())
    gate_sum = state["gate_diag"]
    up_sum = state["up_diag"]
    if tot_cnt > 0.0:
        layer_mean_gate = gate_sum.sum(dim=0) / tot_cnt
        layer_mean_up = up_sum.sum(dim=0) / tot_cnt
    else:
        layer_mean_gate = torch.ones((m_dim,), dtype=torch.float32)
        layer_mean_up = torch.ones((m_dim,), dtype=torch.float32)

    g_floor = max(1e-12, float(layer_mean_gate.mean().item()) * 1e-6)
    u_floor = max(1e-12, float(layer_mean_up.mean().item()) * 1e-6)
    layer_mean_gate = layer_mean_gate.clamp(min=g_floor)
    layer_mean_up = layer_mean_up.clamp(min=u_floor)
    tau = max(0.0, float(shrink_tau))

    def _save_expert_gu(e: int) -> tuple[str, str]:
        cnt_e = float(counts[e].item())
        lam = cnt_e / (cnt_e + tau) if (cnt_e + tau) > 0.0 else 0.0
        denom = max(1.0, cnt_e)

        raw_g = (gate_sum[e] / denom) if cnt_e > 0.0 else torch.zeros_like(layer_mean_gate)
        raw_u = (up_sum[e] / denom) if cnt_e > 0.0 else torch.zeros_like(layer_mean_up)
        d_gate = (lam * raw_g + (1.0 - lam) * layer_mean_gate).clamp(min=g_floor).contiguous()
        d_up = (lam * raw_u + (1.0 - lam) * layer_mean_up).clamp(min=u_floor).contiguous()

        g_tensors: dict[str, torch.Tensor] = {"hout_diag": d_gate}
        u_tensors: dict[str, torch.Tensor] = {"hout_diag": d_up}
        if full_gu and state["gate_hout"] is not None and state["up_hout"] is not None:
            hg_raw = (
                state["gate_hout"][e] / denom
                if cnt_e > 0.0
                else torch.zeros((m_dim, m_dim), dtype=torch.float32)
            )
            hu_raw = (
                state["up_hout"][e] / denom
                if cnt_e > 0.0
                else torch.zeros((m_dim, m_dim), dtype=torch.float32)
            )
            hg = lam * hg_raw + (1.0 - lam) * torch.diag(layer_mean_gate)
            hu = lam * hu_raw + (1.0 - lam) * torch.diag(layer_mean_up)
            hg = 0.5 * (hg + hg.T)
            hu = 0.5 * (hu + hu.T)
            hg.diagonal().clamp_(min=g_floor)
            hu.diagonal().clamp_(min=u_floor)
            g_tensors["hout"] = pack_sym_gpu(hg.contiguous())
            g_tensors["hout_diag"] = hg.diagonal().contiguous()
            u_tensors["hout"] = pack_sym_gpu(hu.contiguous())
            u_tensors["hout_diag"] = hu.diagonal().contiguous()

        g_path = (
            out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.gate_proj.safetensors"
        )
        u_path = out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.up_proj.safetensors"
        _atomic_save_safetensors(g_tensors, g_path)
        _atomic_save_safetensors(u_tensors, u_path)
        return str(g_path), str(u_path)

    with ThreadPoolExecutor(max_workers=max(1, int(save_workers))) as pool:
        saved_gu = list(pool.map(_save_expert_gu, range(num_experts)))

    return {
        "shared_down_path": str(shared_path),
        "down_symlinks": [str(p) for p in symlinks],
        "gate_paths": [g for g, _u in saved_gu],
        "up_paths": [u for _g, u in saved_gu],
        "expert_counts": state["counts"].tolist(),
        "feed_counts": feed_counts,
        "down_tokens": int(state["down_tokens"]),
        "full_gateup": full_gu,
    }


def collect_routed_moe_hout(
    out_dir: str | Path,
    layer_idx: int,
    *,
    key_prefix: str,
    g_mlp: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
    x_mlp: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    down_weights: list[torch.Tensor] | torch.Tensor | None = None,
    gate_weights: list[torch.Tensor] | torch.Tensor | None = None,
    up_weights: list[torch.Tensor] | torch.Tensor | None = None,
    expert_gateup_full_hout: bool = False,
    shrink_tau: float = 32.0,
    accum_state: dict[str, Any] | None = None,
    finalize: bool = True,
    save_workers: int = 4,
    weight_layout: str = "out_in",
) -> dict[str, Any]:
    """Accumulate and optionally save routed MoE expert H_out for one decoder layer.

    1. Accumulates layer-level `D x D` packed upper-triangular `hout` + `hout_diag` from
       `g_mlp` into `_shared_layer_{layer_idx}_experts_down.safetensors`, and symlinks
       `<key_prefix>.layers.{layer_idx}.mlp.experts.{e}.down_proj.safetensors` to it.
    2. Pulls `g_mlp` back through `down_weights` and the exact SwiGLU derivative on routed
       tokens to compute per-expert `hout_diag` (and packed `M x M` `hout` when
       `expert_gateup_full_hout=True` and `intermediate_size <= 512`) for `gate_proj` and
       `up_proj`, shrunk toward the layer-mean diagonal so zero experts are rank-deficient.
    """
    if weight_layout not in ("out_in", "in_out"):
        raise ValueError(f"weight_layout must be 'out_in' or 'in_out', got {weight_layout!r}")
    g2 = g_mlp.detach().reshape(-1, int(g_mlp.shape[-1]))
    n_tok, hidden_size = int(g2.shape[0]), int(g2.shape[1])
    if num_experts <= 0 or intermediate_size <= 0:
        raise ValueError(
            f"num_experts ({num_experts}) and intermediate_size ({intermediate_size}) must be positive"
        )

    state = (
        accum_state
        if accum_state is not None
        else _init_moe_accum_state(
            num_experts,
            hidden_size,
            intermediate_size,
            expert_gateup_full_hout=expert_gateup_full_hout,
        )
    )
    full_gu = bool(state["full_gateup"])

    # Accumulate shared layer-level D x D H_out for all routed experts' down_proj.
    if n_tok > 0:
        dev = g2.device
        g_f32 = g2.float()
        if dev.type == "cuda":
            mat = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=dev)
            syrk_upper_cublas_add_(g_f32, mat)
            packed_delta = pack_sym_gpu(mat).cpu()
            diag_delta = mat.diagonal().contiguous().cpu()
            del mat
        else:
            mat = g_f32.T @ g_f32
            packed_delta = pack_sym_gpu(mat)
            diag_delta = mat.diagonal().contiguous()
            del mat
        state["down_packed"].add_(packed_delta)
        state["down_diag"].add_(diag_delta)
        state["down_tokens"] += n_tok

    # Compute SwiGLU pullback for routed experts' gate_proj and up_proj.
    if n_tok > 0 and down_weights is not None:
        if x_mlp is not None and topk_idx is not None:
            x2 = x_mlp.detach().reshape(-1, int(x_mlp.shape[-1]))
            if int(x2.shape[0]) != n_tok:
                raise ValueError(
                    f"x_mlp token count ({x2.shape[0]}) != g_mlp token count ({n_tok})"
                )
            compute_dev = g2.device
            tk = topk_idx.detach().reshape(n_tok, -1).to(device=compute_dev, dtype=torch.long)
            tw_dev = (
                topk_weights.detach().reshape(n_tok, -1).to(device=compute_dev, dtype=torch.float32)
                if topk_weights is not None
                else torch.ones_like(tk, dtype=torch.float32)
            )
            g_dev = g2.to(device=compute_dev, dtype=torch.float32)
            x_dev = x2.to(device=compute_dev, dtype=torch.float32)

            # Sort token-slot assignments once per layer (no per-expert torch.nonzero host syncs).
            n_slots = int(tk.shape[1])
            flat_ids = tk.reshape(-1)
            valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
            if bool(valid_mask.any().item()):
                counts_list = (
                    torch.bincount(flat_ids[valid_mask], minlength=num_experts).cpu().tolist()
                )
                active_ids = [e for e, cnt in enumerate(counts_list) if cnt > 0]
                if active_ids:
                    order = torch.argsort(flat_ids, stable=True)
                    sorted_ids = flat_ids[order]
                    active_t = torch.tensor(
                        active_ids, dtype=sorted_ids.dtype, device=sorted_ids.device
                    )
                    starts = torch.searchsorted(sorted_ids, active_t, right=False).cpu().tolist()
                    tok_order = torch.div(order, n_slots, rounding_mode="floor")
                    tw_order = tw_dev.reshape(-1).index_select(0, order)

                    use_dev_acc = compute_dev.type == "cuda"
                    if use_dev_acc:
                        acc_gate_diag = torch.zeros(
                            (num_experts, intermediate_size),
                            dtype=torch.float32,
                            device=compute_dev,
                        )
                        acc_up_diag = torch.zeros(
                            (num_experts, intermediate_size),
                            dtype=torch.float32,
                            device=compute_dev,
                        )
                        acc_gate_hout = (
                            torch.zeros(
                                (num_experts, intermediate_size, intermediate_size),
                                dtype=torch.float32,
                                device=compute_dev,
                            )
                            if (full_gu and state["gate_hout"] is not None)
                            else None
                        )
                        acc_up_hout = (
                            torch.zeros(
                                (num_experts, intermediate_size, intermediate_size),
                                dtype=torch.float32,
                                device=compute_dev,
                            )
                            if (full_gu and state["up_hout"] is not None)
                            else None
                        )
                    else:
                        acc_gate_diag = state["gate_diag"]
                        acc_up_diag = state["up_diag"]
                        acc_gate_hout = state["gate_hout"] if full_gu else None
                        acc_up_hout = state["up_hout"] if full_gu else None

                    has_gu_w = gate_weights is not None and up_weights is not None
                    for e, st in zip(active_ids, starts, strict=True):
                        n_e = counts_list[e]
                        en = st + n_e
                        t_dev = tok_order[st:en]
                        g_e = g_dev.index_select(0, t_dev)
                        r_e = tw_order[st:en].unsqueeze(-1)
                        w_down = _get_expert_matrix(down_weights, e, layout=weight_layout).to(
                            device=compute_dev, dtype=torch.float32
                        )
                        g_h = r_e * (g_e @ w_down)

                        if has_gu_w:
                            x_e = x_dev.index_select(0, t_dev)
                            w_gate = _get_expert_matrix(gate_weights, e, layout=weight_layout).to(  # type: ignore[arg-type]
                                device=compute_dev, dtype=torch.float32
                            )
                            w_up = _get_expert_matrix(up_weights, e, layout=weight_layout).to(  # type: ignore[arg-type]
                                device=compute_dev, dtype=torch.float32
                            )
                            u_e = x_e @ w_gate.T
                            v_e = x_e @ w_up.T
                            sig = torch.sigmoid(u_e)
                            silu_u = u_e * sig
                            silu_prime = sig * (1.0 + u_e * (1.0 - sig))
                            g_gate = g_h * silu_prime * v_e
                            g_up = g_h * silu_u
                        else:
                            g_gate = g_h
                            g_up = g_h

                        acc_gate_diag[e].add_(g_gate.square().sum(dim=0))
                        acc_up_diag[e].add_(g_up.square().sum(dim=0))
                        state["counts"][e] += n_e
                        if full_gu and acc_gate_hout is not None and acc_up_hout is not None:
                            acc_gate_hout[e].add_(g_gate.T @ g_gate)
                            acc_up_hout[e].add_(g_up.T @ g_up)

                    if use_dev_acc:
                        state["gate_diag"].add_(acc_gate_diag.cpu())
                        state["up_diag"].add_(acc_up_diag.cpu())
                        if (
                            full_gu
                            and acc_gate_hout is not None
                            and acc_up_hout is not None
                            and state["gate_hout"] is not None
                            and state["up_hout"] is not None
                        ):
                            state["gate_hout"].add_(acc_gate_hout.cpu())
                            state["up_hout"].add_(acc_up_hout.cpu())
        else:
            # Fallback when routing/input activations are unavailable: direct down_proj pullback.
            compute_dev = g2.device
            g_dev = g2.to(device=compute_dev, dtype=torch.float32)
            for e in range(num_experts):
                w_down = _get_expert_matrix(down_weights, e, layout=weight_layout).to(
                    device=compute_dev, dtype=torch.float32
                )
                g_h = g_dev @ w_down
                state["gate_diag"][e].add_(g_h.square().sum(dim=0).cpu())
                state["up_diag"][e].add_(g_h.square().sum(dim=0).cpu())
                state["counts"][e] += n_tok
                if full_gu and state["gate_hout"] is not None and state["up_hout"] is not None:
                    hh = (g_h.T @ g_h).cpu()
                    state["gate_hout"][e].add_(hh)
                    state["up_hout"][e].add_(hh)

    if not finalize:
        return {"state": state}

    result = _finalize_moe_accum_state(
        out_dir,
        layer_idx,
        key_prefix,
        state,
        shrink_tau=shrink_tau,
        save_workers=save_workers,
    )
    result["state"] = state
    return result


def _discover_hf_moe_blocks(
    model: Any, *, key_prefix: str | None = None
) -> list[tuple[str, int, Any]]:
    """Find MoE `mlp` blocks inside a PyTorch/HF causal LM or VLM."""
    skip_tokens = ("visual", "vision", "mtp", "audio")
    found: list[tuple[str, int, Any]] = []
    for name, mod in model.named_modules():
        if not name.endswith(".mlp"):
            continue
        low = name.lower()
        if any(tok in low for tok in skip_tokens):
            continue
        has_experts = hasattr(mod, "experts") or (
            hasattr(mod, "gates") and hasattr(mod, "ups") and hasattr(mod, "downs")
        )
        has_router = hasattr(mod, "gate") or hasattr(mod, "router") or hasattr(mod, "routing_gate")
        if not (has_experts and has_router):
            continue
        parsed = _extract_layer_idx_and_prefix(name)
        if parsed is None:
            continue
        inferred_prefix, layer_idx = parsed
        eff_prefix = key_prefix if key_prefix is not None else inferred_prefix
        found.append((eff_prefix, layer_idx, mod))
    found.sort(key=lambda item: item[1])
    return found


def _extract_wmap_tensor(hook: Any, key: str) -> torch.Tensor | None:
    """Return a non-meta detached tensor for `key` from an accelerate hook or SequentialHook."""
    if hook is None:
        return None
    hooks_to_check = [hook]
    sub_hooks = getattr(hook, "hooks", None)
    if sub_hooks:
        hooks_to_check.extend(sub_hooks)
    for h in hooks_to_check:
        wmap = getattr(h, "weights_map", None)
        if wmap is not None and key in wmap:
            resolved = wmap[key]
            if isinstance(resolved, torch.Tensor) and not getattr(resolved, "is_meta", False):
                return resolved.detach()
    return None


def _get_mod_index(root_mod: Any) -> tuple[dict[int, str], dict[str, Any]]:
    """Build and cache `(id_to_name, name_to_mod)` on `root_mod` for fast ancestor hook lookups."""
    cached = getattr(root_mod, "_yaqa_mod_index", None)
    if cached is not None:
        return cached
    id_to_name: dict[int, str] = {}
    name_to_mod: dict[str, Any] = {}
    for name, sub in root_mod.named_modules():
        id_to_name[id(sub)] = name
        name_to_mod[name] = sub
    cached = (id_to_name, name_to_mod)
    with suppress(AttributeError, TypeError):
        root_mod._yaqa_mod_index = cached
    return cached


def _resolve_param_tensor(
    mod: Any,
    param_name: str,
    *,
    parent_mod: Any = None,
    parent_prefix: str = "",
    root_mod: Any = None,
) -> torch.Tensor | None:
    """Resolve a module parameter/tensor, materializing accelerate meta tensors via `_hf_hook.weights_map`."""
    t = getattr(mod, param_name, None)
    if not isinstance(t, torch.Tensor):
        return None
    if not getattr(t, "is_meta", False):
        return t.detach()

    resolved = _extract_wmap_tensor(getattr(mod, "_hf_hook", None), param_name)
    if resolved is not None:
        return resolved

    full_key = f"{parent_prefix}.{param_name}" if parent_prefix else param_name
    if parent_mod is not None:
        resolved = _extract_wmap_tensor(getattr(parent_mod, "_hf_hook", None), full_key)
        if resolved is not None:
            return resolved

        # Walk parent_mod submodules in case an ancestor block (e.g. `experts` or `mlp`) owns the hook.
        target_rel = parent_prefix
        for rel_name, sub in parent_mod.named_modules():
            if sub is mod:
                target_rel = rel_name
                break
        for anc_name, anc_mod in parent_mod.named_modules():
            ahook = getattr(anc_mod, "_hf_hook", None)
            if ahook is None:
                continue
            if anc_name == "":
                rel_key = f"{target_rel}.{param_name}" if target_rel else param_name
            elif target_rel == anc_name:
                rel_key = param_name
            elif target_rel.startswith(anc_name + "."):
                sub_rel = target_rel[len(anc_name) + 1 :]
                rel_key = f"{sub_rel}.{param_name}" if sub_rel else param_name
            else:
                continue
            resolved = _extract_wmap_tensor(ahook, rel_key)
            if resolved is not None:
                return resolved

    if root_mod is not None:
        id_to_name, name_to_mod = _get_mod_index(root_mod)
        mod_path = id_to_name.get(id(mod))
        if mod_path is not None:
            parts = mod_path.split(".") if mod_path else []
            for cut in range(len(parts), -1, -1):
                anc_path = ".".join(parts[:cut])
                anc_mod = name_to_mod.get(anc_path)
                if anc_mod is None:
                    continue
                ahook = getattr(anc_mod, "_hf_hook", None)
                if ahook is None:
                    continue
                sub_rel = ".".join(parts[cut:])
                rel_key = f"{sub_rel}.{param_name}" if sub_rel else param_name
                resolved = _extract_wmap_tensor(ahook, rel_key)
                if resolved is not None:
                    return resolved

    raise RuntimeError(
        f"Cannot materialize meta tensor {full_key} on {type(mod).__name__}; "
        "no backing tensor found in _hf_hook.weights_map"
    )


def _extract_hf_moe_expert_tensors(
    mlp: Any,
    *,
    root_mod: Any = None,
) -> tuple[
    int,
    int,
    str,
    list[torch.Tensor] | torch.Tensor | None,
    list[torch.Tensor] | torch.Tensor | None,
    list[torch.Tensor] | torch.Tensor | None,
]:
    """Extract `(num_experts, intermediate_size, layout, down, gate, up)` from an HF or EXL3 MoE MLP."""
    if hasattr(mlp, "downs") and hasattr(mlp, "gates") and hasattr(mlp, "ups"):
        downs = list(mlp.downs)
        gates = list(mlp.gates)
        ups = list(mlp.ups)
        n_exp = len(downs)
        if n_exp == 0:
            return 0, 0, "in_out", None, None, None

        def _lin_w(m: Any) -> torch.Tensor:
            inner = getattr(m, "inner", None)
            if inner is not None and isinstance(getattr(inner, "weight", None), torch.Tensor):
                return inner.weight
            w = getattr(m, "weight", None)
            if isinstance(w, torch.Tensor):
                return w
            raise RuntimeError(f"Unsupported exllamav3 MoE linear submodule: {type(m).__name__}")

        dw = [_lin_w(m) for m in downs]
        gw = [_lin_w(m) for m in gates]
        uw = [_lin_w(m) for m in ups]
        # EXL3 Linear stores weight as [in_features, out_features] => down is [M, D].
        inter = int(dw[0].shape[0])
        return n_exp, inter, "in_out", dw, gw, uw

    experts = getattr(mlp, "experts", None)
    if isinstance(experts, torch.nn.ModuleList) and len(experts) > 0:
        n_exp = len(experts)
        dw_list: list[torch.Tensor] = []
        gw_list: list[torch.Tensor] = []
        uw_list: list[torch.Tensor] = []
        for idx, e in enumerate(experts):
            d_w = _resolve_param_tensor(
                e.down_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.down_proj",
                root_mod=root_mod,
            )
            g_w = _resolve_param_tensor(
                e.gate_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.gate_proj",
                root_mod=root_mod,
            )
            u_w = _resolve_param_tensor(
                e.up_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.up_proj",
                root_mod=root_mod,
            )
            if d_w is None or g_w is None or u_w is None:
                raise RuntimeError(f"Missing MoE expert weight tensor at experts.{idx}")
            dw_list.append(d_w)
            gw_list.append(g_w)
            uw_list.append(u_w)
        inter = int(dw_list[0].shape[1])
        return n_exp, inter, "out_in", dw_list, gw_list, uw_list

    if experts is not None and hasattr(experts, "down_proj"):

        def _resolve_expert_attr(attr_name: str) -> torch.Tensor | None:
            raw = getattr(experts, attr_name, None)
            if isinstance(raw, torch.Tensor):
                return _resolve_param_tensor(
                    experts,
                    attr_name,
                    parent_mod=mlp,
                    parent_prefix="experts",
                    root_mod=root_mod,
                )
            if raw is not None and isinstance(getattr(raw, "weight", None), torch.Tensor):
                return _resolve_param_tensor(
                    raw,
                    "weight",
                    parent_mod=mlp,
                    parent_prefix=f"experts.{attr_name}",
                    root_mod=root_mod,
                )
            return None

        dp = _resolve_expert_attr("down_proj")
        if isinstance(dp, torch.Tensor) and dp.ndim == 3:
            n_exp = int(dp.shape[0])
            inter = int(dp.shape[2])
            gw_t: torch.Tensor | None = None
            uw_t: torch.Tensor | None = None
            if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj"):
                gp = _resolve_expert_attr("gate_proj")
                up = _resolve_expert_attr("up_proj")
                if isinstance(gp, torch.Tensor) and isinstance(up, torch.Tensor):
                    gw_t, uw_t = gp, up
            elif hasattr(experts, "gate_up_proj"):
                gup = _resolve_expert_attr("gate_up_proj")
                if isinstance(gup, torch.Tensor) and gup.ndim == 3 and gup.shape[1] == 2 * inter:
                    gw_t = gup[:, :inter, :]
                    uw_t = gup[:, inter:, :]
            return n_exp, inter, "out_in", dp, gw_t, uw_t

    return 0, 0, "out_in", None, None, None


def _compute_moe_routing(
    mlp: Any,
    x_mlp: torch.Tensor,
    num_experts: int,
    *,
    default_top_k: int = 8,
    root_mod: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute `(topk_idx, topk_weights)` from an MoE module's router on `x_mlp`."""
    router: Any = None
    router_attr = ""
    for r_attr in ("gate", "router", "routing_gate"):
        cand = getattr(mlp, r_attr, None)
        if cand is not None:
            router = cand
            router_attr = r_attr
            break
    if router is None:
        return None
    x2 = x_mlp.detach().reshape(-1, int(x_mlp.shape[-1]))
    w_r: torch.Tensor | None = None
    b_r: torch.Tensor | None = None
    if isinstance(router, torch.nn.Linear):
        w_r = _resolve_param_tensor(
            router, "weight", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
        )
        b_r = _resolve_param_tensor(
            router, "bias", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
        )
        if w_r is None:
            return None
        compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
        logits = torch.nn.functional.linear(
            x2.to(device=compute_dev, dtype=torch.float32),
            w_r.to(device=compute_dev, dtype=torch.float32),
            b_r.to(device=compute_dev, dtype=torch.float32) if b_r is not None else None,
        )
    else:
        inner = getattr(router, "inner", None)
        if inner is not None and isinstance(getattr(inner, "weight", None), torch.Tensor):
            w_r = _resolve_param_tensor(
                inner,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"{router_attr}.inner",
                root_mod=root_mod,
            )
            b_raw = _resolve_param_tensor(
                inner,
                "bias",
                parent_mod=mlp,
                parent_prefix=f"{router_attr}.inner",
                root_mod=root_mod,
            )
            if w_r is None:
                return None
            compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
            logits = x2.to(device=compute_dev, dtype=torch.float32) @ w_r.to(
                device=compute_dev, dtype=torch.float32
            )
            if b_raw is not None:
                logits = logits + b_raw.to(device=compute_dev, dtype=torch.float32)
        elif isinstance(getattr(router, "weight", None), torch.Tensor):
            w_r = _resolve_param_tensor(
                router, "weight", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
            )
            if w_r is None:
                return None
            compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
            logits = torch.nn.functional.linear(
                x2.to(device=compute_dev, dtype=torch.float32),
                w_r.to(device=compute_dev, dtype=torch.float32),
            )
        else:
            return None

    if logits.shape[-1] < num_experts:
        return None
    logits = logits[:, :num_experts]
    top_k_attr = getattr(mlp, "top_k", None) or getattr(mlp, "num_experts_per_tok", None)
    k_top = max(1, min(int(top_k_attr or default_top_k), num_experts))
    probs = torch.softmax(logits, dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=k_top, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return topk_idx, topk_w


def _collect_yaqa_exl3_fallback(
    model_dir: str | Path,
    cal_rows: list[torch.Tensor],
    out_path: Path,
    *,
    devices: list[int],
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    model_key_prefix: str | None = None,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    save_workers: int = 4,
    exl3_model: Any = None,
) -> int:
    """ExLlamaV3-backed YAQA/MoE H_out collector when transformers lacks the model class."""
    owns_model = False
    model = exl3_model
    if model is None:
        from exllamav3 import Config, Model

        cfg = Config.from_directory(str(model_dir))
        model = Model.from_config(cfg)
        load_kwargs: dict[str, Any] = {"prefer_cpu": True}
        if devices:
            load_kwargs["use_per_device"] = [float(0)] * len(devices)
        model.load(**load_kwargs)
        owns_model = True

    try:
        modules = list(getattr(model, "modules", ()))
        if not modules:
            raise RuntimeError("exllamav3 model exposes no modules for H_out collection")

        # Locate embedding, decoder blocks, final norm, and lm_head.
        logit_idx = int(getattr(model, "logit_layer_idx", len(modules) - 1))
        head_mod = modules[logit_idx]
        head_inner = getattr(head_mod, "inner", head_mod)
        lm_head_w = getattr(head_inner, "weight", None)
        if not isinstance(lm_head_w, torch.Tensor):
            raise RuntimeError("exllamav3 lm_head has no readable weight tensor")

        # Collect input activations and final hidden states per layer via forward hooks/stepping.
        moe_states: dict[int, tuple[str, dict[str, Any], Any]] = {}
        linear_acc: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
        x_cache_by_layer: dict[int, list[torch.Tensor]] = {}
        default_prefix = model_key_prefix or "model.language_model"

        def _acc_linear(key: str, g_mat: torch.Tensor) -> None:
            if skip_gdn_in_hout and is_gdn_recurrent_in_key(key):
                return
            g2 = g_mat.detach().reshape(-1, int(g_mat.shape[-1])).float().cpu()
            n_dim = int(g2.shape[1])
            if key not in linear_acc:
                linear_acc[key] = (
                    torch.zeros((n_dim * (n_dim + 1) // 2,), dtype=torch.float32),
                    torch.zeros((n_dim,), dtype=torch.float32),
                    0,
                )
            p_acc, d_acc, cnt = linear_acc[key]
            m = g2.T @ g2
            p_acc.add_(pack_sym_gpu(m))
            d_acc.add_(m.diagonal().contiguous())
            linear_acc[key] = (p_acc, d_acc, cnt + int(g2.shape[0]))

        def _get_w_in_out(mod: Any) -> torch.Tensor | None:
            inner = getattr(mod, "inner", None)
            w = (
                getattr(inner, "weight", None)
                if inner is not None
                else getattr(mod, "weight", None)
            )
            return w if isinstance(w, torch.Tensor) else None

        # Run forward per calibration row; compute exact sampled-logit gradient dL/dh at lm_head.
        saved_files = 0
        for r_idx, row in enumerate(cal_rows):
            ids = row.reshape(1, -1) if row.ndim == 1 else row
            layer_inputs: dict[int, torch.Tensor] = {}
            hidden: torch.Tensor | None = None

            if hasattr(model, "forward_modules"):
                hidden = model.forward_modules(ids, layer_inputs)
            else:
                state_x = ids
                for m_idx, mod in enumerate(modules[: logit_idx + 1]):
                    m_key = str(getattr(mod, "key", ""))
                    parsed = _extract_layer_idx_and_prefix(f"{m_key}.") if m_key else None
                    if parsed is not None:
                        layer_inputs[parsed[1]] = state_x.detach().cpu()
                    if m_idx == logit_idx:
                        break
                    out_m = mod.forward(state_x)
                    state_x = out_m[0] if isinstance(out_m, tuple) else out_m
                hidden = state_x

            if hidden is None:
                continue
            h2 = hidden.detach().reshape(-1, int(hidden.shape[-1])).float()
            w_h = lm_head_w.detach().to(device=h2.device, dtype=torch.float32)
            # EXL3 lm_head weight is [D, V]; HF is [V, D].
            if int(w_h.shape[0]) == int(h2.shape[-1]):
                logits = h2 @ w_h
                w_h_dv = w_h
            else:
                logits = h2 @ w_h.T
                w_h_dv = w_h.T

            gen = torch.Generator(device=logits.device).manual_seed(seed + r_idx)
            for _k in range(max(1, samples)):
                probs = torch.softmax(logits / max(1e-6, float(temperature)), dim=-1)
                toks = torch.multinomial(probs, 1, generator=gen)
                probs.scatter_add_(-1, toks, torch.full_like(toks, -1.0, dtype=probs.dtype))
                g_cur = probs @ w_h_dv.T
                g_rms_ref = g_cur.square().mean().sqrt().clamp(min=1e-12)

                # Reverse-propagate residual gradient across decoder blocks.
                for mod in reversed(modules[:logit_idx]):
                    m_key = str(getattr(mod, "key", ""))
                    parsed = _extract_layer_idx_and_prefix(f"{m_key}.") if m_key else None
                    if parsed is None:
                        continue
                    pref, l_idx = parsed
                    eff_pref = model_key_prefix or pref or default_prefix
                    mlp = getattr(mod, "mlp", None)
                    x_l = layer_inputs.get(l_idx)
                    if mlp is not None:
                        n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(mlp)
                        if collect_moe_experts and n_exp > 0 and dw is not None:
                            if l_idx not in moe_states:
                                moe_states[l_idx] = (
                                    eff_pref,
                                    _init_moe_accum_state(
                                        n_exp,
                                        int(g_cur.shape[-1]),
                                        inter_m,
                                        expert_gateup_full_hout=expert_gateup_full_hout,
                                    ),
                                    mlp,
                                )
                            routing = (
                                _compute_moe_routing(mlp, x_l, n_exp) if x_l is not None else None
                            )
                            tk_i, tk_w = routing if routing is not None else (None, None)
                            collect_routed_moe_hout(
                                out_path,
                                l_idx,
                                key_prefix=eff_pref,
                                g_mlp=g_cur,
                                num_experts=n_exp,
                                intermediate_size=inter_m,
                                x_mlp=x_l,
                                topk_idx=tk_i,
                                topk_weights=tk_w,
                                down_weights=dw,
                                gate_weights=gw,
                                up_weights=uw,
                                expert_gateup_full_hout=expert_gateup_full_hout,
                                shrink_tau=expert_shrink_tau,
                                accum_state=moe_states[l_idx][1],
                                finalize=False,
                                weight_layout=layout,
                            )
                        else:
                            for sub_name in ("down_proj", "gate_proj", "up_proj"):
                                sub = getattr(mlp, sub_name, None)
                                if sub is not None and _get_w_in_out(sub) is not None:
                                    sub_key = str(
                                        getattr(
                                            sub, "key", f"{eff_pref}.layers.{l_idx}.mlp.{sub_name}"
                                        )
                                    )
                                    if sub_name == "down_proj":
                                        _acc_linear(sub_key, g_cur)
                    attn = getattr(mod, "attn", None) or getattr(mod, "self_attn", None)
                    if attn is not None:
                        o_mod = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None)
                        if o_mod is not None:
                            o_key = str(
                                getattr(o_mod, "key", f"{eff_pref}.layers.{l_idx}.self_attn.o_proj")
                            )
                            _acc_linear(o_key, g_cur)
                    # Keep residual gradient RMS bounded across depth during surrogate pullback.
                    cur_rms = g_cur.square().mean().sqrt().clamp(min=1e-12)
                    g_cur = g_cur * (g_rms_ref / cur_rms)
            x_cache_by_layer.clear()

        for l_idx, (eff_pref, st, _mlp) in sorted(moe_states.items()):
            _finalize_moe_accum_state(
                out_path,
                l_idx,
                eff_pref,
                st,
                shrink_tau=expert_shrink_tau,
                save_workers=save_workers,
            )
            saved_files += 1 + 2 * int(st["num_experts"])

        for key, (p_acc, d_acc, cnt) in linear_acc.items():
            denom = float(max(1, cnt))
            _atomic_save_safetensors(
                {"hout": (p_acc / denom).contiguous(), "hout_diag": (d_acc / denom).contiguous()},
                out_path / f"{key}.safetensors",
            )
            saved_files += 1

        return saved_files
    finally:
        if owns_model and hasattr(model, "unload"):
            model.unload()


_PARTIAL_CKPT_VERSION = 1


def _yaqa_partial_ckpt_path(out_path: Path, pass_idx: int) -> Path:
    """Return the per-pass partial checkpoint path inside `out_path`."""
    return out_path / f"_yaqa_partial_pass{int(pass_idx)}.pt"


def _hash_cal_rows(cal_rows: list[torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest of calibration row shapes, dtypes, and token IDs."""
    h = hashlib.sha256()
    h.update(f"count={len(cal_rows)}|".encode("ascii"))
    for row in cal_rows:
        t = row.detach().cpu().contiguous()
        h.update(f"{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
        if t.numel() > 0:
            try:
                raw = t.view(torch.uint8).numpy().tobytes()
            except Exception:
                raw = bytes(t.reshape(-1).view(torch.uint8).tolist())
            h.update(raw)
        h.update(b";")
    return h.hexdigest()


def _hash_targets(target_dims: dict[str, int]) -> str:
    """Compute a deterministic SHA-256 digest of sorted `(key, out_features)` targets."""
    h = hashlib.sha256()
    for key in sorted(target_dims.keys()):
        h.update(f"{key}:{int(target_dims[key])}\n".encode())
    return h.hexdigest()


def _hash_moe_blocks(moe_blocks: list[tuple[str, int, Any]]) -> str:
    """Compute a deterministic SHA-256 digest of active MoE `(prefix, layer_idx)` blocks."""
    if not moe_blocks:
        return ""
    h = hashlib.sha256()
    for pref, l_idx, _mod in sorted(moe_blocks, key=lambda item: (int(item[1]), str(item[0]))):
        h.update(f"{pref}:{int(l_idx)}\n".encode())
    return h.hexdigest()


def _build_partial_ckpt_meta(
    *,
    model_dir: str | Path,
    rows: int,
    seqlen: int,
    cal_hash: str,
    samples: int,
    temperature: float,
    seed: int,
    tf32: bool,
    targets_hash: str,
    moe_layers_hash: str,
    expert_gateup_full_hout: bool,
    pass_index: int,
    total_passes: int,
) -> dict[str, Any]:
    """Build the validation metadata dictionary stored alongside a partial checkpoint."""
    try:
        resolved_model_dir = str(Path(model_dir).resolve())
    except OSError:
        resolved_model_dir = str(model_dir)
    return {
        "version": _PARTIAL_CKPT_VERSION,
        "model_dir": resolved_model_dir,
        "rows": int(rows),
        "seqlen": int(seqlen),
        "cal_hash": str(cal_hash),
        "samples": int(samples),
        "temperature": float(temperature),
        "seed": int(seed),
        "tf32": bool(tf32),
        "targets_hash": str(targets_hash),
        "moe_layers_hash": str(moe_layers_hash),
        "expert_gateup_full_hout": bool(expert_gateup_full_hout),
        "pass_index": int(pass_index),
        "total_passes": int(total_passes),
    }


def _cleanup_partial_ckpt(ckpt_path: Path) -> None:
    """Best-effort removal of a partial checkpoint file."""
    try:
        if ckpt_path.exists():
            ckpt_path.unlink()
    except OSError as exc:
        print(
            f" -- [yaqa_fast] Warning: failed to remove partial checkpoint {ckpt_path}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_tensor(
    t: Any,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    nonneg: bool = False,
) -> bool:
    if not (isinstance(t, torch.Tensor) and t.dtype == dtype and tuple(t.shape) == shape):
        return False
    return bool((t >= 0).all().item()) if nonneg else bool(torch.isfinite(t).all().item())


def _should_save_partial_ckpt(
    rows_done: int,
    total_rows: int,
    last_ckpt_rows: int,
    elapsed_since_ckpt_s: float,
    *,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
) -> bool:
    """Decide whether to write `_yaqa_partial_pass{N}.pt` after a flush."""
    if rows_done >= total_rows:
        return False
    if total_rows <= 16:
        return True
    if rows_done - last_ckpt_rows >= max(1, int(ckpt_every_rows)):
        return True
    return elapsed_since_ckpt_s >= max(0.0, float(ckpt_min_interval_s))


_PARTIAL_CKPT_RAW_VERSION = 2
_PARTIAL_CKPT_FORMAT = "raw_safetensors"


def _sync_ckpt_enabled() -> bool:
    """Return True when legacy synchronous torch.save partial checkpoints are requested."""
    return os.environ.get("PACK_LLAMA_YAQA_SYNC_CKPT", "0") == "1"


def _tensor_blake2b_hex(t: torch.Tensor) -> str:
    """Compute a deterministic 16-byte blake2b hex digest over a CPU tensor's raw bytes."""
    tc = t.detach().cpu().contiguous()
    if tc.numel() == 0:
        return hashlib.blake2b(b"", digest_size=16).hexdigest()
    u8 = tc.view(torch.uint8)
    try:
        mv = memoryview(u8.numpy())
        return hashlib.blake2b(mv, digest_size=16).hexdigest()
    except Exception:
        return hashlib.blake2b(bytes(u8.reshape(-1).tolist()), digest_size=16).hexdigest()


def _save_partial_ckpt_legacy(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Legacy synchronous pickle checkpoint writer (rollback via PACK_LLAMA_YAQA_SYNC_CKPT=1)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.parent / f"{ckpt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ckpt_path)
        return True
    except BaseException as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            print(
                f" -- [yaqa_fast] Warning: failed to save partial checkpoint {ckpt_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        raise


def _save_partial_ckpt_raw(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Atomically write a raw safetensors partial checkpoint with blake2b integrity metadata."""
    from safetensors.torch import save_file

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.parent / f"{ckpt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        hp = payload.get("hout_packed") or {}
        hd = payload.get("hout_diag") or {}
        tc = payload.get("tok_counts") or {}
        meta = payload.get("meta") or {}
        moe_raw = payload.get("moe_accum")

        tensors: dict[str, torch.Tensor] = {}
        digests: dict[str, str] = {}
        key_list = sorted(hp.keys())
        key_index: dict[str, str] = {}

        for idx, key in enumerate(key_list):
            sid = str(idx)
            key_index[key] = sid
            hp_t = hp[key].detach().cpu().contiguous()
            hp_name = f"hp.{sid}"
            tensors[hp_name] = hp_t
            digests[hp_name] = _tensor_blake2b_hex(hp_t)
            if key in hd:
                hd_t = hd[key].detach().cpu().contiguous()
                hd_name = f"hd.{sid}"
                tensors[hd_name] = hd_t
                digests[hd_name] = _tensor_blake2b_hex(hd_t)

        # Preserve any extra keys present only in hd (so loader validation catches mismatch cleanly).
        extra_hd_keys: dict[str, str] = {}
        for idx, key in enumerate(sorted(set(hd.keys()) - set(hp.keys()))):
            hd_name = f"hd_extra.{idx}"
            hd_t = hd[key].detach().cpu().contiguous()
            tensors[hd_name] = hd_t
            digests[hd_name] = _tensor_blake2b_hex(hd_t)
            extra_hd_keys[key] = hd_name

        moe_manifest: dict[str, Any] | None = None
        if moe_raw is not None and isinstance(moe_raw, dict):
            moe_manifest = {}
            for l_idx, (pref, st) in sorted(moe_raw.items(), key=lambda kv: int(kv[0])):
                l_str = str(int(l_idx))
                entry_meta: dict[str, Any] = {
                    "prefix": str(pref),
                    "num_experts": int(st["num_experts"]),
                    "hidden_size": int(st["hidden_size"]),
                    "intermediate_size": int(st["intermediate_size"]),
                    "full_gateup": bool(st["full_gateup"]),
                    "down_tokens": int(st["down_tokens"]),
                    "tensors": {},
                }
                for tk_name in ("down_packed", "down_diag", "gate_diag", "up_diag", "counts"):
                    t_val = st.get(tk_name)
                    if isinstance(t_val, torch.Tensor):
                        s_key = f"moe.{l_str}.{tk_name}"
                        t_cpu = t_val.detach().cpu().contiguous()
                        tensors[s_key] = t_cpu
                        digests[s_key] = _tensor_blake2b_hex(t_cpu)
                        entry_meta["tensors"][tk_name] = s_key
                for opt_name in ("gate_hout", "up_hout"):
                    t_val = st.get(opt_name)
                    if isinstance(t_val, torch.Tensor):
                        s_key = f"moe.{l_str}.{opt_name}"
                        t_cpu = t_val.detach().cpu().contiguous()
                        tensors[s_key] = t_cpu
                        digests[s_key] = _tensor_blake2b_hex(t_cpu)
                        entry_meta["tensors"][opt_name] = s_key
                moe_manifest[l_str] = entry_meta

        # Ensure safetensors always has a valid metadata manifest even when target dict is empty.
        manifest: dict[str, Any] = {
            "version": _PARTIAL_CKPT_RAW_VERSION,
            "meta": meta,
            "key_index": key_index,
            "extra_hd_keys": extra_hd_keys,
            "tok_counts": {str(k): tc[k] for k in sorted(tc.keys())},
            "moe_accum": moe_manifest,
            "digests": digests,
        }
        manifest_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        manifest_digest = hashlib.blake2b(manifest_json.encode("utf-8"), digest_size=16).hexdigest()
        sf_meta = {
            "yaqa_partial_format": _PARTIAL_CKPT_FORMAT,
            "yaqa_partial_version": str(_PARTIAL_CKPT_RAW_VERSION),
            "yaqa_partial_manifest": manifest_json,
            "yaqa_partial_manifest_digest": manifest_digest,
        }
        save_file(tensors, str(tmp), metadata=sf_meta)
        os.replace(tmp, ckpt_path)
        return True
    except BaseException as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            print(
                f" -- [yaqa_fast] Warning: failed to save partial checkpoint {ckpt_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        raise


def _save_partial_ckpt(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Atomically write a partial checkpoint (raw safetensors default; legacy pickle on rollback)."""
    if _sync_ckpt_enabled():
        return _save_partial_ckpt_legacy(ckpt_path, payload)
    return _save_partial_ckpt_raw(ckpt_path, payload)


_DEFAULT_SAVE_PARTIAL_CKPT = _save_partial_ckpt


class _AsyncPartialCkptWriter:
    """Background double-buffered partial checkpoint writer with atomic os.replace semantics.

    Alternates between two pre-allocated CPU snapshot slots so copying the next snapshot
    overlaps with background disk I/O without mutating in-flight tensors. Falls back to
    synchronous writes when `PACK_LLAMA_YAQA_SYNC_CKPT=1` or when `force_sync=True`.
    """

    def __init__(
        self,
        save_fn: Callable[[Path, dict[str, Any]], bool] | None = None,
        *,
        force_sync: bool = False,
    ) -> None:
        self._save_fn = _save_partial_ckpt if save_fn is None else save_fn
        self._force_sync = bool(force_sync)
        self._slots: list[dict[str, Any]] = [{}, {}]
        self._slot_idx = 0
        self._executor: ThreadPoolExecutor | None = None
        self._in_flight: Future[bool] | None = None
        self._lock = threading.Lock()
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._sync_writes = 0
        self._slot_allocs = 0
        self._slot_reuses = 0

    def _copy_tensor_into(
        self, cache: dict[str, torch.Tensor], key: str, src: torch.Tensor
    ) -> torch.Tensor:
        dst = cache.get(key)
        if (
            dst is not None
            and dst.device.type == "cpu"
            and dst.dtype == src.dtype
            and dst.shape == src.shape
        ):
            dst.copy_(src, non_blocking=False)
            self._slot_reuses += 1
            return dst
        new_buf = torch.empty(src.shape, dtype=src.dtype, device="cpu")
        new_buf.copy_(src, non_blocking=False)
        cache[key] = new_buf
        self._slot_allocs += 1
        return new_buf

    def _snapshot_payload(self, slot: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        hp_cache: dict[str, torch.Tensor] = slot.setdefault("hp", {})
        hd_cache: dict[str, torch.Tensor] = slot.setdefault("hd", {})
        moe_cache: dict[str, torch.Tensor] = slot.setdefault("moe", {})

        hp_snap = {
            k: self._copy_tensor_into(hp_cache, k, v)
            for k, v in (payload.get("hout_packed") or {}).items()
        }
        hd_snap = {
            k: self._copy_tensor_into(hd_cache, k, v)
            for k, v in (payload.get("hout_diag") or {}).items()
        }
        tc_snap = dict(payload.get("tok_counts") or {})
        meta_snap = dict(payload.get("meta") or {})
        snap: dict[str, Any] = {
            "meta": meta_snap,
            "hout_packed": hp_snap,
            "hout_diag": hd_snap,
            "tok_counts": tc_snap,
        }
        moe_raw = payload.get("moe_accum")
        if moe_raw is not None:
            moe_snap: dict[int, tuple[str, dict[str, Any]]] = {}
            for l_idx, (pref, st) in moe_raw.items():
                st_copy: dict[str, Any] = {}
                for sk, sv in st.items():
                    if isinstance(sv, torch.Tensor):
                        st_copy[sk] = self._copy_tensor_into(moe_cache, f"{l_idx}.{sk}", sv)
                    else:
                        st_copy[sk] = sv
                moe_snap[int(l_idx)] = (str(pref), st_copy)
            snap["moe_accum"] = moe_snap
        return snap

    def _reap_locked(self) -> bool:
        if self._in_flight is None:
            return True
        fut = self._in_flight
        self._in_flight = None
        try:
            ok = bool(fut.result())
        except Exception as exc:
            self._failed += 1
            print(
                f" -- [yaqa_fast] Warning: async partial checkpoint failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        if ok:
            self._completed += 1
        else:
            self._failed += 1
        return ok

    def submit(self, ckpt_path: Path, payload: dict[str, Any]) -> bool:
        """Enqueue a double-buffered background checkpoint write (or run synchronously if configured)."""
        if self._force_sync or _sync_ckpt_enabled():
            self.wait()
            with self._lock:
                self._submitted += 1
                self._sync_writes += 1
            ok = bool(self._save_fn(ckpt_path, payload))
            with self._lock:
                if ok:
                    self._completed += 1
                else:
                    self._failed += 1
            return ok

        # Snapshot into the currently inactive slot BEFORE waiting on the prior in-flight write,
        # overlapping memory copy with disk I/O while keeping both slots race-free.
        with self._lock:
            slot = self._slots[self._slot_idx]
            self._slot_idx = 1 - self._slot_idx
            snap = self._snapshot_payload(slot, payload)
            self._reap_locked()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yaqa-ckpt")
            self._submitted += 1
            self._in_flight = self._executor.submit(self._save_fn, ckpt_path, snap)
        return True

    def wait(self) -> bool:
        """Wait for any in-flight background checkpoint write to complete."""
        with self._lock:
            return self._reap_locked()

    def close(self) -> bool:
        """Flush any in-flight write, shut down the worker thread, and release double buffers."""
        ok = self.wait()
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            self._slots = [{}, {}]
        return ok

    def stats(self) -> dict[str, int]:
        """Return writer counters."""
        with self._lock:
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "failed": self._failed,
                "sync_writes": self._sync_writes,
                "slot_allocs": self._slot_allocs,
                "slot_reuses": self._slot_reuses,
            }


def _validate_moe_accum_payload(
    moe_raw: Any,
    *,
    expected_moe_layers: set[int],
    expert_gateup_full_hout: bool,
) -> dict[int, tuple[str, dict[str, Any]]] | None:
    """Validate deserialized `moe_accum` payload before resuming."""
    if not isinstance(moe_raw, dict):
        return None
    validated: dict[int, tuple[str, dict[str, Any]]] = {}
    for l_idx_raw, entry in moe_raw.items():
        if not _is_strict_int(l_idx_raw) or l_idx_raw not in expected_moe_layers:
            return None
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return None
        pref, state = entry
        if not isinstance(pref, str) or not isinstance(state, dict):
            return None
        try:
            n_exp = int(state["num_experts"])
            hidden = int(state["hidden_size"])
            inter = int(state["intermediate_size"])
            full_gu = bool(state["full_gateup"])
            down_tokens = int(state["down_tokens"])
        except (KeyError, TypeError, ValueError):
            return None
        if n_exp <= 0 or hidden <= 0 or inter <= 0 or down_tokens < 0:
            return None
        if full_gu != bool(expert_gateup_full_hout and inter <= 512):
            return None
        specs = (
            ("down_packed", torch.float32, (hidden * (hidden + 1) // 2,), False),
            ("down_diag", torch.float32, (hidden,), False),
            ("gate_diag", torch.float32, (n_exp, inter), False),
            ("up_diag", torch.float32, (n_exp, inter), False),
            ("counts", torch.long, (n_exp,), True),
        )
        if not all(_is_valid_tensor(state.get(k), dt, shp, nonneg=nn) for k, dt, shp, nn in specs):
            return None
        gh, uh = state.get("gate_hout"), state.get("up_hout")
        if full_gu:
            if not all(
                _is_valid_tensor(mat, torch.float32, (n_exp, inter, inter)) for mat in (gh, uh)
            ):
                return None
        elif gh is not None or uh is not None:
            return None
        validated[l_idx_raw] = (pref, state)
    return validated


def _sniff_ckpt_format(ckpt_path: Path) -> str:
    """Sniff whether `ckpt_path` is raw safetensors, legacy torch/pickle, or corrupt."""
    try:
        file_size = ckpt_path.stat().st_size
        if file_size < 2:
            return "corrupt"
        with open(ckpt_path, "rb") as f:
            head = f.read(16)
    except OSError:
        return "corrupt"
    if len(head) >= 9:
        hdr_len = struct.unpack("<Q", head[:8])[0]
        if 2 <= hdr_len < file_size and head[8:9] == b"{":
            return "raw_safetensors"
    if head.startswith(b"PK\x03\x04") or head[:1] == b"\x80":
        return "legacy_pt"
    return "corrupt"


def _load_partial_ckpt_raw(ckpt_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load and blake2b-verify a raw safetensors partial checkpoint."""
    from safetensors import safe_open

    try:
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            sf_meta = f.metadata() or {}
            if sf_meta.get("yaqa_partial_format") != _PARTIAL_CKPT_FORMAT:
                return None, "invalid raw checkpoint format tag"
            manifest_json = sf_meta.get("yaqa_partial_manifest", "")
            manifest_digest = sf_meta.get("yaqa_partial_manifest_digest", "")
            if not manifest_json or not manifest_digest:
                return None, "missing manifest or manifest digest"
            actual_md = hashlib.blake2b(manifest_json.encode("utf-8"), digest_size=16).hexdigest()
            if actual_md != manifest_digest:
                return None, "manifest integrity digest mismatch"
            manifest = json.loads(manifest_json)
            if not isinstance(manifest, dict):
                return None, "manifest is not a dict"
            digests = manifest.get("digests")
            if not isinstance(digests, dict):
                return None, "missing tensor digests map"

            file_keys = set(f.keys())
            if file_keys != set(digests.keys()):
                return None, "tensor key set does not match manifest digests"

            loaded_tensors: dict[str, torch.Tensor] = {}
            for t_name in file_keys:
                t_val = f.get_tensor(t_name)
                if _tensor_blake2b_hex(t_val) != digests[t_name]:
                    return None, f"integrity digest mismatch for tensor {t_name}"
                loaded_tensors[t_name] = t_val

        key_index = manifest.get("key_index")
        extra_hd_keys = manifest.get("extra_hd_keys") or {}
        tok_counts = manifest.get("tok_counts")
        meta = manifest.get("meta")
        if not (
            isinstance(key_index, dict) and isinstance(tok_counts, dict) and isinstance(meta, dict)
        ):
            return None, "incomplete manifest fields"

        hp: dict[str, torch.Tensor] = {}
        hd: dict[str, torch.Tensor] = {}
        for orig_key, sid in key_index.items():
            hp_name = f"hp.{sid}"
            if hp_name in loaded_tensors:
                hp[orig_key] = loaded_tensors[hp_name]
            hd_name = f"hd.{sid}"
            if hd_name in loaded_tensors:
                hd[orig_key] = loaded_tensors[hd_name]
        for orig_key, hd_name in extra_hd_keys.items():
            if hd_name in loaded_tensors:
                hd[orig_key] = loaded_tensors[hd_name]

        payload: dict[str, Any] = {
            "meta": meta,
            "hout_packed": hp,
            "hout_diag": hd,
            "tok_counts": tok_counts,
            "moe_accum": None,
        }
        moe_manifest = manifest.get("moe_accum")
        if moe_manifest is not None:
            if not isinstance(moe_manifest, dict):
                return None, "invalid moe_accum manifest"
            moe_out: dict[int, tuple[str, dict[str, Any]]] = {}
            for l_str, entry in moe_manifest.items():
                l_idx = int(l_str)
                t_map = entry.get("tensors") or {}
                st: dict[str, Any] = {
                    "num_experts": int(entry["num_experts"]),
                    "hidden_size": int(entry["hidden_size"]),
                    "intermediate_size": int(entry["intermediate_size"]),
                    "full_gateup": bool(entry["full_gateup"]),
                    "down_tokens": int(entry["down_tokens"]),
                    "gate_hout": None,
                    "up_hout": None,
                }
                for st_key, s_key in t_map.items():
                    st[st_key] = loaded_tensors[s_key]
                moe_out[l_idx] = (str(entry["prefix"]), st)
            payload["moe_accum"] = moe_out
        return payload, None
    except Exception as exc:
        return None, f"raw load error: {type(exc).__name__}: {exc}"


def _load_partial_ckpt(
    ckpt_path: Path,
    expected_meta: dict[str, Any],
    expected_dims: dict[str, int],
    *,
    expected_moe_layers: set[int] | None = None,
) -> dict[str, Any] | None:
    """Load and validate a partial checkpoint, discarding corrupted or mismatched files with a warning."""
    if not ckpt_path.is_file():
        return None

    def _discard(reason: str) -> None:
        print(
            f" -- [yaqa_fast] Warning: ignoring partial checkpoint {ckpt_path.name} ({reason}); "
            "starting pass from row 0",
            file=sys.stderr,
            flush=True,
        )
        _cleanup_partial_ckpt(ckpt_path)

    fmt = _sniff_ckpt_format(ckpt_path)
    if fmt == "raw_safetensors":
        payload, err = _load_partial_ckpt_raw(ckpt_path)
        if err is not None or payload is None:
            _discard(err or "raw checkpoint integrity failure")
            return None
    elif fmt == "legacy_pt":
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            _discard(f"load error: {type(exc).__name__}: {exc}")
            return None
    else:
        _discard("load error: unrecognized or corrupt checkpoint header")
        return None

    if not isinstance(payload, dict):
        _discard("payload is not a dict")
        return None
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        _discard("missing metadata dict")
        return None

    for field, exp_val in expected_meta.items():
        if field not in meta or meta[field] != exp_val:
            _discard(f"mismatch on {field}: ckpt={meta.get(field)!r} expected={exp_val!r}")
            return None

    completed_rows = meta.get("completed_rows")
    if (
        not _is_strict_int(completed_rows)
        or not isinstance(completed_rows, int)
        or completed_rows <= 0
        or completed_rows >= int(expected_meta["rows"])
    ):
        _discard(f"invalid completed_rows={completed_rows!r} for rows={expected_meta['rows']!r}")
        return None

    hp, hd, tc = payload.get("hout_packed"), payload.get("hout_diag"), payload.get("tok_counts")
    if not (isinstance(hp, dict) and isinstance(hd, dict) and isinstance(tc, dict)):
        _discard("missing accumulator dicts")
        return None

    exp_keys = set(expected_dims.keys())
    if set(hp.keys()) != exp_keys or set(hd.keys()) != exp_keys or set(tc.keys()) != exp_keys:
        _discard("accumulator key set mismatch")
        return None

    for key, n in expected_dims.items():
        if not _is_valid_tensor(hp[key], torch.float32, (n * (n + 1) // 2,)):
            _discard(f"invalid hout_packed tensor for {key}")
            return None
        if not _is_valid_tensor(hd[key], torch.float32, (n,)):
            _discard(f"invalid hout_diag tensor for {key}")
            return None
        if not _is_strict_int(tc[key]) or tc[key] < 0:
            _discard(f"invalid tok_counts value for {key}: {tc[key]!r}")
            return None

    result: dict[str, Any] = {
        "meta": meta,
        "completed_rows": completed_rows,
        "hout_packed": hp,
        "hout_diag": hd,
        "tok_counts": tc,
        "moe_accum": None,
    }
    if expected_moe_layers:
        if payload.get("moe_accum") is None:
            _discard("missing moe_accum payload for active MoE layers")
            return None
        moe_valid = _validate_moe_accum_payload(
            payload["moe_accum"],
            expected_moe_layers=expected_moe_layers,
            expert_gateup_full_hout=bool(expected_meta["expert_gateup_full_hout"]),
        )
        if moe_valid is None:
            _discard("invalid moe_accum payload")
            return None
        result["moe_accum"] = moe_valid
    return result


def _load_cal_token_weights_and_multimodal(
    cal_data: str | Path | None,
    cal_rows: list[torch.Tensor],
    *,
    image_token_id: int | None = None,
    alpha_vis: float = 0.10,
    multimodal_batches: Any = None,
    processor: Any = None,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    """Load optional per-token weights from cal.safetensors and/or multimodal sidecar.

    Reads:
    1. Optional ``token_weights`` tensor inside ``cal_data`` (when ``.safetensors``).
    2. Optional sidecar JSON at ``<cal_path>.multimodal.json`` (or stem + ``.multimodal.json``)
       with ``image_token_id``, ``alpha_vis``, ``visual_masks`` / ``rows``.
    3. Optional ``image_token_id`` token matching on ``cal_rows``.
    4. Optional ``multimodal_batches`` (with optional ``processor``).

    Returns ``(row_weights_list_or_None, meta_dict)``.
    """
    n_rows = len(cal_rows)
    if n_rows == 0:
        return None, {}

    row_lens = [int(r.numel()) for r in cal_rows]
    weights: list[torch.Tensor] = [torch.ones((ln,), dtype=torch.float32) for ln in row_lens]
    any_modified = False
    meta: dict[str, Any] = {
        "has_token_weights": False,
        "sidecar_path": None,
        "visual_tokens": 0,
        "alpha_vis": float(alpha_vis),
    }

    eff_alpha = float(alpha_vis)
    eff_img_tok_id = image_token_id

    if cal_data is not None:
        cp = Path(cal_data)
        if cp.is_file() and cp.suffix == ".safetensors":
            try:
                from safetensors import safe_open

                with safe_open(str(cp), framework="pt", device="cpu") as f:
                    if "token_weights" in set(f.keys()):
                        tw_raw = f.get_tensor("token_weights").detach().to(torch.float32)
                        if tw_raw.ndim == 2:
                            for i in range(min(n_rows, int(tw_raw.shape[0]))):
                                ln = row_lens[i]
                                sl = tw_raw[i, :ln].clamp(min=0.0)
                                weights[i][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
                        elif tw_raw.ndim == 1 and n_rows == 1:
                            sl = tw_raw[: row_lens[0]].clamp(min=0.0)
                            weights[0][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
            except Exception as exc:
                # Dummy/non-safetensors files in offline unit tests fall back cleanly.
                if exc.__class__.__name__ != "SafetensorError" and not isinstance(
                    exc, (OSError, ValueError, RuntimeError, KeyError, TypeError)
                ):
                    raise

        sidecar_candidates = [
            Path(f"{cp}.multimodal.json"),
            cp.with_suffix(".multimodal.json"),
        ]
        sidecar_path = next((p for p in sidecar_candidates if p.is_file()), None)
        if sidecar_path is not None:
            meta["sidecar_path"] = str(sidecar_path)
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "alpha_vis" in data and data["alpha_vis"] is not None:
                    eff_alpha = float(data["alpha_vis"])
                    meta["alpha_vis"] = eff_alpha
                if eff_img_tok_id is None and data.get("image_token_id") is not None:
                    eff_img_tok_id = int(data["image_token_id"])
                vm_list = data.get("visual_masks")
                if isinstance(vm_list, list):
                    for i in range(min(n_rows, len(vm_list))):
                        entry = vm_list[i]
                        if not entry:
                            continue
                        ln = row_lens[i]
                        mask = torch.zeros((ln,), dtype=torch.bool)
                        if isinstance(entry, list) and entry and isinstance(entry[0], list):
                            for span in entry:
                                if len(span) == 2:
                                    s0 = max(0, int(span[0]))
                                    s1 = min(ln, int(span[1]))
                                    if s1 > s0:
                                        mask[s0:s1] = True
                        else:
                            mv = torch.as_tensor(entry, dtype=torch.bool).reshape(-1)[:ln]
                            mask[: mv.numel()] = mv
                        if bool(mask.any()):
                            weights[i] = torch.where(mask, weights[i] * eff_alpha, weights[i])
                            meta["visual_tokens"] += int(mask.sum().item())
                            any_modified = True
                rows_info = data.get("rows")
                if isinstance(rows_info, list):
                    for i in range(min(n_rows, len(rows_info))):
                        ri = rows_info[i]
                        if not isinstance(ri, dict):
                            continue
                        ln = row_lens[i]
                        if ri.get("token_weights") is not None:
                            rw = torch.as_tensor(ri["token_weights"], dtype=torch.float32).reshape(
                                -1
                            )[:ln]
                            weights[i][: rw.numel()].copy_(rw.clamp(min=0.0))
                            any_modified = True
                            meta["has_token_weights"] = True
                        if ri.get("visual_mask") is not None:
                            mv = torch.as_tensor(ri["visual_mask"], dtype=torch.bool).reshape(-1)[
                                :ln
                            ]
                            if bool(mv.any()):
                                weights[i][: mv.numel()] = torch.where(
                                    mv,
                                    weights[i][: mv.numel()] * eff_alpha,
                                    weights[i][: mv.numel()],
                                )
                                meta["visual_tokens"] += int(mv.sum().item())
                                any_modified = True

    if eff_img_tok_id is not None:
        tid = int(eff_img_tok_id)
        for i, row in enumerate(cal_rows):
            flat = row.reshape(-1)
            vis = flat == tid
            if bool(vis.any()):
                weights[i] = torch.where(vis, weights[i] * eff_alpha, weights[i])
                meta["visual_tokens"] += int(vis.sum().item())
                any_modified = True

    if multimodal_batches is not None:
        mm_seq = list(multimodal_batches)
        for i in range(min(n_rows, len(mm_seq))):
            raw = mm_seq[i]
            if processor is not None and not isinstance(raw, dict) and callable(processor):
                raw = processor(raw, return_tensors="pt")
            if isinstance(raw, dict):
                ln = row_lens[i]
                for vm_key in ("visual_mask", "image_mask", "vision_mask"):
                    if vm_key in raw and raw[vm_key] is not None:
                        mv = torch.as_tensor(raw[vm_key], dtype=torch.bool).reshape(-1)[:ln]
                        if bool(mv.any()):
                            weights[i][: mv.numel()] = torch.where(
                                mv, weights[i][: mv.numel()] * eff_alpha, weights[i][: mv.numel()]
                            )
                            meta["visual_tokens"] += int(mv.sum().item())
                            any_modified = True
                        break

    if not any_modified:
        return None, {}
    return weights, meta


def _apply_row_token_weight_scale(
    grad_2d: torch.Tensor,
    row_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Scale 2D token vectors ``[T, D]`` by ``sqrt(w_t)`` so ``g.T @ g`` scales linearly by ``w_t``."""
    if row_weight is None:
        return grad_2d
    n_tok = int(grad_2d.shape[0])
    w = row_weight.detach().to(device=grad_2d.device, dtype=torch.float32).reshape(-1)
    if w.numel() == 0:
        return grad_2d
    if w.numel() != n_tok:
        if w.numel() > n_tok:
            w = w[:n_tok]
        else:
            pad = torch.ones((n_tok - w.numel(),), device=w.device, dtype=w.dtype)
            w = torch.cat([w, pad], dim=0)
    scale = torch.sqrt(w.clamp(min=0.0)).to(dtype=grad_2d.dtype).unsqueeze(-1)
    return grad_2d * scale


def _fallback_slice_8k_rows(
    cal_rows: list[torch.Tensor],
    row_weights: list[torch.Tensor] | None = None,
    *,
    split_threshold: int = 4096,
    start_idx: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, int]:
    """Slice rows longer than ``split_threshold`` into 50% 2K (2048) / 50% 4K (4096) chunks."""
    out_rows: list[torch.Tensor] = list(cal_rows[:start_idx])
    out_w: list[torch.Tensor] | None = (
        list(row_weights[:start_idx]) if row_weights is not None else None
    )
    long_seen = 0
    for idx in range(start_idx, len(cal_rows)):
        row = cal_rows[idx]
        rw = row_weights[idx] if (row_weights is not None and idx < len(row_weights)) else None
        seq_len = int(row.shape[-1])
        if seq_len <= int(split_threshold):
            out_rows.append(row)
            if out_w is not None and rw is not None:
                out_w.append(rw)
            continue
        # Alternate 2048 and 4096 across long rows for deterministic 50% 2K / 50% 4K split.
        chunk_len = 2048 if (long_seen % 2 == 0) else 4096
        long_seen += 1
        for s0 in range(0, seq_len, chunk_len):
            s1 = min(seq_len, s0 + chunk_len)
            if s1 - s0 < 16 and s0 > 0:
                continue
            out_rows.append(row[..., s0:s1].contiguous())
            if out_w is not None and rw is not None:
                out_w.append(rw[s0:s1].contiguous())
    return out_rows, out_w, long_seen


def _extract_moe_router_and_norm(
    mlp_mod: Any,
    *,
    root_mod: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract optional router weight ``[E, D]`` and input RMSNorm gamma ``[D]`` for FEED."""
    router_w: torch.Tensor | None = None
    gate = getattr(mlp_mod, "gate", None)
    if gate is None:
        gate = getattr(mlp_mod, "router", None)
    if gate is not None:
        router_w = _resolve_param_tensor(gate, "weight", root_mod=root_mod)
    rms_g: torch.Tensor | None = None
    for norm_attr in ("post_attention_layernorm", "input_layernorm", "norm"):
        nm = getattr(mlp_mod, norm_attr, None)
        if nm is not None:
            rms_g = _resolve_param_tensor(nm, "weight", root_mod=root_mod)
            if rms_g is not None:
                break
    return router_w, rms_g


def _detect_total_ram_bytes() -> int:
    """Detect total physical host RAM in bytes from /proc/meminfo or sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        pass
    return _detect_available_ram_bytes()


def estimate_model_safetensors_bytes(model_dir: str | Path) -> int:
    """Estimate total model weight shard bytes inside `model_dir`."""
    p = Path(model_dir)
    if not p.is_dir():
        return 0
    st_files = [f for f in p.glob("*.safetensors") if f.is_file() and not f.name.startswith(".")]
    if st_files:
        return sum(int(f.stat().st_size) for f in st_files)
    bin_files = [f for f in p.glob("*.bin") if f.is_file() and not f.name.startswith(".")]
    if bin_files:
        return sum(int(f.stat().st_size) for f in bin_files)
    return 0


def should_stream_yaqa_layers(
    model_dir: str | Path,
    *,
    avail_ram_bytes: int | None = None,
    ram_fraction: float = 0.8,
) -> bool:
    """Return True when model shards exceed `ram_fraction * host_ram` (>0.8 * RAM by default).

    Prevents HF `accelerate` offload from thrashing disk across every calibration row.
    """
    env_override = os.environ.get("PACK_LLAMA_YAQA_STREAM_LAYERS", "")
    if env_override == "1":
        return True
    if env_override == "0":
        return False
    model_bytes = estimate_model_safetensors_bytes(model_dir)
    if model_bytes <= 0:
        return False
    host_ram = (
        int(avail_ram_bytes)
        if (avail_ram_bytes is not None and avail_ram_bytes > 0)
        else _detect_total_ram_bytes()
    )
    if host_ram <= 0:
        return False
    return model_bytes > int(host_ram * float(ram_fraction))


def _advise_dontneed(path: Path) -> None:
    """Best-effort POSIX_FADV_DONTNEED so read-once >RAM shard pages do not evict hot RAM."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    with suppress(OSError):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _save_layer_input_spill(spill_dir: Path, layer_idx: int, rows: list[torch.Tensor]) -> Path:
    from safetensors.torch import save_file

    spill_dir.mkdir(parents=True, exist_ok=True)
    path = spill_dir / f"_act_layer_{int(layer_idx)}.safetensors"
    tmp = spill_dir / f"_act_layer_{int(layer_idx)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tensors = {f"r.{i}": r.detach().cpu().contiguous() for i, r in enumerate(rows)}
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, path)
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return path


def _load_layer_input_spill(path: Path) -> list[torch.Tensor]:
    from safetensors import safe_open

    rows: list[torch.Tensor] = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys(), key=lambda k: int(k.split(".", 1)[1]))
        for k in keys:
            rows.append(f.get_tensor(k))
    _advise_dontneed(path)
    with suppress(OSError):
        path.unlink(missing_ok=True)
    return rows


def collect_yaqa_batch_over_layer(
    *,
    num_layers: int,
    cal_rows: list[torch.Tensor],
    out_dir: str | Path,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    load_layer_fn: Callable[[int], torch.nn.Module],
    unload_layer_fn: Callable[[int, torch.nn.Module], None],
    lm_head_grad_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    find_layer_targets_fn: Callable[[int, torch.nn.Module], dict[str, torch.nn.Module]],
    compute_device: torch.device | str = "cpu",
    samples: int = 1,
    skip_gdn_in_hout: bool = True,
    row_token_weights: list[torch.Tensor] | None = None,
    resume: bool = True,
    save_workers: int = 4,
    token_chunk: int = 2048,
    max_act_ram_bytes: int | None = None,
    act_spill_dir: Path | None = None,
    layer_forward_fn: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] | None = None,
    register_layer_hooks_fn: Callable[
        [int, torch.nn.Module, list[Any], list[torch.Tensor | None], list[int]], None
    ]
    | None = None,
    finalize_layer_fn: Callable[[int, torch.nn.Module], int] | None = None,
) -> int:
    """Collect YAQA H_out with batch-over-layer streaming (at most 1 layer resident at a time).

    Processes ALL calibration rows through layer `l` before unloading it and loading layer
    `l + 1`, cutting disk reads on >RAM models from `O(rows * model_size)` to `O(2 * model_size)`.
    Saves each layer's `.safetensors` Hessian files immediately after its backward pass so peak
    Hessian accumulator memory is bounded by a single decoder layer.
    """
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = torch.device(compute_device)
    n_rows = len(cal_rows)
    n_samples = max(1, int(samples))
    if num_layers <= 0 or n_rows == 0:
        return 0

    def _call_layer(mod: torch.nn.Module, x_in: torch.Tensor) -> torch.Tensor:
        out = layer_forward_fn(mod, x_in) if layer_forward_fn is not None else mod(x_in)
        return out[0] if isinstance(out, tuple) else out

    # Step 1: Embed all calibration rows once.
    acts: list[torch.Tensor] = [embed_fn(row).detach().cpu() for row in cal_rows]
    per_layer_act_bytes = sum(a.numel() * a.element_size() for a in acts)
    total_act_bytes = per_layer_act_bytes * int(num_layers)
    spill_budget = (
        int(max_act_ram_bytes)
        if max_act_ram_bytes is not None
        else int(_detect_available_ram_bytes() * 0.45)
    )
    use_spill = total_act_bytes > max(0, spill_budget)
    spill_dir = Path(act_spill_dir) if act_spill_dir is not None else out_path / "_yaqa_stream_acts"
    ram_layer_inputs: list[list[torch.Tensor] | None] = [None] * int(num_layers)
    spill_paths: list[Path | None] = [None] * int(num_layers)

    try:
        # Step 2: Forward sweep (1 layer resident at a time across ALL calibration rows).
        for l_idx in range(int(num_layers)):
            if use_spill:
                spill_paths[l_idx] = _save_layer_input_spill(spill_dir, l_idx, acts)
            else:
                ram_layer_inputs[l_idx] = [a.clone() for a in acts]
            layer_mod = load_layer_fn(l_idx)
            try:
                with torch.no_grad():
                    for r_idx in range(n_rows):
                        x_dev = acts[r_idx].to(dev)
                        y_dev = _call_layer(layer_mod, x_dev)
                        acts[r_idx] = y_dev.detach().cpu()
                        del x_dev, y_dev
            finally:
                unload_layer_fn(l_idx, layer_mod)
                del layer_mod

        # Step 3: Compute dL/dh gradients at lm_head for all rows and samples.
        grads: list[list[torch.Tensor]] = [
            [lm_head_grad_fn(acts[r_idx], r_idx, k).detach().cpu() for k in range(n_samples)]
            for r_idx in range(n_rows)
        ]
        del acts

        # Step 4: Reverse backward sweep (1 layer resident at a time; save immediately per layer).
        saved_total = 0
        for l_idx in range(int(num_layers) - 1, -1, -1):
            sp = spill_paths[l_idx]
            if sp is not None:
                x_rows = _load_layer_input_spill(sp)
                spill_paths[l_idx] = None
            else:
                cached = ram_layer_inputs[l_idx]
                ram_layer_inputs[l_idx] = None
                x_rows = cached if cached is not None else []

            layer_mod = load_layer_fn(l_idx)
            hooks: list[Any] = []
            try:
                raw_targets = find_layer_targets_fn(l_idx, layer_mod)
                targets: dict[str, torch.nn.Module] = {}
                for key, mod in raw_targets.items():
                    if skip_gdn_in_hout and is_gdn_recurrent_in_key(key):
                        continue
                    targets[key] = mod

                save_keys: list[str] = []
                for key in targets:
                    dst = out_path / f"{key}.safetensors"
                    if resume and dst.is_file() and dst.stat().st_size > 64:
                        continue
                    save_keys.append(key)

                target_dims = [(key, int(targets[key].out_features)) for key in save_keys]  # type: ignore[arg-type]
                acc_dev = torch.device("cpu")
                if dev.type == "cuda" and target_dims and torch.cuda.is_available():
                    free_vram, _tot_vram = torch.cuda.mem_get_info(dev)
                    if can_accumulate_on_gpu(
                        target_dims,
                        free_vram_bytes=int(free_vram),
                        token_chunk=token_chunk,
                    ):
                        acc_dev = dev

                hout_packed: dict[str, torch.Tensor] = {}
                hout_diag: dict[str, torch.Tensor] = {}
                tok_counts: dict[str, int] = {}
                for key, n in target_dims:
                    hout_packed[key] = torch.zeros(
                        (n * (n + 1) // 2,), dtype=torch.float32, device=acc_dev
                    )
                    hout_diag[key] = torch.zeros((n,), dtype=torch.float32, device=acc_dev)
                    tok_counts[key] = 0

                max_n = max((n for _, n in target_dims), default=0)
                scratch = (
                    torch.empty((max_n, max_n), dtype=torch.float32, device=acc_dev)
                    if max_n > 0
                    else None
                )
                f32_stage = (
                    torch.empty(
                        (max(1, int(token_chunk)), max_n), dtype=torch.float32, device=acc_dev
                    )
                    if (acc_dev.type == "cuda" and max_n > 0)
                    else None
                )

                cur_row_w: list[torch.Tensor | None] = [None]
                cur_tag = [0, 0]
                seen_bwd: set[tuple[int, int, str]] = set()
                seen_lock = threading.Lock()
                row_bufs: dict[str, list[torch.Tensor]] = {key: [] for key in save_keys}

                def _make_hook(
                    key: str,
                    _cur_row_w=cur_row_w,
                    _cur_tag=cur_tag,
                    _seen_bwd=seen_bwd,
                    _seen_lock=seen_lock,
                    _row_bufs=row_bufs,
                ):
                    def _fwd(_mod, _inp, mod_out):
                        y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
                        if not isinstance(y, torch.Tensor) or not y.requires_grad:
                            return
                        rw_snap = _cur_row_w[0]

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_tag[0], _cur_tag[1], key)
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                            _row_bufs[key].append(g2)

                        y.register_hook(_bwd)

                    return _fwd

                for key in save_keys:
                    hooks.append(targets[key].register_forward_hook(_make_hook(key)))
                if register_layer_hooks_fn is not None:
                    register_layer_hooks_fn(l_idx, layer_mod, hooks, cur_row_w, cur_tag)

                for r_idx in range(n_rows):
                    cur_row_w[0] = (
                        row_token_weights[r_idx]
                        if (row_token_weights is not None and r_idx < len(row_token_weights))
                        else None
                    )
                    for k in range(n_samples):
                        cur_tag[0] = r_idx
                        cur_tag[1] = k
                        with seen_lock:
                            seen_bwd.clear()
                        x_in = x_rows[r_idx].to(dev).detach().requires_grad_(True)
                        y_out = _call_layer(layer_mod, x_in)
                        g_out = grads[r_idx][k].to(device=y_out.device, dtype=y_out.dtype)
                        y_out.backward(g_out)
                        if x_in.grad is not None:
                            grads[r_idx][k] = x_in.grad.detach().cpu()
                        del x_in, y_out, g_out

                        for key in save_keys:
                            bufs = row_bufs[key]
                            if not bufs:
                                continue
                            tok_counts[key] += accumulate_hessian_from_buffers(
                                bufs,
                                hout_packed[key],
                                hout_diag[key],
                                scratch=scratch,
                                f32_stage=f32_stage,
                                token_chunk=token_chunk,
                            )
                            bufs.clear()

                def _save_layer_key(
                    key: str,
                    _hp: dict[str, torch.Tensor] = hout_packed,
                    _hd: dict[str, torch.Tensor] = hout_diag,
                    _tc: dict[str, int] = tok_counts,
                ) -> str:
                    cnt = max(1, _tc[key])
                    hp_cpu = (_hp[key] / float(cnt)).detach().cpu().contiguous()
                    hd_cpu = (_hd[key] / float(cnt)).detach().cpu().contiguous()
                    tmp = out_path / f"{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                    dst = out_path / f"{key}.safetensors"
                    save_file({"hout": hp_cpu, "hout_diag": hd_cpu}, str(tmp))
                    os.replace(tmp, dst)
                    return key

                if save_keys:
                    with ThreadPoolExecutor(max_workers=max(1, int(save_workers))) as save_pool:
                        saved = list(save_pool.map(_save_layer_key, save_keys))
                    saved_total += len(saved)
                if finalize_layer_fn is not None:
                    saved_total += int(finalize_layer_fn(l_idx, layer_mod))

                del hout_packed, hout_diag, tok_counts, scratch, f32_stage, row_bufs
            finally:
                for h in hooks:
                    h.remove()
                unload_layer_fn(l_idx, layer_mod)
                del layer_mod, x_rows
        return saved_total
    finally:
        for sp in spill_paths:
            if sp is not None:
                with suppress(OSError):
                    sp.unlink(missing_ok=True)
        if use_spill and spill_dir.is_dir():
            with suppress(OSError):
                spill_dir.rmdir()


def _build_safetensors_weight_index(model_dir: Path) -> dict[str, Path]:
    """Map safetensors tensor key -> shard Path using index JSON or scanning shards."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = data.get("weight_map")
        if isinstance(wmap, dict):
            return {str(k): model_dir / str(v) for k, v in wmap.items()}
    from safetensors import safe_open

    out: dict[str, Path] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        if sf.name.startswith("."):
            continue
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in list(f.keys()):
                out[k] = sf
    return out


def _assign_module_weights_from_index(
    mod: torch.nn.Module,
    prefix: str,
    w_index: dict[str, Path],
    *,
    device: torch.device,
) -> list[Path]:
    """Load tensors for `mod` matching `prefix` from safetensors shards onto `device`."""
    from safetensors import safe_open

    by_shard: dict[Path, list[tuple[str, str]]] = {}
    for rel_name, _param in mod.named_parameters(recurse=True):
        full_key = f"{prefix}.{rel_name}" if prefix else rel_name
        shard = w_index.get(full_key)
        if shard is not None:
            by_shard.setdefault(shard, []).append((rel_name, full_key))

    loaded_shards: list[Path] = []
    for shard, entries in by_shard.items():
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for rel_name, full_key in entries:
                parts = rel_name.split(".")
                parent: Any = mod
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                attr = parts[-1]
                t = f.get_tensor(full_key).to(device=device)
                param = torch.nn.Parameter(t, requires_grad=False)
                setattr(parent, attr, param)
        loaded_shards.append(shard)
    return loaded_shards


def _release_module_to_meta(mod: torch.nn.Module, shards: list[Path]) -> None:
    """Release module parameter storage back to meta device and advise OS to drop read shards."""
    mod.to("meta")
    for s in shards:
        _advise_dontneed(s)


def _collect_yaqa_stream_hf_model(
    model_dir: str | Path,
    cal_rows: list[torch.Tensor],
    out_path: Path,
    *,
    devices: list[int],
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    model_key_prefix: str | None = None,
    row_token_weights: list[torch.Tensor] | None = None,
    resume: bool = True,
    save_workers: int = 4,
    logit_chunk_tokens: int = 256,
) -> int:
    """Batch-over-layer streaming HF collector used when model shards exceed 0.8 * host RAM."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    mdir = Path(model_dir)
    w_index = _build_safetensors_weight_index(mdir)
    if not w_index:
        raise RuntimeError(f"No safetensors shards found in {mdir}")

    cfg = AutoConfig.from_pretrained(str(mdir), trust_remote_code=False)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(cfg)

    inner_lm = getattr(skeleton, "model", None)
    layers_attr = getattr(inner_lm, "layers", None) if inner_lm is not None else None
    embed_mod = getattr(inner_lm, "embed_tokens", None) if inner_lm is not None else None
    norm_mod = getattr(inner_lm, "norm", None) if inner_lm is not None else None
    lm_head_mod = getattr(skeleton, "lm_head", None)
    if (
        inner_lm is None
        or not isinstance(layers_attr, torch.nn.ModuleList)
        or embed_mod is None
        or lm_head_mod is None
    ):
        raise RuntimeError(
            "Streaming layer collector requires standard model.{embed_tokens,layers,norm}/lm_head layout"
        )

    dev = (
        torch.device(f"cuda:{devices[0]}")
        if (devices and torch.cuda.is_available())
        else torch.device("cpu")
    )
    loaded_shard_cache: dict[int, list[Path]] = {}
    eff_prefix = (model_key_prefix or "model").rstrip(".")
    layer_prefix_base = f"{eff_prefix}.layers"

    embed_shards = _assign_module_weights_from_index(
        embed_mod, f"{eff_prefix}.embed_tokens", w_index, device=dev
    )
    embed_weight_backup: torch.Tensor | None = None
    if "lm_head.weight" not in w_index and hasattr(embed_mod, "weight"):
        embed_weight_backup = embed_mod.weight.detach().cpu().clone()

    def _embed_fn(row: torch.Tensor) -> torch.Tensor:
        ids = row.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        with torch.no_grad():
            return embed_mod(ids)

    # Embed immediately and unload embedding before layer sweep.
    acts_precomputed = [_embed_fn(r).detach().cpu() for r in cal_rows]
    _release_module_to_meta(embed_mod, embed_shards)

    embed_cursor = [0]

    def _pre_embed_fn(_row: torch.Tensor) -> torch.Tensor:
        i = embed_cursor[0]
        embed_cursor[0] = i + 1
        return acts_precomputed[i]

    def _load_layer(l_idx: int) -> torch.nn.Module:
        mod = layers_attr[l_idx]
        shards = _assign_module_weights_from_index(
            mod, f"{layer_prefix_base}.{l_idx}", w_index, device=dev
        )
        loaded_shard_cache[l_idx] = shards
        return mod

    def _unload_layer(l_idx: int, mod: torch.nn.Module) -> None:
        shards = loaded_shard_cache.pop(l_idx, [])
        _release_module_to_meta(mod, shards)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _find_layer_targets(l_idx: int, mod: torch.nn.Module) -> dict[str, torch.nn.Module]:
        out_t: dict[str, torch.nn.Module] = {}
        for sub_name, sub_mod in mod.named_modules():
            if isinstance(sub_mod, torch.nn.Linear) and sub_name:
                full_key = f"{layer_prefix_base}.{l_idx}.{sub_name}"
                if collect_moe_experts and _is_routed_moe_expert_key(full_key):
                    continue
                out_t[full_key] = sub_mod
        return out_t

    moe_layer_states: dict[int, dict[str, Any]] = {}
    moe_layer_x: dict[int, torch.Tensor] = {}

    def _register_moe_hooks(
        l_idx: int,
        layer_mod: torch.nn.Module,
        hooks: list[Any],
        cur_row_w: list[torch.Tensor | None],
        cur_tag: list[int],
    ) -> None:
        if not collect_moe_experts:
            return
        mlp_mod = getattr(layer_mod, "mlp", None)
        if mlp_mod is None:
            return
        has_experts = hasattr(mlp_mod, "experts") or (
            hasattr(mlp_mod, "gates") and hasattr(mlp_mod, "ups") and hasattr(mlp_mod, "downs")
        )
        has_router = (
            hasattr(mlp_mod, "gate")
            or hasattr(mlp_mod, "router")
            or hasattr(mlp_mod, "routing_gate")
        )
        if not (has_experts and has_router):
            return
        if resume:
            shared_p = out_path / f"_shared_layer_{int(l_idx)}_experts_down.safetensors"
            if shared_p.is_file() and shared_p.stat().st_size > 64:
                return
        seen_moe: set[tuple[int, int]] = set()

        def _pre(_m, args):
            if args and isinstance(args[0], torch.Tensor):
                moe_layer_x[l_idx] = args[0].detach().to(torch.bfloat16)

        def _fwd(_m, _inp, mod_out):
            y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
            if not isinstance(y, torch.Tensor) or not y.requires_grad:
                return
            rw_snap = cur_row_w[0]

            def _bwd(grad: torch.Tensor):
                tag = (cur_tag[0], cur_tag[1])
                if tag in seen_moe:
                    return
                seen_moe.add(tag)
                n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(
                    mlp_mod, root_mod=layer_mod
                )
                if n_exp <= 0 or dw is None:
                    return
                g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                if rw_snap is not None:
                    g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                if l_idx not in moe_layer_states:
                    moe_layer_states[l_idx] = _init_moe_accum_state(
                        n_exp,
                        int(g2.shape[-1]),
                        inter_m,
                        expert_gateup_full_hout=expert_gateup_full_hout,
                    )
                x_l = moe_layer_x.pop(l_idx, None)
                routing = (
                    _compute_moe_routing(mlp_mod, x_l, n_exp, root_mod=layer_mod)
                    if x_l is not None
                    else None
                )
                tk_i, tk_w = routing if routing is not None else (None, None)
                collect_routed_moe_hout(
                    out_path,
                    l_idx,
                    key_prefix=eff_prefix,
                    g_mlp=g2,
                    num_experts=n_exp,
                    intermediate_size=inter_m,
                    x_mlp=x_l,
                    topk_idx=tk_i,
                    topk_weights=tk_w,
                    down_weights=dw,
                    gate_weights=gw,
                    up_weights=uw,
                    expert_gateup_full_hout=expert_gateup_full_hout,
                    shrink_tau=expert_shrink_tau,
                    accum_state=moe_layer_states[l_idx],
                    finalize=False,
                    weight_layout=layout,
                )

            y.register_hook(_bwd)

        hooks.append(mlp_mod.register_forward_pre_hook(_pre))
        hooks.append(mlp_mod.register_forward_hook(_fwd))

    def _finalize_moe(l_idx: int, layer_mod: torch.nn.Module) -> int:
        st = moe_layer_states.pop(l_idx, None)
        moe_layer_x.pop(l_idx, None)
        if st is None:
            return 0
        mlp_mod = getattr(layer_mod, "mlp", None)
        feed_router_w: torch.Tensor | None = None
        feed_rms_g: torch.Tensor | None = None
        feed_gw: Any = None
        feed_uw: Any = None
        feed_layout = "out_in"
        if feed_cold_experts and mlp_mod is not None:
            feed_router_w, feed_rms_g = _extract_moe_router_and_norm(mlp_mod, root_mod=layer_mod)
            _ne, _im, feed_layout, _dw, feed_gw, feed_uw = _extract_hf_moe_expert_tensors(
                mlp_mod, root_mod=layer_mod
            )
        _finalize_moe_accum_state(
            out_path,
            l_idx,
            eff_prefix,
            st,
            shrink_tau=expert_shrink_tau,
            save_workers=save_workers,
            feed_cold_experts=feed_cold_experts,
            cold_tau=cold_tau,
            router_weight=feed_router_w,
            rms_gamma=feed_rms_g,
            gate_weights=feed_gw,
            up_weights=feed_uw,
            weight_layout=feed_layout,
        )
        return 1 + 2 * int(st["num_experts"])

    head_state: dict[str, Any] = {"loaded": False, "shards": []}

    def _ensure_head_loaded() -> None:
        if head_state["loaded"]:
            return
        sh: list[Path] = []
        if norm_mod is not None:
            sh.extend(
                _assign_module_weights_from_index(
                    norm_mod, f"{eff_prefix}.norm", w_index, device=dev
                )
            )
        if "lm_head.weight" in w_index:
            sh.extend(
                _assign_module_weights_from_index(lm_head_mod, "lm_head", w_index, device=dev)
            )
        elif embed_weight_backup is not None:
            lm_head_mod.weight = torch.nn.Parameter(
                embed_weight_backup.to(dev), requires_grad=False
            )
        head_state["shards"] = sh
        head_state["loaded"] = True

    gens: dict[int, torch.Generator] = {}
    chunk_t = max(1, int(logit_chunk_tokens))

    def _lm_head_grad(h_cpu: torch.Tensor, r_idx: int, _k: int) -> torch.Tensor:
        _ensure_head_loaded()
        h_in = h_cpu.to(dev).detach().requires_grad_(True)
        h_normed = norm_mod(h_in) if norm_mod is not None else h_in
        logits = lm_head_mod(h_normed)
        vocab = int(logits.shape[-1])
        logits_flat = logits.detach().reshape(-1, vocab)
        n_toks = int(logits_flat.shape[0])
        gen = gens.get(r_idx)
        if gen is None:
            gen = torch.Generator(device=logits.device).manual_seed(seed + r_idx)
            gens[r_idx] = gen
        grad_flat = torch.empty_like(logits_flat)
        for t0_idx in range(0, n_toks, chunk_t):
            t1_idx = min(n_toks, t0_idx + chunk_t)
            probs_c = torch.softmax(logits_flat[t0_idx:t1_idx].float() / temperature, dim=-1)
            toks = torch.multinomial(probs_c, 1, generator=gen)
            probs_c.scatter_add_(-1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype))
            grad_flat[t0_idx:t1_idx] = probs_c.to(logits.dtype)
        logits.backward(grad_flat.reshape(logits.shape))
        g_h = h_in.grad.detach().cpu() if h_in.grad is not None else torch.zeros_like(h_cpu)
        return g_h

    def _lm_head_grad_with_cleanup(h_cpu: torch.Tensor, r_idx: int, k: int) -> torch.Tensor:
        g_h = _lm_head_grad(h_cpu, r_idx, k)
        if r_idx == len(cal_rows) - 1 and k == max(1, samples) - 1 and head_state["loaded"]:
            if norm_mod is not None:
                norm_mod.to("meta")
            lm_head_mod.to("meta")
            for s in head_state["shards"]:
                _advise_dontneed(s)
            head_state["shards"] = []
            head_state["loaded"] = False
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return g_h

    return collect_yaqa_batch_over_layer(
        num_layers=len(layers_attr),
        cal_rows=cal_rows,
        out_dir=out_path,
        embed_fn=_pre_embed_fn,
        load_layer_fn=_load_layer,
        unload_layer_fn=_unload_layer,
        lm_head_grad_fn=_lm_head_grad_with_cleanup,
        find_layer_targets_fn=_find_layer_targets,
        compute_device=dev,
        samples=samples,
        skip_gdn_in_hout=skip_gdn_in_hout,
        row_token_weights=row_token_weights,
        resume=resume,
        save_workers=save_workers,
        register_layer_hooks_fn=_register_moe_hooks,
        finalize_layer_fn=_finalize_moe,
    )


def collect_yaqa_1pass(
    model_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    devices: list[int],
    reserve_vram: list[float] | None = None,
    rows: int | None = None,
    cols: int | None = None,
    flush_rows: int = 16,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    tf32: bool = True,
    save_workers: int = 8,
    grad_ckpt: bool = True,
    logit_chunk_tokens: int = 256,
    max_ram_gb: float | None = None,
    resume: bool = True,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = False,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    alpha_vis: float = 0.10,
    image_token_id: int | None = None,
    multimodal_batches: Any = None,
    processor: Any = None,
    model_key_prefix: str | None = None,
    backend: str = "auto",
) -> int:
    """Collect full FP32 unweighted `Hout` for decoder layers, auto-batching by host RAM.

    Streams BF16 backward gradients `d` asynchronously to pinned host RAM for
    `flush_rows` rows, then runs Triton BF16 upper-triangular packed SYRK on all GPUs
    in parallel and accumulates into packed upper-tri FP32 host arrays. Automatically
    shrinks `flush_rows` or splits into multiple target passes when RAM is tight, and
    skips already-saved `.safetensors` files when `resume=True`.
    """
    from safetensors.torch import save_file

    yh = _import_yaqa_hessians()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)

    if reserve_vram is None:
        # With gradient checkpointing enabled, peak activation VRAM is ~2-4 GB/GPU,
        # so keeping reserve_vram low (8 GB, 10 GB on last GPU) keeps 30B BF16 100%
        # resident on 2x 48 GB GPUs without accelerate CPU/disk offload.
        if grad_ckpt:
            eff_reserve = [8.0] * len(devices)
            if eff_reserve:
                eff_reserve[-1] = 10.0
        else:
            eff_reserve = [24.0] * len(devices)
    else:
        eff_reserve = list(reserve_vram)

    ns = argparse.Namespace(
        model_dir=str(model_dir),
        cal_data=str(cal_data),
        out_dir=str(out_path),
        device=",".join(str(d) for d in devices),
        hessian_device=None,
        reserve_vram=eff_reserve,
        layers=None,
        head=False,
        rows=rows,
        skip_rows=0,
        cols=cols,
        sides="out",
        passes=None,
        unweighted=True,
        diag=False,
        samples=samples,
        temperature=temperature,
        seed=seed,
        tf32=tf32,
        pattern=".*",
        key_prefix=None,
        dry_run=False,
        log_interval=16,
    )

    if backend not in ("auto", "hf", "exl3"):
        raise ValueError(f"backend must be 'auto', 'hf', or 'exl3', got {backend!r}")

    t0 = time.time()
    cal_rows = yh.load_rows(ns)
    row_token_weights, mm_meta = _load_cal_token_weights_and_multimodal(
        cal_data,
        cal_rows,
        image_token_id=image_token_id,
        alpha_vis=alpha_vis,
        multimodal_batches=multimodal_batches,
        processor=processor,
    )
    if mm_meta:
        print(
            f" -- [yaqa_fast] Loaded token weights/multimodal metadata: "
            f"has_token_weights={mm_meta.get('has_token_weights')}, "
            f"visual_tokens={mm_meta.get('visual_tokens')}, "
            f"alpha_vis={mm_meta.get('alpha_vis')}",
            file=sys.stderr,
            flush=True,
        )
    if backend == "exl3":
        try:
            saved_exl3 = _collect_yaqa_exl3_fallback(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                model_key_prefix=model_key_prefix,
                samples=samples,
                temperature=temperature,
                seed=seed,
                save_workers=save_workers,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        return saved_exl3

    if should_stream_yaqa_layers(model_dir):
        print(
            " -- [yaqa_fast] Model exceeds 0.8 * host RAM; attempting batch-over-layer streaming",
            file=sys.stderr,
            flush=True,
        )
        try:
            saved_stream = _collect_yaqa_stream_hf_model(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                samples=samples,
                temperature=temperature,
                seed=seed,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                feed_cold_experts=feed_cold_experts,
                cold_tau=cold_tau,
                model_key_prefix=model_key_prefix,
                row_token_weights=row_token_weights,
                resume=resume,
                save_workers=save_workers,
                logit_chunk_tokens=logit_chunk_tokens,
            )
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            return saved_stream
        except Exception as stream_exc:
            print(
                f" -- [yaqa_fast] Batch-over-layer streaming unavailable ({type(stream_exc).__name__}: "
                f"{stream_exc}); falling back to standard loader",
                file=sys.stderr,
                flush=True,
            )

    try:
        model = yh.load_model(ns, devices)
    except (ValueError, KeyError, ImportError, OSError, RuntimeError) as exc:
        if backend == "hf":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            raise
        print(
            f" -- [yaqa_fast] HF model load failed ({type(exc).__name__}: {exc}); "
            "falling back to exllamav3 backend",
            file=sys.stderr,
            flush=True,
        )
        try:
            saved_exl3 = _collect_yaqa_exl3_fallback(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                model_key_prefix=model_key_prefix,
                samples=samples,
                temperature=temperature,
                seed=seed,
                save_workers=save_workers,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        return saved_exl3

    gc_active = False
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            gc_active = True
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
                gc_active = True
            except (TypeError, ValueError, RuntimeError) as exc:
                print(
                    f"[yaqa_fast] gradient_checkpointing_enable failed: {exc}",
                    file=sys.stderr,
                )
                gc_active = False
        except (ValueError, RuntimeError) as exc:
            print(
                f"[yaqa_fast] gradient_checkpointing_enable failed: {exc}",
                file=sys.stderr,
            )
            gc_active = False
    if gc_active:
        # HuggingFace GradientCheckpointingLayer only checkpoints when module.training is True.
        # Keep any Dropout submodules in eval() so forward/backward remains 100% deterministic.
        model.train()
        for sub_m in model.modules():
            if isinstance(sub_m, torch.nn.Dropout):
                sub_m.eval()
    targets, first, _last, _head = yh.find_targets(ns, model)
    targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}

    if skip_gdn_in_hout:
        before_gdn = len(targets)
        targets = {
            name: (key, mod)
            for name, (key, mod) in targets.items()
            if not (is_gdn_recurrent_in_key(name) or is_gdn_recurrent_in_key(key))
        }
        skipped_gdn = before_gdn - len(targets)
        if skipped_gdn > 0:
            print(
                f" -- [yaqa_fast] GDN guard: skipping 2-sided hout on {skipped_gdn} recurrent in_proj tensors",
                file=sys.stderr,
                flush=True,
            )

    moe_blocks: list[tuple[str, int, Any]] = []
    if collect_moe_experts:
        eff_model_key_prefix = model_key_prefix
        if eff_model_key_prefix is None:
            prefix_counts: dict[str, int] = {}
            for _name, (key, _mod) in targets.items():
                parsed = _extract_layer_idx_and_prefix(key)
                if parsed is not None:
                    pref, _l_idx = parsed
                    prefix_counts[pref] = prefix_counts.get(pref, 0) + 1
            if prefix_counts:
                eff_model_key_prefix = max(prefix_counts.items(), key=lambda kv: kv[1])[0]
        moe_blocks = _discover_hf_moe_blocks(model, key_prefix=eff_model_key_prefix)
        if moe_blocks:
            before_exp = len(targets)
            targets = {
                name: (key, mod)
                for name, (key, mod) in targets.items()
                if not (_is_routed_moe_expert_key(name) or _is_routed_moe_expert_key(key))
            }
            skipped_exp = before_exp - len(targets)
            print(
                f" -- [yaqa_fast] MoE H_out: discovered {len(moe_blocks)} MoE mlp blocks "
                f"(prefix={eff_model_key_prefix!r}, excluded {skipped_exp} per-expert linear targets from dense buffer)",
                file=sys.stderr,
                flush=True,
            )

    if not targets and not moe_blocks:
        raise RuntimeError("No decoder linear targets found")

    pending_moe_blocks: list[tuple[str, int, Any]] = []
    if resume:
        pending_targets = {}
        for name, (key, mod) in targets.items():
            existing = out_path / f"{key}.safetensors"
            if existing.is_file() and existing.stat().st_size > 64:
                continue
            pending_targets[name] = (key, mod)
        skipped_cnt = len(targets) - len(pending_targets)
        if skipped_cnt > 0:
            print(
                f" -- [yaqa_fast] Resume: skipping {skipped_cnt}/{len(targets)} existing files",
                file=sys.stderr,
                flush=True,
            )
        for pref, l_idx, mlp_mod in moe_blocks:
            shared_p = out_path / f"_shared_layer_{l_idx}_experts_down.safetensors"
            if shared_p.is_file() and shared_p.stat().st_size > 64:
                continue
            pending_moe_blocks.append((pref, l_idx, mlp_mod))
        if not pending_targets and not pending_moe_blocks:
            del model
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            return len(targets)
    else:
        pending_targets = dict(targets)
        pending_moe_blocks = list(moe_blocks)

    max_seq_len = max((int(r.numel()) for r in cal_rows), default=int(cols or 2048))
    cal_hash = _hash_cal_rows(cal_rows)
    avail_bytes = (
        int(max_ram_gb * (1024**3))
        if (max_ram_gb is not None and max_ram_gb > 0)
        else _detect_available_ram_bytes()
    )
    pass_batches, eff_flush_rows = plan_yaqa_ram_batches(
        [(name, int(mod.out_features)) for name, (_k, mod) in pending_targets.items()],
        seq_len=max_seq_len,
        avail_ram_bytes=avail_bytes,
        requested_flush_rows=flush_rows,
    )
    if not pass_batches and pending_moe_blocks:
        pass_batches = [[]]

    in_device = model.get_input_embeddings().weight.device
    d2h_streams: dict[int, torch.cuda.Stream] = {
        d: torch.cuda.Stream(device=torch.device(f"cuda:{d}")) for d in devices
    }

    print(
        f" -- [yaqa_fast] Collection plan: {len(pending_targets)} pending tensors "
        f"({len(pass_batches)} pass(es)), flush_rows={eff_flush_rows}, "
        f"avail_ram={avail_bytes / (1024**3):.1f} GiB, GPUs={devices}, "
        f"{len(cal_rows)} rows, grad_ckpt={gc_active}, reserve_vram={eff_reserve}",
        file=sys.stderr,
        flush=True,
    )

    saved_total = len(targets) - len(pending_targets)
    chunk_t = max(1, int(logit_chunk_tokens))

    try:
        for pass_idx, batch_names in enumerate(pass_batches, start=1):
            batch_targets = {name: pending_targets[name] for name in batch_names}
            by_dev: dict[int, list[tuple[str, str, Any]]] = {d: [] for d in devices}
            for name, (key, mod) in batch_targets.items():
                if mod.weight.device.type == "cuda":
                    dev_idx = (
                        int(mod.weight.device.index) if mod.weight.device.index is not None else 0
                    )
                else:
                    dev_idx = int(devices[0]) if devices else -1
                by_dev.setdefault(dev_idx, []).append((name, key, mod))
                if dev_idx >= 0 and dev_idx not in d2h_streams:
                    d2h_streams[dev_idx] = torch.cuda.Stream(device=torch.device(f"cuda:{dev_idx}"))

            cuda_devs = [d for d in by_dev if d >= 0 and torch.cuda.is_available()]
            per_dev_pin_budget = (
                max(64 * 1024**2, int(avail_bytes * 0.25) // max(1, len(cuda_devs)))
                if cuda_devs
                else 0
            )
            slab_pools: dict[int, _PinnedSlabPool] = {
                d: _PinnedSlabPool(
                    slab_bytes=min(256 * 1024**2, max(64 * 1024**2, per_dev_pin_budget // 4)),
                    max_total_bytes=per_dev_pin_budget,
                    pin_memory=True,
                )
                for d in cuda_devs
            }
            gpu_accum_devs: set[int] = set()
            for d in cuda_devs:
                dev_dims = [(key, int(mod.out_features)) for _n, key, mod in by_dev.get(d, [])]
                if not dev_dims:
                    continue
                try:
                    free_vram, _tot_vram = torch.cuda.mem_get_info(torch.device(f"cuda:{d}"))
                except Exception:
                    free_vram = 0
                if can_accumulate_on_gpu(
                    dev_dims, free_vram_bytes=int(free_vram), token_chunk=2048
                ):
                    gpu_accum_devs.add(d)
                else:
                    print(
                        f" -- [yaqa_fast] VRAM tight on cuda:{d}; using CPU Hessian accumulation fallback",
                        file=sys.stderr,
                        flush=True,
                    )

            hout_packed: dict[str, torch.Tensor] = {}
            hout_diag: dict[str, torch.Tensor] = {}
            tok_counts: dict[str, int] = {}
            d_buffers: dict[str, list[torch.Tensor]] = {}
            out_dims: dict[str, int] = {}
            key_dev: dict[str, int] = {}

            for dev_idx, items in by_dev.items():
                acc_device = (
                    torch.device(f"cuda:{dev_idx}")
                    if dev_idx in gpu_accum_devs
                    else torch.device("cpu")
                )
                for _name, key, mod in items:
                    n = int(mod.out_features)
                    out_dims[key] = n
                    key_dev[key] = dev_idx
                    hout_packed[key] = torch.zeros(
                        (n * (n + 1) // 2,), dtype=torch.float32, device=acc_device
                    )
                    hout_diag[key] = torch.zeros((n,), dtype=torch.float32, device=acc_device)
                    tok_counts[key] = 0
                    d_buffers[key] = []

            ckpt_path = _yaqa_partial_ckpt_path(out_path, pass_idx)
            active_moe_blocks = pending_moe_blocks if pass_idx == 1 else []
            ckpt_meta = _build_partial_ckpt_meta(
                model_dir=model_dir,
                rows=len(cal_rows),
                seqlen=max_seq_len,
                cal_hash=cal_hash,
                samples=samples,
                temperature=temperature,
                seed=seed,
                tf32=tf32,
                targets_hash=_hash_targets(out_dims),
                moe_layers_hash=_hash_moe_blocks(active_moe_blocks),
                expert_gateup_full_hout=bool(expert_gateup_full_hout),
                pass_index=pass_idx,
                total_passes=len(pass_batches),
            )
            start_row = 0
            moe_accum_init: dict[int, tuple[str, dict[str, Any]]] | None = None
            if resume:
                loaded_ckpt = _load_partial_ckpt(
                    ckpt_path,
                    ckpt_meta,
                    out_dims,
                    expected_moe_layers={int(l_idx) for _p, l_idx, _m in active_moe_blocks},
                )
                if loaded_ckpt is not None:
                    start_row = int(loaded_ckpt["completed_rows"])
                    for key in out_dims:
                        hout_packed[key].copy_(loaded_ckpt["hout_packed"][key])
                        hout_diag[key].copy_(loaded_ckpt["hout_diag"][key])
                        tok_counts[key] = int(loaded_ckpt["tok_counts"][key])
                    if active_moe_blocks and loaded_ckpt.get("moe_accum") is not None:
                        moe_accum_init = loaded_ckpt["moe_accum"]
                    print(
                        f" -- [yaqa_fast] Resume: loaded partial checkpoint for pass "
                        f"{pass_idx}/{len(pass_batches)} at row {start_row}/{len(cal_rows)} "
                        f"from {ckpt_path.name}",
                        file=sys.stderr,
                        flush=True,
                    )
            last_ckpt_rows = start_row
            last_ckpt_t = time.monotonic()
            eff_ckpt_every_rows = max(1, int(ckpt_every_rows))
            eff_ckpt_min_interval_s = max(0.0, float(ckpt_min_interval_s))
            ckpt_writer = _AsyncPartialCkptWriter(
                save_fn=_save_partial_ckpt,
                force_sync=(_save_partial_ckpt is not _DEFAULT_SAVE_PARTIAL_CKPT),
            )

            # Belt-and-suspenders dedup guard so gradient checkpointing recomputation never double-counts.
            cur_step = [0, 0]
            cur_row_w: list[torch.Tensor | None] = [None]
            seen_lock = threading.Lock()
            seen_bwd: set[tuple[int, int, str]] = set()

            def _make_fwd_hook(
                key: str,
                _cur_step=cur_step,
                _cur_row_w=cur_row_w,
                _seen_bwd=seen_bwd,
                _seen_lock=seen_lock,
                _d_buffers=d_buffers,
                _slab_pools=slab_pools,
            ):
                def _fwd(_mod, _inp, mod_out):
                    if mod_out.requires_grad:
                        rw_snap = _cur_row_w[0]

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], key)
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, grad.shape[-1])
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                            g2 = g2.to(torch.bfloat16)
                            if g2.is_cuda:
                                dev_idx = g2.device.index
                                cstream = d2h_streams.get(dev_idx)
                                if cstream is not None:
                                    cstream.wait_stream(torch.cuda.current_stream(g2.device))
                                    pool = _slab_pools.get(dev_idx)
                                    with torch.cuda.stream(cstream):
                                        if pool is not None:
                                            host_buf = pool.alloc(g2.shape, torch.bfloat16)
                                        else:
                                            host_buf = torch.empty(
                                                g2.shape, dtype=torch.bfloat16, pin_memory=True
                                            )
                                        host_buf.copy_(g2, non_blocking=True)
                                    g2.record_stream(cstream)
                                    _d_buffers[key].append(host_buf)
                                    return
                            _d_buffers[key].append(g2.cpu())

                        mod_out.register_hook(_bwd)

                return _fwd

            hooks = []
            for _name, (key, mod) in batch_targets.items():
                hooks.append(mod.register_forward_hook(_make_fwd_hook(key)))

            moe_accum: dict[int, tuple[str, dict[str, Any]]] = {}
            if moe_accum_init:
                moe_accum.update(moe_accum_init)
            moe_x_cache: dict[int, torch.Tensor] = {}
            moe_block_map: dict[int, Any] = {
                int(l_idx): mlp_mod for _p, l_idx, mlp_mod in pending_moe_blocks
            }
            if pass_idx == 1 and pending_moe_blocks:

                def _make_moe_pre_hook(layer_idx: int, _moe_x=moe_x_cache):
                    def _pre(_mod, args):
                        if args and isinstance(args[0], torch.Tensor):
                            _moe_x[layer_idx] = args[0].detach().to(torch.bfloat16)

                    return _pre

                def _make_moe_fwd_hook(
                    pref: str,
                    layer_idx: int,
                    mlp_mod: Any,
                    _cur_step=cur_step,
                    _cur_row_w=cur_row_w,
                    _seen_bwd=seen_bwd,
                    _seen_lock=seen_lock,
                    _moe_accum=moe_accum,
                    _moe_x=moe_x_cache,
                    _root_mod=model,
                ):
                    def _fwd(_mod, _inp, mod_out):
                        y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
                        if not isinstance(y, torch.Tensor) or not y.requires_grad:
                            return
                        rw_snap = _cur_row_w[0]

                        def _bwd_moe(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], f"__moe_mlp_{layer_idx}")
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(
                                mlp_mod, root_mod=_root_mod
                            )
                            if n_exp <= 0 or dw is None:
                                return
                            g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                            if layer_idx not in _moe_accum:
                                _moe_accum[layer_idx] = (
                                    pref,
                                    _init_moe_accum_state(
                                        n_exp,
                                        int(g2.shape[-1]),
                                        inter_m,
                                        expert_gateup_full_hout=expert_gateup_full_hout,
                                    ),
                                )
                            x_l = _moe_x.pop(layer_idx, None)
                            routing = (
                                _compute_moe_routing(mlp_mod, x_l, n_exp, root_mod=_root_mod)
                                if x_l is not None
                                else None
                            )
                            tk_i, tk_w = routing if routing is not None else (None, None)
                            collect_routed_moe_hout(
                                out_path,
                                layer_idx,
                                key_prefix=pref,
                                g_mlp=g2,
                                num_experts=n_exp,
                                intermediate_size=inter_m,
                                x_mlp=x_l,
                                topk_idx=tk_i,
                                topk_weights=tk_w,
                                down_weights=dw,
                                gate_weights=gw,
                                up_weights=uw,
                                expert_gateup_full_hout=expert_gateup_full_hout,
                                shrink_tau=expert_shrink_tau,
                                accum_state=_moe_accum[layer_idx][1],
                                finalize=False,
                                weight_layout=layout,
                            )

                        y.register_hook(_bwd_moe)

                    return _fwd

                for pref, l_idx, mlp_mod in pending_moe_blocks:
                    hooks.append(mlp_mod.register_forward_pre_hook(_make_moe_pre_hook(l_idx)))
                    hooks.append(
                        mlp_mod.register_forward_hook(_make_moe_fwd_hook(pref, l_idx, mlp_mod))
                    )

            def _start_graph(_mod, a, kw):
                if len(a):
                    return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
                kw2 = dict(kw)
                kw2["hidden_states"] = kw2["hidden_states"].detach().requires_grad_(True)
                return a, kw2

            hooks.append(first.register_forward_pre_hook(_start_graph, with_kwargs=True))

            def _flush_device(
                dev_idx: int,
                _by_dev=by_dev,
                _out_dims=out_dims,
                _d_buffers=d_buffers,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
                _gpu_accum_devs=gpu_accum_devs,
                _slab_pools=slab_pools,
            ) -> None:
                if dev_idx < 0:
                    items = _by_dev.get(dev_idx, [])
                    for _name, key, _mod in items:
                        bufs = _d_buffers[key]
                        if not bufs:
                            continue
                        _tok_counts[key] += accumulate_hessian_from_buffers(
                            bufs, _hout_packed[key], _hout_diag[key]
                        )
                        bufs.clear()
                    return
                dev = torch.device(f"cuda:{dev_idx}")
                torch.cuda.set_device(dev)
                d2h_streams[dev_idx].synchronize()
                items = _by_dev.get(dev_idx, [])
                if not items:
                    return
                max_n = max(_out_dims[key] for _, key, _ in items)
                scratch = torch.empty((max_n, max_n), dtype=torch.float32, device=dev)
                f32_stage = torch.empty((2048, max_n), dtype=torch.float32, device=dev)
                use_gpu_acc = dev_idx in _gpu_accum_devs
                try:
                    if use_gpu_acc:
                        for _name, key, _mod in items:
                            bufs = _d_buffers[key]
                            if not bufs:
                                continue
                            _tok_counts[key] += accumulate_hessian_from_buffers(
                                bufs,
                                _hout_packed[key],
                                _hout_diag[key],
                                scratch=scratch,
                                f32_stage=f32_stage,
                                token_chunk=2048,
                                non_blocking_h2d=True,
                            )
                        # Single sync per device per flush before resetting the pinned slab pool.
                        torch.cuda.current_stream(dev).synchronize()
                        for _name, key, _mod in items:
                            _d_buffers[key].clear()
                    else:
                        for _name, key, _mod in items:
                            bufs = _d_buffers[key]
                            if not bufs:
                                continue
                            n = _out_dims[key]
                            mat = scratch[:n, :n]
                            mat.zero_()
                            n_tok = 0
                            for buf in bufs:
                                sub = buf.to(dev, non_blocking=True)
                                n_tok += int(sub.shape[0])
                                _syrk_upper_bf16_to_f32_add_(
                                    sub, mat, token_chunk=2048, f32_stage=f32_stage
                                )
                                del sub
                            packed_delta = pack_sym_gpu(mat).cpu()
                            diag_delta = mat.diagonal().contiguous().cpu()
                            _hout_packed[key].add_(packed_delta)
                            _hout_diag[key].add_(diag_delta)
                            _tok_counts[key] += n_tok
                            del packed_delta, diag_delta
                        torch.cuda.current_stream(dev).synchronize()
                        for _name, key, _mod in items:
                            _d_buffers[key].clear()
                finally:
                    pool = _slab_pools.get(dev_idx)
                    if pool is not None:
                        pool.reset()
                    del scratch, f32_stage
                    if not use_gpu_acc:
                        torch.cuda.empty_cache()

            flush_devs = sorted(by_dev.keys())

            def _flush_all(
                _flush_dev=_flush_device, _pass_idx=pass_idx, _flush_devs=flush_devs
            ) -> None:
                tf = time.time()
                with ThreadPoolExecutor(max_workers=max(1, len(_flush_devs))) as pool:
                    futs = [pool.submit(_flush_dev, d) for d in _flush_devs]
                    for f in futs:
                        f.result()
                print(
                    f" -- [yaqa_fast] Flushed pass {_pass_idx}/{len(pass_batches)} "
                    f"across {len(_flush_devs)} GPUs in {time.time() - tf:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

            try:
                oom_fallback_done = False
                r = start_row
                while r < len(cal_rows):
                    row = cal_rows[r]
                    row_len = int(row.shape[-1])
                    cur_row_w[0] = (
                        row_token_weights[r]
                        if (row_token_weights is not None and r < len(row_token_weights))
                        else None
                    )
                    ids = row.to(in_device)
                    if ids.ndim == 1:
                        ids = ids.unsqueeze(0)
                    elif ids.ndim > 2:
                        ids = ids.reshape(-1, ids.shape[-1])
                    # Run >4096 rows with microbatch=1 (already single row) and gradient checkpointing.
                    if row_len > 4096 and ids.shape[0] > 1:
                        ids = ids[:1]
                    gen: torch.Generator | None = None
                    out: Any = None
                    logits: Any = None
                    logits_flat: Any = None
                    vocab = 0
                    n_toks = 0
                    try:
                        for k in range(samples):
                            cur_step[0] = r
                            cur_step[1] = k
                            with seen_lock:
                                seen_bwd.clear()
                            if k == 0 or gc_active:
                                out = model(input_ids=ids, use_cache=False)
                                logits = out.logits
                                vocab = int(logits.shape[-1])
                                logits_flat = logits.detach().reshape(-1, vocab)
                                n_toks = int(logits_flat.shape[0])
                                if gen is None:
                                    gen = torch.Generator(device=logits.device).manual_seed(
                                        seed + r
                                    )
                            assert (
                                logits is not None and logits_flat is not None and gen is not None
                            )
                            grad_flat = torch.empty_like(logits_flat)
                            for t0_idx in range(0, n_toks, chunk_t):
                                t1_idx = min(n_toks, t0_idx + chunk_t)
                                probs_c = torch.softmax(
                                    logits_flat[t0_idx:t1_idx].float() / temperature, dim=-1
                                )
                                toks = torch.multinomial(probs_c, 1, generator=gen)
                                probs_c.scatter_add_(
                                    -1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype)
                                )
                                grad_flat[t0_idx:t1_idx] = probs_c.to(logits.dtype)
                                del probs_c, toks
                            keep_graph = (not gc_active) and (k < samples - 1)
                            if not keep_graph:
                                grad_logits = grad_flat.reshape(logits.shape)
                                del out, logits_flat, grad_flat
                                logits.backward(grad_logits, retain_graph=False)
                                del logits, grad_logits
                                out = None
                                logits = None
                                logits_flat = None
                            else:
                                logits.backward(grad_flat.reshape(logits.shape), retain_graph=True)
                                del grad_flat
                    except torch.cuda.OutOfMemoryError:
                        moe_x_cache.clear()
                        out = None
                        logits = None
                        logits_flat = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if row_len > 4096 and not oom_fallback_done:
                            cal_rows, row_token_weights, n_sliced = _fallback_slice_8k_rows(
                                cal_rows,
                                row_token_weights,
                                split_threshold=4096,
                                start_idx=r,
                            )
                            oom_fallback_done = True
                            if n_sliced > 0:
                                print(
                                    "[yaqa_fast] 8K OOM fallback -> 50% 2K / 50% 4K",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                continue
                        raise
                    moe_x_cache.clear()
                    del out, logits, logits_flat

                    if (r + 1) % eff_flush_rows == 0 or (r + 1) == len(cal_rows):
                        dt = time.time() - t0
                        print(
                            f" -- [yaqa_fast] pass {pass_idx}/{len(pass_batches)} row {r + 1}/{len(cal_rows)}, "
                            f"{dt:.0f}s elapsed",
                            file=sys.stderr,
                            flush=True,
                        )
                        _flush_all()
                        rows_done = r + 1
                        total_rows = len(cal_rows)
                        now_mono = time.monotonic()
                        if rows_done < total_rows and _should_save_partial_ckpt(
                            rows_done,
                            total_rows,
                            last_ckpt_rows,
                            now_mono - last_ckpt_t,
                            ckpt_every_rows=eff_ckpt_every_rows,
                            ckpt_min_interval_s=eff_ckpt_min_interval_s,
                        ):
                            ckpt_payload: dict[str, Any] = {
                                "meta": {**ckpt_meta, "completed_rows": int(rows_done)},
                                "hout_packed": hout_packed,
                                "hout_diag": hout_diag,
                                "tok_counts": tok_counts,
                            }
                            if active_moe_blocks:
                                ckpt_payload["moe_accum"] = moe_accum
                            if ckpt_writer.submit(ckpt_path, ckpt_payload):
                                last_ckpt_rows = rows_done
                                last_ckpt_t = now_mono
                                print(
                                    f" -- [yaqa_fast] Queued partial checkpoint "
                                    f"{ckpt_path.name} at row {rows_done}/{total_rows}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    r += 1
            finally:
                cur_row_w[0] = None
                for h in hooks:
                    h.remove()
                ckpt_writer.close()
                for s_pool in slab_pools.values():
                    s_pool.close()

            if moe_accum:
                t_moe = time.time()
                moe_saved = 0
                for l_idx, (pref, st) in sorted(moe_accum.items()):
                    feed_router_w: torch.Tensor | None = None
                    feed_rms_g: torch.Tensor | None = None
                    feed_gw: Any = None
                    feed_uw: Any = None
                    feed_layout = "out_in"
                    if feed_cold_experts and int(l_idx) in moe_block_map:
                        mlp_mod = moe_block_map[int(l_idx)]
                        feed_router_w, feed_rms_g = _extract_moe_router_and_norm(
                            mlp_mod, root_mod=model
                        )
                        _ne, _im, feed_layout, _dw, feed_gw, feed_uw = (
                            _extract_hf_moe_expert_tensors(mlp_mod, root_mod=model)
                        )
                    _finalize_moe_accum_state(
                        out_path,
                        l_idx,
                        pref,
                        st,
                        shrink_tau=expert_shrink_tau,
                        save_workers=save_workers,
                        feed_cold_experts=feed_cold_experts,
                        cold_tau=cold_tau,
                        router_weight=feed_router_w,
                        rms_gamma=feed_rms_g,
                        gate_weights=feed_gw,
                        up_weights=feed_uw,
                        weight_layout=feed_layout,
                    )
                    moe_saved += 1 + 2 * int(st["num_experts"])
                saved_total += moe_saved
                print(
                    f" -- [yaqa_fast] Finalized {len(moe_accum)} MoE layers "
                    f"({moe_saved} files+symlinks) in {time.time() - t_moe:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                moe_accum.clear()
                moe_x_cache.clear()

            ts = time.time()

            def _save_one(
                key: str,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
            ) -> str:
                cnt = max(1, _tok_counts[key])
                tensors = {
                    "hout": (_hout_packed[key] / float(cnt)).detach().cpu().contiguous(),
                    "hout_diag": (_hout_diag[key] / float(cnt)).detach().cpu().contiguous(),
                }
                tmp = out_path / f"{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                dst = out_path / f"{key}.safetensors"
                save_file(tensors, str(tmp))
                os.replace(tmp, dst)
                return key

            with ThreadPoolExecutor(max_workers=max(1, save_workers)) as pool:
                saved = list(pool.map(_save_one, list(hout_packed.keys())))
            saved_total += len(saved)
            _cleanup_partial_ckpt(ckpt_path)
            print(
                f" -- [yaqa_fast] Pass {pass_idx}/{len(pass_batches)} saved {len(saved)} Hessian files "
                f"in {time.time() - ts:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            del (
                hout_packed,
                hout_diag,
                d_buffers,
                tok_counts,
                out_dims,
                slab_pools,
                gpu_accum_devs,
                key_dev,
            )
            gc.collect()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        del model
        torch.cuda.empty_cache()

    print(
        f" -- [yaqa_fast] Finished {saved_total}/{len(targets)} Hessian files in {time.time() - t0:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    return saved_total


def run_fast_yaqa_hessians(
    model_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    devices: list[int],
    reserve_vram: list[float] | None = None,
    rows: int | None = None,
    cols: int | None = None,
    flush_rows: int = 16,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    tf32: bool = True,
    save_workers: int = 8,
    grad_ckpt: bool = True,
    logit_chunk_tokens: int = 256,
    max_ram_gb: float | None = None,
    resume: bool = True,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    alpha_vis: float = 0.10,
    image_token_id: int | None = None,
    multimodal_batches: Any = None,
    processor: Any = None,
    model_key_prefix: str | None = None,
    backend: str = "auto",
) -> int:
    """High-level entry point for fast YAQA H_out collection with GDN guard and routed MoE support."""
    return collect_yaqa_1pass(
        model_dir,
        cal_data,
        out_dir,
        devices=devices,
        reserve_vram=reserve_vram,
        rows=rows,
        cols=cols,
        flush_rows=flush_rows,
        ckpt_every_rows=ckpt_every_rows,
        ckpt_min_interval_s=ckpt_min_interval_s,
        samples=samples,
        temperature=temperature,
        seed=seed,
        tf32=tf32,
        save_workers=save_workers,
        grad_ckpt=grad_ckpt,
        logit_chunk_tokens=logit_chunk_tokens,
        max_ram_gb=max_ram_gb,
        resume=resume,
        skip_gdn_in_hout=skip_gdn_in_hout,
        collect_moe_experts=collect_moe_experts,
        expert_gateup_full_hout=expert_gateup_full_hout,
        expert_shrink_tau=expert_shrink_tau,
        feed_cold_experts=feed_cold_experts,
        cold_tau=cold_tau,
        alpha_vis=alpha_vis,
        image_token_id=image_token_id,
        multimodal_batches=multimodal_batches,
        processor=processor,
        model_key_prefix=model_key_prefix,
        backend=backend,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="RAM-safe YAQA Hessian collector & linear blender")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="RAM-auto-batched host d-buffered Hout collection")
    p_col.add_argument("-m", "--model-dir", required=True)
    p_col.add_argument("-c", "--cal-data", required=True)
    p_col.add_argument("-o", "--out-dir", required=True)
    p_col.add_argument("-d", "--devices", default="0,1,2,3")
    p_col.add_argument("-rv", "--reserve-vram", default="auto")
    p_col.add_argument("-r", "--rows", type=int, default=128)
    p_col.add_argument("-cc", "--cols", type=int, default=2048)
    p_col.add_argument("--flush-rows", type=int, default=16)
    p_col.add_argument("--ckpt-every-rows", type=int, default=32)
    p_col.add_argument("--ckpt-min-interval-s", type=float, default=300.0)
    p_col.add_argument("--max-ram-gb", type=float, default=None)
    p_col.add_argument("--no-resume", action="store_true", default=False)
    p_col.add_argument("-n", "--samples", type=int, default=1)
    p_col.add_argument("-t", "--temperature", type=float, default=1.0)
    p_col.add_argument("--seed", type=int, default=0)
    p_col.add_argument("--tf32", action="store_true", default=True)
    p_col.add_argument("--no-grad-ckpt", action="store_true", default=False)
    p_col.add_argument("--logit-chunk-tokens", type=int, default=256)
    p_col.add_argument("--include-gdn-in-hout", action="store_true", default=False)
    p_col.add_argument("--collect-moe-experts", action="store_true", default=False)
    p_col.add_argument("--expert-gateup-full-hout", action="store_true", default=False)
    p_col.add_argument("--expert-shrink-tau", type=float, default=32.0)
    p_col.add_argument("--model-key-prefix", default=None)
    p_col.add_argument("--backend", choices=("auto", "hf", "exl3"), default="auto")

    p_mix = sub.add_parser("mix", help="Linearly blend two unweighted YAQA Hessian directories")
    p_mix.add_argument("--a", required=True)
    p_mix.add_argument("--wa", type=float, default=0.85)
    p_mix.add_argument("--b", required=True)
    p_mix.add_argument("--wb", type=float, default=0.15)
    p_mix.add_argument("-o", "--out-dir", required=True)
    p_mix.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "collect":
        devs = [int(x) for x in args.devices.split(",")]
        rv_str = str(args.reserve_vram).strip().lower()
        rvs = None if rv_str in ("", "auto") else [float(x) for x in rv_str.split(",")]
        collect_yaqa_1pass(
            args.model_dir,
            args.cal_data,
            args.out_dir,
            devices=devs,
            reserve_vram=rvs,
            rows=args.rows,
            cols=args.cols,
            flush_rows=args.flush_rows,
            ckpt_every_rows=int(args.ckpt_every_rows),
            ckpt_min_interval_s=float(args.ckpt_min_interval_s),
            samples=args.samples,
            temperature=args.temperature,
            seed=args.seed,
            tf32=args.tf32,
            grad_ckpt=not bool(args.no_grad_ckpt),
            logit_chunk_tokens=int(args.logit_chunk_tokens),
            max_ram_gb=args.max_ram_gb,
            resume=not bool(args.no_resume),
            skip_gdn_in_hout=not bool(args.include_gdn_in_hout),
            collect_moe_experts=bool(args.collect_moe_experts),
            expert_gateup_full_hout=bool(args.expert_gateup_full_hout),
            expert_shrink_tau=float(args.expert_shrink_tau),
            model_key_prefix=args.model_key_prefix,
            backend=str(args.backend),
        )
    elif args.cmd == "mix":
        n = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(
            f" -- [yaqa_fast] Blended {n} Hessian files into {args.out_dir}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    _cli()
