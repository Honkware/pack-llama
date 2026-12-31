"""Device flush and atomic shard-save helpers split out of yaqa/collector.py."""

from __future__ import annotations

import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

from .dma import _PinnedSlabPool
from .shrinkage import ledoit_wolf_shrink_packed
from .syrk import (
    _syrk_upper_bf16_to_f32_add_,
    accumulate_hessian_from_buffers,
    pack_sym_gpu,
)


def stage_tensor_d2h(
    t: torch.Tensor,
    buf_list: list[torch.Tensor],
    *,
    d2h_streams: dict[int, torch.cuda.Stream],
    slab_pools: dict[int, _PinnedSlabPool],
    cast_bf16_cuda: bool = True,
) -> None:
    """Stage a 2D tensor into pinned host memory asynchronously on CUDA or CPU."""
    if t.is_cuda:
        t_src = t.to(torch.bfloat16) if (cast_bf16_cuda and t.dtype != torch.bfloat16) else t
        dev_idx = t_src.device.index
        cstream = d2h_streams.get(dev_idx)
        if cstream is not None:
            cstream.wait_stream(torch.cuda.current_stream(t_src.device))
            pool = slab_pools.get(dev_idx)
            with torch.cuda.stream(cstream):
                host_buf = (
                    pool.alloc(t_src.shape, t_src.dtype)
                    if pool is not None
                    else torch.empty(t_src.shape, dtype=t_src.dtype, pin_memory=True)
                )
                host_buf.copy_(t_src, non_blocking=True)
            t_src.record_stream(cstream)
            buf_list.append(host_buf)
            return
        buf_list.append(t_src.cpu())
        return
    buf_list.append(t.cpu())


def flush_device_buffers(
    dev_idx: int,
    *,
    by_dev: dict[int, list[tuple[str, str, Any]]],
    out_dims: dict[str, int],
    d_buffers: dict[str, list[torch.Tensor]],
    hout_packed: dict[str, torch.Tensor],
    hout_diag: dict[str, torch.Tensor],
    tok_counts: dict[str, int],
    gpu_accum_devs: set[int],
    slab_pools: dict[int, _PinnedSlabPool],
    d2h_streams: dict[int, torch.cuda.Stream],
    x_hz_buffers: dict[str, list[torch.Tensor]] | None = None,
    hin_hz_packed: dict[str, torch.Tensor] | None = None,
    hin_hz_diag: dict[str, torch.Tensor] | None = None,
    in_dims: dict[str, int] | None = None,
) -> None:
    """Flush buffered BF16 gradients (and optional HZ-PTQ inputs) into packed FP32 Hessian accumulators."""
    if dev_idx < 0:
        items = by_dev.get(dev_idx, [])
        for _name, key, _mod in items:
            bufs = d_buffers[key]
            if bufs:
                if hout_packed[key].numel() == 0:
                    for buf in bufs:
                        hout_diag[key].add_(buf.float().square().sum(dim=0))
                        tok_counts[key] += int(buf.shape[0])
                else:
                    tok_counts[key] += accumulate_hessian_from_buffers(
                        bufs, hout_packed[key], hout_diag[key]
                    )
                bufs.clear()
            if (
                x_hz_buffers is not None
                and hin_hz_packed is not None
                and hin_hz_diag is not None
                and key in x_hz_buffers
                and x_hz_buffers[key]
                and hin_hz_packed[key].numel() > 0
            ):
                accumulate_hessian_from_buffers(
                    x_hz_buffers[key], hin_hz_packed[key], hin_hz_diag[key]
                )
                x_hz_buffers[key].clear()
        return

    dev = torch.device(f"cuda:{dev_idx}")
    torch.cuda.set_device(dev)
    d2h_streams[dev_idx].synchronize()
    items = by_dev.get(dev_idx, [])
    if not items:
        return
    full_dims = [out_dims[key] for _, key, _ in items if hout_packed[key].numel() > 0]
    if in_dims is not None and hin_hz_packed is not None:
        full_dims.extend(
            in_dims[key] for _, key, _ in items if key in hin_hz_packed and hin_hz_packed[key].numel() > 0
        )
    max_n = max(full_dims, default=0)
    scratch: torch.Tensor | None = (
        torch.empty((max_n, max_n), dtype=torch.float32, device=dev) if max_n > 0 else None
    )
    f32_stage: torch.Tensor | None = (
        torch.empty((2048, max_n), dtype=torch.float32, device=dev) if max_n > 0 else None
    )
    use_gpu_acc = dev_idx in gpu_accum_devs
    try:
        if use_gpu_acc:
            for _name, key, _mod in items:
                bufs = d_buffers[key]
                if bufs:
                    if hout_packed[key].numel() == 0:
                        for buf in bufs:
                            sub = buf.to(dev, non_blocking=True)
                            hout_diag[key].add_(
                                sub.float().square().sum(dim=0).to(hout_diag[key].device)
                            )
                            tok_counts[key] += int(sub.shape[0])
                    else:
                        tok_counts[key] += accumulate_hessian_from_buffers(
                            bufs,
                            hout_packed[key],
                            hout_diag[key],
                            scratch=scratch,
                            f32_stage=f32_stage,
                            token_chunk=2048,
                            non_blocking_h2d=True,
                        )
                if (
                    x_hz_buffers is not None
                    and hin_hz_packed is not None
                    and hin_hz_diag is not None
                    and key in x_hz_buffers
                    and x_hz_buffers[key]
                    and hin_hz_packed[key].numel() > 0
                ):
                    accumulate_hessian_from_buffers(
                        x_hz_buffers[key],
                        hin_hz_packed[key],
                        hin_hz_diag[key],
                        scratch=scratch,
                        f32_stage=f32_stage,
                        token_chunk=2048,
                        non_blocking_h2d=True,
                    )
            # Single sync per device per flush before resetting the pinned slab pool.
            torch.cuda.current_stream(dev).synchronize()
            for _name, key, _mod in items:
                d_buffers[key].clear()
                if x_hz_buffers is not None and key in x_hz_buffers:
                    x_hz_buffers[key].clear()
        else:
            for _name, key, _mod in items:
                bufs = d_buffers[key]
                if bufs:
                    if hout_packed[key].numel() == 0:
                        for buf in bufs:
                            sub = buf.to(dev, non_blocking=True)
                            hout_diag[key].add_(sub.float().square().sum(dim=0).cpu())
                            tok_counts[key] += int(sub.shape[0])
                    else:
                        assert scratch is not None and f32_stage is not None
                        n = out_dims[key]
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
                        hout_packed[key].add_(packed_delta)
                        hout_diag[key].add_(diag_delta)
                        tok_counts[key] += n_tok
                        del packed_delta, diag_delta
                if (
                    x_hz_buffers is not None
                    and hin_hz_packed is not None
                    and hin_hz_diag is not None
                    and in_dims is not None
                    and key in x_hz_buffers
                    and x_hz_buffers[key]
                    and hin_hz_packed[key].numel() > 0
                ):
                    assert scratch is not None and f32_stage is not None
                    k_in = in_dims[key]
                    mat_in = scratch[:k_in, :k_in]
                    mat_in.zero_()
                    for xbuf in x_hz_buffers[key]:
                        sub_x = xbuf.to(dev, non_blocking=True)
                        _syrk_upper_bf16_to_f32_add_(
                            sub_x, mat_in, token_chunk=2048, f32_stage=f32_stage
                        )
                        del sub_x
                    hin_hz_packed[key].add_(pack_sym_gpu(mat_in).cpu())
                    hin_hz_diag[key].add_(mat_in.diagonal().contiguous().cpu())
            torch.cuda.current_stream(dev).synchronize()
            for _name, key, _mod in items:
                d_buffers[key].clear()
                if x_hz_buffers is not None and key in x_hz_buffers:
                    x_hz_buffers[key].clear()
    finally:
        pool = slab_pools.get(dev_idx)
        if pool is not None:
            pool.reset()
        if scratch is not None:
            del scratch
        if f32_stage is not None:
            del f32_stage
        if not use_gpu_acc:
            torch.cuda.empty_cache()


def flush_all_devices(
    flush_devs: list[int],
    *,
    pass_idx: int,
    total_passes: int,
    by_dev: dict[int, list[tuple[str, str, Any]]],
    out_dims: dict[str, int],
    d_buffers: dict[str, list[torch.Tensor]],
    hout_packed: dict[str, torch.Tensor],
    hout_diag: dict[str, torch.Tensor],
    tok_counts: dict[str, int],
    gpu_accum_devs: set[int],
    slab_pools: dict[int, _PinnedSlabPool],
    d2h_streams: dict[int, torch.cuda.Stream],
    x_hz_buffers: dict[str, list[torch.Tensor]] | None = None,
    hin_hz_packed: dict[str, torch.Tensor] | None = None,
    hin_hz_diag: dict[str, torch.Tensor] | None = None,
    in_dims: dict[str, int] | None = None,
) -> None:
    """Flush all active devices in parallel and log elapsed time."""
    tf = time.time()
    with ThreadPoolExecutor(max_workers=max(1, len(flush_devs))) as pool:
        futs = [
            pool.submit(
                flush_device_buffers,
                d,
                by_dev=by_dev,
                out_dims=out_dims,
                d_buffers=d_buffers,
                hout_packed=hout_packed,
                hout_diag=hout_diag,
                tok_counts=tok_counts,
                gpu_accum_devs=gpu_accum_devs,
                slab_pools=slab_pools,
                d2h_streams=d2h_streams,
                x_hz_buffers=x_hz_buffers,
                hin_hz_packed=hin_hz_packed,
                hin_hz_diag=hin_hz_diag,
                in_dims=in_dims,
            )
            for d in flush_devs
        ]
        for f in futs:
            f.result()
    print(
        f" -- [yaqa_fast] Flushed pass {pass_idx}/{total_passes} "
        f"across {len(flush_devs)} GPUs in {time.time() - tf:.1f}s",
        file=sys.stderr,
        flush=True,
    )


def save_hessian_shards(
    out_path: Path,
    *,
    hout_packed: dict[str, torch.Tensor],
    hout_diag: dict[str, torch.Tensor],
    tok_counts: dict[str, int],
    tok_weight_sums: dict[str, float],
    diag_only_keys: set[str],
    save_workers: int = 8,
    ledoit_wolf_shrink: bool = False,
    hin_hz_packed: dict[str, torch.Tensor] | None = None,
) -> list[str]:
    """Normalize, optionally Ledoit-Wolf shrink, and atomically save Hessian safetensors shards."""
    from safetensors.torch import save_file

    def _save_one(key: str) -> str:
        denom = max(1e-12, float(tok_weight_sums.get(key, 0.0)) or float(max(1, tok_counts[key])))
        if key in diag_only_keys:
            tensors: dict[str, torch.Tensor] = {
                "hout_diag": (hout_diag[key] / denom).detach().cpu().contiguous(),
            }
        else:
            p_norm = (hout_packed[key] / denom).detach().cpu().contiguous()
            d_norm = (hout_diag[key] / denom).detach().cpu().contiguous()
            if ledoit_wolf_shrink:
                n_eff = max(1, int(round(denom)))
                p_norm, d_norm, _alpha = ledoit_wolf_shrink_packed(
                    p_norm, d_norm, n_samples=n_eff
                )
            tensors = {
                "hout": p_norm,
                "hout_diag": d_norm,
            }
        if hin_hz_packed is not None and key in hin_hz_packed and hin_hz_packed[key].numel() > 0:
            tensors["hin_hz"] = (hin_hz_packed[key] / denom).detach().cpu().contiguous()
        tmp = out_path / f"{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
        dst = out_path / f"{key}.safetensors"
        save_file(tensors, str(tmp))
        os.replace(tmp, dst)
        return key

    with ThreadPoolExecutor(max_workers=max(1, save_workers)) as pool:
        return list(pool.map(_save_one, list(hout_packed.keys())))
