"""Runtime MoE batching hooks for stock exllamav3 quantization.

Scales half-integer trellis scratch waves, group_quant_linears stack sizes,
and batched Cholesky/refit chunk budgets dynamically to the active GPU's VRAM
and SM count instead of hardcoded low-VRAM caps.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import lru_cache
from typing import Any

import torch


def _cuda_free_bytes(device: Any) -> int:
    try:
        if not torch.cuda.is_available():
            return 0
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0
        free, _total = torch.cuda.mem_get_info(dev)
        return int(free)
    except Exception:
        return 0


def _cuda_mp_count(device: Any) -> int:
    try:
        if not torch.cuda.is_available():
            return 0
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0
        props = torch.cuda.get_device_properties(dev)
        return int(getattr(props, "multi_processor_count", 0))
    except Exception:
        return 0


def adaptive_frac_wave(device: Any, ka: int, *, min_wave: int = 128) -> int:
    """Compute resident wave size for quantize_tiles_frac scratch buffers.

    Each tile in temp_edges uses 256 * 2048 * 2 bytes (1 MiB). Caps the wave
    at free_vram // 16 so smaller GPUs stay safe while H200 / 5090 saturate all SMs.
    """
    mp_count = _cuda_mp_count(device)
    if mp_count <= 0:
        return int(min_wave)
    blocks_per_sm = 2 if int(ka) >= 3 else 1
    target = max(int(min_wave), blocks_per_sm * mp_count)
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(min_wave)
    vram_cap = max(int(min_wave), free // (16 * (1 << 20)))
    return int(min(target, vram_cap))


def adaptive_max_stack(
    device: Any,
    k: int = 2048,
    n: int = 1024,
    *,
    base: int = 16,
    cap: int = 64,
) -> int:
    """Select max_stack in [base, cap] keeping stacked LDLQ buffers within VRAM budget."""
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(base)
    bytes_per_matrix = max(1, int(k) * int(n) * 4 * 5)
    budget = min(2 * (1 << 30), free // 6)
    fit = budget // bytes_per_matrix
    if fit >= cap:
        return int(cap)
    # Step down by multiples of 16, floored at base.
    stepped = (fit // 16) * 16
    return int(max(base, min(cap, stepped)))


def adaptive_batch_chunk_elems(
    device: Any,
    *,
    base: int = 32 << 20,
    cap: int = 256 << 20,
) -> int:
    """Return fp32 element budget for batched Cholesky and scale-refit chunks."""
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(base)
    return int(max(base, min(cap, free // 24)))


def _default_cuda_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


@contextmanager
def install_moe_batch_hooks(
    exl3_quant_mod: Any | None = None,
    convert_mod: Any | None = None,
    *,
    max_stack_cap: int = 64,
    max_cat_cols_cap: int = 65536,
) -> Iterator[dict[str, Any]]:
    """Reversibly install VRAM-adaptive MoE batching hooks into exllamav3."""
    saved: list[tuple[Any, str, Any]] = []
    stats: dict[str, Any] = {
        "frac_wave_hooked": False,
        "group_hooked": False,
        "frac_waves": {},
        "max_stacks": [],
    }

    if exl3_quant_mod is not None and hasattr(exl3_quant_mod, "get_temp_buffers_frac"):
        orig_get_frac = exl3_quant_mod.get_temp_buffers_frac

        @lru_cache
        def _pl_get_temp_buffers_frac(device: Any, ka: int) -> tuple[torch.Tensor, torch.Tensor]:
            wave = adaptive_frac_wave(device, ka)
            stats["frac_waves"][int(ka)] = int(wave)
            edges = 65536 >> int(ka)
            temp_costs = torch.zeros((wave, 2, edges), dtype=torch.half, device=device)
            temp_edges = torch.empty((wave, 256, 2048), dtype=torch.short, device=device)
            return temp_costs, temp_edges

        saved.append((exl3_quant_mod, "get_temp_buffers_frac", orig_get_frac))
        exl3_quant_mod.get_temp_buffers_frac = _pl_get_temp_buffers_frac
        stats["frac_wave_hooked"] = True

    if convert_mod is not None and hasattr(convert_mod, "group_quant_linears"):
        orig_group = convert_mod.group_quant_linears

        def _pl_group_quant_linears(
            linears: Any,
            strategy: Any,
            capture_H: Any,
            max_cat_cols: int = 32768,
            max_stack: int = 16,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            dev = _default_cuda_device()
            if max_stack == 16 and linears:
                k_max = max(int(getattr(lin, "in_features", 2048)) for lin in linears)
                n_max = max(int(getattr(lin, "out_features", 1024)) for lin in linears)
                max_stack = adaptive_max_stack(dev, k_max, n_max, base=16, cap=max_stack_cap)
                stats["max_stacks"].append(int(max_stack))
            if max_cat_cols == 32768 and _cuda_free_bytes(dev) >= 32 * (1 << 30):
                max_cat_cols = int(max_cat_cols_cap)
            return orig_group(
                linears, strategy, capture_H, max_cat_cols, max_stack, *args, **kwargs
            )

        saved.append((convert_mod, "group_quant_linears", orig_group))
        convert_mod.group_quant_linears = _pl_group_quant_linears
        stats["group_hooked"] = True

    try:
        yield stats
    finally:
        if stats["frac_wave_hooked"]:
            with suppress(Exception):
                _pl_get_temp_buffers_frac.cache_clear()
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
        if stats["frac_wave_hooked"] and exl3_quant_mod is not None:
            clear_fn = getattr(exl3_quant_mod, "clear_temp_buffers", None)
            if callable(clear_fn):
                with suppress(Exception):
                    clear_fn()


__all__ = [
    "adaptive_batch_chunk_elems",
    "adaptive_frac_wave",
    "adaptive_max_stack",
    "install_moe_batch_hooks",
]
