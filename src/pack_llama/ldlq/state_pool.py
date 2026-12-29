"""GPU state residency heuristic and pinned CPU slab pool for calibration activations."""

from __future__ import annotations

import os
from typing import Any

import torch


def _cuda_free_bytes(device: Any = None) -> int:
    """Return free CUDA bytes on `device`, or 0 when CUDA is unavailable."""
    try:
        if not torch.cuda.is_available():
            return 0
        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        if dev.type != "cuda":
            return 0
        free, _total = torch.cuda.mem_get_info(dev)
        return int(free)
    except (RuntimeError, ValueError, TypeError, AssertionError):
        return 0


_GPU_STATE_HEADROOM_BYTES = 24 * (1 << 30)


def _should_keep_state_on_gpu(
    state_bytes: int,
    device: Any = None,
    *,
    headroom_bytes: int = _GPU_STATE_HEADROOM_BYTES,
) -> bool:
    """Return True only when GPU-resident state is explicitly opted in and fits safely.

    Defaults to False because stock exllamav3 module.forward() can mutate a GPU-resident
    state[i] buffer in-place during capture_H when prepare_for_device() is a no-op.
    Opt in with PACK_LLAMA_ENABLE_GPU_STATE=1 (override off with PACK_LLAMA_NO_GPU_STATE=1).
    """
    if os.environ.get("PACK_LLAMA_ENABLE_GPU_STATE") != "1":
        return False
    if os.environ.get("PACK_LLAMA_NO_GPU_STATE") == "1":
        return False
    if not torch.cuda.is_available():
        return False
    free = _cuda_free_bytes(device)
    return free > int(state_bytes) + int(headroom_bytes)


class _PinnedStateSlabPool:
    """Single contiguous pinned CPU fallback pool handing out non-overlapping row views."""

    def __init__(self, *, pin_memory: bool = True) -> None:
        self._pin_memory = bool(pin_memory)
        self._slots: dict[int, torch.Tensor] = {}
        self._slab: torch.Tensor | None = None
        self._offset: int = 0
        self.pinned_allocs: int = 0
        self.reused_hits: int = 0

    def _alloc_slab(self, nbytes: int) -> torch.Tensor:
        use_pin = self._pin_memory and torch.cuda.is_available()
        try:
            slab = torch.empty((max(1, nbytes),), dtype=torch.uint8, pin_memory=use_pin)
        except Exception:
            slab = torch.empty((max(1, nbytes),), dtype=torch.uint8)
        self.pinned_allocs += 1
        return slab

    def reserve_for_state(self, total_bytes: int) -> None:
        """Pre-allocate a single contiguous pinned slab for `total_bytes`."""
        need = max(1, int(total_bytes))
        if self._slab is None or self._slab.numel() < need:
            self._slab = self._alloc_slab(need)
            self._offset = 0
            self._slots.clear()

    def copy_to_cpu(self, rs: torch.Tensor, slot_key: int | None = None) -> torch.Tensor:
        """Copy `rs` into a contiguous pinned CPU slot view (reusing existing slot when compatible)."""
        shape = tuple(int(d) for d in rs.shape)
        dtype = rs.dtype
        nbytes = rs.numel() * rs.element_size()
        if slot_key is not None and slot_key in self._slots:
            existing = self._slots[slot_key]
            if existing.shape == shape and existing.dtype == dtype and existing.is_contiguous():
                existing.copy_(rs)
                self.reused_hits += 1
                return existing

        if self._slab is not None and self._offset + nbytes <= self._slab.numel():
            # Align offset to 256 bytes for DMA cleanliness.
            aligned = (self._offset + 255) & ~255
            if aligned + nbytes <= self._slab.numel():
                raw = self._slab[aligned : aligned + nbytes]
                view = raw.view(dtype).view(shape)
                self._offset = aligned + nbytes
                view.copy_(rs)
                if slot_key is not None:
                    self._slots[slot_key] = view
                return view

        use_pin = self._pin_memory and torch.cuda.is_available()
        try:
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pin)
        except Exception:
            buf = torch.empty(shape, dtype=dtype, device="cpu")
        self.pinned_allocs += 1
        buf.copy_(rs)
        if slot_key is not None:
            self._slots[slot_key] = buf
        return buf

    def clear(self) -> None:
        self._slots.clear()
        self._slab = None
        self._offset = 0


__all__ = ["_PinnedStateSlabPool", "_cuda_free_bytes", "_should_keep_state_on_gpu"]
