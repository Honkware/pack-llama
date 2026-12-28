"""Streamed block offloader, active MoE expert streaming, and Stage 5 tuning heuristics."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import torch


def resolve_teacher_cache_path(
    out_dir: Path,
    teacher_cache_path: Path | str | None = None,
) -> Path | None:
    """Resolve explicit, env-configured (PACK_LLAMA_TEACHER_CACHE), or auto-discovered cache."""
    if teacher_cache_path is not None:
        return Path(teacher_cache_path)
    env_val = os.environ.get("PACK_LLAMA_TEACHER_CACHE", "").strip()
    if env_val:
        return Path(env_val)
    parent = out_dir.parent
    for cand_name in (
        "qwen4_teacher_pre_head.safetensors",
        "qwen4_teacher_pre_head.pt",
        "teacher_pre_head.safetensors",
        "teacher_pre_head.pt",
    ):
        cand = parent / cand_name
        if cand.is_file():
            return cand
    return None


def recommend_stage5_tuning(
    vram_gib: float | None = None,
    *,
    model_vram_gib: float = 10.5,
) -> dict[str, Any]:
    """Recommend Stage 5 slice_cols, checkpoint_stride, and batching based on GPU VRAM."""
    if vram_gib is None:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_gib = float(props.total_memory) / float(1024**3)
        else:
            total_gib = 24.0
    else:
        total_gib = float(vram_gib)

    stream_layers = bool(float(model_vram_gib) > total_gib - 6.0)
    if total_gib >= 32.0:
        return {
            "vram_gib": total_gib,
            "slice_cols": 4096,
            "checkpoint_stride": 2,
            "micro_batch_size": 2,
            "chunk_size": 8192,
            "stream_layers": stream_layers,
        }
    headroom = total_gib - float(model_vram_gib)
    return {
        "vram_gib": total_gib,
        "slice_cols": 2048,
        "checkpoint_stride": 1,
        "micro_batch_size": 2 if headroom >= 10.0 else 1,
        "chunk_size": 8192,
        "stream_layers": stream_layers,
    }


def _to_cpu_pinned(t: torch.Tensor, pin: bool) -> torch.Tensor:
    out = t.detach().cpu()
    if pin:
        with suppress(RuntimeError):
            out = out.pin_memory()
    return out


class StreamedBlockOffloader:
    """Double-buffered pinned-RAM offloader for frozen tensors inside transformer blocks.

    Keeps trainable parameters and small buffers resident on compute_device while streaming
    large frozen buffers, frozen parameters, and non-module .inner quantized tensors
    (e.g. EXL3 trellis buffers) via an async CUDA transfer stream.
    """

    def __init__(
        self,
        blocks: Sequence[torch.nn.Module],
        compute_device: torch.device | str,
        *,
        min_offload_bytes: int = 65536,
        pin_memory: bool = True,
        inner_tensor_attrs: tuple[str, ...] = ("trellis", "weight", "q_weight"),
    ) -> None:
        self.blocks = list(blocks)
        self.compute_device = torch.device(compute_device)
        self.use_cuda = self.compute_device.type == "cuda" and torch.cuda.is_available()
        self.pin_memory = bool(pin_memory and self.use_cuda)
        self._transfer_stream = (
            torch.cuda.Stream(device=self.compute_device) if self.use_cuda else None
        )
        # Per block: list of (owner, key, kind, cpu_tensor)
        self._slots: list[list[tuple[Any, str, str, torch.Tensor]]] = []
        self._prefetched: dict[int, tuple[list[torch.Tensor], Any]] = {}
        self._resident: set[int] = set()
        self.max_resident_blocks = 0
        self.transfer_count = 0
        self._total_bytes = 0

        threshold = max(0, int(min_offload_bytes))
        seen_slots: set[tuple[int, str, str]] = set()
        for blk in self.blocks:
            blk_slots: list[tuple[Any, str, str, torch.Tensor]] = []
            for mod in blk.modules():
                for bname, buf in list(mod._buffers.items()):
                    if isinstance(buf, torch.Tensor) and not buf.requires_grad:
                        nbytes = buf.numel() * buf.element_size()
                        slot_id = (id(mod), bname, "buffer")
                        if nbytes >= threshold and slot_id not in seen_slots:
                            seen_slots.add(slot_id)
                            cpu_t = _to_cpu_pinned(buf, self.pin_memory)
                            mod._buffers[bname] = cpu_t
                            blk_slots.append((mod, bname, "buffer", cpu_t))
                            self._total_bytes += nbytes
                for pname, param in list(mod._parameters.items()):
                    if isinstance(param, torch.Tensor) and not param.requires_grad:
                        nbytes = param.numel() * param.element_size()
                        slot_id = (id(mod), pname, "param")
                        if nbytes >= threshold and slot_id not in seen_slots:
                            seen_slots.add(slot_id)
                            cpu_t = _to_cpu_pinned(param.data, self.pin_memory)
                            param.data = cpu_t
                            blk_slots.append((mod, pname, "param", cpu_t))
                            self._total_bytes += nbytes
                inner = getattr(mod, "inner", None)
                if inner is not None and not isinstance(inner, torch.nn.Module):
                    for attr in inner_tensor_attrs:
                        t_val = getattr(inner, attr, None)
                        if isinstance(t_val, torch.Tensor) and not t_val.requires_grad:
                            nbytes = t_val.numel() * t_val.element_size()
                            slot_id = (id(inner), attr, "attr")
                            if nbytes >= threshold and slot_id not in seen_slots:
                                seen_slots.add(slot_id)
                                cpu_t = _to_cpu_pinned(t_val, self.pin_memory)
                                setattr(inner, attr, cpu_t)
                                blk_slots.append((inner, attr, "attr", cpu_t))
                                self._total_bytes += nbytes
            self._slots.append(blk_slots)

    def _assign(self, owner: Any, key: str, kind: str, tensor: torch.Tensor) -> None:
        if kind == "buffer":
            owner._buffers[key] = tensor
        elif kind == "param":
            owner._parameters[key].data = tensor
        else:
            setattr(owner, key, tensor)

    def _current(self, owner: Any, key: str, kind: str) -> torch.Tensor:
        if kind == "buffer":
            return owner._buffers[key]
        if kind == "param":
            return owner._parameters[key].data
        return getattr(owner, key)

    def offloaded_bytes(self) -> int:
        return self._total_bytes

    def prefetch(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots):
            return
        if idx in self._prefetched or idx in self._resident:
            return
        slots = self._slots[idx]
        if not slots:
            self._prefetched[idx] = ([], None)
            self.transfer_count += 1
            return
        if self.use_cuda and self._transfer_stream is not None:
            gpu_tensors: list[torch.Tensor] = []
            with torch.cuda.stream(self._transfer_stream):
                for _owner, _key, _kind, cpu_t in slots:
                    gpu_tensors.append(cpu_t.to(self.compute_device, non_blocking=True))
                evt = torch.cuda.Event()
                evt.record(self._transfer_stream)
            self._prefetched[idx] = (gpu_tensors, evt)
        else:
            gpu_tensors = [
                cpu_t.to(self.compute_device) if cpu_t.device != self.compute_device else cpu_t
                for _owner, _key, _kind, cpu_t in slots
            ]
            self._prefetched[idx] = (gpu_tensors, None)
        self.transfer_count += 1

    def activate(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots) or idx in self._resident:
            return
        if idx not in self._prefetched:
            self.prefetch(idx)
        gpu_tensors, ready_evt = self._prefetched.pop(idx)
        if self.use_cuda and ready_evt is not None:
            torch.cuda.current_stream(self.compute_device).wait_event(ready_evt)
        for (owner, key, kind, _cpu_t), gpu_t in zip(self._slots[idx], gpu_tensors, strict=True):
            self._assign(owner, key, kind, gpu_t)
        self._resident.add(idx)
        if len(self._resident) > self.max_resident_blocks:
            self.max_resident_blocks = len(self._resident)

    def evict(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._slots):
            return
        if idx in self._prefetched:
            gpu_tensors, _evt = self._prefetched.pop(idx)
            if self.use_cuda:
                cur_s = torch.cuda.current_stream(self.compute_device)
                for gpu_t in gpu_tensors:
                    if gpu_t.is_cuda:
                        gpu_t.record_stream(cur_s)
        if idx in self._resident:
            cur_s = torch.cuda.current_stream(self.compute_device) if self.use_cuda else None
            for owner, key, kind, cpu_t in self._slots[idx]:
                if cur_s is not None:
                    cur_t = self._current(owner, key, kind)
                    if cur_t.is_cuda:
                        cur_t.record_stream(cur_s)
                self._assign(owner, key, kind, cpu_t)
            self._resident.discard(idx)

    def evict_all(self) -> None:
        for idx in list(self._resident | set(self._prefetched.keys())):
            self.evict(idx)


@contextmanager
def TemporaryDeviceContext(
    target: torch.Tensor | torch.nn.Module,
    device: torch.device | str,
    *,
    non_blocking: bool = True,
):
    """Temporarily move a frozen head tensor or module onto device and restore CPU on exit."""
    dst = torch.device(device)
    if isinstance(target, torch.nn.Module):
        params = list(target.parameters())
        orig_dev = params[0].device if params else torch.device("cpu")
        if orig_dev != dst:
            target.to(dst, non_blocking=non_blocking)
        try:
            yield target
        finally:
            if orig_dev != dst:
                if dst.type == "cuda" and orig_dev.type == "cpu" and torch.cuda.is_available():
                    torch.cuda.current_stream(dst).synchronize()
                target.to(orig_dev, non_blocking=non_blocking)
    else:
        orig_dev = target.device
        moved = target.to(dst, non_blocking=non_blocking) if orig_dev != dst else target
        try:
            yield moved
        finally:
            del moved


def streamed_layer_stage5_step(
    blocks: Sequence[torch.nn.Module],
    micro_inputs: Sequence[torch.Tensor],
    loss_fn: Callable[[torch.Tensor, int], torch.Tensor],
    *,
    block_forward: Callable[[torch.nn.Module, torch.Tensor, int], torch.Tensor] | None = None,
    offloader: StreamedBlockOffloader | None = None,
    compute_device: torch.device | str | None = None,
    min_offload_bytes: int = 65536,
    pin_memory: bool = True,
) -> dict[str, Any]:
    """Run one exact batch-over-layer double-buffered Stage 5 forward+backward step.

    Streams each block once forward (0 -> L-1) and once backward (L-1 -> 0) across all
    micro-batches, keeping at most 1 active (+ 1 prefetched) block in VRAM with exact
    gradients identical to full-resident autograd. Block L-1 stays warm across the
    head/loss boundary so it is not re-transferred for backward (2*L - 1 transfers).
    """
    if not micro_inputs:
        raise ValueError("micro_inputs must be non-empty")
    if compute_device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(compute_device)

    use_pin = bool(pin_memory and dev.type == "cuda" and torch.cuda.is_available())
    if offloader is None:
        offloader = StreamedBlockOffloader(
            blocks,
            dev,
            min_offload_bytes=min_offload_bytes,
            pin_memory=use_pin,
        )

    fwd_fn = (lambda blk, x, _m: blk(x)) if block_forward is None else block_forward
    num_blocks = len(blocks)
    num_mb = len(micro_inputs)
    saved_inputs: list[list[torch.Tensor | None]] = [[None] * num_mb for _ in range(num_blocks)]
    total_loss = 0.0

    try:
        # Forward pass: stream 0 -> L-1, running all micro-batches per resident block.
        cur_h = [_to_cpu_pinned(x, use_pin) for x in micro_inputs]
        if num_blocks > 0:
            offloader.prefetch(0)
        for i in range(num_blocks):
            offloader.activate(i)
            if i + 1 < num_blocks:
                offloader.prefetch(i + 1)
            for m in range(num_mb):
                saved_inputs[i][m] = cur_h[m]
                inp_dev = cur_h[m].to(dev, non_blocking=True)
                with torch.no_grad():
                    out_m = fwd_fn(blocks[i], inp_dev, m)
                cur_h[m] = _to_cpu_pinned(out_m, use_pin)
                del inp_dev, out_m
            if i < num_blocks - 1:
                offloader.evict(i)

        # Head / loss pass on boundary activations.
        cur_grad: list[torch.Tensor] = []
        for m in range(num_mb):
            h_m = cur_h[m].detach().to(dev, non_blocking=True).requires_grad_(True)
            loss_m = loss_fn(h_m, m) / float(num_mb)
            loss_m.backward()
            total_loss += float(loss_m.detach().item())
            if h_m.grad is None:
                cur_grad.append(torch.zeros_like(cur_h[m]))
            else:
                cur_grad.append(_to_cpu_pinned(h_m.grad, use_pin))
            del h_m, loss_m

        # Backward pass: stream L-1 -> 0, reusing warm block L-1 from end of forward.
        for i in range(num_blocks - 1, -1, -1):
            offloader.activate(i)
            if i - 1 >= 0:
                offloader.prefetch(i - 1)
            for m in range(num_mb):
                inp_cpu = saved_inputs[i][m]
                saved_inputs[i][m] = None
                assert inp_cpu is not None
                inp_m = inp_cpu.detach().to(dev, non_blocking=True).requires_grad_(True)
                g_out = cur_grad[m].to(dev, non_blocking=True)
                out_m = fwd_fn(blocks[i], inp_m, m)
                out_m.backward(g_out)
                if inp_m.grad is None:
                    cur_grad[m] = torch.zeros_like(inp_cpu)
                else:
                    cur_grad[m] = _to_cpu_pinned(inp_m.grad, use_pin)
                del inp_cpu, inp_m, g_out, out_m
            offloader.evict(i)
    finally:
        offloader.evict_all()

    return {
        "loss": total_loss,
        "num_blocks": num_blocks,
        "num_micro_batches": num_mb,
        "max_resident_blocks": offloader.max_resident_blocks,
        "transfer_count": offloader.transfer_count,
        "offloaded_bytes": offloader.offloaded_bytes(),
    }


def active_expert_ids_for_batch(topk_indices: torch.Tensor, num_experts: int) -> list[int]:
    """Return sorted unique expert IDs in [0, num_experts) that receive at least one token."""
    if topk_indices.numel() == 0 or num_experts <= 0:
        return []
    uniq = torch.unique(topk_indices.detach().reshape(-1)).tolist()
    return sorted(int(e) for e in uniq if 0 <= int(e) < int(num_experts))


def stream_active_moe_experts(
    experts: Sequence[torch.nn.Module],
    x_flat: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    compute_device: torch.device | str | None = None,
    chunk_experts: int = 16,
    offloader: StreamedBlockOffloader | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Run MoE experts only for active IDs in chunks, skipping zero-token experts entirely."""
    n_experts = len(experts)
    if topk_indices.numel() == 0 or n_experts <= 0:
        return torch.zeros_like(x_flat), {"active_experts": 0, "skipped_experts": max(0, n_experts)}

    dev = x_flat.device if compute_device is None else torch.device(compute_device)
    c_size = max(1, int(chunk_experts))
    idx_2d = topk_indices.reshape(x_flat.shape[0], -1)
    n_slots = idx_2d.shape[1]
    flat_ids = idx_2d.detach().reshape(-1)
    w_flat = topk_weights.reshape(-1)

    # Sort token-slot assignments once per layer (no per-expert torch.nonzero host syncs).
    valid_mask = (flat_ids >= 0) & (flat_ids < n_experts)
    if not bool(valid_mask.any().item()):
        return torch.zeros_like(x_flat), {"active_experts": 0, "skipped_experts": n_experts}
    counts = torch.bincount(flat_ids[valid_mask], minlength=n_experts).cpu().tolist()
    active_ids = [eid for eid, cnt in enumerate(counts) if cnt > 0]
    skipped = n_experts - len(active_ids)

    order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[order]
    # Compute starting offsets in sorted_ids via searchsorted once on CPU/GPU.
    active_t = torch.tensor(active_ids, dtype=sorted_ids.dtype, device=sorted_ids.device)
    starts = torch.searchsorted(sorted_ids, active_t, right=False).cpu().tolist()
    tok_order = torch.div(order, n_slots, rounding_mode="floor")
    out = torch.zeros(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)
    grad_on = torch.is_grad_enabled()
    pos_map = {eid: (st, st + counts[eid]) for eid, st in zip(active_ids, starts, strict=True)}

    for c0 in range(0, len(active_ids), c_size):
        chunk = active_ids[c0 : c0 + c_size]
        if offloader is not None:
            for eid in chunk:
                offloader.activate(eid)
        try:
            for eid in chunk:
                st, en = pos_map[eid]
                tok_idx = tok_order[st:en]
                slot_pos = order[st:en]
                x_e = x_flat.index_select(0, tok_idx).to(dev)
                w_e = (
                    w_flat.index_select(0, slot_pos)
                    .to(device=x_flat.device, dtype=x_flat.dtype)
                    .unsqueeze(-1)
                )
                y_e = experts[eid](x_e).to(device=x_flat.device, dtype=x_flat.dtype)
                contrib = y_e * w_e
                if grad_on:
                    out = out.index_add(0, tok_idx, contrib)
                else:
                    out.index_add_(0, tok_idx, contrib)
        finally:
            if offloader is not None and not grad_on:
                for eid in chunk:
                    offloader.evict(eid)

    return out, {"active_experts": len(active_ids), "skipped_experts": skipped}
