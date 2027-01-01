"""Streamed block offloader, length-bucketed microbatching, and teacher pre-head caches."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import torch

from .autograd import exl3_svh_linear

try:
    import exllamav3_ext as _exllamav3_ext
except ImportError:
    _exllamav3_ext = None


class PolishOutOfMemoryError(torch.cuda.OutOfMemoryError):
    """Unrecovered Stage-5 OOM tagged with the phase and teacher mode it happened in."""

    def __init__(
        self, phase: str, teacher_mode: str, cause: BaseException, *, oom_retry: bool = False
    ) -> None:
        super().__init__(f"stage5 out of memory in {phase} (teacher={teacher_mode}): {cause}")
        self.phase = phase
        self.teacher_mode = teacher_mode
        self.cause = cause
        self.oom_retry = oom_retry


def find_out_of_memory(exc: BaseException) -> BaseException | None:
    """Return the GPU OOM in an exception chain, or None when the failure has another cause."""
    untyped: BaseException | None = None
    cur: BaseException | None = exc
    while cur is not None:
        if isinstance(cur, torch.cuda.OutOfMemoryError):
            return cur
        # CUDA extensions outside torch surface allocator failures as a plain RuntimeError.
        if isinstance(cur, RuntimeError) and "out of memory" in str(cur).lower():
            untyped = cur
        cur = cur.__cause__ or (None if cur.__suppress_context__ else cur.__context__)
    return untyped


def oom_failure_receipt(oom: BaseException, device: torch.device | str) -> dict[str, Any]:
    """JSON-serializable record of a Stage-5 OOM for quantization_config.json."""
    phase, teacher_mode, cause, oom_retry = "train", "unknown", oom, False
    if isinstance(oom, PolishOutOfMemoryError):
        phase, teacher_mode, cause = oom.phase, oom.teacher_mode, oom.cause
        oom_retry = oom.oom_retry
    receipt: dict[str, Any] = {
        "phase": phase,
        "teacher_mode": teacher_mode,
        "teacher_oom_retry": oom_retry,
        "exception_type": type(cause).__name__,
        "exception_message": str(cause),
    }
    if torch.cuda.is_available():
        gib = float(1024**3)
        free, total = torch.cuda.mem_get_info(device)
        receipt["cuda_memory_gib"] = {
            "free": round(free / gib, 2),
            "total": round(total / gib, 2),
            "allocated": round(torch.cuda.memory_allocated(device) / gib, 2),
            "reserved": round(torch.cuda.memory_reserved(device) / gib, 2),
            "peak_allocated": round(torch.cuda.max_memory_allocated(device) / gib, 2),
            "peak_reserved": round(torch.cuda.max_memory_reserved(device) / gib, 2),
        }
    return receipt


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
    is_large = float(model_vram_gib) >= 10.0
    if total_gib >= 32.0:
        return {
            "vram_gib": total_gib,
            "slice_cols": 4096,
            "checkpoint_stride": 1 if is_large else 2,
            "micro_batch_size": 1 if is_large else 2,
            "chunk_size": 8192,
            "stream_layers": stream_layers,
        }
    headroom = total_gib - float(model_vram_gib)
    return {
        "vram_gib": total_gib,
        "slice_cols": 2048,
        "checkpoint_stride": 1,
        "micro_batch_size": 2 if (headroom >= 10.0 and not is_large) else 1,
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
            evict_s: torch.cuda.Stream | None = (
                torch.cuda.current_stream(self.compute_device) if self.use_cuda else None
            )
            for owner, key, kind, cpu_t in self._slots[idx]:
                if evict_s is not None:
                    cur_t = self._current(owner, key, kind)
                    if cur_t.is_cuda:
                        cur_t.record_stream(evict_s)
                self._assign(owner, key, kind, cpu_t)
            self._resident.discard(idx)

    def evict_all(self) -> None:
        for idx in list(self._resident | set(self._prefetched.keys())):
            self.evict(idx)


@contextmanager
def layer_offloaded_forward(
    trunk: torch.nn.Module, layers: Sequence[torch.nn.Module], device: torch.device
):
    """Run trunk.forward on device while only the executing decoder layer is resident there.

    All trunk tensors outside layers stay on device, so every op sees the operands it would see
    in a fully resident trunk. The trunk is frozen in place; layers end on the CPU.
    """
    in_layers = {id(mod) for layer in layers for mod in layer.modules()}
    trunk.requires_grad_(False)
    for mod in trunk.modules():
        if id(mod) not in in_layers:
            mod._apply(lambda t: t.to(device), recurse=False)
    # Torch caches freed pinned pages, which would keep a whole pinned teacher in host RAM.
    offloader = StreamedBlockOffloader(layers, device, min_offload_bytes=0, pin_memory=False)

    def _evict(idx: int) -> None:
        if offloader.use_cuda:
            # Evicted tensors are reusable only after their kernels finish; without the wait
            # several layers pile up in VRAM.
            torch.cuda.current_stream(device).synchronize()
        offloader.evict(idx)

    hooks = []
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_pre_hook(lambda *_a, i=i: offloader.activate(i)))
        hooks.append(layer.register_forward_hook(lambda *_a, i=i: _evict(i)))
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
        offloader.evict_all()


def require_host_ram_for_teacher(
    ref_dir: Path, batches: Sequence[torch.Tensor], *, margin_bytes: int = 4 * 1024**3
) -> None:
    """Raise MemoryError unless host RAM holds the teacher, its FP16 pre-head cache and a margin."""
    from ..core.contract import inspect_model_topology
    from ..yaqa.dma import _detect_available_ram_bytes
    from ..yaqa.stream_layers import estimate_model_safetensors_bytes

    gib = float(1024**3)
    teacher = estimate_model_safetensors_bytes(ref_dir)
    cache = 2 * inspect_model_topology(ref_dir).hidden_size * sum(b.numel() for b in batches)
    required = teacher + cache + margin_bytes
    available = _detect_available_ram_bytes()
    if available < required:
        raise MemoryError(
            f"layer_offload teacher needs {required / gib:.1f} GiB of host RAM "
            f"(weights {teacher / gib:.1f}, hidden cache {cache / gib:.1f}, "
            f"margin {margin_bytes / gib:.1f}) but only {available / gib:.1f} GiB is available"
        )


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


def load_shard_map(model_dir: Any) -> dict[str, str]:
    """Return tensor_key -> relative shard filename map from index json or single safetensors shard."""
    from ..core.contract import load_shard_map as _load_shard_map

    return _load_shard_map(model_dir)


class _EXL3SvhOverride:
    """Stock exllamav3 params['ovr'] shim routing LinearEXL3 through EXL3SvhAutograd with trainable svh."""

    def __init__(
        self,
        inner: Any,
        svh_param: torch.nn.Parameter,
        *,
        slice_cols: int = 2048,
    ) -> None:
        self.inner = inner
        self.svh_param = svh_param
        self.slice_cols = slice_cols

    def forward(
        self,
        x: torch.Tensor,
        params: dict[str, Any],
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        # Keep inner's stored FP16 svh synced to current parameter value for native forward.
        with torch.no_grad():
            self.inner.svh.copy_(self.svh_param.detach().to(self.inner.svh.dtype))
        y = exl3_svh_linear(
            x_c,
            self.svh_param,
            self.inner.suh,
            self.inner.trellis,
            getattr(self.inner, "bias", None),
            slice_cols=self.slice_cols,
            k_bits=int(getattr(self.inner, "K", 0)),
            exl3_linear=self.inner,
        )
        if out_dtype is not None and y.dtype != out_dtype:
            y = y.to(out_dtype)
        return y


def _collect_pre_head_hidden(
    model: Any,
    batches: list[torch.Tensor],
    *,
    ovr: dict[str, Any] | None = None,
) -> list[torch.Tensor]:
    """Run exllamav3 Model forward up to final norm (pre-lm_head) via stock params['skip_lm_head']=True."""
    hiddens: list[torch.Tensor] = []
    for batch in batches:
        ids = batch if batch.ndim == 2 else batch.unsqueeze(0)
        params: dict[str, Any] = {"skip_lm_head": True}
        if ovr:
            params["ovr"] = ovr
        x = model.forward(ids, params=params)
        hiddens.append(x)
    return hiddens


def _teacher_cache_fingerprint(
    ref_dir: Any,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    general_val_batches: list[torch.Tensor] | None = None,
) -> str:
    """Deterministic fingerprint for cached Stage-5 teacher pre-head hidden states."""
    import hashlib

    h = hashlib.sha256()
    h.update(str(Path(ref_dir).resolve()).encode("utf-8"))
    gv_list = list(general_val_batches or ())
    h.update(f"|tr={len(train_batches)}|va={len(val_batches)}|".encode())
    groups: list[tuple[str, list[torch.Tensor]]] = [("tr", train_batches), ("va", val_batches)]
    if gv_list:
        h.update(f"gva={len(gv_list)}|".encode())
        groups.append(("gva", gv_list))
    for group_name, batches in groups:
        h.update(group_name.encode())
        for b in batches:
            t = b.detach().cpu().contiguous()
            h.update(f"{tuple(t.shape)}:{t.dtype}:".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _read_logit_scaling_from_dir(ref_dir: Path) -> tuple[float, float]:
    """Read `(output_multiplier, final_logit_softcapping)` from `ref_dir/config.json`."""
    import json

    cfg_path = ref_dir / "config.json"
    if not cfg_path.is_file():
        return 1.0, 0.0
    try:
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 1.0, 0.0
    if not isinstance(cfg_raw, dict):
        return 1.0, 0.0
    raw_sub = cfg_raw.get("text_config")
    sub: dict[str, Any] = raw_sub if isinstance(raw_sub, dict) else {}
    out_mult = float(cfg_raw.get("output_multiplier", sub.get("output_multiplier", 1.0)))
    softcap = float(cfg_raw.get("final_logit_softcapping", sub.get("final_logit_softcapping", 0.0)))
    return out_mult, softcap


def _load_teacher_cache(
    cache_file: Path,
    n_train: int,
    n_val: int,
    *,
    expected_fingerprint: str | None = None,
    allow_prefix: bool = False,
    prefix_fingerprint_fn: Any | None = None,
    n_general_val: int = 0,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]] | None:
    """Load cached `(lm_head_w, teacher_train, teacher_val)` from a safetensors file if valid."""
    res = _load_teacher_cache_with_general(
        cache_file,
        n_train,
        n_val,
        n_general_val=n_general_val,
        expected_fingerprint=expected_fingerprint,
        allow_prefix=allow_prefix,
        prefix_fingerprint_fn=prefix_fingerprint_fn,
    )
    if res is None:
        return None
    return res[0], res[1], res[2]


def _load_teacher_cache_with_general(
    cache_file: Path,
    n_train: int,
    n_val: int,
    *,
    n_general_val: int = 0,
    expected_fingerprint: str | None = None,
    allow_prefix: bool = False,
    prefix_fingerprint_fn: Any | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor] | None] | None:
    """Load cached ``(lm_head_w, teacher_train, teacher_val, teacher_general_val)`` if valid."""
    if not cache_file.is_file():
        return None
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(cache_file), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            keys = set(sf.keys())
            if "lm_head" not in keys:
                return None
            if not all(f"va_{i}" in keys for i in range(n_val)):
                return None
            if n_general_val > 0 and not all(f"gva_{i}" in keys for i in range(n_general_val)):
                return None
            k_tr = 0
            while k_tr < n_train and f"tr_{k_tr}" in keys:
                k_tr += 1
            tr_ok = (0 < k_tr <= n_train) if allow_prefix else (k_tr == n_train)
            if not tr_ok:
                return None
            if expected_fingerprint is not None:
                saved_fp = meta.get("fingerprint")
                if saved_fp and saved_fp != expected_fingerprint:
                    fp_ok = False
                    if allow_prefix and callable(prefix_fingerprint_fn):
                        saved_n_raw = meta.get("n_train")
                        if saved_n_raw is not None:
                            try:
                                saved_n_tr = int(saved_n_raw)
                            except ValueError:
                                saved_n_tr = k_tr
                        else:
                            saved_n_tr = sum(1 for k in keys if k.startswith("tr_"))
                        if saved_n_tr > 0:
                            alt_fp = prefix_fingerprint_fn(saved_n_tr)
                            fp_ok = alt_fp is not None and saved_fp == alt_fp
                    if not fp_ok:
                        return None
            lm_head = sf.get_tensor("lm_head")
            tr = [sf.get_tensor(f"tr_{i}") for i in range(k_tr)]
            va = [sf.get_tensor(f"va_{i}") for i in range(n_val)]
            gva = (
                [sf.get_tensor(f"gva_{i}") for i in range(n_general_val)]
                if n_general_val > 0
                else None
            )
    except (OSError, RuntimeError, ValueError, SafetensorError):
        return None
    return lm_head, tr, va, gva


def _save_teacher_cache(
    cache_file: Path,
    lm_head_w: torch.Tensor,
    teacher_train: list[torch.Tensor],
    teacher_val: list[torch.Tensor],
    *,
    teacher_general_val: list[torch.Tensor] | None = None,
    fingerprint: str | None = None,
) -> None:
    """Atomically save `(lm_head_w, teacher_train, teacher_val[, teacher_general_val])` to disk."""
    import os

    from safetensors.torch import save_file

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "lm_head": lm_head_w.detach().to(torch.float16).cpu().contiguous()
    }
    for i, h in enumerate(teacher_train):
        tensors[f"tr_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    for i, h in enumerate(teacher_val):
        tensors[f"va_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    if teacher_general_val:
        for i, h in enumerate(teacher_general_val):
            tensors[f"gva_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    metadata: dict[str, str] | None = (
        {
            "fingerprint": str(fingerprint),
            "n_train": str(len(teacher_train)),
            "n_val": str(len(teacher_val)),
        }
        if fingerprint
        else None
    )
    tmp = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
    try:
        if metadata is not None:
            save_file(tensors, str(tmp), metadata=metadata)
        else:
            save_file(tensors, str(tmp))
        os.replace(tmp, cache_file)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _collect_streamed_teacher_pre_head(
    ref_dir: Path,
    train_batches: Sequence[torch.Tensor],
    val_batches: Sequence[torch.Tensor],
    device: torch.device,
    *,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    log_every_layers: int = 8,
    log_every_rows: int = 16,
    log_fn: Any | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float]:
    """Stream unquantized teacher via exllamav3 (1 block in VRAM) to cache pre-lm_head hidden states."""
    import sys
    import time

    from exllamav3 import Config, Model
    from safetensors import safe_open

    tr_used = (
        list(train_batches[: max(0, int(max_train_rows))])
        if max_train_rows is not None
        else list(train_batches)
    )
    va_used = (
        list(val_batches[: max(0, int(max_val_rows))])
        if max_val_rows is not None
        else list(val_batches)
    )
    all_seqs = [
        (b if b.ndim == 2 else b.unsqueeze(0)).detach().to(dtype=torch.long, device="cpu")
        for b in (*tr_used, *va_used)
    ]
    n_tr = len(tr_used)
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    ref_steps = ref_model.fwd_modules
    params_rows: list[dict[str, Any]] = [{} for _ in all_seqs]
    states = [ref_model.prepare_inputs(r, p) for r, p in zip(all_seqs, params_rows, strict=True)]
    lm_head_w: torch.Tensor | None = None

    _emit = log_fn if log_fn is not None else (lambda msg: print(msg, file=sys.stderr, flush=True))
    t0 = time.monotonic()
    total_layers = len(ref_steps)
    total_rows = len(all_seqs)
    eff_layer_step = int(log_every_layers) if log_every_layers and log_every_layers > 0 else 0
    eff_row_step = int(log_every_rows) if log_every_rows and log_every_rows > 0 else 0
    if eff_layer_step > 0 or eff_row_step > 0:
        _emit(
            f"[pack-llama] stage5 teacher stream start: "
            f"{total_rows} rows (tr={n_tr}, va={len(va_used)}) x {total_layers} modules"
        )

    try:
        with torch.inference_mode():
            for idx, (mod, inst, _m_idx) in enumerate(ref_steps):
                is_last = idx == total_layers - 1
                ref_cfg.stc.begin_deferred_load()
                mod.load(device if not mod.caps.get("prefer_cpu") else "cpu")
                ref_cfg.stc.end_deferred_load()
                if is_last:
                    inner = getattr(mod, "inner", mod)
                    w_attr = getattr(inner, "weight", None)
                    if isinstance(w_attr, torch.Tensor):
                        lm_head_w = w_attr.detach().cpu().contiguous()
                    mod.unload()
                    ref_cfg.stc.close()
                    if eff_layer_step > 0:
                        _emit(
                            f"[pack-llama] stage5 teacher stream: "
                            f"layer {idx + 1}/{total_layers} lm_head done "
                            f"(elapsed={time.monotonic() - t0:.1f}s)"
                        )
                    break
                next_states: list[Any] = []
                for r in range(len(states)):
                    p = params_rows[r]
                    p.setdefault("input_ids", all_seqs[r])
                    p["layer_instance"] = inst
                    x = mod.prepare_for_device(states[r], p)
                    y = mod.forward(x, p)
                    if torch.is_tensor(y):
                        # Preserve FP32 between layers for hyperconnection (GatedResidual/PLE) kFloat kernels.
                        y = y.detach().cpu()
                    next_states.append(y)
                    del x
                    if eff_row_step > 0 and ((r + 1) % eff_row_step == 0 or r == total_rows - 1):
                        _emit(
                            f"[pack-llama] stage5 teacher stream: "
                            f"layer {idx + 1}/{total_layers} row {r + 1}/{total_rows} "
                            f"elapsed={time.monotonic() - t0:.1f}s"
                        )
                states = next_states
                mod.unload()
                ref_cfg.stc.close()
                if eff_layer_step > 0 and (
                    idx == 0 or (idx + 1) % eff_layer_step == 0 or idx == total_layers - 1
                ):
                    _emit(
                        f"[pack-llama] stage5 teacher stream: "
                        f"layer {idx + 1}/{total_layers} done "
                        f"({total_rows} rows, elapsed={time.monotonic() - t0:.1f}s)"
                    )
    finally:
        with suppress(Exception):
            ref_model.unload()
        with suppress(Exception):
            ref_cfg.stc.close()

    if lm_head_w is None:
        rmap = load_shard_map(ref_dir)
        for cand_k in (
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ):
            if cand_k in rmap:
                with safe_open(str(ref_dir / rmap[cand_k]), framework="pt", device="cpu") as sf:
                    lm_head_w = sf.get_tensor(cand_k).detach().cpu()
                break
    if lm_head_w is None:
        raise RuntimeError(f"Could not extract lm_head weight from {ref_dir}")

    out_mult, softcap = _read_logit_scaling_from_dir(ref_dir)

    teacher_train = [t.to(torch.float16).cpu() for t in states[:n_tr]]
    teacher_val = [t.to(torch.float16).cpu() for t in states[n_tr:]]
    return teacher_train, teacher_val, lm_head_w, out_mult, softcap


def _extract_logit_scaling(config: Any) -> tuple[float, float]:
    """Read (output_multiplier, final_logit_softcapping) from HF config or nested text_config."""
    if config is None:
        return 1.0, 0.0
    sub = getattr(config, "text_config", None)

    def _get(attr: str, default: float) -> float:
        val = getattr(config, attr, None)
        if val is None and sub is not None:
            val = getattr(sub, attr, None)
        return float(default if val is None else val)

    return _get("output_multiplier", 1.0), _get("final_logit_softcapping", 0.0)


def _resolve_stage5_mbs(
    requested_mbs: int,
    *,
    hidden_size: int = 0,
    n_layers: int = 0,
    max_seq_len: int = 0,
) -> int:
    """Resolve effective Stage-5 micro-batch cap respecting PACK_LLAMA_STAGE5_MBS rollback env."""
    env_mbs = os.environ.get("PACK_LLAMA_STAGE5_MBS", "").strip()
    if env_mbs.isdigit() and int(env_mbs) >= 1:
        return int(env_mbs)
    if int(requested_mbs) > 1:
        return int(requested_mbs)
    if (hidden_size >= 4096 or n_layers >= 40) and max_seq_len >= 2048:
        return 1
    return max(1, int(recommend_stage5_tuning().get("micro_batch_size", 1)))


def _plan_length_bucketed_microbatches(
    step_indices: Sequence[int],
    seq_lens: Sequence[int],
    *,
    base_mbs: int = 2,
    max_mbs_short: int = 4,
    short_len: int = 1024,
    mid_len: int = 2048,
) -> list[list[int]]:
    """Group exact same-length rows inside one optimizer step into bounded micro-batches."""
    if int(base_mbs) <= 1:
        return [[int(i)] for i in step_indices]
    groups: list[list[int]] = []
    open_buckets: dict[int, list[int]] = {}
    for raw_i in step_indices:
        idx = int(raw_i)
        s_len = int(seq_lens[idx])
        if s_len <= int(short_len):
            cap = max(int(base_mbs), int(max_mbs_short))
        elif s_len <= int(mid_len):
            cap = min(int(base_mbs), 2)
        else:
            cap = 1
        bucket = open_buckets.get(s_len)
        if bucket is None or len(bucket) >= cap:
            bucket = [idx]
            open_buckets[s_len] = bucket
            groups.append(bucket)
        else:
            bucket.append(idx)
    return groups


def _collect_pre_head_batched(
    model: Any,
    batches: Sequence[torch.Tensor],
    *,
    get_pre_head_fn: Any,
    max_mbs_short: int = 8,
    max_mbs_mid: int = 4,
    short_len: int = 1024,
    mid_len: int = 2048,
) -> list[torch.Tensor]:
    """Collect Pass-1 teacher pre-head hidden states using exact-length micro-batching."""
    n_items = len(batches)
    if n_items == 0:
        return []
    env_mbs = os.environ.get("PACK_LLAMA_STAGE5_MBS", "").strip()
    force_single = env_mbs == "1"
    seq_lens = [int(b.shape[-1]) for b in batches]
    out: list[torch.Tensor | None] = [None] * n_items

    # Only batch 1D or [1, T] entries; leave pre-batched [B>1, T] rows standalone.
    bucketable: list[int] = []
    for i, b in enumerate(batches):
        if not force_single and (b.ndim == 1 or (b.ndim == 2 and b.shape[0] == 1)):
            bucketable.append(i)
        else:
            out[i] = get_pre_head_fn(model, b).detach().to(torch.float16).cpu()

    groups = _plan_length_bucketed_microbatches(
        bucketable,
        seq_lens,
        base_mbs=1 if force_single else max_mbs_mid,
        max_mbs_short=max_mbs_short,
        short_len=short_len,
        mid_len=mid_len,
    )
    for grp in groups:
        if len(grp) == 1:
            idx = grp[0]
            out[idx] = get_pre_head_fn(model, batches[idx]).detach().to(torch.float16).cpu()
        else:
            cat_in = torch.cat(
                [batches[i] if batches[i].ndim == 2 else batches[i].unsqueeze(0) for i in grp],
                dim=0,
            )
            cat_h = get_pre_head_fn(model, cat_in).detach().to(torch.float16).cpu()
            for row_i, idx in enumerate(grp):
                out[idx] = cat_h[row_i : row_i + 1].contiguous()
    return [t for t in out if t is not None]


def _should_keep_lm_head_on_gpu(
    lm_head_w: torch.Tensor | None,
    device: torch.device,
    *,
    headroom_bytes: int = 8 * 1024**3,
) -> bool:
    """Return True when free CUDA VRAM comfortably fits lm_head_w plus headroom."""
    if lm_head_w is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    if lm_head_w.device == device:
        return True
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    except RuntimeError:
        return False
    need_bytes = lm_head_w.numel() * lm_head_w.element_size() + int(headroom_bytes)
    return int(free_bytes) > int(need_bytes)
