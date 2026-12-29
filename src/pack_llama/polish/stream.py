"""Streamed block offloader, active MoE expert streaming, and Stage 5 tuning heuristics."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:
    import exllamav3_ext as _exllamav3_ext
except ImportError:
    _exllamav3_ext = None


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


def _sanitize_weight_row(row: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    t = row.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if max_len is not None and max_len >= 0:
        t = t[: int(max_len)]
    t = torch.nan_to_num(t, nan=1.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    return t.contiguous()


def load_cal_token_weights(
    cal_path: Path | str | None,
    num_rows: int,
    max_cols: int | None = None,
) -> list[torch.Tensor] | None:
    """Load optional per-token float32 weights from a calibration .safetensors or .pt file.

    Returns None if ``cal_path`` is missing, unreadable, contains no ``token_weights`` entry,
    or yields no rows. When a ``lengths`` tensor is present, each row is trimmed to its
    recorded length (and further truncated to ``max_cols`` when specified).
    """
    if cal_path is None or int(num_rows) <= 0:
        return None
    path = Path(cal_path)
    if not path.is_file():
        return None

    limit_rows = int(num_rows)
    col_cap = int(max_cols) if max_cols is not None else None
    raw_w: Any = None
    raw_lengths: Any = None

    try:
        suffix = path.suffix.lower()
        if suffix == ".safetensors":
            from safetensors import SafetensorError, safe_open

            try:
                with safe_open(str(path), framework="pt", device="cpu") as sf:
                    keys = set(sf.keys())
                    if "token_weights" not in keys:
                        return None
                    raw_w = sf.get_tensor("token_weights")
                    if "lengths" in keys:
                        raw_lengths = sf.get_tensor("lengths")
            except (OSError, RuntimeError, ValueError, SafetensorError):
                return None
        elif suffix in {".pt", ".pth"}:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
            if not isinstance(payload, dict) or "token_weights" not in payload:
                return None
            raw_w = payload["token_weights"]
            raw_lengths = payload.get("lengths")
        else:
            return None
    except (OSError, RuntimeError, ValueError, EOFError):
        return None

    lengths_list: list[int] | None = None
    if isinstance(raw_lengths, torch.Tensor):
        lengths_list = [int(v) for v in raw_lengths.detach().cpu().reshape(-1).tolist()]
    elif isinstance(raw_lengths, Sequence) and not isinstance(raw_lengths, (str, bytes)):
        lengths_list = [int(v) for v in raw_lengths]

    rows: list[torch.Tensor] = []
    if isinstance(raw_w, torch.Tensor):
        if raw_w.ndim == 1:
            n_take = min(limit_rows, 1)
            for i in range(n_take):
                r_cap = col_cap
                if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                    r_cap = min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
                rows.append(_sanitize_weight_row(raw_w, r_cap))
        elif raw_w.ndim >= 2:
            n_take = min(limit_rows, int(raw_w.shape[0]))
            for i in range(n_take):
                r_cap = col_cap
                if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                    r_cap = min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
                rows.append(_sanitize_weight_row(raw_w[i], r_cap))
        else:
            return None
    elif isinstance(raw_w, Sequence) and not isinstance(raw_w, (str, bytes)):
        n_take = min(limit_rows, len(raw_w))
        for i in range(n_take):
            item = raw_w[i]
            t_item = item if isinstance(item, torch.Tensor) else torch.tensor(item)
            r_cap = col_cap
            if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                r_cap = min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
            rows.append(_sanitize_weight_row(t_item, r_cap))
    else:
        return None

    return rows if rows else None


def resolve_auto_polish_row_weights(
    pool_kl_gaps: dict[str, float],
    row_pool_labels: Sequence[str],
    *,
    prior_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-row Stage-5 weights via Tier-0 ``calibrate.solve_polish_cal_mix``.

    Returns ``(row_weights, pool_mix_weights)`` where ``row_weights`` is a float32 1D tensor
    of length ``len(row_pool_labels)`` normalized to mean 1.0 so loss magnitude is preserved.
    """
    from ..calibrate import solve_polish_cal_mix

    labels = [str(lbl) for lbl in row_pool_labels]
    if not labels:
        return torch.empty((0,), dtype=torch.float32), {}

    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    n_rows = float(len(labels))

    if prior_weights is None:
        eff_prior = {k: float(c) / n_rows for k, c in sorted(counts.items())}
    else:
        eff_prior = dict(prior_weights)

    mix_weights = solve_polish_cal_mix(pool_kl_gaps, eff_prior)
    raw = [max(0.0, float(mix_weights.get(lbl, 0.0))) / float(counts[lbl]) for lbl in labels]
    weights = torch.tensor(raw, dtype=torch.float32)
    mean_w = float(weights.mean().item())
    if not math.isfinite(mean_w) or mean_w <= 1e-12:
        weights = torch.ones((len(labels),), dtype=torch.float32)
    else:
        weights = weights / mean_w
    return weights, mix_weights


def resolve_onq_fraction(
    target_bpw: float,
    polish_onpolicy_frac: float | None = None,
    *,
    disable_onq: bool = False,
) -> float:
    """Resolve OnQ student-rollout fraction: 0.30 at <=3.0 bpw, 0.0 above unless set."""
    if disable_onq:
        return 0.0
    if polish_onpolicy_frac is not None:
        val = float(polish_onpolicy_frac)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"polish_onpolicy_frac must be finite and within [0.0, 1.0], got {polish_onpolicy_frac}"
            )
        return val
    return 0.30 if float(target_bpw) <= 3.0 else 0.0


def compute_onq_dynamic_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    skew_alpha: float = 0.1,
) -> torch.Tensor:
    """Compute finite, non-negative skewed forward KL on dynamic student-rollout logits.

    Teacher logits are detached; gradients flow cleanly through ``student_logits``.
    """
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"teacher_logits shape {tuple(teacher_logits.shape)} != "
            f"student_logits shape {tuple(student_logits.shape)}"
        )
    alpha = max(0.0, min(1.0, float(skew_alpha)))
    t_f = teacher_logits.detach().to(torch.float32)
    s_f = student_logits.to(torch.float32)
    log_p = F.log_softmax(t_f, dim=-1)
    log_q = F.log_softmax(s_f, dim=-1)
    p = log_p.exp()
    if alpha > 0.0:
        q = log_q.exp()
        mix = (alpha * p + (1.0 - alpha) * q).clamp(min=1e-12)
        kl_tok = (p * (log_p - torch.log(mix))).sum(dim=-1)
    else:
        kl_tok = (p * (log_p - log_q)).sum(dim=-1)
    return kl_tok.clamp(min=0.0).mean()


def build_onq_weights(
    n_tok: int,
    onq_frac: float,
    device: torch.device,
    *,
    per_row_len: int | None = None,
    row_weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Build normalized per-token OnQ weights (onq_frac / |S|) * m_i matching onq_loss_from_hidden.

    When ``per_row_len`` is provided (equal-length bucketed batch), selects the exact same
    strided suffix subset per row and applies optional ``row_weights`` normalized by their sum.
    """
    n_total = max(0, int(n_tok))
    frac = float(onq_frac)
    weights = torch.zeros((n_total,), dtype=torch.float32, device=device)
    if n_total <= 0 or frac <= 0.0:
        return weights

    if per_row_len is not None and int(per_row_len) > 0 and n_total % int(per_row_len) == 0:
        row_t = int(per_row_len)
        n_rows = n_total // row_t
        n_sel = max(1, min(row_t, int(round(row_t * frac))))
        if n_sel < row_t:
            step = max(1, row_t // n_sel)
            sel_local = torch.arange(row_t - 1, -1, -step, device=device)[:n_sel].flip(0)
        else:
            sel_local = torch.arange(row_t, device=device)
        if row_weights is not None and len(row_weights) == n_rows:
            rw_vals = [float(v) for v in row_weights]
            rw_sum = sum(rw_vals)
            if rw_sum <= 1e-12:
                return weights
            for r_i, rw in enumerate(rw_vals):
                weights[r_i * row_t + sel_local] = (frac * (rw / rw_sum)) / float(sel_local.numel())
        else:
            inv_denom = frac / float(max(1, n_rows) * sel_local.numel())
            for r_i in range(n_rows):
                weights[r_i * row_t + sel_local] = inv_denom
        return weights

    n_sel = max(1, min(n_total, int(round(n_total * frac))))
    if n_sel < n_total:
        step = max(1, n_total // n_sel)
        sel_idx = torch.arange(n_total - 1, -1, -step, device=device)[:n_sel].flip(0)
    else:
        sel_idx = torch.arange(n_total, device=device)
    weights[sel_idx] = frac / float(sel_idx.numel())
    return weights


def onq_loss_from_hidden(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    onq_frac: float,
    skew_alpha: float = 0.1,
    chunk_size: int = 2048,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    max_dense_elements: int = 4_000_000,
) -> torch.Tensor:
    """Compute OnQ dynamic KL on a suffix/strided token slice using pre-head hidden states."""
    d_model = int(h_student.shape[-1])
    hs_flat = h_student.reshape(-1, d_model)
    ht_flat = h_teacher.detach().reshape(-1, d_model)
    n_tok = int(hs_flat.shape[0])
    if n_tok <= 0 or float(onq_frac) <= 0.0:
        return h_student.new_zeros(())
    n_sel = max(1, min(n_tok, int(round(n_tok * float(onq_frac)))))
    if n_sel < n_tok:
        step = max(1, n_tok // n_sel)
        sel_idx = torch.arange(n_tok - 1, -1, -step, device=hs_flat.device)[:n_sel].flip(0)
        hs_sel = hs_flat.index_select(0, sel_idx)
        ht_sel = ht_flat.index_select(0, sel_idx)
    else:
        hs_sel = hs_flat
        ht_sel = ht_flat

    w = lm_head_weight.detach().to(device=hs_sel.device)
    transposed = w.shape[1] != d_model
    vocab = int(w.shape[1] if transposed else w.shape[0])
    if n_sel * vocab <= int(max_dense_elements):
        wf = w.to(torch.float32)
        if transposed:
            s_logits = (hs_sel.to(torch.float32) @ wf) * float(output_multiplier)
            t_logits = (ht_sel.to(torch.float32) @ wf) * float(output_multiplier)
        else:
            s_logits = (hs_sel.to(torch.float32) @ wf.T) * float(output_multiplier)
            t_logits = (ht_sel.to(torch.float32) @ wf.T) * float(output_multiplier)
        sc = float(final_logit_softcapping)
        if sc > 0.0:
            s_logits = sc * torch.tanh(s_logits / sc)
            t_logits = sc * torch.tanh(t_logits / sc)
        return compute_onq_dynamic_kl(t_logits, s_logits, skew_alpha=skew_alpha)

    ones = torch.ones((n_sel,), dtype=torch.float32, device=hs_sel.device)
    return weighted_chunked_skewed_fkl(
        hs_sel,
        ht_sel,
        w,
        ones,
        alpha=skew_alpha,
        chunk_size=chunk_size,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )


def has_16gram_loop(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    window: int = 16,
    max_repeats: int = 4,
) -> bool:
    """Pure-Python/torch n-gram repetition loop detector (default: 16-gram, >=4 repeats)."""
    if isinstance(token_ids, torch.Tensor):
        seq = token_ids.detach().reshape(-1).cpu().tolist()
    else:
        seq = list(token_ids)
    n = len(seq)
    win = int(window)
    lim = int(max_repeats)
    if win <= 0 or lim <= 1 or n < win * lim:
        return False
    counts: dict[tuple[Any, ...], int] = {}
    for i in range(n - win + 1):
        span = tuple(seq[i : i + win])
        c = counts.get(span, 0) + 1
        if c >= lim:
            return True
        counts[span] = c
    return False


def compute_loop_rate_16gram(
    sequences: Sequence[Sequence[int] | torch.Tensor],
    *,
    window: int = 16,
    max_repeats: int = 4,
) -> float:
    """Return fraction of sequences triggering 16-gram repetition loop detection."""
    if not sequences:
        return 0.0
    hits = sum(
        1 for seq in sequences if has_16gram_loop(seq, window=window, max_repeats=max_repeats)
    )
    return float(hits) / float(len(sequences))


@torch.no_grad()
def greedy_loop_rate_from_hidden(
    hiddens: Sequence[torch.Tensor],
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    window: int = 16,
    max_repeats: int = 4,
) -> float:
    """Compute 16-gram repetition loop rate from pre-head hidden states using chunked argmax."""
    if not hiddens:
        return 0.0
    w = lm_head_weight.detach()
    csize = max(1, int(chunk_size))
    seqs: list[torch.Tensor] = []
    for h in hiddens:
        hf = h.detach().to(device=w.device, dtype=torch.float32)
        if hf.ndim == 2:
            hf = hf.unsqueeze(0)
        d_model = hf.shape[-1]
        transposed = w.shape[1] != d_model
        vocab = w.shape[1] if transposed else w.shape[0]
        for b in range(hf.shape[0]):
            hb = hf[b]
            best_val = torch.full(
                (hb.shape[0],), float("-inf"), dtype=torch.float32, device=w.device
            )
            best_idx = torch.zeros((hb.shape[0],), dtype=torch.long, device=w.device)
            for c0 in range(0, vocab, csize):
                c1 = min(vocab, c0 + csize)
                wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
                val_c, idx_c = (hb @ wc.T).max(dim=-1)
                mask = val_c > best_val
                best_val = torch.where(mask, val_c, best_val)
                best_idx = torch.where(mask, idx_c + c0, best_idx)
            seqs.append(best_idx.cpu())
    return compute_loop_rate_16gram(seqs, window=window, max_repeats=max_repeats)


def check_onq_rollback_gate(
    *,
    val_kld_before: float,
    val_kld_after: float,
    loop_rate_before: float,
    loop_rate_after: float,
) -> tuple[bool, str]:
    """Reject OnQ update on any non-finite metric, val KLD regression, or loop-rate increase."""
    for name, val in (
        ("val_kld_before", val_kld_before),
        ("val_kld_after", val_kld_after),
        ("loop_rate_before", loop_rate_before),
        ("loop_rate_after", loop_rate_after),
    ):
        if not math.isfinite(float(val)):
            return False, f"rejected: non-finite {name}={val}"
    kb = float(val_kld_before)
    ka = float(val_kld_after)
    lb = float(loop_rate_before)
    la = float(loop_rate_after)
    if ka > kb:
        return False, f"rejected: onq val KLD regressed ({kb:.6g} -> {ka:.6g})"
    if la > lb:
        return False, f"rejected: onq 16-gram loop rate increased ({lb:.6g} -> {la:.6g})"
    return (
        True,
        f"accepted: onq val_kld {kb:.6g}->{ka:.6g}, loop_rate {lb:.6g}->{la:.6g}",
    )


def cap_batches_for_oom(
    batches: Sequence[torch.Tensor],
    *,
    max_seq_len: int = 4096,
    ratios: tuple[float, float, float] = (0.50, 0.40, 0.10),
    token_weights: list[torch.Tensor] | None = None,
    teacher_hiddens: list[torch.Tensor] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, list[torch.Tensor] | None, int]:
    """Cap rows longer than ``max_seq_len`` (4096) on OOM using 50/40/10 target lengths."""
    cap = max(1, int(max_seq_len))
    long_indices = [i for i, b in enumerate(batches) if int(b.shape[-1]) > cap]
    if not long_indices:
        return list(batches), token_weights, teacher_hiddens, 0

    emit = log_fn if log_fn is not None else (lambda msg: print(msg, file=sys.stderr, flush=True))
    n_total = len(batches)
    r0, r1, _r2 = ratios
    n_2k = int(round(n_total * float(r0)))
    n_4k = int(round(n_total * float(r0 + r1)))
    short_cap = min(cap, 2048)

    out_batches = list(batches)
    out_weights = list(token_weights) if token_weights is not None else None
    out_teacher = list(teacher_hiddens) if teacher_hiddens is not None else None

    for rank, idx in enumerate(long_indices):
        row_cap = short_cap if rank < n_2k else (cap if rank < n_4k else cap)
        b = out_batches[idx]
        if int(b.shape[-1]) > row_cap:
            out_batches[idx] = b[..., :row_cap].contiguous()
            if out_weights is not None and idx < len(out_weights):
                out_weights[idx] = out_weights[idx][:row_cap].contiguous()
            if out_teacher is not None and idx < len(out_teacher):
                out_teacher[idx] = out_teacher[idx][:, :row_cap].contiguous()

    emit(
        f"[pack-llama] stage5 OOM row cap: capped {len(long_indices)}/{n_total} rows > {cap} "
        f"(50/40/10 schedule, max_seq_len={cap})"
    )
    return out_batches, out_weights, out_teacher, len(long_indices)


def align_token_weights_for_batch(
    weights: torch.Tensor | None,
    n_tokens: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Align a per-row 1D token weight tensor to ``n_tokens`` on ``device``."""
    if weights is None or n_tokens <= 0:
        return None
    w = weights.detach().to(device=device, dtype=torch.float32).reshape(-1)
    w = torch.nan_to_num(w, nan=1.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    if w.numel() == n_tokens:
        return w
    if w.numel() > n_tokens:
        return w[:n_tokens].contiguous()
    if w.numel() == 0:
        return torch.ones((n_tokens,), dtype=torch.float32, device=device)
    pad = torch.ones((n_tokens - w.numel(),), dtype=torch.float32, device=device)
    return torch.cat((w, pad), dim=0)


def _can_use_hgemm(device: torch.device, ext_mod: Any = None) -> bool:
    ext = ext_mod if ext_mod is not None else _exllamav3_ext
    return bool(device.type == "cuda" and ext is not None and hasattr(ext, "hgemm"))


def prepare_fp16_with_pow2_scale(
    x: torch.Tensor,
    *,
    threshold: float = 32768.0,
) -> tuple[torch.Tensor, float]:
    """Cast tensor to FP16 with exact power-of-2 scaling when absmax exceeds threshold."""
    if x.numel() == 0:
        return x.to(torch.float16), 1.0
    absmax = float(x.detach().abs().max().item())
    if not math.isfinite(absmax) or absmax <= float(threshold):
        return (x if x.dtype == torch.float16 else x.to(torch.float16)), 1.0
    scale = 2.0 ** math.ceil(math.log2(absmax / float(threshold)))
    scaled = (x.detach().float() / scale).to(torch.float16)
    return scaled, float(scale)


def _tc_matmul_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    b_transposed: bool = False,
    a_f16_pre: torch.Tensor | None = None,
    a_t_f16_pre: torch.Tensor | None = None,
    a_scale: float = 1.0,
    out_buf: torch.Tensor | None = None,
    ext_mod: Any = None,
) -> torch.Tensor:
    """Compute a @ b (or a @ b.T) returning FP32 using hgemm FP16->FP32 TC with graceful fallback."""
    ext = ext_mod if ext_mod is not None else _exllamav3_ext
    if _can_use_hgemm(a.device, ext_mod=ext) and b.dtype == torch.float16:
        if a_f16_pre is not None:
            a_f16 = a_f16_pre
            scale = float(a_scale)
        else:
            a_f16, scale = prepare_fp16_with_pow2_scale(a)
        m_dim = int(a_f16.shape[0])
        if b_transposed:
            n_dim = int(b.shape[0])
            if b.is_contiguous():
                # Zero-copy wc: (a @ b.T)^T = b @ a.T -> [N, M] FP32.
                a_t = (
                    a_t_f16_pre
                    if (a_t_f16_pre is not None and a_t_f16_pre.is_contiguous())
                    else a_f16.T.contiguous()
                )
                out_nm = (
                    out_buf[: n_dim * m_dim].view(n_dim, m_dim)
                    if (out_buf is not None and out_buf.numel() >= n_dim * m_dim)
                    else torch.empty((n_dim, m_dim), dtype=torch.float32, device=a.device)
                )
                ext.hgemm(b, a_t, out_nm)
                out = out_nm.T
            else:
                b_c = b.T.contiguous()
                out = (
                    out_buf[: m_dim * n_dim].view(m_dim, n_dim)
                    if (out_buf is not None and out_buf.numel() >= m_dim * n_dim)
                    else torch.empty((m_dim, n_dim), dtype=torch.float32, device=a.device)
                )
                ext.hgemm(a_f16.contiguous(), b_c, out)
        else:
            n_dim = int(b.shape[1])
            b_c = b if b.is_contiguous() else b.contiguous()
            out = (
                out_buf[: m_dim * n_dim].view(m_dim, n_dim)
                if (out_buf is not None and out_buf.numel() >= m_dim * n_dim)
                else torch.empty((m_dim, n_dim), dtype=torch.float32, device=a.device)
            )
            ext.hgemm(a_f16.contiguous(), b_c, out)
        if scale != 1.0:
            out = out * scale
        return out

    if a.is_cuda and b.dtype in (torch.bfloat16, torch.float16):
        # Avoid per-chunk FP32 weight casts by running TC matmul directly in weight dtype.
        if b.dtype == torch.float16:
            if a_f16_pre is not None:
                a_tc = a_f16_pre
                scale = float(a_scale)
            else:
                a_tc, scale = prepare_fp16_with_pow2_scale(a)
        else:
            a_tc = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
            scale = 1.0
        res = (a_tc @ (b.T if b_transposed else b)).to(torch.float32)
        if scale != 1.0:
            res = res * scale
        return res

    a32 = a if a.dtype == torch.float32 else a.to(torch.float32)
    b32 = b if b.dtype == torch.float32 else b.to(torch.float32)
    return a32 @ (b32.T if b_transposed else b32)


def run_unified_chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    off_scale: float = 1.0,
    onq_weights: torch.Tensor | None = None,
    need_grad: bool = True,
    return_per_token: bool = False,
    triton_pass2_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
    ext_mod: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified 2-pass vocab-chunked skewed forward KL using hgemm TC, Triton Pass-2, and fused OnQ.

    Supports both training (need_grad=True) and eval (return_per_token=True, need_grad=False)
    with zero per-chunk FP32 weight casts when lm_head_weight is FP16/BF16 on CUDA.
    """
    d_model = int(h_student.shape[-1])
    hs = h_student.detach().reshape(-1, d_model)
    ht = h_teacher.detach().reshape(-1, d_model)
    if hs.shape != ht.shape:
        raise ValueError(f"h_student shape {tuple(hs.shape)} != h_teacher shape {tuple(ht.shape)}")

    w = lm_head_weight.detach().to(device=hs.device)
    if w.ndim != 2:
        raise ValueError(f"lm_head_weight must be 2D, got shape {tuple(w.shape)}")
    if w.shape[1] == d_model:
        transposed = False
    elif w.shape[0] == d_model:
        transposed = True
    else:
        raise ValueError(
            f"lm_head_weight shape {tuple(w.shape)} incompatible with hidden dim {d_model}"
        )

    n_tok = int(hs.shape[0])
    vocab = int(w.shape[1] if transposed else w.shape[0])
    if n_tok == 0:
        empty_tok = torch.empty((0,), dtype=torch.float32, device=hs.device)
        zero_loss = torch.zeros((), dtype=torch.float32, device=hs.device)
        zero_grad = (
            torch.zeros((0, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
        )
        return (empty_tok if return_per_token else zero_loss), zero_grad

    inv_t = 1.0 / max(float(temperature), 1e-6)
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    h_delta = float(huber_delta)
    c_gamma = max(0.0, float(conf_gamma))
    a = max(0.0, min(1.0 - 1e-7, float(alpha)))
    csize = max(1, int(chunk_size))
    eps = 1e-12
    base_jac = out_mult * inv_t
    eff_off_scale = float(off_scale)

    use_hgemm = _can_use_hgemm(hs.device, ext_mod=ext_mod) and w.dtype == torch.float16
    use_tc_w = bool(hs.is_cuda and w.dtype in (torch.bfloat16, torch.float16))
    hs_f16: torch.Tensor | None = None
    ht_f16: torch.Tensor | None = None
    hs_t_f16: torch.Tensor | None = None
    ht_t_f16: torch.Tensor | None = None
    hs_scale = 1.0
    ht_scale = 1.0
    if use_hgemm or (use_tc_w and w.dtype == torch.float16):
        hs_f16, hs_scale = prepare_fp16_with_pow2_scale(hs)
        ht_f16, ht_scale = prepare_fp16_with_pow2_scale(ht)
        if use_hgemm and not transposed:
            hs_t_f16 = hs_f16.T.contiguous()
            ht_t_f16 = ht_f16.T.contiguous()

    logits_s_buf: torch.Tensor | None = None
    logits_t_buf: torch.Tensor | None = None
    if use_hgemm:
        buf_numel = n_tok * min(csize, vocab)
        logits_s_buf = torch.empty((buf_numel,), dtype=torch.float32, device=hs.device)
        logits_t_buf = torch.empty((buf_numel,), dtype=torch.float32, device=hs.device)

    def _chunk_logits(
        h_mat: torch.Tensor,
        wc: torch.Tensor,
        *,
        h_f16_pre: torch.Tensor | None,
        h_t_f16_pre: torch.Tensor | None,
        h_scale: float,
        want_jac: bool,
        out_buf: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        z_raw = (
            _tc_matmul_fp32(
                h_mat,
                wc,
                b_transposed=True,
                a_f16_pre=h_f16_pre,
                a_t_f16_pre=h_t_f16_pre,
                a_scale=h_scale,
                out_buf=out_buf,
                ext_mod=ext_mod,
            )
            * out_mult
        )
        if softcap > 0.0:
            t_val = torch.tanh(z_raw / softcap)
            jac = (out_mult * inv_t) * (1.0 - t_val * t_val) if want_jac else None
            return (softcap * t_val) * inv_t, jac
        return z_raw * inv_t, None

    # Pass 1: exact streaming log-sum-exp (and teacher max logit for confidence weighting).
    lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    max_lt = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = w[:, c0:c1].T if transposed else w[c0:c1]
        if transposed and use_hgemm and not wc.is_contiguous():
            wc = wc.contiguous()
        ls_c, _ = _chunk_logits(
            hs,
            wc,
            h_f16_pre=hs_f16,
            h_t_f16_pre=hs_t_f16,
            h_scale=hs_scale,
            want_jac=False,
            out_buf=logits_s_buf,
        )
        lt_c, _ = _chunk_logits(
            ht,
            wc,
            h_f16_pre=ht_f16,
            h_t_f16_pre=ht_t_f16,
            h_scale=ht_scale,
            want_jac=False,
            out_buf=logits_t_buf,
        )
        lse_s = torch.logaddexp(lse_s, torch.logsumexp(ls_c, dim=-1))
        lse_t = torch.logaddexp(lse_t, torch.logsumexp(lt_c, dim=-1))
        if c_gamma > 0.0:
            max_lt = torch.maximum(max_lt, lt_c.amax(dim=-1))

    if c_gamma > 0.0:
        max_p = torch.exp((max_lt - lse_t).clamp(max=0.0))
        c_tok = 1.0 + c_gamma * max_p
    else:
        c_tok = torch.ones((n_tok,), dtype=torch.float32, device=hs.device)

    # Pass 2: exact per-token skewed FKL + optional softcap-Jacobian-weighted d(D_t)/dh_t.
    d_tok = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
    w_dot_q = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device) if need_grad else None
    qw_acc = (
        torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
    )
    qrw_acc = (
        torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
    )
    pass2_f16_safe = bool(
        use_hgemm
        and abs(base_jac) <= 100.0
        and a <= 0.99
        and os.environ.get("PACK_LLAMA_STAGE5_PASS2_FP32") != "1"
    )
    triton_out_dt = torch.float16 if pass2_f16_safe else torch.float32

    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = w[:, c0:c1].T if transposed else w[c0:c1]
        if transposed and use_hgemm and not wc.is_contiguous():
            wc = wc.contiguous()
        ls_c, jac_s = _chunk_logits(
            hs,
            wc,
            h_f16_pre=hs_f16,
            h_t_f16_pre=hs_t_f16,
            h_scale=hs_scale,
            want_jac=need_grad,
            out_buf=logits_s_buf,
        )
        lt_c, _ = _chunk_logits(
            ht,
            wc,
            h_f16_pre=ht_f16,
            h_t_f16_pre=ht_t_f16,
            h_scale=ht_scale,
            want_jac=False,
            out_buf=logits_t_buf,
        )
        if need_grad and w_dot_q is not None and qw_acc is not None and qrw_acc is not None:
            if hs.is_cuda and triton_pass2_fn is not None:
                qj, qjr, d_c, wdq_c = triton_pass2_fn(
                    ls_c,
                    lt_c,
                    lse_s,
                    lse_t,
                    jac_s,
                    a,
                    base_jac,
                    eps,
                    out_dtype=triton_out_dt,
                )
                d_tok = d_tok + d_c
                w_dot_q = w_dot_q + wdq_c
                qw_acc = qw_acc + _tc_matmul_fp32(
                    qj,
                    wc,
                    b_transposed=False,
                    a_f16_pre=qj if qj.dtype == torch.float16 else None,
                    a_scale=1.0,
                    ext_mod=ext_mod,
                )
                qrw_acc = qrw_acc + _tc_matmul_fp32(
                    qjr,
                    wc,
                    b_transposed=False,
                    a_f16_pre=qjr if qjr.dtype == torch.float16 else None,
                    a_scale=1.0,
                    ext_mod=ext_mod,
                )
            else:
                log_q = ls_c - lse_s.unsqueeze(-1)
                log_p = lt_c - lse_t.unsqueeze(-1)
                q = torch.exp(log_q)
                p = torch.exp(log_p)
                qj = q * jac_s if jac_s is not None else q * base_jac
                if a > 0.0:
                    mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                    d_tok = d_tok + (p * (log_p - torch.log(mix))).sum(dim=-1)
                    r = (1.0 - a) * (p / mix)
                    w_dot_q = w_dot_q + (r * q).sum(dim=-1)
                    qjr = qj * r
                else:
                    d_tok = d_tok + (p * (log_p - log_q)).sum(dim=-1)
                    w_dot_q = w_dot_q + p.sum(dim=-1)
                    qjr = p * jac_s if jac_s is not None else p * base_jac
                qw_acc = qw_acc + _tc_matmul_fp32(qj, wc, b_transposed=False, ext_mod=ext_mod)
                qrw_acc = qrw_acc + _tc_matmul_fp32(qjr, wc, b_transposed=False, ext_mod=ext_mod)
        else:
            log_q = ls_c - lse_s.unsqueeze(-1)
            log_p = lt_c - lse_t.unsqueeze(-1)
            p = torch.exp(log_p)
            if a > 0.0:
                q = torch.exp(log_q)
                mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                d_tok = d_tok + (p * (log_p - torch.log(mix))).sum(dim=-1)
            else:
                d_tok = d_tok + (p * (log_p - log_q)).sum(dim=-1)

    d_tok_pos = d_tok.clamp(min=0.0)
    if return_per_token:
        return d_tok_pos, None

    if token_weights is not None:
        wt = token_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        off_denom = float(wt.sum().item())
        w_tok = wt * c_tok
    else:
        off_denom = float(max(1, n_tok))
        w_tok = c_tok

    if off_denom > 1e-12 and eff_off_scale != 0.0:
        if h_delta > 0.0:
            loss_tok = (
                (eff_off_scale / off_denom) * w_tok * h_delta * torch.log1p(d_tok_pos / h_delta)
            )
            tok_mult = (eff_off_scale / off_denom) * (w_tok / (1.0 + d_tok_pos / h_delta))
        else:
            loss_tok = (eff_off_scale / off_denom) * w_tok * d_tok_pos
            tok_mult = (eff_off_scale / off_denom) * w_tok
    else:
        loss_tok = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
        tok_mult = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)

    if onq_weights is not None:
        onq_w = onq_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        loss_tok = loss_tok + onq_w * d_tok_pos
        tok_mult = tok_mult + onq_w

    total_loss = loss_tok.sum()
    if not need_grad or w_dot_q is None or qw_acc is None or qrw_acc is None:
        return total_loss, None
    grad_h = tok_mult.unsqueeze(-1) * (w_dot_q.unsqueeze(-1) * qw_acc - qrw_acc)
    return total_loss, grad_h


class _WeightedChunkedSkewedFKLFn(torch.autograd.Function):
    """Exact 2-pass vocab-chunked skewed forward KL with per-token weighting and optional fused OnQ."""

    @staticmethod
    def forward(
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        token_weights: torch.Tensor | None,
        alpha: float = 0.1,
        temperature: float = 1.0,
        chunk_size: int = 2048,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
        huber_delta: float = 0.0,
        conf_gamma: float = 0.0,
        onq_frac: float = 0.0,
        onq_weights: torch.Tensor | None = None,
        triton_pass2_fn: Any = None,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        d_model = int(orig_shape[-1])
        n_tok = int(h_student.numel() // max(1, d_model))
        wt = (
            align_token_weights_for_batch(token_weights, n_tok, h_student.device)
            if token_weights is not None
            else None
        )
        eff_onq_frac = max(0.0, min(1.0, float(onq_frac)))
        eff_onq_w: torch.Tensor | None = onq_weights
        if eff_onq_w is None and eff_onq_frac > 0.0:
            eff_onq_w = build_onq_weights(n_tok, eff_onq_frac, h_student.device)
        off_scale = (1.0 - eff_onq_frac) if eff_onq_frac > 0.0 else 1.0

        loss, grad_h = run_unified_chunked_skewed_fkl(
            h_student,
            h_teacher,
            lm_head_weight,
            token_weights=wt,
            alpha=alpha,
            temperature=temperature,
            chunk_size=chunk_size,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            off_scale=off_scale,
            onq_weights=eff_onq_w,
            need_grad=True,
            triton_pass2_fn=triton_pass2_fn,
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
            None,
            None,
            None,
            None,
        )


def weighted_chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor | None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    onq_frac: float = 0.0,
    onq_weights: torch.Tensor | None = None,
    triton_pass2_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked skewed FKL weighted by per-token weights with optional fused OnQ."""
    return _WeightedChunkedSkewedFKLFn.apply(
        h_student,
        h_teacher,
        lm_head_weight,
        token_weights,
        alpha,
        temperature,
        chunk_size,
        output_multiplier,
        final_logit_softcapping,
        huber_delta,
        conf_gamma,
        onq_frac,
        onq_weights,
        triton_pass2_fn,
    )
