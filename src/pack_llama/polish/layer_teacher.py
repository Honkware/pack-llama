"""Layer-major teacher pre-head collection, cgroup RAM detection, and atomic polish checkpoints."""

from __future__ import annotations

import inspect
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .loss_stream import _can_use_hgemm
from .surgery_hf import _find_decoder_layers

_CGROUP_UNLIMITED_SENTINEL = 1 << 58


def _read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= 0 else None


def _read_meminfo_avail_bytes(meminfo_path: Path) -> int | None:
    try:
        text = meminfo_path.read_text(encoding="utf-8")
    except OSError:
        return None
    vals: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            try:
                vals[parts[0][:-1]] = int(parts[1]) * 1024
            except ValueError:
                continue
    if "MemAvailable" in vals:
        return vals["MemAvailable"]
    if "MemFree" in vals:
        return vals["MemFree"] + vals.get("Buffers", 0) + vals.get("Cached", 0)
    return None


def detect_container_ram_bytes(
    *,
    cgroup_v2_dir: Path | str = "/sys/fs/cgroup",
    cgroup_v1_dir: Path | str = "/sys/fs/cgroup/memory",
    meminfo_path: Path | str | None = None,
) -> int:
    """Return usable host/container RAM bytes, honoring cgroup v2, cgroup v1, then /proc/meminfo."""
    host_avail: int | None = None
    if meminfo_path is not None:
        host_avail = _read_meminfo_avail_bytes(Path(meminfo_path))
    else:
        try:
            from ..yaqa.dma import _detect_available_ram_bytes

            host_avail = int(_detect_available_ram_bytes())
        except Exception:
            host_avail = _read_meminfo_avail_bytes(Path("/proc/meminfo"))

    # 1. cgroup v2: memory.max and memory.current
    v2_dir = Path(cgroup_v2_dir)
    v2_max = _read_int_file(v2_dir / "memory.max")
    if v2_max is not None and 0 < v2_max < _CGROUP_UNLIMITED_SENTINEL:
        v2_cur = _read_int_file(v2_dir / "memory.current") or 0
        cg_avail = max(0, v2_max - v2_cur)
        return min(cg_avail, host_avail) if (host_avail is not None and host_avail > 0) else cg_avail

    # 2. cgroup v1 fallback: memory.limit_in_bytes and memory.usage_in_bytes
    v1_dir = Path(cgroup_v1_dir)
    v1_lim = _read_int_file(v1_dir / "memory.limit_in_bytes")
    if v1_lim is not None and 0 < v1_lim < _CGROUP_UNLIMITED_SENTINEL:
        v1_use = _read_int_file(v1_dir / "memory.usage_in_bytes") or 0
        cg_avail = max(0, v1_lim - v1_use)
        return min(cg_avail, host_avail) if (host_avail is not None and host_avail > 0) else cg_avail

    # 3. Host /proc/meminfo fallback
    if host_avail is not None and host_avail > 0:
        return host_avail
    fallback = _read_meminfo_avail_bytes(Path("/proc/meminfo"))
    if fallback is not None and fallback > 0:
        return fallback
    return 0


def _extract_model_logit_scaling(cfg: Any) -> tuple[float, float]:
    if cfg is None:
        return 1.0, 0.0
    tcfg = getattr(cfg, "text_config", cfg)
    out_mult = getattr(tcfg, "output_multiplier", None)
    if out_mult is None:
        out_mult = getattr(cfg, "output_multiplier", 1.0)
    softcap = getattr(tcfg, "final_logit_softcapping", None)
    if softcap is None:
        softcap = getattr(cfg, "final_logit_softcapping", 0.0)
    return float(1.0 if out_mult is None else out_mult), float(0.0 if softcap is None else softcap)


def _group_chunk_by_seqlen(
    items: Sequence[tuple[int, int, torch.Tensor]],
) -> list[list[tuple[int, int, torch.Tensor]]]:
    """Group rows by identical sequence length for batched layer-major execution."""
    by_len: dict[int, list[tuple[int, int, torch.Tensor]]] = {}
    order: list[int] = []
    for item in items:
        slen = int(item[2].shape[-1])
        if slen not in by_len:
            by_len[slen] = []
            order.append(slen)
        by_len[slen].append(item)
    groups: list[list[tuple[int, int, torch.Tensor]]] = []
    for slen in order:
        bucket = by_len[slen]
        max_mbs = 8 if slen <= 1024 else (4 if slen <= 2048 else 1)
        for off in range(0, len(bucket), max_mbs):
            groups.append(bucket[off : off + max_mbs])
    return groups


def _run_layer_on_hidden(
    layer: torch.nn.Module,
    h: torch.Tensor,
    *,
    pos_ids: torch.Tensor,
    pos_emb: Any,
    sig_params: Any,
) -> torch.Tensor:
    kw: dict[str, Any] = {}
    if "position_embeddings" in sig_params and pos_emb is not None:
        kw["position_embeddings"] = pos_emb
    if "position_ids" in sig_params:
        kw["position_ids"] = pos_ids
    if "use_cache" in sig_params:
        kw["use_cache"] = False
    out = layer(h, **kw)
    return out[0] if isinstance(out, tuple) else out


def _move_non_layer_modules(
    trunk: torch.nn.Module,
    layers: Sequence[torch.nn.Module],
    device: torch.device,
) -> None:
    in_layers = {id(mod) for layer in layers for mod in layer.modules()}
    trunk.requires_grad_(False)
    for mod in trunk.modules():
        if id(mod) not in in_layers:
            mod._apply(lambda t: t.to(device), recurse=False)


def collect_teacher_pre_head_layer_major(
    model: torch.nn.Module,
    batch_groups: Sequence[Sequence[torch.Tensor]],
    device: torch.device | str,
    *,
    chunk_rows: int = 16,
    get_pre_head: Callable[..., torch.Tensor] | None = None,
    offloader_cls: Any = None,
    load_dt: torch.dtype | None = None,
) -> tuple[torch.Tensor, list[list[torch.Tensor]], tuple[float, float]]:
    """Collect pre-head teacher hiddens by sweeping each decoder layer ONCE per super-chunk.

    Moves each decoder block to `device` once per super-chunk of `chunk_rows` rows (replacing
    40x synchronous batch-major PCIe transfers with 1x layer-major sweep) and returns
    `(lm_head_w_fp16_cpu, hiddens_per_group_fp16_cpu, (out_mult, softcap))`.
    """
    dev = torch.device(device)
    model.eval()
    lm_head_dt = (
        torch.float16
        if (_can_use_hgemm(dev) or load_dt is None)
        else load_dt
    )
    model_any: Any = model
    out_emb: Any = (
        model_any.get_output_embeddings()
        if hasattr(model, "get_output_embeddings")
        else getattr(model, "lm_head", None)
    )
    if out_emb is None or not hasattr(out_emb, "weight"):
        raise RuntimeError("Could not locate lm_head output embeddings on teacher model")
    lm_head_w = out_emb.weight.detach().to(dev).to(dtype=lm_head_dt).cpu()
    scaling = _extract_model_logit_scaling(getattr(model, "config", None))

    out_groups: list[list[torch.Tensor]] = [
        [torch.empty(0) for _ in grp] for grp in batch_groups
    ]
    flat_rows: list[tuple[int, int, torch.Tensor]] = [
        (gi, ri, b)
        for gi, grp in enumerate(batch_groups)
        for ri, b in enumerate(grp)
    ]
    if not flat_rows:
        return lm_head_w, out_groups, scaling

    layers = _find_decoder_layers(model)
    base = getattr(model, "model", getattr(model, "transformer", None))
    trunk: Any = model if base is None else getattr(base, "language_model", base)
    embed: Any = (
        trunk.get_input_embeddings()
        if hasattr(trunk, "get_input_embeddings")
        else getattr(trunk, "embed_tokens", getattr(trunk, "wte", None))
    )
    if embed is None and hasattr(model, "get_input_embeddings"):
        embed = model_any.get_input_embeddings()
    final_norm = getattr(trunk, "norm", getattr(trunk, "ln_f", None))
    rotary_emb = getattr(trunk, "rotary_emb", None)

    if layers is None or embed is None:
        if get_pre_head is not None:
            with torch.no_grad():
                for gi, ri, b in flat_rows:
                    out_groups[gi][ri] = get_pre_head(model, b).detach().to(torch.float16).cpu()
            return lm_head_w, out_groups, scaling
        raise RuntimeError("could not locate decoder layers for the layer_offload teacher")

    _move_non_layer_modules(trunk, layers, dev)
    offloader = (
        offloader_cls(layers, dev, min_offload_bytes=0, pin_memory=False)
        if offloader_cls is not None
        else None
    )

    def _activate(idx: int) -> None:
        if offloader is not None:
            offloader.activate(idx)
        else:
            layers[idx].to(dev)

    def _evict(idx: int) -> None:
        if dev.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(dev).synchronize()
        if offloader is not None:
            offloader.evict(idx)
        else:
            layers[idx].to("cpu")

    step_rows = max(1, int(chunk_rows))
    layer_sigs = [inspect.signature(layer.forward).parameters for layer in layers]

    try:
        with torch.no_grad():
            for c0 in range(0, len(flat_rows), step_rows):
                chunk = flat_rows[c0 : c0 + step_rows]
                packed_batches = _group_chunk_by_seqlen(chunk)

                # Embed each micro-batch in the super-chunk once on dev; store hidden states on CPU.
                h_bufs: list[torch.Tensor] = []
                pos_ids_bufs: list[torch.Tensor] = []
                pos_emb_bufs: list[Any] = []
                for grp_items in packed_batches:
                    ids_list = [
                        (b if b.ndim == 2 else b.unsqueeze(0)) for _, _, b in grp_items
                    ]
                    ids = torch.cat(ids_list, dim=0).to(dev)
                    h0 = embed(ids)
                    seq_len = int(ids.shape[1])
                    pos_ids = (
                        torch.arange(seq_len, device=dev, dtype=torch.long)
                        .unsqueeze(0)
                        .expand(ids.shape[0], -1)
                    )
                    pos_emb = rotary_emb(h0, pos_ids) if rotary_emb is not None else None
                    h_bufs.append(h0.cpu() if dev.type == "cuda" else h0)
                    pos_ids_bufs.append(pos_ids.cpu() if dev.type == "cuda" else pos_ids)
                    if pos_emb is not None and dev.type == "cuda":
                        if isinstance(pos_emb, tuple):
                            pos_emb_bufs.append(tuple(t.cpu() for t in pos_emb))
                        else:
                            pos_emb_bufs.append(pos_emb.cpu())
                    else:
                        pos_emb_bufs.append(pos_emb)

                # Single layer-major sweep: move each decoder layer to dev ONCE for the entire chunk.
                for li, layer in enumerate(layers):
                    _activate(li)
                    try:
                        sig_p = layer_sigs[li]
                        for bi in range(len(packed_batches)):
                            h_in = h_bufs[bi].to(dev) if h_bufs[bi].device != dev else h_bufs[bi]
                            p_ids = (
                                pos_ids_bufs[bi].to(dev)
                                if pos_ids_bufs[bi].device != dev
                                else pos_ids_bufs[bi]
                            )
                            p_emb = pos_emb_bufs[bi]
                            if p_emb is not None and dev.type == "cuda":
                                if isinstance(p_emb, tuple):
                                    p_emb = tuple(t.to(dev) for t in p_emb)
                                elif isinstance(p_emb, torch.Tensor):
                                    p_emb = p_emb.to(dev)
                            h_out = _run_layer_on_hidden(
                                layer,
                                h_in,
                                pos_ids=p_ids,
                                pos_emb=p_emb,
                                sig_params=sig_p,
                            )
                            h_bufs[bi] = h_out.cpu() if dev.type == "cuda" else h_out
                    finally:
                        _evict(li)

                # Final norm on dev -> FP16 CPU per row.
                for bi, grp_items in enumerate(packed_batches):
                    h_last = h_bufs[bi].to(dev) if h_bufs[bi].device != dev else h_bufs[bi]
                    if final_norm is not None:
                        h_last = final_norm(h_last)
                    h_fp16 = h_last.detach().to(torch.float16).cpu()
                    for row_pos, (gi, ri, _) in enumerate(grp_items):
                        out_groups[gi][ri] = h_fp16[row_pos : row_pos + 1].contiguous()
    finally:
        if offloader is not None:
            offloader.evict_all()
        else:
            for layer in layers:
                layer.to("cpu")

    return lm_head_w, out_groups, scaling


def save_polish_checkpoint(path: Path | str, state: dict[str, Any]) -> Path:
    """Atomically save polish step checkpoint (temp file + os.replace)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".polish_ckpt_", suffix=".pt", dir=str(dst.parent))
    os.close(fd)
    try:
        torch.save(state, tmp_name)
        os.replace(tmp_name, str(dst))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst


def load_polish_checkpoint(path: Path | str | None) -> dict[str, Any] | None:
    """Load an atomic polish checkpoint if present, else return None."""
    if path is None:
        return None
    src = Path(path)
    if not src.is_file():
        return None
    obj = torch.load(str(src), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError(f"Invalid polish checkpoint format in {src}: expected dict")
    return obj


def emit_polish_telemetry(
    telemetry_cb: Callable[[dict[str, Any]], None] | None,
    event: str,
    payload: dict[str, Any],
) -> None:
    """Emit a structured telemetry event via `telemetry_cb` if provided."""
    if telemetry_cb is None:
        return
    try:
        telemetry_cb({"event": event, **payload})
    except Exception as exc:
        print(f"[pack-llama] warn: telemetry_cb failed on {event}: {exc}", file=sys.stderr)


def build_polish_checkpoint_state(
    *,
    trainable: Sequence[tuple[Any, ...]],
    opt: torch.optim.Optimizer,
    sched: Any,
    step: int,
    batch_cursor: int,
    best_val_kld: dict[str, float],
    best_state: dict[str, torch.Tensor],
    best_step: int,
    oom_ladder: Sequence[str],
    losses: Sequence[float],
    val_history: Sequence[dict[str, Any]],
    ema_grads: dict[str, torch.Tensor] | None = None,
    ema_grad_sq: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Serialize trainable params, optimizer/scheduler states, step, cursor, best KLD, and OOM ladder."""
    return {
        "version": 1,
        "step": int(step),
        "batch_cursor": int(batch_cursor),
        "best_val_kld": dict(best_val_kld),
        "best_step": int(best_step),
        "oom_ladder": list(oom_ladder),
        "losses": [float(x) for x in losses],
        "val_history": list(val_history),
        "params": {str(entry[0]): entry[1].detach().cpu().clone() for entry in trainable},
        "best_state": {k: v.detach().cpu().clone() for k, v in best_state.items()},
        "ema_grads": {k: v.detach().cpu().clone() for k, v in (ema_grads or {}).items()},
        "ema_grad_sq": {k: v.detach().cpu().clone() for k, v in (ema_grad_sq or {}).items()},
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if hasattr(sched, "state_dict") else None,
    }


def restore_polish_checkpoint_state(
    ckpt: dict[str, Any],
    *,
    trainable: Sequence[tuple[Any, ...]],
    opt: torch.optim.Optimizer,
    sched: Any,
    best_kld: dict[str, float],
    best_state: dict[str, torch.Tensor],
    oom_ladder: list[str],
    losses: list[float],
    val_history: list[dict[str, Any]],
    ema_grads: dict[str, torch.Tensor],
    ema_grad_sq: dict[str, torch.Tensor] | None = None,
) -> tuple[int, int, int]:
    """Restore trainable params, optimizer, scheduler, and loop state; return `(start_step, cursor, best_step)`."""
    saved_params = ckpt.get("params", {})
    with torch.no_grad():
        for entry in trainable:
            key, p = str(entry[0]), entry[1]
            if key in saved_params:
                p.copy_(saved_params[key].to(device=p.device, dtype=p.dtype))

    if ckpt.get("optimizer") is not None:
        opt.load_state_dict(ckpt["optimizer"])
    if ckpt.get("scheduler") is not None and hasattr(sched, "load_state_dict"):
        sched.load_state_dict(ckpt["scheduler"])

    saved_best = ckpt.get("best_val_kld")
    if isinstance(saved_best, dict):
        best_kld.clear()
        best_kld.update({str(k): float(v) for k, v in saved_best.items()})
    saved_best_state = ckpt.get("best_state", {})
    if isinstance(saved_best_state, dict):
        for entry in trainable:
            key, p = str(entry[0]), entry[1]
            if key in saved_best_state:
                best_state[key] = saved_best_state[key].to(device=p.device, dtype=p.dtype).clone()

    oom_ladder[:] = [str(x) for x in ckpt.get("oom_ladder", ())]
    losses[:] = [float(x) for x in ckpt.get("losses", ())]
    saved_vh = ckpt.get("val_history")
    if isinstance(saved_vh, list) and saved_vh:
        val_history[:] = list(saved_vh)

    saved_ema = ckpt.get("ema_grads", {})
    if isinstance(saved_ema, dict):
        for entry in trainable:
            key, p = str(entry[0]), entry[1]
            if key in saved_ema:
                ema_grads[key] = saved_ema[key].to(device=p.device, dtype=torch.float32).clone()
    if ema_grad_sq is not None:
        saved_sq = ckpt.get("ema_grad_sq", {})
        if isinstance(saved_sq, dict):
            for entry in trainable:
                key, p = str(entry[0]), entry[1]
                if key in saved_sq:
                    ema_grad_sq[key] = saved_sq[key].to(device=p.device, dtype=torch.float32).clone()

    return (
        int(ckpt.get("step", 0)),
        int(ckpt.get("batch_cursor", 0)),
        int(ckpt.get("best_step", 0)),
    )


__all__ = [
    "build_polish_checkpoint_state",
    "collect_teacher_pre_head_layer_major",
    "detect_container_ram_bytes",
    "emit_polish_telemetry",
    "load_polish_checkpoint",
    "restore_polish_checkpoint_state",
    "save_polish_checkpoint",
]
