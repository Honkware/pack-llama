"""Stage 4.5 / EPTP: Selective E2E-Proximal Trellis Re-Packing (100% stock exllamav3 mul1 compatible).

Tier 4 module: imports only `hessian`, `polish` (for StreamedBlockOffloader), and stdlib/torch.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .eptp_step import (
    compute_eptp_target_weight,
    run_selective_eptp_repack,
    run_tile_cd_post_repack,
)


def select_top_kl_tensors(
    tensor_kl: dict[str, float],
    *,
    max_tensors: int = 48,
    min_kl_share: float = 0.75,
) -> list[str]:
    """Select the highest-KL tensors covering at least `min_kl_share` of total KL, capped at `max_tensors`.

    A share of 1.0 or more disables the share stop, leaving `max_tensors` as the only limit.
    """
    if not tensor_kl or max_tensors <= 0:
        return []
    ranked = sorted(
        ((name, max(0.0, float(kl))) for name, kl in tensor_kl.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    total = sum(v for _, v in ranked)
    if total <= 0.0:
        return []

    selected: list[str] = []
    cum = 0.0
    share = float(min_kl_share)
    target = max(0.0, share) * total if share < 1.0 else math.inf
    for name, kl in ranked:
        if kl <= 0.0:
            break
        selected.append(name)
        cum += kl
        if len(selected) >= int(max_tensors) or cum >= target:
            break
    return selected


def _atomic_update_shard(
    shard_path: Any, updates: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Atomically replace selected tensors in a safetensors shard, returning backups for rollback."""
    import os
    import tempfile
    from pathlib import Path

    from safetensors import safe_open
    from safetensors.torch import save_file

    path = Path(shard_path)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        for k in f.keys():  # noqa: SIM118
            tensors[k] = f.get_tensor(k)
    backup = {k: tensors[k].clone() for k in updates if k in tensors}
    for k, v in updates.items():
        tensors[k] = v.detach().cpu().contiguous()

    fd, tmp_name = tempfile.mkstemp(prefix=".eptp_", suffix=".safetensors", dir=str(path.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=metadata if metadata else None)
        os.replace(tmp_name, str(path))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return backup


def _load_hout_for_key(hessians_dir: Any, key: str) -> torch.Tensor | None:
    """Load optional 2D `hout` (preferred, packed upper-tri or square) or 1D `hout_diag` fallback."""
    if hessians_dir is None:
        return None
    hpath = Path(hessians_dir) / f"{key}.safetensors"
    if not hpath.is_file():
        return None
    try:
        from safetensors import safe_open

        with safe_open(str(hpath), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if "hout" in keys:
                raw = f.get_tensor("hout").float()
                if raw.ndim == 2 and raw.shape[0] == raw.shape[1]:
                    return (0.5 * (raw + raw.T)).contiguous()
                if raw.ndim == 1:
                    from ..ldlq.hessian import unpack_upper_tri

                    n = int(round((math.sqrt(1.0 + 8.0 * raw.numel()) - 1.0) / 2.0))
                    if n * (n + 1) // 2 == raw.numel():
                        return unpack_upper_tri(raw, n)
            if "hout_diag" in keys:
                return f.get_tensor("hout_diag").float()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[eptp] Failed to load hout for {key} from {hpath}: {exc}", file=sys.stderr)
        return None
    return None


def _load_hin_for_key(
    hessians_dir: Any, key: str, expected_dim: int | None = None
) -> torch.Tensor | None:
    """Load optional full 2D `hin` (packed upper-tri or square) for a tensor key."""
    if hessians_dir is None:
        return None
    hpath = Path(hessians_dir) / f"{key}.safetensors"
    if not hpath.is_file():
        return None
    try:
        from safetensors import safe_open

        with safe_open(str(hpath), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if "hin" not in keys:
                return None
            raw = f.get_tensor("hin").float()
        if raw.ndim == 2 and raw.shape[0] == raw.shape[1]:
            mat = 0.5 * (raw + raw.T)
        elif raw.ndim == 1:
            from ..ldlq.hessian import unpack_upper_tri

            n = int(round((math.sqrt(1.0 + 8.0 * raw.numel()) - 1.0) / 2.0))
            if n * (n + 1) // 2 != raw.numel():
                return None
            mat = unpack_upper_tri(raw, n)
        else:
            return None
        if expected_dim is not None and int(mat.shape[0]) != int(expected_dim):
            return None
        return mat.contiguous()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[eptp] Failed to load hin for {key} from {hpath}: {exc}", file=sys.stderr)
        return None


def _resolve_hin_for_repack(
    key: str,
    d_in: int,
    *,
    h_in_acc: dict[str, torch.Tensor] | None = None,
    h_in_obs: dict[str, int] | None = None,
    x_sq_acc: dict[str, torch.Tensor] | None = None,
    x_obs: dict[str, int] | None = None,
    hessians_dir: Any = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Resolve full 2D `H_in` when available, falling back to `torch.diag(h_in_d)` only if absent."""
    disk_hin = _load_hin_for_key(hessians_dir, key, expected_dim=d_in)
    if disk_hin is not None:
        return disk_hin.to(device=device, dtype=torch.float32) if device is not None else disk_hin

    if h_in_acc is not None and key in h_in_acc:
        h_raw = h_in_acc[key]
        if h_raw.ndim == 2 and h_raw.shape == (d_in, d_in):
            denom = float(max(1, (h_in_obs or {}).get(key, 1)))
            h_2d = (h_raw / denom).float()
            h_2d = 0.5 * (h_2d + h_2d.T)
            return h_2d.to(device=device, dtype=torch.float32) if device is not None else h_2d

    if x_sq_acc is not None and key in x_sq_acc:
        h_in_d = (x_sq_acc[key] / float(max(1, (x_obs or {}).get(key, 1)))).clamp(min=1e-12)
    else:
        h_in_d = torch.ones((d_in,), dtype=torch.float32)
    h_mat = torch.diag(h_in_d.float())
    return h_mat.to(device=device, dtype=torch.float32) if device is not None else h_mat


def _estimate_safetensors_bytes(model_dir: Any) -> int:
    """Estimate model weight footprint in bytes from safetensors shards on disk."""
    root = Path(model_dir)
    if not root.is_dir():
        return 0
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = data.get("weight_map", {})
            if isinstance(wmap, dict) and wmap:
                shards = sorted({str(v) for v in wmap.values()})
                return sum((root / s).stat().st_size for s in shards if (root / s).is_file())
        except (OSError, ValueError, TypeError) as exc:
            print(f"[eptp] Failed to read {idx_path}: {exc}", file=sys.stderr)
    return sum(p.stat().st_size for p in root.glob("*.safetensors") if p.is_file())


def should_stream_hf_model(
    ref_dir: Any,
    device: torch.device,
    *,
    headroom_gb: float = 6.0,
) -> bool:
    """Return True when single-GPU resident HF loading would exceed usable free VRAM."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    weight_bytes = _estimate_safetensors_bytes(ref_dir)
    if weight_bytes <= 0:
        return False
    dev_idx = device.index if device.index is not None else 0
    free_bytes, _total_bytes = torch.cuda.mem_get_info(dev_idx)
    usable_bytes = max(0, int(free_bytes) - int(float(headroom_gb) * (1024**3)))
    return weight_bytes > usable_bytes


def load_teacher_pre_head_cache(
    cache_path: Any,
) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
    """Load pre-cached `(teacher_train_h, teacher_val_h)` hidden states from a `.pt` file."""
    if cache_path is None:
        return None
    p = Path(cache_path)
    if not p.is_file():
        return None
    obj = torch.load(str(p), map_location="cpu", weights_only=True)
    if isinstance(obj, dict):
        tr = obj.get("train", obj.get("teacher_train_h"))
        va = obj.get("val", obj.get("teacher_val_h"))
    elif isinstance(obj, tuple) and len(obj) == 2:
        tr, va = obj
    else:
        raise ValueError(
            f"Unsupported teacher pre-head cache structure in {p}: {type(obj).__name__}"
        )
    if not isinstance(tr, list) or not isinstance(va, list):
        raise ValueError(f"Teacher pre-head cache in {p} must contain train/val tensor lists")
    return (
        [t.detach().to(torch.float16).cpu() for t in tr],
        [t.detach().to(torch.float16).cpu() for t in va],
    )


def save_teacher_pre_head_cache(
    cache_path: Any,
    teacher_train_h: list[torch.Tensor],
    teacher_val_h: list[torch.Tensor],
) -> Path:
    """Atomically save `(teacher_train_h, teacher_val_h)` CPU FP16 hidden states to a `.pt` file."""
    dst = Path(cache_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".teacher_pre_head_", suffix=".pt", dir=str(dst.parent))
    os.close(fd)
    try:
        payload = {
            "train": [t.detach().to(torch.float16).cpu().contiguous() for t in teacher_train_h],
            "val": [t.detach().to(torch.float16).cpu().contiguous() for t in teacher_val_h],
        }
        torch.save(payload, tmp_name)
        os.replace(tmp_name, str(dst))
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst


def _forward_hf_layers_streamed(
    model: torch.nn.Module,
    batch: torch.Tensor,
    *,
    device: torch.device,
    offloader: Any,
) -> torch.Tensor:
    """Run an HF causal LM forward layer-by-layer with `StreamedBlockOffloader`."""
    from ..polish import TemporaryDeviceContext

    ids = batch if batch.ndim == 2 else batch.unsqueeze(0)
    base = getattr(model, "model", getattr(model, "transformer", None))
    if base is not None:
        base = getattr(base, "language_model", base)
    if base is None:
        return model(
            input_ids=ids.to(device), output_hidden_states=True, use_cache=False
        ).hidden_states[-1]
    layers = getattr(base, "layers", getattr(base, "h", None))
    embed = getattr(base, "embed_tokens", getattr(base, "wte", None))
    norm = getattr(base, "norm", getattr(base, "ln_f", None))
    if layers is None or embed is None:
        return base(input_ids=ids.to(device), use_cache=False).last_hidden_state

    with TemporaryDeviceContext(embed, device):
        h = embed(ids.to(device))

    seq_len = int(h.shape[1])
    position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    rotary = getattr(base, "rotary_emb", None)
    pos_emb: Any = None
    if rotary is not None:
        with TemporaryDeviceContext(rotary, device):
            pos_emb = rotary(h, position_ids)

    n_layers = len(layers)
    try:
        if n_layers > 0:
            offloader.prefetch(0)
        for idx, layer in enumerate(layers):
            if idx + 1 < n_layers:
                offloader.prefetch(idx + 1)
            offloader.activate(idx)
            sig_params = inspect.signature(layer.forward).parameters
            call_kw: dict[str, Any] = {}
            if "use_cache" in sig_params:
                call_kw["use_cache"] = False
            if "position_ids" in sig_params:
                call_kw["position_ids"] = position_ids
            if pos_emb is not None and "position_embeddings" in sig_params:
                call_kw["position_embeddings"] = pos_emb
            out = layer(h, **call_kw)
            h = out[0] if isinstance(out, tuple) else out
            offloader.evict(idx)
    finally:
        offloader.evict_all()

    if norm is not None:
        with TemporaryDeviceContext(norm, device):
            h = norm(h)
    return h


def cache_teacher_pre_head_streamed(
    model: torch.nn.Module,
    batches: list[torch.Tensor],
    *,
    device: torch.device,
    offloader: Any = None,
    min_offload_bytes: int = 65536,
) -> list[torch.Tensor]:
    """Compute teacher pre-head hidden states one transformer block at a time via `StreamedBlockOffloader`."""
    from ..polish import StreamedBlockOffloader

    base = getattr(model, "model", getattr(model, "transformer", None))
    if base is not None:
        base = getattr(base, "language_model", base)
    layers = getattr(base, "layers", getattr(base, "h", None)) if base is not None else None
    if layers is None:
        with torch.no_grad():
            return [
                model(
                    input_ids=(b if b.ndim == 2 else b.unsqueeze(0)).to(device),
                    output_hidden_states=True,
                    use_cache=False,
                )
                .hidden_states[-1]
                .detach()
                .to(torch.float16)
                .cpu()
                for b in batches
            ]

    eff_offloader = offloader or StreamedBlockOffloader(
        list(layers), device, min_offload_bytes=min_offload_bytes
    )
    out_states: list[torch.Tensor] = []
    with torch.no_grad():
        for b in batches:
            h = _forward_hf_layers_streamed(model, b, device=device, offloader=eff_offloader)
            out_states.append(h.detach().to(torch.float16).cpu())
    return out_states


def _load_hf_model_for_eptp(ref_dir: Any, load_dev_map: dict[str, Any]) -> Any:
    """Load HF CausalLM with VLM (`AutoModelForImageTextToText` / `AutoModelForVision2Seq`) fallback."""
    from transformers import AutoModelForCausalLM

    kw: dict[str, Any] = {
        "torch_dtype": torch.float16,
        "device_map": load_dev_map,
        "trust_remote_code": True,
    }
    try:
        return AutoModelForCausalLM.from_pretrained(str(ref_dir), **kw)
    except ValueError:
        import transformers as _tf

        last_exc: Exception | None = None
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            cls_obj = getattr(_tf, cls_name, None)
            if cls_obj is None:
                continue
            try:
                return cls_obj.from_pretrained(str(ref_dir), **kw)
            except ValueError as exc:
                last_exc = exc
        raise (last_exc or ValueError(f"Could not load model from {ref_dir}")) from last_exc


def _load_dense_tensors(
    model: torch.nn.Module,
    linears: dict[str, torch.nn.Linear],
    load_key: Callable[[str], torch.Tensor | None],
) -> int:
    """Copy the checkpoint's unquantized tensors (norms, biases, embeddings) into the student.

    `linears` already hold their decoded EXL3 weights. Returns the number of tensors loaded.
    """
    for name, mod in linears.items():
        bias = load_key(f"{name}.bias")
        if bias is not None and mod.bias is None:
            mod.bias = torch.nn.Parameter(
                bias.to(device=mod.weight.device, dtype=mod.weight.dtype), requires_grad=False
            )
    decoded = {f"{name}.weight" for name in linears}
    loaded = 0
    for name, param in model.named_parameters():
        value = load_key(name) if name not in decoded else None
        if value is None:
            continue
        if value.shape != param.shape:
            raise ValueError(
                f"{name}: checkpoint shape {tuple(value.shape)} != model {tuple(param.shape)}"
            )
        param.data.copy_(value)
        loaded += 1
    return loaded


def run_exl3_eptp_job(
    out_dir: Any,
    ref_dir: Any,
    *,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    general_val_batches: list[torch.Tensor] | None = None,
    hessians_dir: Any = None,
    max_tensors: int = 48,
    min_kl_share: float = 0.75,
    eta: float = 1.0,
    clip_ratio: float = 0.75,
    trust_ratio: float | None = None,
    backtrack_scales: Sequence[float] = (1.0, 0.5, 0.25),
    patience: int = 8,
    general_val_guard: bool = True,
    max_general_regress: float = 0.002,
    use_tile_cd: bool = False,
    chunk_size: int = 4096,
    teacher_pre_head_cache: Any = None,
    stream_layers: bool | None = None,
    headroom_gb: float = 6.0,
    max_full_hin_dim: int = 8192,
    include_lm_head: bool = True,
    zero_step: bool = False,
) -> dict[str, Any]:
    """Run selective Stage-5.5 post-polish EPTP re-packing with adaptive backtracking and dual-domain guard."""
    import gc

    from safetensors import safe_open

    from ..polish import (
        StreamedBlockOffloader,
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        chunked_skewed_fkl,
        eval_student_head_kl_per_token,
        load_shard_map,
        student_head_tiled_skewed_fkl_backward,
    )

    if not train_batches or not val_batches:
        return {
            "applied": False,
            "accepted_keys": [],
            "rejected_keys": [],
            "reason": "empty_batches",
        }

    eff_clip_ratio = float(clip_ratio if trust_ratio is None else trust_ratio)
    from exllamav3.modules.quant.exl3_lib import quantize as exl3_q

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    root = Path(out_dir)
    shard_map = load_shard_map(root)
    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_cache:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_cache[rel].get(key)

    use_stream = (
        should_stream_hf_model(ref_dir, dev, headroom_gb=headroom_gb)
        if stream_layers is None
        else bool(stream_layers)
    )
    load_dev_map: dict[str, Any] = {"": "cpu"} if use_stream else {"": dev}
    model = _load_hf_model_for_eptp(ref_dir, load_dev_map)
    model.eval()
    eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
    lm_head_w = model.get_output_embeddings().weight.detach().to(torch.float16).to(dev).clone()

    base_mod = getattr(model, "model", getattr(model, "transformer", None))
    if base_mod is not None:
        base_mod = getattr(base_mod, "language_model", base_mod)
    hf_layers = (
        getattr(base_mod, "layers", getattr(base_mod, "h", None)) if base_mod is not None else None
    )
    stream_offloader: StreamedBlockOffloader | None = None
    if use_stream and hf_layers is not None:
        stream_offloader = StreamedBlockOffloader(list(hf_layers), dev)

    def _get_pre_head(batch: torch.Tensor) -> torch.Tensor:
        if stream_offloader is not None:
            return _forward_hf_layers_streamed(model, batch, device=dev, offloader=stream_offloader)
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        if base_mod is not None:
            out = base_mod(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

    cached_teacher = load_teacher_pre_head_cache(teacher_pre_head_cache)
    if cached_teacher is not None:
        teacher_train_h, teacher_val_h = cached_teacher
    else:
        if stream_offloader is not None:
            teacher_train_h = cache_teacher_pre_head_streamed(
                model, train_batches, device=dev, offloader=stream_offloader
            )
            teacher_val_h = cache_teacher_pre_head_streamed(
                model, val_batches, device=dev, offloader=stream_offloader
            )
        else:
            with torch.no_grad():
                teacher_train_h = [
                    _get_pre_head(b).detach().to(torch.float16).cpu() for b in train_batches
                ]
                teacher_val_h = [
                    _get_pre_head(b).detach().to(torch.float16).cpu() for b in val_batches
                ]
        if teacher_pre_head_cache is not None:
            save_teacher_pre_head_cache(teacher_pre_head_cache, teacher_train_h, teacher_val_h)

    gv_batches = list(general_val_batches or ())
    teacher_general_val_h: list[torch.Tensor] | None = None
    if gv_batches and general_val_guard:
        if stream_offloader is not None:
            teacher_general_val_h = cache_teacher_pre_head_streamed(
                model, gv_batches, device=dev, offloader=stream_offloader
            )
        else:
            with torch.no_grad():
                teacher_general_val_h = [
                    _get_pre_head(b).detach().to(torch.float16).cpu() for b in gv_batches
                ]

    # Swap quantized EXL3 weights into the reference model, saving BF16/FP16 originals on CPU.
    orig_w_cpu: dict[str, torch.Tensor] = {}
    q_meta: dict[str, tuple[float, bool, bool]] = {}
    linears: dict[str, torch.nn.Linear] = {}
    lm_head_key: str | None = None
    lm_head_untied = False
    embed_w = model.get_input_embeddings().weight
    for name, mod in model.named_modules():
        is_lm_head = name == "lm_head" or name.endswith(".lm_head")
        if not name or "embed_tokens" in name or (is_lm_head and not include_lm_head):
            continue
        if not isinstance(mod, torch.nn.Linear) or f"{name}.trellis" not in shard_map:
            continue
        trellis = _load_key(f"{name}.trellis")
        suh = _load_key(f"{name}.suh")
        svh = _load_key(f"{name}.svh")
        if trellis is None or suh is None or svh is None:
            continue
        k_bits = float(trellis.shape[2]) / 16.0
        mcg = _load_key(f"{name}.mcg") is not None
        mul1 = (_load_key(f"{name}.mul1") is not None) or (not mcg)
        orig_w_cpu[name] = mod.weight.detach().to(torch.float16).cpu().clone()
        q_meta[name] = (k_bits, mcg, mul1)
        linears[name] = mod
        if is_lm_head:
            lm_head_key = name
            if mod.weight.data_ptr() == embed_w.data_ptr():
                # The export stores the head and the embedding separately, so only the head is swapped.
                mod.weight = torch.nn.Parameter(mod.weight.detach().clone())
                lm_head_untied = True
        with torch.no_grad():
            w_unit = _reconstruct_exl3_unit_weight(
                trellis.to(dev),
                suh.to(dev),
                k_bits=k_bits,
                mcg=mcg,
                mul1=mul1,
            )
            w_q = (w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(
                mod.weight.dtype
            )
            mod.weight.data.copy_(w_q.to(mod.weight.device))
    dense_tensors_loaded = _load_dense_tensors(model, linears, _load_key)

    if stream_offloader is not None and hf_layers is not None:
        stream_offloader = StreamedBlockOffloader(list(hf_layers), dev)

    if not linears:
        shard_cache.clear()
        if stream_offloader is not None:
            stream_offloader.evict_all()
        gc.collect()
        return {
            "applied": False,
            "accepted_keys": [],
            "rejected_keys": [],
            "reason": "no_exl3_linears",
        }

    # Capture E2E FKL gradients and input second-moment diagonals H_in_diag across train_batches.
    x_sq_acc: dict[str, torch.Tensor] = {}
    x_obs: dict[str, int] = {}
    grad_acc: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in linears.items():
        mod.weight.requires_grad_(True)

        def _make_in_hook(lname: str):
            def _hook(_m: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor):
                    x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                    sq = (x * x).mean(dim=0).cpu()
                    x_sq_acc[lname] = sq if lname not in x_sq_acc else (x_sq_acc[lname] + sq)
                    x_obs[lname] = x_obs.get(lname, 0) + 1

            return _hook

        hooks.append(mod.register_forward_hook(_make_in_hook(name)))

    try:
        n_train = max(1, len(train_batches))
        for idx, b in enumerate(train_batches):
            model.zero_grad(set_to_none=True)
            h_s = _get_pre_head(b)
            h_t = teacher_train_h[idx].to(dev)
            if lm_head_key is not None:
                _, grad_h = student_head_tiled_skewed_fkl_backward(
                    h_s,
                    h_t,
                    linears[lm_head_key],
                    lm_head_w,
                    loss_scale=1.0,
                    alpha=0.1,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                )
                h_s.backward(grad_h)
            else:
                loss = chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_head_w,
                    alpha=0.1,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                )
                loss.backward()
            for name, mod in linears.items():
                if mod.weight.grad is not None:
                    g = mod.weight.grad.detach().to(torch.float32).cpu() / float(n_train)
                    grad_acc[name] = g if name not in grad_acc else (grad_acc[name] + g)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        for mod in linears.values():
            mod.weight.requires_grad_(False)

    # Estimate per-tensor KL contribution |<grad_e2e, W_hat - W_orig>| and rank.
    tensor_kl: dict[str, float] = {}
    for name, mod in linears.items():
        if name not in grad_acc:
            continue
        w_hat_cpu = mod.weight.detach().to(torch.float32).cpu()
        w_orig_cpu = orig_w_cpu[name].to(torch.float32)
        tensor_kl[name] = float((grad_acc[name] * (w_hat_cpu - w_orig_cpu)).sum().abs().item())

    selected = select_top_kl_tensors(tensor_kl, max_tensors=max_tensors, min_kl_share=min_kl_share)
    if (
        include_lm_head
        and lm_head_key is not None
        and lm_head_key in tensor_kl
        and lm_head_key not in selected
        and max_tensors > 0
    ):
        selected = [lm_head_key, *selected[: max(0, int(max_tensors) - 1)]]

    # Accumulate exact full 2D H_in = (x^T x) / T strictly for selected tensors lacking disk `hin`.
    h_in_acc: dict[str, torch.Tensor] = {}
    h_in_obs: dict[str, int] = {}
    need_full_hin = [
        key
        for key in selected
        if _load_hin_for_key(hessians_dir, key, expected_dim=int(linears[key].in_features)) is None
        and int(linears[key].in_features) <= int(max_full_hin_dim)
    ]
    if need_full_hin:
        hin_hooks: list[Any] = []
        for key in need_full_hin:

            def _make_full_hin_hook(lname: str):
                def _hook(_m: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                    if inputs and isinstance(inputs[0], torch.Tensor):
                        x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                        gram = (x.T @ x).cpu()
                        h_in_acc[lname] = (
                            gram if lname not in h_in_acc else (h_in_acc[lname] + gram)
                        )
                        h_in_obs[lname] = h_in_obs.get(lname, 0) + int(x.shape[0])

                return _hook

            hin_hooks.append(linears[key].register_forward_hook(_make_full_hin_hook(key)))
        try:
            with torch.no_grad():
                for b in train_batches:
                    h_s = _get_pre_head(b)
                    if lm_head_key is not None and lm_head_key in need_full_hin:
                        # Trigger forward hook on lm_head without materializing full logits.
                        x_h = h_s.detach().to(torch.float32).reshape(-1, h_s.shape[-1])
                        gram_h = (x_h.T @ x_h).cpu()
                        h_in_acc[lm_head_key] = (
                            gram_h
                            if lm_head_key not in h_in_acc
                            else (h_in_acc[lm_head_key] + gram_h)
                        )
                        h_in_obs[lm_head_key] = h_in_obs.get(lm_head_key, 0) + int(x_h.shape[0])
        finally:
            for h in hin_hooks:
                h.remove()

    def _eval_batches_kld(
        batches: Sequence[torch.Tensor],
        teacher_h_list: Sequence[torch.Tensor],
    ) -> float:
        from ..core.pool import reference_precision

        vals: list[float] = []
        with torch.no_grad(), reference_precision():
            for idx, b in enumerate(batches):
                h_s = _get_pre_head(b)
                h_t = teacher_h_list[idx].to(dev)
                if lm_head_key is not None:
                    tok_kl = eval_student_head_kl_per_token(
                        h_s,
                        h_t,
                        linears[lm_head_key],
                        lm_head_w,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    )
                else:
                    tok_kl = _chunked_kl_per_token(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    )
                vals.append(float(tok_kl.mean().item()))
        return float(sum(vals) / max(1, len(vals)))

    def _eval_val_kld() -> float:
        return _eval_batches_kld(val_batches, teacher_val_h)

    eval_general_fn = (
        (lambda: _eval_batches_kld(gv_batches, teacher_general_val_h))
        if (general_val_guard and gv_batches and teacher_general_val_h is not None)
        else None
    )

    def _get_state(key: str):
        mod = linears[key]
        w_orig = orig_w_cpu[key].T.contiguous().float()
        w_hat = mod.weight.detach().to(torch.float32).cpu().T.contiguous()
        g_e2e = grad_acc[key].T.contiguous().float()
        d_in = int(w_orig.shape[0])
        h_in = _resolve_hin_for_repack(
            key,
            d_in,
            h_in_acc=h_in_acc,
            h_in_obs=h_in_obs,
            x_sq_acc=x_sq_acc,
            x_obs=x_obs,
            hessians_dir=hessians_dir,
            device=torch.device("cpu"),
        )
        h_out = _load_hout_for_key(hessians_dir, key)
        return w_orig, w_hat, g_e2e, h_in, h_out

    last_repack_ctx: dict[str, dict[str, Any]] = {}

    def _repack(key: str, w_star: torch.Tensor):
        mod = linears[key]
        prev_w = mod.weight.data.detach().clone()
        prev_ctx = last_repack_ctx.pop(key, None)
        k_bits, mcg, mul1 = q_meta[key]
        d_in = int(w_star.shape[0])
        h_mat = _resolve_hin_for_repack(
            key,
            d_in,
            h_in_acc=h_in_acc,
            h_in_obs=h_in_obs,
            x_sq_acc=x_sq_acc,
            x_obs=x_obs,
            hessians_dir=hessians_dir,
            device=dev,
        )
        h_data = {"H": h_mat, "count": 1, "finalized": False, "device": dev}
        is_int_k = abs(k_bits - round(k_bits)) < 1e-6 and 1 <= int(round(k_bits)) <= 8
        want_unpacked = bool(use_tile_cd) and is_int_k and hasattr(exl3_q, "pack_trellis")
        quant_args: dict[str, Any] = {
            "K": int(round(k_bits)) if is_int_k else float(k_bits),
            "devices": [dev.index if dev.index is not None else 0],
            "codebook": "mul1" if mul1 else "mcg",
            "sigma_reg": 0.025,
            "apply_out_scales": None,
            "scaled_hessian": True,
            "mcg": mcg,
            "mul1": mul1,
        }
        if want_unpacked:
            quant_args["no_pack"] = True
        h_out = _load_hout_for_key(hessians_dir, key)
        if h_out is not None and h_out.ndim == 1:
            quant_args["out_hessian_diag"] = h_out.to(dev)
        elif h_out is not None and h_out.ndim == 2:
            quant_args["H_out"] = h_out.to(dev)
            quant_args["out_hessian_diag"] = torch.diagonal(h_out).to(dev)

        w_q_kn, _proxy, q_tensors = exl3_q.quantize_exl3(
            w_star.to(device=dev, dtype=torch.float32).contiguous(),
            h_data,
            quant_args,
            return_weight_q=True,
        )
        encoded_unpacked: torch.Tensor | None = None
        if want_unpacked and "trellis" in q_tensors and q_tensors["trellis"].shape[-1] == 256:
            encoded_unpacked = q_tensors["trellis"].detach().clone()
            pack_args = {k: v for k, v in quant_args.items() if k != "no_pack"}
            q_tensors["trellis"] = exl3_q.pack_trellis(encoded_unpacked.to(dev), pack_args)

        with torch.no_grad():
            mod.weight.data.copy_(w_q_kn.T.to(device=mod.weight.device, dtype=mod.weight.dtype))

        rel = shard_map[f"{key}.trellis"]
        shard_path = root / rel
        updates: dict[str, torch.Tensor] = {}
        for suffix in ("trellis", "suh", "svh"):
            if suffix in q_tensors:
                updates[f"{key}.{suffix}"] = q_tensors[suffix]
        backup = _atomic_update_shard(shard_path, updates)

        if want_unpacked and encoded_unpacked is not None:
            last_repack_ctx[key] = {
                "w_q_kn": w_q_kn.detach().to(device=dev, dtype=torch.float32),
                "encoded": encoded_unpacked.to(dev),
                "h_in": h_mat,
                "h_out": h_out.to(dev) if h_out is not None else None,
                "quant_args": {k: v for k, v in quant_args.items() if k != "no_pack"},
                "k_bits": int(round(k_bits)),
                "mcg": mcg,
                "mul1": mul1,
                "suh": q_tensors.get("suh"),
                "svh": q_tensors.get("svh"),
                "shard_path": shard_path,
            }

        def _restore() -> None:
            with torch.no_grad():
                mod.weight.data.copy_(prev_w)
            _atomic_update_shard(shard_path, backup)
            if prev_ctx is not None:
                last_repack_ctx[key] = prev_ctx

        return _restore

    def _tile_cd_post_repack(
        key: str, w_star: torch.Tensor
    ) -> tuple[Any, dict[str, Any]]:
        ctx = last_repack_ctx.get(key)
        if ctx is None:
            return None, {"skipped": True, "accepted_tiles": 0}
        mod = linears[key]
        prev_w = mod.weight.data.detach().clone()
        wq_cd, enc_cd, stats = run_tile_cd_post_repack(
            w_star.to(device=dev, dtype=torch.float32).contiguous(),
            ctx["w_q_kn"],
            ctx["encoded"],
            ctx["k_bits"],
            h_in=ctx["h_in"],
            h_out=ctx["h_out"],
            mcg=ctx["mcg"],
            mul1=ctx["mul1"],
        )
        if int(stats.get("accepted_tiles", 0)) <= 0:
            return None, stats
        packed_cd = exl3_q.pack_trellis(enc_cd.to(dev), ctx["quant_args"])
        suh_t = ctx.get("suh")
        svh_t = ctx.get("svh")
        with torch.no_grad():
            if suh_t is not None and svh_t is not None:
                w_unit_cd = _reconstruct_exl3_unit_weight(
                    packed_cd.to(dev),
                    suh_t.to(dev),
                    k_bits=float(ctx["k_bits"]),
                    mcg=ctx["mcg"],
                    mul1=ctx["mul1"],
                )
                w_q_cd = (w_unit_cd * svh_t.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(
                    mod.weight.dtype
                )
                mod.weight.data.copy_(w_q_cd.to(mod.weight.device))
            else:
                mod.weight.data.copy_(
                    wq_cd.T.to(device=mod.weight.device, dtype=mod.weight.dtype)
                )
        shard_path = ctx["shard_path"]
        cd_backup = _atomic_update_shard(shard_path, {f"{key}.trellis": packed_cd})

        def _restore_cd() -> None:
            with torch.no_grad():
                mod.weight.data.copy_(prev_w)
            _atomic_update_shard(shard_path, cd_backup)

        return _restore_cd, stats

    try:
        res = run_selective_eptp_repack(
            selected,
            get_state_fn=_get_state,
            repack_fn=_repack,
            eval_val_kld_fn=_eval_val_kld,
            eta=eta,
            clip_ratio=eff_clip_ratio,
            backtrack_scales=backtrack_scales,
            patience=patience,
            eval_general_kld_fn=eval_general_fn,
            general_val_guard=general_val_guard,
            max_general_regress=max_general_regress,
            tile_cd_fn=_tile_cd_post_repack if use_tile_cd else None,
            zero_step=zero_step,
        )
    finally:
        shard_cache.clear()
        h_in_acc.clear()
        last_repack_ctx.clear()
        if stream_offloader is not None:
            stream_offloader.evict_all()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "applied": bool(res["accepted_keys"]),
        "reason": "improved" if res["accepted_keys"] else "no_improvement",
        "selected_count": len(selected),
        "min_kl_share": float(min_kl_share),
        "tensor_kl": {k: tensor_kl[k] for k in selected},
        "tensor_kl_total": sum(tensor_kl.values()),
        "dense_tensors_loaded": dense_tensors_loaded,
        "lm_head_untied": lm_head_untied,
        "streamed": bool(stream_offloader is not None),
        "use_tile_cd": bool(use_tile_cd),
        **res,
    }


__all__ = [
    "cache_teacher_pre_head_streamed",
    "compute_eptp_target_weight",
    "load_teacher_pre_head_cache",
    "run_exl3_eptp_job",
    "run_selective_eptp_repack",
    "run_tile_cd_post_repack",
    "save_teacher_pre_head_cache",
    "select_top_kl_tensors",
    "should_stream_hf_model",
]
