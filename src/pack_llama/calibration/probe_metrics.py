"""Tier-2 activation-only VJP probe for optimal calibration mix solving.

Computes 1-sample real-FIM Sketch A input/output covariances (H_in, H_out) and
zero-FLOP MoE router counts while keeping all model parameters frozen
(``requires_grad_(False)``) and differentiating only with respect to
``inputs_embeds`` so ``.weight.grad`` is never allocated or populated.

Tier 2 module: may import only Tier 0-2 modules (``calibrate``, ``yaqa_fast``).
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import inspect
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..yaqa.moe_hout import is_gdn_recurrent_in_key

_OPENBLAS_THREAD_FNS: list[tuple[Any, Any]] | None = None


def _get_openblas_thread_fns() -> list[tuple[Any, Any]]:
    global _OPENBLAS_THREAD_FNS
    if _OPENBLAS_THREAD_FNS is not None:
        return _OPENBLAS_THREAD_FNS
    fns: list[tuple[Any, Any]] = []
    try:
        site_dir = Path(np.__file__).resolve().parent.parent
        cand_dirs = [site_dir / "numpy.libs", site_dir / "scipy.libs"]
        for d in cand_dirs:
            if not d.is_dir():
                continue
            for so_path in sorted(d.glob("*openblas*.so*")):
                try:
                    lib = ctypes.CDLL(str(so_path))
                except OSError:
                    continue
                for g_name, s_name in (
                    ("scipy_openblas_get_num_threads64_", "scipy_openblas_set_num_threads64_"),
                    ("scipy_openblas_get_num_threads", "scipy_openblas_set_num_threads"),
                    ("openblas_get_num_threads", "openblas_set_num_threads"),
                ):
                    g_fn = getattr(lib, g_name, None)
                    s_fn = getattr(lib, s_name, None)
                    if g_fn is not None and s_fn is not None:
                        g_fn.restype = ctypes.c_int
                        s_fn.argtypes = [ctypes.c_int]
                        fns.append((g_fn, s_fn))
                        break
    except Exception:
        fns = []
    _OPENBLAS_THREAD_FNS = fns
    return fns


@contextlib.contextmanager
def _single_thread_blas_for_small_rank(rank: int) -> Iterator[None]:
    """Avoid multi-thread OpenBLAS futex thrashing on repeated <=256x256 Cholesky/eigh calls."""
    if int(rank) > 256:
        yield
        return
    fns = _get_openblas_thread_fns()
    if not fns:
        yield
        return
    saved: list[tuple[Any, int]] = []
    try:
        for g_fn, s_fn in fns:
            prev = int(g_fn())
            if prev > 1:
                saved.append((s_fn, prev))
                s_fn(1)
        yield
    finally:
        for s_fn, prev in saved:
            s_fn(prev)


_LAYER_INDEX_RE = re.compile(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)(?:\.|$)")
_GDN_LAYER_TOKENS = ("linear", "gdn", "recurrent", "deltanet", "ssm", "mamba")
_QSA_LAYER_TOKENS = ("full", "qsa", "softmax", "global", "attention", "attn")
_EXCLUDED_NON_TEXT_TOKENS = (
    "vision_tower",
    "vision_encoder",
    "vision_model",
    "visual.",
    "v.blk.",
    "multi_modal_projector",
    "mm_projector",
    "merger",
    "vision_language_adapter",
    "mtp",
)


def _evenly_spaced_pick(candidates: Sequence[int], count: int) -> list[int]:
    """Select up to ``count`` evenly spaced unique items from ``candidates``."""
    vals = list(candidates)
    if count <= 0 or not vals:
        return []
    if len(vals) <= count:
        return vals
    if count == 1:
        return [vals[len(vals) // 2]]
    out: list[int] = []
    seen: set[int] = set()
    span = len(vals) - 1
    for i in range(count):
        pos = round(i * span / (count - 1))
        idx = vals[pos]
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    if len(out) < count:
        for idx in vals:
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
                if len(out) >= count:
                    break
    return sorted(out)


def _classify_layer_type(raw_type: str) -> str:
    low = raw_type.strip().lower()
    if any(tok in low for tok in _GDN_LAYER_TOKENS):
        return "gdn"
    if any(tok in low for tok in _QSA_LAYER_TOKENS):
        return "qsa"
    return "other"


def select_probe_layers(
    arch: str,
    num_layers: int,
    *,
    layer_types: Sequence[str] | None = None,
) -> list[int]:
    """Select 6-8 stratified decoder layers for the activation-only VJP probe.

    - For hybrid architectures (``arch="moe_hybrid"`` or when ``layer_types`` mixes
      QSA full-attention and GDN linear-attention layers): picks layer 0, 3 QSA
      layers, 2 GDN layers, and the final layer ``num_layers - 1``.
    - For dense architectures (e.g., 52-layer Glimmer): picks
      ``{0, 1, L // 4, L // 2, 3 * L // 4, L - 2, L - 1}``.
    """
    n_layers = int(num_layers)
    if n_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if n_layers <= 8:
        return list(range(n_layers))

    arch_low = arch.strip().lower()
    is_hybrid = "hybrid" in arch_low or "qwen4" in arch_low or "gdn" in arch_low

    qsa_indices: list[int] = []
    gdn_indices: list[int] = []
    if layer_types is not None:
        if len(layer_types) != n_layers:
            raise ValueError(
                f"layer_types length ({len(layer_types)}) must match num_layers ({n_layers})"
            )
        for i, lt in enumerate(layer_types):
            kind = _classify_layer_type(str(lt))
            if kind == "gdn":
                gdn_indices.append(i)
            elif kind == "qsa":
                qsa_indices.append(i)
        if qsa_indices and gdn_indices:
            is_hybrid = True
    elif is_hybrid:
        # Standard hybrid cadence: every 4th layer is full attention (QSA), others GDN.
        for i in range(n_layers):
            if (i + 1) % 4 == 0:
                qsa_indices.append(i)
            else:
                gdn_indices.append(i)

    chosen: set[int] = set()
    if is_hybrid and (qsa_indices or gdn_indices):
        chosen.add(0)
        chosen.add(n_layers - 1)
        qsa_interior = [i for i in qsa_indices if 0 < i < n_layers - 1]
        gdn_interior = [i for i in gdn_indices if 0 < i < n_layers - 1]
        qsa_pick = _evenly_spaced_pick(qsa_interior if len(qsa_interior) >= 3 else qsa_indices, 3)
        gdn_pick = _evenly_spaced_pick(gdn_interior if len(gdn_interior) >= 2 else gdn_indices, 2)
        chosen.update(qsa_pick)
        chosen.update(gdn_pick)
        # Ensure we hit at least 6 layers if hybrid splits overlap with 0 or L-1.
        if len(chosen) < 6:
            for idx in _evenly_spaced_pick(list(range(n_layers)), 7):
                if len(chosen) >= 6:
                    break
                chosen.add(idx)
        return sorted(chosen)[:8]

    dense_set = {
        0,
        1,
        n_layers // 4,
        n_layers // 2,
        (3 * n_layers) // 4,
        n_layers - 2,
        n_layers - 1,
    }
    chosen = {i for i in dense_set if 0 <= i < n_layers}
    if len(chosen) < 6:
        for idx in _evenly_spaced_pick(list(range(n_layers)), 6):
            chosen.add(idx)
            if len(chosen) >= 6:
                break
    return sorted(chosen)[:8]


def project_to_common_subspace(
    mats: Sequence[np.ndarray],
    *,
    rank: int = 256,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Project symmetric PSD covariances onto a shared top-``rank`` basis + exact tail scalar.

    Returns ``(projected_mats, tail_scalars, basis_vr)`` where ``tail_scalars[i]`` is
    ``(tr(M_i) - tr(V_r^T M_i V_r)) / (d - r)`` when ``d > r`` (else ``0.0``).
    """
    if not mats:
        raise ValueError("mats must be non-empty")
    sym = [
        0.5 * (np.asarray(m, dtype=np.float64) + np.asarray(m, dtype=np.float64).T) for m in mats
    ]
    d = int(sym[0].shape[0])
    r = int(rank)
    if r <= 0 or d <= r:
        return (
            sym,
            np.zeros(len(sym), dtype=np.float64),
            np.eye(d, dtype=np.float64),
        )

    # Build common eigenbasis from trace-normalized average so high-energy pools do not dominate.
    norm_mats = [a / max(float(np.trace(a)) / max(1, d), 1e-18) for a in sym]
    mean_h = np.mean(np.stack(norm_mats, axis=0), axis=0)
    mean_h = 0.5 * (mean_h + mean_h.T)
    _evals, evecs = np.linalg.eigh(mean_h)
    vr = evecs[:, -r:]
    d_tail = d - r
    proj: list[np.ndarray] = []
    tails = np.zeros(len(sym), dtype=np.float64)
    for i, a in enumerate(sym):
        sub = vr.T @ a @ vr
        sub = 0.5 * (sub + sub.T)
        proj.append(sub)
        tails[i] = max((float(np.trace(a)) - float(np.trace(sub))) / float(d_tail), 0.0)
    return proj, tails, vr


def _extract_layer_idx(name: str) -> int | None:
    m = _LAYER_INDEX_RE.search(name)
    if m is not None:
        return int(m.group(1))
    return None


def _is_routed_expert_linear(name: str) -> bool:
    low = name.strip().lower()
    return ".experts." in low


def _is_excluded_non_text_module(name: str) -> bool:
    low = name.strip().lower()
    if low == "visual" or low.endswith(".visual"):
        return True
    return any(tok in low for tok in _EXCLUDED_NON_TEXT_TOKENS)


def _is_target_probe_linear(name: str, mod: torch.nn.Module) -> str | None:
    """Return 'attn_o', 'mlp_in', or 'mlp_down' for hooked linear projections, else None."""
    if not isinstance(mod, torch.nn.Linear):
        return None
    if _is_excluded_non_text_module(name):
        return None
    if is_gdn_recurrent_in_key(name):
        return None
    if _is_routed_expert_linear(name):
        return None
    low = name.strip().lower()
    leaf = low.rsplit(".", 1)[-1]
    if leaf in ("o_proj", "out_proj") and (
        "self_attn" in low or ".attn." in low or "attention" in low or low.startswith("attn.")
    ):
        return "attn_o"
    if leaf == "out_proj" and ("linear_attn" in low or "gdn" in low):
        return "attn_o"
    if leaf in ("mlp", "ffn", "feed_forward"):
        return "mlp_down"
    if "mlp" in low or "ffn" in low or "feed_forward" in low or "shared_expert" in low:
        if leaf in ("down_proj", "fc2", "w2"):
            return "mlp_down"
        if leaf in ("gate_proj", "fc1", "w1", "gate_up_proj"):
            return "mlp_in"
    return None


def _build_countsketch_cpu(
    mod_name: str,
    side: str,
    dim: int,
    sketch_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic stratified CountSketch (bucket_idx[dim], sign[dim]) on CPU."""
    key = f"{mod_name}|{side}|{dim}|{sketch_dim}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    seed = int.from_bytes(digest, byteorder="little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.arange(dim, dtype=torch.long) % int(sketch_dim)
    bucket_idx = base[torch.randperm(dim, generator=gen)]
    sign_bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8)
    sign = sign_bits.to(dtype=torch.float32).mul_(2.0).sub_(1.0)
    return bucket_idx, sign


def _infer_num_layers(model: torch.nn.Module) -> int:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for c_obj in (text_cfg, cfg):
        if c_obj is None:
            continue
        for attr in ("num_hidden_layers", "n_layer", "num_layers"):
            val = getattr(c_obj, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    found: set[int] = set()
    for name, _mod in model.named_modules():
        if _is_excluded_non_text_module(name):
            continue
        idx = _extract_layer_idx(name)
        if idx is not None:
            found.add(idx)
    if found:
        return max(found) + 1
    return 1


def _infer_layer_types(model: torch.nn.Module, num_layers: int) -> list[str] | None:
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for c_obj in (text_cfg, cfg):
        if c_obj is None:
            continue
        raw = getattr(c_obj, "layer_types", None)
        if isinstance(raw, (list, tuple)) and len(raw) == num_layers:
            return [str(x) for x in raw]
    return None


def _resolve_image_token_id(model: torch.nn.Module, image_token_id: int | None) -> int | None:
    if image_token_id is not None:
        return int(image_token_id)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) if cfg is not None else None
    for c_obj in (cfg, text_cfg):
        if c_obj is None:
            continue
        for attr in ("image_token_id", "image_token_index"):
            val = getattr(c_obj, attr, None)
            if isinstance(val, int):
                return val
    return None


def _discover_moe_routers(model: torch.nn.Module) -> list[tuple[int, str, torch.nn.Module]]:
    """Find router/gate modules across all MoE layers for zero-FLOP forward counting."""
    routers: list[tuple[int, str, torch.nn.Module]] = []
    seen_ids: set[int] = set()
    for name, mod in model.named_modules():
        if _is_excluded_non_text_module(name):
            continue
        if not hasattr(mod, "experts"):
            continue
        gate = getattr(mod, "gate", None)
        if gate is None:
            gate = getattr(mod, "router", None)
        if isinstance(gate, torch.nn.Module) and id(gate) not in seen_ids:
            l_idx = _extract_layer_idx(name)
            layer_id = l_idx if l_idx is not None else len(routers)
            routers.append((layer_id, f"{name}.gate", gate))
            seen_ids.add(id(gate))
    return routers


def _normalize_batch_item(
    item: Any,
    *,
    max_seq_len: int,
    image_token_id: int | None,
    alpha_vis: float,
    processor: Any = None,
    is_multimodal: bool = False,
) -> dict[str, Any]:
    """Normalize a raw batch/row into ``{input_ids, token_weights, visual_count, extra_kwargs}``."""
    raw = item
    if is_multimodal and processor is not None and not isinstance(item, Mapping):
        if callable(processor):
            raw = processor(item, return_tensors="pt")
        elif hasattr(processor, "process"):
            raw = processor.process(item)

    extra_kwargs: dict[str, Any] = {}
    visual_mask: torch.Tensor | None = None
    explicit_w: torch.Tensor | None = None

    if isinstance(raw, Mapping):
        ids_raw = raw["input_ids"]
        ids = torch.as_tensor(ids_raw, dtype=torch.long)
        for vm_key in ("visual_mask", "image_mask", "vision_mask"):
            if vm_key in raw and raw[vm_key] is not None:
                visual_mask = torch.as_tensor(raw[vm_key], dtype=torch.bool)
                break
        if "token_weights" in raw and raw["token_weights"] is not None:
            explicit_w = torch.as_tensor(raw["token_weights"], dtype=torch.float32)
        if "attention_mask" in raw and raw["attention_mask"] is not None:
            extra_kwargs["attention_mask"] = torch.as_tensor(raw["attention_mask"])
        for mm_key in ("pixel_values", "image_grid_thw", "pixel_attention_mask"):
            if mm_key in raw and raw[mm_key] is not None:
                extra_kwargs[mm_key] = raw[mm_key]
    elif isinstance(raw, torch.Tensor):
        ids = raw.to(dtype=torch.long)
    else:
        ids = torch.as_tensor(raw, dtype=torch.long)

    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    elif ids.ndim > 2:
        ids = ids.reshape(-1, ids.shape[-1])

    if max_seq_len > 0 and ids.shape[1] > max_seq_len:
        ids = ids[:, :max_seq_len]
        if "attention_mask" in extra_kwargs and isinstance(
            extra_kwargs["attention_mask"], torch.Tensor
        ):
            am = extra_kwargs["attention_mask"]
            if am.ndim == 1:
                am = am.unsqueeze(0)
            extra_kwargs["attention_mask"] = am[:, :max_seq_len]

    bsz, seqlen = int(ids.shape[0]), int(ids.shape[1])
    if explicit_w is not None:
        w = explicit_w.reshape(bsz, -1)[:, :seqlen].clone()
        if w.shape[1] < seqlen:
            pad = torch.ones((bsz, seqlen - w.shape[1]), dtype=torch.float32)
            w = torch.cat([w, pad], dim=1)
    else:
        w = torch.ones((bsz, seqlen), dtype=torch.float32)

    vis = torch.zeros((bsz, seqlen), dtype=torch.bool)
    if visual_mask is not None:
        vm = visual_mask.reshape(bsz, -1)[:, :seqlen]
        vis[:, : vm.shape[1]] |= vm
    if image_token_id is not None:
        vis |= ids == int(image_token_id)

    if bool(vis.any()):
        w = torch.where(vis, w * float(alpha_vis), w)

    # Zero out masked padding tokens if attention_mask is present.
    if "attention_mask" in extra_kwargs and isinstance(
        extra_kwargs["attention_mask"], torch.Tensor
    ):
        am = extra_kwargs["attention_mask"]
        if am.ndim == 1:
            am = am.unsqueeze(0)
        am_b = am[:, :seqlen].to(dtype=torch.float32)
        if am_b.shape == w.shape:
            w = w * (am_b > 0).to(dtype=torch.float32)

    return {
        "input_ids": ids,
        "token_weights": w,
        "visual_count": int(vis.sum().item()),
        "total_count": int(ids.numel()),
        "extra_kwargs": extra_kwargs,
    }


def _forward_accepts_kwarg(model: torch.nn.Module, name: str) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == name or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _extract_logits(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(
        f"Unable to extract logits tensor from model output of type {type(out).__name__}"
    )


def _extract_router_topk(
    router_out: Any,
    *,
    num_experts_hint: int | None = None,
    top_k: int = 2,
) -> tuple[torch.Tensor | None, int]:
    """Extract top-k expert indices [T, K] from a router/gate forward output."""
    logits: torch.Tensor | None = None
    if isinstance(router_out, torch.Tensor):
        logits = router_out
    elif isinstance(router_out, (tuple, list)) and router_out:
        first = router_out[0]
        if isinstance(first, torch.Tensor):
            if first.dtype in (torch.int32, torch.int64, torch.int16, torch.uint8):
                tk = first.detach().reshape(-1, first.shape[-1] if first.ndim > 1 else 1).long()
                n_e = num_experts_hint or (int(tk.max().item()) + 1 if tk.numel() > 0 else 0)
                return tk, n_e
            logits = first
    if logits is None or not logits.is_floating_point():
        return None, 0
    l2 = logits.detach().reshape(-1, int(logits.shape[-1]))
    n_e = int(l2.shape[-1])
    if n_e <= 0 or l2.shape[0] == 0:
        return None, n_e
    k_eff = min(max(1, int(top_k)), n_e)
    tk = torch.topk(l2.float(), k=k_eff, dim=-1).indices
    return tk, n_e


def _finalize_cov(
    sum_mat: torch.Tensor | None,
    weight_sum: float,
    dim: int,
) -> np.ndarray:
    if sum_mat is None or weight_sum <= 1e-18:
        return np.eye(dim, dtype=np.float64) * 1e-6
    cov = (sum_mat.detach().cpu().to(torch.float64) / float(weight_sum)).numpy()
    cov = 0.5 * (cov + cov.T)
    return cov


def _call_from_pretrained(
    cls_obj: Any,
    model_path: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    use_device_map: bool,
) -> tuple[torch.nn.Module, bool]:
    from_pt = getattr(cls_obj, "from_pretrained", None)
    if not callable(from_pt):
        raise ValueError(f"{cls_obj!r} has no callable from_pretrained")

    attempts: list[tuple[dict[str, Any], bool]] = []
    if use_device_map:
        attempts.append(
            (
                {
                    "dtype": dtype,
                    "low_cpu_mem_usage": True,
                    "trust_remote_code": True,
                    "device_map": {"": device},
                },
                True,
            )
        )
        attempts.append(
            (
                {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                    "trust_remote_code": True,
                    "device_map": {"": device},
                },
                True,
            )
        )
    attempts.append(
        (
            {
                "dtype": dtype,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            },
            False,
        )
    )
    attempts.append(
        (
            {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True,
                "trust_remote_code": True,
            },
            False,
        )
    )
    attempts.append(({"dtype": dtype}, False))
    attempts.append(({"torch_dtype": dtype}, False))

    last_sig_err: Exception | None = None
    for kw, placed in attempts:
        try:
            return from_pt(model_path, **kw), placed
        except (TypeError, ImportError) as exc:
            last_sig_err = exc
            continue
        except ValueError as exc:
            if placed and ("accelerate" in str(exc).lower() or "device_map" in str(exc).lower()):
                last_sig_err = exc
                continue
            raise
    if last_sig_err is not None:
        raise last_sig_err
    return from_pt(model_path), False


def _load_model_from_dir(model_dir: str | Path, device: torch.device) -> torch.nn.Module:
    import transformers as _tf

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    has_accelerate = importlib.util.find_spec("accelerate") is not None
    use_device_map = device.type == "cuda" and has_accelerate
    model_path = str(model_dir)

    last_exc: Exception | None = None
    for cls_name in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModel",
    ):
        cls_obj = getattr(_tf, cls_name, None)
        if cls_obj is None:
            continue
        try:
            model, placed = _call_from_pretrained(
                cls_obj,
                model_path,
                dtype=dtype,
                device=device,
                use_device_map=use_device_map,
            )
            if not placed:
                model.to(device)
            model.eval()
            return model
        except (ValueError, KeyError, OSError) as exc:
            last_exc = exc
            continue

    if last_exc is not None:
        raise last_exc
    raise ValueError(f"Could not load model from {model_dir}")
