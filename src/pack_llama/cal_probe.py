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
import gc
import hashlib
import importlib.util
import inspect
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .calibrate import solve_optimal_cal_mix
from .yaqa_fast import is_gdn_recurrent_in_key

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
    mean_h = sum(norm_mats) / float(len(norm_mats))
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


def run_activation_vjp_probe(
    model_or_dir: Any,
    pool_batches: Mapping[str, Sequence[Any]],
    probe_batches: Mapping[str, Sequence[Any]],
    *,
    arch: str = "dense",
    multimodal_batches: Mapping[str, Sequence[Any]] | None = None,
    processor: Any = None,
    image_token_id: int | None = None,
    alpha_vis: float = 0.10,
    max_rows_per_bucket: int = 16,
    max_seq_len: int = 1024,
    subspace_rank: int = 256,
    max_cov_dim: int = 1024,
    device: torch.device | str | None = None,
    layer_types: Sequence[str] | None = None,
    total_cal_tokens: float = 262144.0,
    prior_weights: dict[str, float] | None = None,
    **solver_kwargs: Any,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run an activation-only VJP probe and solve the optimal calibration mix.

    Freezes every model parameter (``requires_grad_(False)``), enables
    ``inputs_embeds.requires_grad_(True)``, hooks ``attn_o``, ``mlp_in`` (``H_in``
    only), and ``mlp_down`` (``H_in`` and ``H_out``) on 6-8 stratified probe layers
    (excluding GDN ``in_proj_qkv`` / ``in_proj_z`` and redundant ``up_proj``),
    applies a deterministic shared CountSketch whenever feature dimension exceeds
    ``max_cov_dim``, attaches zero-FLOP MoE router forward hooks across all MoE
    layers, runs 1-sample real-FIM Sketch A, downweights visual patch tokens by
    ``alpha_vis``, projects covariances to the top-``subspace_rank`` common
    subspace with exact isotropic tail scalars, and delegates to
    ``calibrate.solve_optimal_cal_mix``.
    """
    if not pool_batches:
        raise ValueError("pool_batches must be non-empty")
    if not probe_batches:
        raise ValueError("probe_batches must be non-empty")

    eff_max_dim: int | None = (
        max(int(max_cov_dim), int(subspace_rank), 64) if int(max_cov_dim) > 0 else None
    )

    owns_model = isinstance(model_or_dir, (str, Path))
    if owns_model:
        eff_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model = _load_model_from_dir(model_or_dir, eff_device)
    else:
        model = model_or_dir
        if device is not None:
            eff_device = torch.device(device)
        else:
            first_p = next(model.parameters(), None)
            eff_device = first_p.device if first_p is not None else torch.device("cpu")

    orig_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
    for p in model.parameters():
        orig_req_grad.append((p, bool(p.requires_grad)))
        p.requires_grad_(False)
        if p.grad is not None:
            p.grad = None

    was_training = bool(model.training)
    model.eval()

    hooked_specs: list[tuple[int, str, str, torch.nn.Module]] = []
    routers: list[tuple[int, str, torch.nn.Module]] = []
    embed_mod: torch.nn.Module | None = None
    _run_bucket: Any = None
    sketch_cpu_cache: dict[tuple[str, str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    sketch_dev_cache: dict[
        tuple[str, str, int, int, torch.device, torch.dtype],
        tuple[torch.Tensor, torch.Tensor],
    ] = {}

    def _get_device_countsketch(
        mod_name: str,
        side: str,
        dim: int,
        sketch_dim: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev_key = (mod_name, side, dim, sketch_dim, dev, dtype)
        cached = sketch_dev_cache.get(dev_key)
        if cached is not None:
            return cached
        cpu_key = (mod_name, side, dim, sketch_dim)
        cpu_pair = sketch_cpu_cache.get(cpu_key)
        if cpu_pair is None:
            cpu_pair = _build_countsketch_cpu(mod_name, side, dim, sketch_dim)
            sketch_cpu_cache[cpu_key] = cpu_pair
        b_idx = cpu_pair[0].to(device=dev)
        b_sign = cpu_pair[1].to(device=dev, dtype=dtype)
        pair = (b_idx, b_sign)
        sketch_dev_cache[dev_key] = pair
        return pair

    try:
        num_layers = _infer_num_layers(model)
        eff_layer_types = (
            layer_types if layer_types is not None else _infer_layer_types(model, num_layers)
        )
        eff_image_token_id = _resolve_image_token_id(model, image_token_id)
        probe_layers = select_probe_layers(arch, num_layers, layer_types=eff_layer_types)
        probe_layer_set = set(probe_layers)

        for mod_name, mod in model.named_modules():
            role = _is_target_probe_linear(mod_name, mod)
            if role is None:
                continue
            l_idx = _extract_layer_idx(mod_name)
            if l_idx is None:
                l_idx = 0
            if l_idx not in probe_layer_set:
                continue
            hooked_specs.append((l_idx, role, mod_name, mod))

        if not hooked_specs:
            # Fallback for ultra-minimal mocks lacking layer indices in module names.
            for mod_name, mod in model.named_modules():
                if (
                    isinstance(mod, torch.nn.Linear)
                    and not is_gdn_recurrent_in_key(mod_name)
                    and not _is_excluded_non_text_module(mod_name)
                ):
                    hooked_specs.append((0, "mlp_down", mod_name, mod))
            probe_layers = [0]

        active_layers = sorted({l_idx for l_idx, _role, _nm, _m in hooked_specs})
        routers = _discover_moe_routers(model)

        embed_mod = (
            model.get_input_embeddings()
            if callable(getattr(model, "get_input_embeddings", None))
            else None
        )
        if not isinstance(embed_mod, torch.nn.Module):
            embed_mod = next(
                (m for m in model.modules() if isinstance(m, torch.nn.Embedding)), None
            )
        accepts_inputs_embeds = embed_mod is not None and _forward_accepts_kwarg(
            model, "inputs_embeds"
        )
        accepts_input_ids = _forward_accepts_kwarg(model, "input_ids")
        accepts_use_cache = _forward_accepts_kwarg(model, "use_cache")

        def _run_bucket(
            bucket_name: str, items: Sequence[Any], mm_items: Sequence[Any] | None, seed_base: int
        ) -> dict[str, Any]:
            rows: list[dict[str, Any]] = []
            max_rows = max(1, int(max_rows_per_bucket))
            for item in list(items)[:max_rows]:
                rows.append(
                    _normalize_batch_item(
                        item,
                        max_seq_len=max_seq_len,
                        image_token_id=eff_image_token_id,
                        alpha_vis=alpha_vis,
                        processor=processor,
                        is_multimodal=False,
                    )
                )
            if mm_items:
                for item in list(mm_items)[:max_rows]:
                    rows.append(
                        _normalize_batch_item(
                            item,
                            max_seq_len=max_seq_len,
                            image_token_id=eff_image_token_id,
                            alpha_vis=alpha_vis,
                            processor=processor,
                            is_multimodal=True,
                        )
                    )

            # Per-module on-device accumulators transferred to CPU once at bucket end.
            h_in_sum: dict[str, torch.Tensor] = {}
            h_in_w_t: dict[str, torch.Tensor] = {}
            h_in_cnt: dict[str, int] = {}
            h_in_dim: dict[str, int] = {}

            h_out_sum: dict[str, torch.Tensor] = {}
            h_out_w_t: dict[str, torch.Tensor] = {}
            h_out_cnt: dict[str, int] = {}
            h_out_dim: dict[str, int] = {}

            router_counts_t: dict[str, torch.Tensor] = {}
            visual_tokens = 0
            total_tokens = 0
            cur_tok_w: list[torch.Tensor | None] = [None]

            def _accum_gram(
                raw_t: torch.Tensor,
                tw_flat: torch.Tensor | None,
                mod_name: str,
                side: str,
                sum_dict: dict[str, torch.Tensor],
                w_dict: dict[str, torch.Tensor],
                cnt_dict: dict[str, int],
                dim_dict: dict[str, int],
            ) -> None:
                d_orig = int(raw_t.shape[-1])
                x2d = raw_t.detach().reshape(-1, d_orig)
                n_t = int(x2d.shape[0])
                use_sketch = eff_max_dim is not None and d_orig > eff_max_dim
                acc_dtype = (
                    torch.float32 if (use_sketch or x2d.device.type != "cpu") else torch.float64
                )
                x = x2d.to(dtype=acc_dtype)
                if tw_flat is not None and tw_flat.numel() == n_t:
                    w_vec = tw_flat.to(device=x.device, dtype=acc_dtype).clamp(min=0.0)
                else:
                    w_vec = torch.ones((n_t,), device=x.device, dtype=acc_dtype)
                w_sum = w_vec.sum()
                xw = x * torch.sqrt(w_vec).unsqueeze(-1)
                if use_sketch:
                    assert eff_max_dim is not None
                    m_dim = eff_max_dim
                    b_idx, b_sign = _get_device_countsketch(
                        mod_name, side, d_orig, m_dim, x.device, acc_dtype
                    )
                    xw_s = torch.zeros((n_t, m_dim), device=x.device, dtype=acc_dtype)
                    xw_s.index_add_(1, b_idx, xw * b_sign)
                    gram = xw_s.T @ xw_s
                    cov_dim = m_dim
                else:
                    gram = xw.T @ xw
                    cov_dim = d_orig

                if mod_name not in sum_dict:
                    sum_dict[mod_name] = gram
                    w_dict[mod_name] = w_sum.to(dtype=torch.float64)
                    cnt_dict[mod_name] = n_t
                    dim_dict[mod_name] = cov_dim
                else:
                    sum_dict[mod_name].add_(gram)
                    w_dict[mod_name].add_(w_sum.to(dtype=torch.float64))
                    cnt_dict[mod_name] += n_t

            def _make_probe_hook(mod_name: str, *, capture_out: bool):
                def _fwd(_mod: torch.nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    tw_flat = cur_tok_w[0]
                    if inp and isinstance(inp[0], torch.Tensor):
                        _accum_gram(
                            inp[0],
                            tw_flat,
                            mod_name,
                            "in",
                            h_in_sum,
                            h_in_w_t,
                            h_in_cnt,
                            h_in_dim,
                        )

                    if not capture_out:
                        return
                    y = out[0] if isinstance(out, tuple) else out
                    if isinstance(y, torch.Tensor) and y.requires_grad:

                        def _bwd(grad: torch.Tensor) -> None:
                            _accum_gram(
                                grad,
                                tw_flat,
                                mod_name,
                                "out",
                                h_out_sum,
                                h_out_w_t,
                                h_out_cnt,
                                h_out_dim,
                            )

                        y.register_hook(_bwd)

                return _fwd

            def _make_router_hook(router_name: str):
                def _rhook(_mod: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                    tk, n_e = _extract_router_topk(out)
                    if tk is None or n_e <= 0:
                        return
                    n_t = int(tk.shape[0])
                    tw_flat = cur_tok_w[0]
                    if tw_flat is not None and tw_flat.numel() == n_t:
                        w_tok = (
                            tw_flat.detach()
                            .to(device=tk.device, dtype=torch.float64)
                            .clamp(min=0.0)
                        )
                    else:
                        w_tok = torch.ones((n_t,), device=tk.device, dtype=torch.float64)
                    counts = router_counts_t.get(router_name)
                    if counts is None or int(counts.numel()) != n_e:
                        counts = torch.zeros((n_e,), device=tk.device, dtype=torch.float64)
                        router_counts_t[router_name] = counts
                    for slot in range(int(tk.shape[1])):
                        counts.index_add_(0, tk[:, slot].reshape(-1), w_tok)

                return _rhook

            def _force_embed_grad(_m: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
                if isinstance(out, torch.Tensor) and out.is_floating_point():
                    # Clone after requires_grad_(True) so in-place VLM visual scatter
                    # (inputs_embeds[mask] = image_embeds) operates on a non-leaf tensor.
                    return out.detach().requires_grad_(True).clone()
                return out

            handles: list[Any] = []
            for _l_idx, role, mod_name, mod in hooked_specs:
                handles.append(
                    mod.register_forward_hook(
                        _make_probe_hook(mod_name, capture_out=(role != "mlp_in"))
                    )
                )
            for _l_idx, r_name, r_mod in routers:
                handles.append(r_mod.register_forward_hook(_make_router_hook(r_name)))

            embed_hook_handle = None
            if not accepts_inputs_embeds and embed_mod is not None:
                embed_hook_handle = embed_mod.register_forward_hook(_force_embed_grad)
                handles.append(embed_hook_handle)

            try:
                for r_idx, row in enumerate(rows):
                    ids = row["input_ids"].to(eff_device)
                    tw = row["token_weights"].to(eff_device).reshape(-1)
                    cur_tok_w[0] = tw
                    visual_tokens += int(row["visual_count"])
                    total_tokens += int(row["total_count"])

                    call_kw: dict[str, Any] = {}
                    for k, v in row["extra_kwargs"].items():
                        if _forward_accepts_kwarg(model, k):
                            call_kw[k] = v.to(eff_device) if isinstance(v, torch.Tensor) else v
                    if accepts_use_cache:
                        call_kw["use_cache"] = False

                    def _call_with_input_ids(
                        kw_map: dict[str, Any] = call_kw, tok_ids: torch.Tensor = ids
                    ) -> Any:
                        tmp_handle = None
                        if embed_hook_handle is None and embed_mod is not None:
                            tmp_handle = embed_mod.register_forward_hook(_force_embed_grad)
                        try:
                            if accepts_input_ids:
                                return model(input_ids=tok_ids, **kw_map)
                            return model(tok_ids, **kw_map)
                        finally:
                            if tmp_handle is not None:
                                tmp_handle.remove()

                    if (
                        accepts_inputs_embeds
                        and embed_mod is not None
                        and "pixel_values" not in call_kw
                    ):
                        emb = embed_mod(ids).detach().clone().requires_grad_(True)
                        try:
                            out = model(inputs_embeds=emb, **call_kw)
                        except (ValueError, TypeError):
                            out = _call_with_input_ids()
                    else:
                        out = _call_with_input_ids()

                    logits = _extract_logits(out)
                    if not logits.requires_grad:
                        continue
                    vocab = int(logits.shape[-1])
                    logits_f = logits.detach().reshape(-1, vocab).float()
                    probs = torch.softmax(logits_f, dim=-1)
                    gen = torch.Generator(device=probs.device).manual_seed(seed_base + r_idx)
                    sampled = torch.multinomial(probs, 1, generator=gen)
                    # 1-sample real-FIM Sketch A score gradient: probs - one_hot(sampled).
                    # Per-token weight w_t is applied as sqrt(w_t) inside H_in/H_out so
                    # covariance contributions scale linearly by w_t (alpha_vis for visual tokens).
                    probs.scatter_add_(
                        -1, sampled, torch.full_like(sampled, -1.0, dtype=probs.dtype)
                    )
                    grad_logits = probs.reshape(logits.shape).to(logits.dtype)
                    logits.backward(grad_logits, retain_graph=False)
                    del out, logits, logits_f, probs, sampled, grad_logits
            finally:
                cur_tok_w[0] = None
                for h in handles:
                    h.remove()

            # Transfer on-device accumulators to CPU float64 once per bucket in hooked order.
            mod_names = [nm for _li, _rl, nm, _m in hooked_specs]
            h_in_w = {nm: float(t.detach().cpu().item()) for nm, t in h_in_w_t.items()}
            h_out_w = {nm: float(t.detach().cpu().item()) for nm, t in h_out_w_t.items()}
            router_counts = {rn: t.detach().cpu().numpy() for rn, t in router_counts_t.items()}
            h_in_keys = [nm for nm in mod_names if nm in h_in_sum]
            h_in_covs = [
                _finalize_cov(h_in_sum.get(nm), h_in_w.get(nm, 0.0), h_in_dim.get(nm, 1))
                for nm in h_in_keys
            ]
            h_out_keys = [nm for nm in mod_names if nm in h_out_sum]
            h_out_covs = [
                _finalize_cov(h_out_sum.get(nm), h_out_w.get(nm, 0.0), h_out_dim.get(nm, 1))
                for nm in h_out_keys
            ]
            h_in_sum.clear()
            h_in_w_t.clear()
            h_out_sum.clear()
            h_out_w_t.clear()
            router_counts_t.clear()

            return {
                "bucket": bucket_name,
                "h_in_keys": h_in_keys,
                "h_in_covs": dict(zip(h_in_keys, h_in_covs, strict=True)),
                "h_in_counts": dict(h_in_cnt),
                "h_in_weight_sums": dict(h_in_w),
                "h_out_keys": h_out_keys,
                "h_out_covs": dict(zip(h_out_keys, h_out_covs, strict=True)),
                "h_out_counts": dict(h_out_cnt),
                "h_out_weight_sums": dict(h_out_w),
                "router_counts": router_counts,
                "visual_tokens": visual_tokens,
                "total_tokens": total_tokens,
            }

        pool_names = sorted(pool_batches.keys())
        probe_names = sorted(probe_batches.keys())
        mm_map = dict(multimodal_batches) if multimodal_batches is not None else {}

        pool_res = {
            name: _run_bucket(name, pool_batches[name], mm_map.get(name), seed_base=1000 + i * 97)
            for i, name in enumerate(pool_names)
        }
        probe_res = {
            name: _run_bucket(name, probe_batches[name], mm_map.get(name), seed_base=5000 + i * 97)
            for i, name in enumerate(probe_names)
        }

        # Verify activation-only VJP invariant: no parameter ever receives a .grad tensor.
        params_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
        if params_with_grad > 0:
            raise RuntimeError(
                f"Activation-only VJP violated: {params_with_grad} parameter(s) have non-None .grad"
            )

        # Intersect hooked module keys present across all pools and probes.
        common_in_keys = sorted(
            set.intersection(*(set(pool_res[k]["h_in_keys"]) for k in pool_names))
            & set.intersection(*(set(probe_res[m]["h_in_keys"]) for m in probe_names))
        )
        if not common_in_keys:
            raise RuntimeError("No common hooked modules captured H_in across pools and probes")

        common_out_keys = sorted(
            set.intersection(*(set(pool_res[k]["h_out_keys"]) for k in pool_names))
            & set.intersection(*(set(probe_res[m]["h_out_keys"]) for m in probe_names))
        )
        common_out_set = set(common_out_keys)

        # Compute explicit top-r common subspace projections and exact tail scalars per hooked module.
        subspace_tail_scalars: dict[str, dict[str, float]] = {}
        for mod_key in common_in_keys:
            all_mats = [pool_res[k]["h_in_covs"][mod_key] for k in pool_names] + [
                probe_res[m]["h_in_covs"][mod_key] for m in probe_names
            ]
            _proj, tails, _vr = project_to_common_subspace(all_mats, rank=subspace_rank)
            all_labels = [f"pool:{k}" for k in pool_names] + [f"probe:{m}" for m in probe_names]
            subspace_tail_scalars[mod_key] = {
                lbl: float(t) for lbl, t in zip(all_labels, tails.tolist(), strict=True)
            }

        pool_covs = {k: [pool_res[k]["h_in_covs"][mk] for mk in common_in_keys] for k in pool_names}
        probe_covs = {
            m: [probe_res[m]["h_in_covs"][mk] for mk in common_in_keys] for m in probe_names
        }

        pool_hout_covs: dict[str, list[np.ndarray]] | None = None
        probe_hout_covs: dict[str, list[np.ndarray]] | None = None
        if common_out_set:
            # Neutral 1x1 unit covariance for H_in-only modules (e.g. mlp_in gate_proj)
            # preserves full 2-sided Kronecker solving on attn_o and mlp_down modules.
            unit_hout = np.ones((1, 1), dtype=np.float64)
            pool_hout_covs = {
                k: [
                    pool_res[k]["h_out_covs"][mk] if mk in common_out_set else unit_hout
                    for mk in common_in_keys
                ]
                for k in pool_names
            }
            probe_hout_covs = {
                m: [
                    probe_res[m]["h_out_covs"][mk] if mk in common_out_set else unit_hout
                    for mk in common_in_keys
                ]
                for m in probe_names
            }

        # Aggregate MoE router counts across all MoE layers if present.
        pool_expert_counts: dict[str, np.ndarray] | None = None
        probe_expert_weights: np.ndarray | None = None
        if routers:
            all_router_names = sorted(
                set().union(*(pool_res[k]["router_counts"].keys() for k in pool_names))
            )
            if all_router_names:
                pool_expert_counts = {
                    k: np.concatenate(
                        [
                            pool_res[k]["router_counts"][rn]
                            for rn in all_router_names
                            if rn in pool_res[k]["router_counts"]
                        ]
                    )
                    for k in pool_names
                }
                sizes = {arr.size for arr in pool_expert_counts.values()}
                if len(sizes) == 1 and next(iter(sizes)) > 0:
                    probe_parts = []
                    for rn in all_router_names:
                        accs = [
                            probe_res[m]["router_counts"][rn]
                            for m in probe_names
                            if rn in probe_res[m]["router_counts"]
                        ]
                        if accs:
                            probe_parts.append(sum(accs))
                    if len(probe_parts) == len(all_router_names):
                        pw = np.concatenate(probe_parts)
                        if pw.size == next(iter(sizes)) and float(pw.sum()) > 1e-18:
                            probe_expert_weights = pw
                else:
                    pool_expert_counts = None

        with _single_thread_blas_for_small_rank(subspace_rank):
            opt_weights, solver_diag = solve_optimal_cal_mix(
                pool_covs,
                probe_covs,
                pool_hout_covs=pool_hout_covs,
                probe_hout_covs=probe_hout_covs,
                pool_expert_counts=pool_expert_counts,
                probe_expert_weights=probe_expert_weights,
                total_cal_tokens=total_cal_tokens,
                prior_weights=prior_weights,
                subspace_rank=subspace_rank,
                **solver_kwargs,
            )

        vis_total = sum(pool_res[k]["visual_tokens"] for k in pool_names) + sum(
            probe_res[m]["visual_tokens"] for m in probe_names
        )
        tok_total = sum(pool_res[k]["total_tokens"] for k in pool_names) + sum(
            probe_res[m]["total_tokens"] for m in probe_names
        )
        ref_pool = pool_names[0]
        diagnostics: dict[str, Any] = {
            "solver_diag": solver_diag,
            "probe_layers": active_layers,
            "selected_probe_layers": probe_layers,
            "hooked_modules": [nm for _li, _rl, nm, _m in hooked_specs],
            "hooked_module_roles": {nm: rl for _li, rl, nm, _m in hooked_specs},
            "num_moe_layers_hooked": len(routers),
            "h_in_cov_shapes": {
                mk: list(pool_res[ref_pool]["h_in_covs"][mk].shape) for mk in common_in_keys
            },
            "h_out_cov_shapes": {
                mk: list(pool_res[ref_pool]["h_out_covs"][mk].shape) for mk in common_out_keys
            },
            "h_in_counts": {
                **{f"pool:{k}": pool_res[k]["h_in_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_in_counts"] for m in probe_names},
            },
            "h_in_weight_sums": {
                **{f"pool:{k}": pool_res[k]["h_in_weight_sums"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_in_weight_sums"] for m in probe_names},
            },
            "h_out_counts": {
                **{f"pool:{k}": pool_res[k]["h_out_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_out_counts"] for m in probe_names},
            },
            "h_out_weight_sums": {
                **{f"pool:{k}": pool_res[k]["h_out_weight_sums"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_out_weight_sums"] for m in probe_names},
            },
            "router_counts": {
                **{f"pool:{k}": pool_res[k]["router_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["router_counts"] for m in probe_names},
            },
            "subspace_rank": int(subspace_rank),
            "max_cov_dim": int(max_cov_dim),
            "effective_max_cov_dim": int(eff_max_dim) if eff_max_dim is not None else 0,
            "subspace_tail_scalars": subspace_tail_scalars,
            "alpha_vis": float(alpha_vis),
            "visual_token_count": int(vis_total),
            "total_token_count": int(tok_total),
            "params_with_grad": int(params_with_grad),
        }
        return opt_weights, diagnostics
    finally:
        sketch_dev_cache.clear()
        sketch_cpu_cache.clear()
        if owns_model:
            orig_req_grad.clear()
            hooked_specs.clear()
            routers.clear()
            embed_mod = None
            _run_bucket = None
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for p, was_rg in orig_req_grad:
                p.requires_grad_(was_rg)
                if p.grad is not None:
                    p.grad = None
            if was_training:
                model.train()


__all__ = [
    "project_to_common_subspace",
    "run_activation_vjp_probe",
    "select_probe_layers",
]
