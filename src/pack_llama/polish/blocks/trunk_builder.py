"""Fallback trait-composed trunk config, step-0/gate evaluators, and shard loader."""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...core.contract import patch_tensors_in_place_batched
from ..autograd import _HAS_EXLLAMAV3_EXT
from .hyper_residual import (
    DenseSwiGLUMLP,
    GatedResidualConnection,
    PerLayerEmbeddingBlock,
    TraitDecoderBlock,
    _FrozenCastLinear,
)
from .linear_attn import GatedDeltaNetLayer
from .moe import _HAS_RECONSTRUCT_HAD_BATCH, EXL3GroupedProjection, GroupedMoEExperts, MoEMLPBlock
from .sparse_attn import QuerySparseAttentionLayer, SparseIndexerLite


@dataclass
class TraitTrunkConfig:
    """Parsed architecture parameters for trait-composed trunk polish."""

    arch: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    rms_norm_eps: float
    hc_mult: int
    layer_types: tuple[str, ...]
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    rope_theta: float
    partial_rotary_factor: float
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    linear_conv_kernel_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    output_gate_type: str
    use_moe: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    intermediate_size: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0

    @property
    def rotary_dim(self) -> int:
        raw = int(round(self.head_dim * self.partial_rotary_factor))
        return max(2, min(self.head_dim, (raw // 2) * 2))

    @property
    def sparse_threshold(self) -> int:
        return int(self.indexer_budget) + max(0, int(self.indexer_compress_ratio) - 1)


def is_trait_trunk_architecture(model_dir: Path | str) -> bool:
    """Return True if model_dir/config.json describes a Qwen4* or Qwen4Exp* architecture."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    archs = raw.get("architectures") or []
    for a in archs:
        s = str(a)
        if s.startswith("Qwen4") or s.startswith("Qwen4Exp"):
            return True
    mtype = str(raw.get("model_type", "")).lower()
    return mtype in {"qwen4", "qwen4_moe", "qwen4_exp"}


def parse_trait_trunk_config(cfg_raw: dict[str, Any]) -> TraitTrunkConfig:
    """Parse flat or nested text_config Qwen4 / Qwen4Exp config JSON into TraitTrunkConfig."""
    raw_sub = cfg_raw.get("text_config")
    sub: dict[str, Any] = raw_sub if isinstance(raw_sub, dict) else {}

    def _get(key: str, default: Any = None) -> Any:
        if key in sub:
            return sub[key]
        if key in cfg_raw:
            return cfg_raw[key]
        return default

    archs = cfg_raw.get("architectures") or []
    arch = str(archs[0]) if archs else str(cfg_raw.get("model_type", "Qwen4"))
    hidden_size = int(_get("hidden_size", 2048))
    num_layers = int(_get("num_hidden_layers", 40))
    num_q_heads = int(_get("num_attention_heads", 16))
    num_kv_heads = int(_get("num_key_value_heads", num_q_heads))
    head_dim = int(_get("head_dim") or (hidden_size // max(1, num_q_heads)))
    full_attn_interval = int(_get("full_attention_interval", 4))

    raw_lt = _get("layer_types")
    if isinstance(raw_lt, list) and len(raw_lt) == num_layers:
        layer_types = tuple(
            "full_attention" if str(t) == "indexed_attention" else str(t) for t in raw_lt
        )
    else:
        layer_types = tuple(
            "full_attention" if (i + 1) % full_attn_interval == 0 else "linear_attention"
            for i in range(num_layers)
        )

    rope_params = _get("rope_parameters")
    if isinstance(rope_params, dict):
        rope_theta = float(rope_params.get("rope_theta", _get("rope_theta", 10_000_000.0)))
        partial_rot = float(
            rope_params.get("partial_rotary_factor", _get("partial_rotary_factor", 1.0))
        )
    else:
        rope_theta = float(_get("rope_theta", 10_000_000.0))
        partial_rot = float(_get("partial_rotary_factor", 1.0))

    num_experts = int(_get("num_experts", _get("num_local_experts", 1)))
    use_moe = num_experts > 1 or ("moe" in arch.lower()) or ("exp" in arch.lower())
    default_idx_heads = 4 if use_moe else 16
    ple_ids_raw = _get("ple_layer_ids") or []
    ple_layer_ids = tuple(int(x) for x in ple_ids_raw) if use_moe else ()
    eos_raw = _get("eos_token_id", 151645)
    eos_token_id = int(eos_raw[0]) if isinstance(eos_raw, list) and eos_raw else int(eos_raw)

    return TraitTrunkConfig(
        arch=arch,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=int(_get("vocab_size", 151936)),
        rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
        hc_mult=int(_get("hc_count", 4)),
        layer_types=layer_types,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rot,
        indexer_n_heads=int(_get("indexer_n_heads", default_idx_heads)),
        indexer_kv_heads=int(_get("indexer_kv_heads", 1)),
        indexer_head_dim=int(_get("indexer_head_dim", 256)),
        indexer_budget=int(_get("indexer_budget", 2048)),
        indexer_compress_ratio=int(_get("indexer_compress_ratio", 4)),
        linear_conv_kernel_dim=int(_get("linear_conv_kernel_dim", 4)),
        linear_num_key_heads=int(_get("linear_num_key_heads", 16)),
        linear_num_value_heads=int(_get("linear_num_value_heads", 32)),
        linear_key_head_dim=int(_get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(_get("linear_value_head_dim", 128)),
        output_gate_type=str(_get("output_gate_type", "silu")),
        use_moe=use_moe,
        num_experts=num_experts,
        num_experts_per_tok=int(_get("num_experts_per_tok", 8)),
        moe_intermediate_size=int(_get("moe_intermediate_size", 512)),
        shared_expert_intermediate_size=int(_get("shared_expert_intermediate_size", 512)),
        intermediate_size=int(_get("intermediate_size", 4096)),
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=int(_get("ple_embed_dim", hidden_size)),
        ple_conv_kernel_size=int(_get("ple_conv_kernel_size", 4)),
        ngram_size=int(_get("ngram_size", 3)),
        heads_per_ngram=int(_get("heads_per_ngram", 8)),
        eos_token_id=eos_token_id,
        output_multiplier=float(_get("output_multiplier", 1.0)),
        final_logit_softcapping=float(_get("final_logit_softcapping", 0.0)),
    )


def _assign_layer_devices(
    num_layers: int,
    primary_device: torch.device,
    *,
    multi_gpu: bool = True,
) -> tuple[list[torch.device], torch.device]:
    """Split Qwen4 layers 0..half-1 on cuda:0 and half..N-1 + mixer/head on cuda:1 when >=2 GPUs."""
    if multi_gpu and primary_device.type == "cuda" and torch.cuda.device_count() >= 2:
        d0 = torch.device("cuda:0")
        d1 = torch.device("cuda:1")
        split = num_layers // 2
        return [d0 if i < split else d1 for i in range(num_layers)], d1
    return [primary_device for _ in range(num_layers)], primary_device


def evaluate_step0_parity(
    h_student_0: torch.Tensor,
    h_exl3: torch.Tensor,
    *,
    max_rel_err: float = 0.25,
    min_cos_sim: float = 0.98,
) -> tuple[bool, float]:
    """Step-0 dual parity gate (relative L2 error and cosine similarity) vs exllamav3 Model."""
    hs = h_student_0.detach().float().cpu()
    he = h_exl3.detach().float().cpu()
    if hs.shape != he.shape:
        return False, float("inf")
    denom = float(he.norm().item())
    if denom <= 0.0 or not math.isfinite(denom):
        return False, float("inf")
    rel_err = float((hs - he).norm().item() / denom)
    cos_sim = float(F.cosine_similarity(hs.reshape(-1), he.reshape(-1), dim=0).item())
    ok = (
        math.isfinite(rel_err)
        and math.isfinite(cos_sim)
        and rel_err <= float(max_rel_err)
        and cos_sim >= float(min_cos_sim)
    )
    return ok, rel_err


def evaluate_engine_gate(
    before_kl: float,
    before_p99: float,
    after_kl: float,
    after_p99: float,
    *,
    min_improve_ratio: float = 0.998,
    max_p99_ratio: float = 1.02,
) -> tuple[bool, str]:
    """Mandatory post-polish exllamav3 engine acceptance gate."""
    for name, val in (
        ("before_kl", before_kl),
        ("before_p99", before_p99),
        ("after_kl", after_kl),
        ("after_p99", after_p99),
    ):
        if not math.isfinite(val):
            return False, f"rejected: non-finite {name}={val}"
    kl_limit = before_kl * float(min_improve_ratio)
    p99_limit = before_p99 * float(max_p99_ratio)
    if after_kl >= kl_limit:
        return (
            False,
            f"rejected: engine after_kl={after_kl:.6g} >= {kl_limit:.6g} (before={before_kl:.6g})",
        )
    if after_p99 > p99_limit:
        return (
            False,
            f"rejected: engine after_p99={after_p99:.6g} > {p99_limit:.6g} (before={before_p99:.6g})",
        )
    return (
        True,
        f"accepted: engine kl {before_kl:.6g} -> {after_kl:.6g}, p99 {before_p99:.6g} -> {after_p99:.6g}",
    )


def _load_teacher_cache_any(
    cache_path: Path,
    n_train: int,
    n_val: int,
    *,
    allow_prefix: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor | None] | None:
    """Load cached pre-head teacher hidden states from .safetensors or .pt."""
    if not cache_path.is_file():
        return None
    if cache_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(cache_path), device="cpu")
        tr = [data[f"tr_{i}"] for i in range(n_train) if f"tr_{i}" in data]
        va = [data[f"va_{i}"] for i in range(n_val) if f"va_{i}" in data]
        tr_ok = (0 < len(tr) <= n_train) if allow_prefix else (len(tr) == n_train)
        if not tr_ok or len(va) != n_val:
            return None
        return tr, va, data.get("lm_head")
    payload = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return None
    tr_raw = payload.get("teacher_train")
    if tr_raw is None:
        tr_raw = payload.get("train")
    va_raw = payload.get("teacher_val")
    if va_raw is None:
        va_raw = payload.get("val")
    if isinstance(tr_raw, torch.Tensor):
        tr_list = [tr_raw[i : i + 1] for i in range(min(n_train, tr_raw.shape[0]))]
    elif isinstance(tr_raw, list):
        tr_list = list(tr_raw[:n_train])
    else:
        tr_list = []
    if isinstance(va_raw, torch.Tensor):
        va_list = [va_raw[i : i + 1] for i in range(min(n_val, va_raw.shape[0]))]
    elif isinstance(va_raw, list):
        va_list = list(va_raw[:n_val])
    else:
        va_list = []
    tr_ok = (0 < len(tr_list) <= n_train) if allow_prefix else (len(tr_list) == n_train)
    if not tr_ok or len(va_list) != n_val:
        return None
    lm_head = payload.get("lm_head")
    return tr_list, va_list, lm_head if isinstance(lm_head, torch.Tensor) else None


def _backup_shard_tensors(
    root: Path,
    shard_map: dict[str, str],
    keys: Sequence[str],
) -> dict[str, dict[str, torch.Tensor]]:
    """Read exact original tensors grouped by relative shard path for lossless rollback."""
    from safetensors import safe_open

    by_shard: dict[str, list[str]] = {}
    for key in keys:
        rel = shard_map.get(key)
        if rel is not None:
            by_shard.setdefault(rel, []).append(key)
    backup: dict[str, dict[str, torch.Tensor]] = {}
    for rel, shard_keys in by_shard.items():
        with safe_open(str(root / rel), framework="pt", device="cpu") as sf:
            backup[rel] = {k: sf.get_tensor(k).clone() for k in shard_keys}
    return backup


def _restore_shard_tensors(
    root: Path,
    backup: dict[str, dict[str, torch.Tensor]],
) -> None:
    header_cache: dict[Any, Any] = {}
    for rel, orig_map in backup.items():
        if orig_map:
            patch_tensors_in_place_batched(root / rel, orig_map, header_cache=header_cache)


def _snap_fp16_local(
    param: torch.Tensor,
    grad: torch.Tensor | None,
    *,
    midpoint_band: float = 0.5,
) -> torch.Tensor:
    """Round FP32 tensor to FP16, flipping near-midpoint entries along the descent direction."""
    x = param.detach().to(torch.float32)
    y0_16 = x.to(torch.float16)
    if grad is None or midpoint_band <= 0.0:
        return y0_16
    g = grad.detach().to(device=x.device, dtype=torch.float32)
    y0 = y0_16.to(torch.float32)
    target_16 = torch.where(
        g > 0.0,
        torch.full_like(y0_16, float("-inf")),
        torch.full_like(y0_16, float("inf")),
    )
    y_alt_16 = torch.nextafter(y0_16, target_16)
    y_alt = y_alt_16.to(torch.float32)
    mid = 0.5 * (y0 + y_alt)
    ulp = (y_alt - y0).abs()
    valid = torch.isfinite(x) & torch.isfinite(g) & (g != 0.0) & torch.isfinite(y_alt) & (ulp > 0.0)
    near_mid = valid & ((x - mid).abs() <= (0.5 * float(midpoint_band) * ulp))
    return torch.where(near_mid, y_alt_16, y0_16)


def _chunked_kl_tokens(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked forward KL per token [n_tok] in FP32."""
    hs = h_student.detach().reshape(-1, h_student.shape[-1]).to(torch.float32)
    ht = h_teacher.detach().reshape(-1, h_teacher.shape[-1]).to(torch.float32)
    w = lm_head_weight.detach().to(device=hs.device)
    d_model = hs.shape[-1]
    transposed = w.shape[1] != d_model
    n_tok = hs.shape[0]
    vocab = w.shape[1] if transposed else w.shape[0]
    csize = max(1, int(chunk_size))

    def _logits(h_mat: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        z = (h_mat @ wc.T) * float(output_multiplier)
        if final_logit_softcapping > 0.0:
            z = float(final_logit_softcapping) * torch.tanh(z / float(final_logit_softcapping))
        return z

    lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        lse_s = torch.logaddexp(lse_s, torch.logsumexp(_logits(hs, wc), dim=-1))
        lse_t = torch.logaddexp(lse_t, torch.logsumexp(_logits(ht, wc), dim=-1))

    kl = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        log_q = _logits(hs, wc) - lse_s.unsqueeze(-1)
        log_p = _logits(ht, wc) - lse_t.unsqueeze(-1)
        kl = kl + (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)
    return kl.clamp(min=0.0)


def _stats_from_kls(vec: torch.Tensor) -> dict[str, float]:
    v = vec.detach().reshape(-1).to(torch.float32)
    return {
        "mean": float(v.mean().item()),
        "med": float(v.median().item()),
        "p99": float(torch.quantile(v, 0.99).item()) if v.numel() > 1 else float(v.max().item()),
    }


def _collect_exl3_pre_head_hiddens(
    model_dir: Path,
    batches: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Run actual exllamav3 Model forward up to final mixer (pre-lm_head) on CPU/GPU."""
    from exllamav3 import Config, Model

    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    if torch.cuda.device_count() >= 2:
        model.load()
    else:
        model.load(device=device)
    hiddens: list[torch.Tensor] = []
    lm_head_w: torch.Tensor | None = None
    try:
        with torch.inference_mode():
            for batch in batches:
                ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(
                    dtype=torch.long, device="cpu"
                )
                h = model.forward(ids, params={"skip_lm_head": True})
                hiddens.append(h.detach().float().cpu())
            for mod in reversed(model.modules):
                if getattr(mod, "key", "") == "lm_head":
                    inner = getattr(mod, "inner", mod)
                    w = getattr(inner, "weight", None)
                    if isinstance(w, torch.Tensor):
                        lm_head_w = w.detach().to(torch.float16).cpu()
                    break
    finally:
        with suppress(RuntimeError, AttributeError):
            model.unload()
        with suppress(RuntimeError, AttributeError):
            cfg.stc.close()
    return hiddens, lm_head_w


def _load_cpu_ple_embeddings(
    model_dir: Path,
    cfg: TraitTrunkConfig,
    *,
    device: torch.device | str | None = None,
) -> tuple[dict[int, Callable[[torch.Tensor], torch.Tensor]], Callable[[], None]]:
    """Load exllamav3 PLE n-gram embedding tables (host/disk-streamed; dequant on target device)."""
    if not cfg.ple_layer_ids:

        def _empty_cleanup() -> None:
            return None

        return {}, _empty_cleanup
    from exllamav3 import Config, Model

    embed_dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    ex_cfg = Config.from_directory(str(model_dir))
    ex_model = Model.from_config(ex_cfg)
    loaded_embs: list[Any] = []
    ple_map: dict[int, Callable[[torch.Tensor], torch.Tensor]] = {}
    try:
        for mod in ex_model.modules:
            ple_emb = getattr(mod, "ple_embedding", None)
            if ple_emb is None:
                continue
            raw_idx = int(getattr(mod, "layer_idx", 0))
            layer_idx = -raw_idx - 1 if raw_idx < 0 else raw_idx
            # Packed table stays on disk/host RAM; only looked-up rows copy to embed_dev for ngram_dequant.
            ex_cfg.stc.begin_deferred_load()
            ple_emb.load(embed_dev)
            ex_cfg.stc.end_deferred_load()
            loaded_embs.append(ple_emb)

            def _make_lookup(pe: Any = ple_emb) -> Callable[[torch.Tensor], torch.Tensor]:
                def _lookup(token_history: torch.Tensor) -> torch.Tensor:
                    with torch.no_grad():
                        return pe.forward(token_history.to("cpu"), {})

                return _lookup

            ple_map[layer_idx] = _make_lookup(ple_emb)
    except Exception:
        for pe in loaded_embs:
            with suppress(RuntimeError, AttributeError):
                pe.unload()
        with suppress(RuntimeError, AttributeError):
            ex_cfg.stc.close()
        raise

    def _cleanup() -> None:
        for pe in loaded_embs:
            with suppress(RuntimeError, AttributeError):
                pe.unload()
        with suppress(RuntimeError, AttributeError):
            ex_cfg.stc.close()

    return ple_map, _cleanup


def _build_trait_runner_from_shards(
    root: Path,
    cfg: TraitTrunkConfig,
    shard_map: dict[str, str],
    primary_device: torch.device,
    *,
    compressed_linear_cls: type[nn.Module],
    slice_cols: int = 2048,
    multi_gpu: bool = True,
    ple_embeddings: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    use_grouped_moe: bool | None = None,
) -> tuple[
    nn.Embedding,
    nn.ModuleList,
    GatedResidualConnection,
    torch.Tensor,
    list[tuple[str, nn.Parameter, Callable[[], torch.Tensor], torch.dtype, bool, str]],
    list[torch.device],
    torch.device,
    int,
]:
    """Load native compressed-EXL3 Qwen4 runner directly from safetensors shards (no HF BF16)."""
    from safetensors import safe_open

    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _get_tensor(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_cache:
            with safe_open(str(root / rel), framework="pt", device="cpu") as sf:
                shard_cache[rel] = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
        return shard_cache[rel].get(key)

    def _find_prefix() -> str:
        if "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight" in shard_map:
            return "model.language_model"
        return "model"

    def _param_export(
        param: nn.Parameter,
        orig_shape: tuple[int, ...] | None = None,
    ) -> Callable[[], torch.Tensor]:
        def _export() -> torch.Tensor:
            if orig_shape is not None and tuple(param.shape) != orig_shape:
                return param.reshape(orig_shape)
            return param

        return _export

    prefix = _find_prefix()
    layer_devs, head_dev = _assign_layer_devices(
        cfg.num_layers, primary_device, multi_gpu=multi_gpu
    )
    # Trainable entries: (ckpt_key, param, export_fn, orig_dtype, is_rel_svh, group_tag)
    trainable: list[
        tuple[str, nn.Parameter, Callable[[], torch.Tensor], torch.dtype, bool, str]
    ] = []
    used_compressed = 0

    def _wrap_linear(
        key_prefix: str,
        target_dev: torch.device,
        *,
        group_tag: str = "dense",
    ) -> nn.Module:
        nonlocal used_compressed
        trellis = _get_tensor(f"{key_prefix}.trellis")
        suh = _get_tensor(f"{key_prefix}.suh")
        svh = _get_tensor(f"{key_prefix}.svh")
        if trellis is not None and suh is not None and svh is not None:
            k_bits = float(trellis.shape[2]) / 16.0
            mcg = f"{key_prefix}.mcg" in shard_map
            mul1 = (f"{key_prefix}.mul1" in shard_map) or (not mcg)
            bias_t = _get_tensor(f"{key_prefix}.bias")
            can_comp = _HAS_EXLLAMAV3_EXT and target_dev.type == "cuda"
            if can_comp:
                mod: Any = compressed_linear_cls(
                    trellis.to(target_dev),
                    svh.to(target_dev),
                    suh.to(target_dev),
                    bias_t.to(target_dev) if bias_t is not None else None,
                    k_bits=k_bits,
                    mcg=mcg,
                    mul1=mul1,
                    slice_cols=slice_cols,
                    train_suh=False,
                    train_bias=False,
                ).to(target_dev)
                used_compressed += 1
                trainable.append(
                    (
                        f"{key_prefix}.svh",
                        mod.svh_delta,
                        mod.effective_svh,
                        svh.dtype,
                        True,
                        group_tag,
                    )
                )
                return mod
        w = _get_tensor(f"{key_prefix}.weight")
        if w is None:
            raise KeyError(f"Missing EXL3 or dense weight for {key_prefix}")
        b = _get_tensor(f"{key_prefix}.bias")
        return _FrozenCastLinear(
            w.to(device=target_dev, dtype=torch.float16),
            b.to(device=target_dev, dtype=torch.float16) if b is not None else None,
        ).to(target_dev)

    emb_w = _get_tensor(f"{prefix}.embed_tokens.weight")
    if emb_w is None:
        raise KeyError(f"Missing embedding weight {prefix}.embed_tokens.weight")
    embed = nn.Embedding.from_pretrained(emb_w.to(torch.float16), freeze=True).to(layer_devs[0])

    blocks = nn.ModuleList()
    ple_map = ple_embeddings or {}
    for li in range(cfg.num_layers):
        l_dev = layer_devs[li]
        l_key = f"{prefix}.layers.{li}"
        ple_mod: PerLayerEmbeddingBlock | None = None
        if (li + 1) in cfg.ple_layer_ids:
            pk = f"{l_key}.ple"
            nk_w = _get_tensor(f"{pk}.norm_key.weight")
            nq_w = _get_tensor(f"{pk}.norm_query.weight")
            nc_w = _get_tensor(f"{pk}.norm_conv.weight")
            cw = _get_tensor(f"{pk}.conv1d.weight")
            if cw is None:
                cw = _get_tensor(f"{pk}.short_conv.weight")
            if nk_w is not None and nq_w is not None and nc_w is not None and cw is not None:
                ple_mod = PerLayerEmbeddingBlock(
                    hc_mult=cfg.hc_mult,
                    hidden_size=cfg.hidden_size,
                    rms_eps=cfg.rms_norm_eps,
                    conv_dilation=cfg.ngram_size,
                    key_proj=_wrap_linear(f"{pk}.key_proj", l_dev, group_tag="dense"),
                    value_proj=_wrap_linear(f"{pk}.value_proj", l_dev, group_tag="dense"),
                    norm_key_w=nk_w.to(l_dev),
                    norm_query_w=nq_w.to(l_dev),
                    norm_conv_w=nc_w.to(l_dev),
                    conv_w=cw.to(l_dev),
                    ple_embedding_fn=ple_map.get(li),
                ).to(l_dev)
                for n_name, p_norm in (
                    ("norm_key", ple_mod.norm_key_w),
                    ("norm_query", ple_mod.norm_query_w),
                    ("norm_conv", ple_mod.norm_conv_w),
                ):
                    nk_key = f"{pk}.{n_name}.weight"
                    t_orig = _get_tensor(nk_key)
                    orig_dt = t_orig.dtype if t_orig is not None else torch.bfloat16
                    trainable.append(
                        (
                            nk_key,
                            p_norm,
                            _param_export(
                                p_norm, tuple(t_orig.shape) if t_orig is not None else None
                            ),
                            orig_dt,
                            False,
                            "norm",
                        )
                    )

        def _make_hc(
            site_key: str, use_combine: bool = True, _d: torch.device = l_dev
        ) -> GatedResidualConnection:
            nw = _get_tensor(f"{site_key}.hc_norm.weight")
            dw = _get_tensor(f"{site_key}.input_mix_weight_down.weight")
            uw = _get_tensor(f"{site_key}.input_mix_weight_up.weight")
            iw = _get_tensor(f"{site_key}.block_inject_weight.weight") if use_combine else None
            if nw is None or dw is None or uw is None:
                raise KeyError(f"Missing GatedResidual tensors under {site_key}")
            hc = GatedResidualConnection(
                hc_mult=cfg.hc_mult,
                hidden_size=cfg.hidden_size,
                rms_eps=cfg.rms_norm_eps,
                norm_w=nw.to(_d),
                down_w=dw.to(_d),
                up_w=uw.to(_d),
                inject_w=iw.to(_d) if iw is not None else None,
                use_combine=use_combine,
            ).to(_d)
            trainable.append(
                (
                    f"{site_key}.hc_norm.weight",
                    hc.norm_w,
                    _param_export(hc.norm_w, tuple(nw.shape)),
                    nw.dtype,
                    False,
                    "norm",
                )
            )
            return hc

        attn_hc = _make_hc(f"{l_key}.attn_hyper_connection", use_combine=True)
        mlp_hc = _make_hc(f"{l_key}.mlp_hyper_connection", use_combine=True)

        if cfg.layer_types[li] == "linear_attention":
            ak = f"{l_key}.linear_attn"
            cw_t = _get_tensor(f"{ak}.conv1d.weight")
            cb_t = _get_tensor(f"{ak}.conv1d.bias")
            al_t = _get_tensor(f"{ak}.A_log")
            db_t = _get_tensor(f"{ak}.dt_bias")
            nw_t = _get_tensor(f"{ak}.norm.weight")
            if cw_t is None or al_t is None or db_t is None or nw_t is None:
                raise KeyError(f"Missing GDN tensors under {ak}")
            attn_mod: nn.Module = GatedDeltaNetLayer(
                num_k_heads=cfg.linear_num_key_heads,
                num_v_heads=cfg.linear_num_value_heads,
                k_head_dim=cfg.linear_key_head_dim,
                v_head_dim=cfg.linear_value_head_dim,
                rms_eps=cfg.rms_norm_eps,
                in_proj_qkv=_wrap_linear(f"{ak}.in_proj_qkv", l_dev, group_tag="dense"),
                in_proj_z=_wrap_linear(f"{ak}.in_proj_z", l_dev, group_tag="dense"),
                in_proj_b=_wrap_linear(f"{ak}.in_proj_b", l_dev, group_tag="dense"),
                in_proj_a=_wrap_linear(f"{ak}.in_proj_a", l_dev, group_tag="dense"),
                out_proj=_wrap_linear(f"{ak}.out_proj", l_dev, group_tag="dense"),
                conv1d_w=cw_t.to(l_dev),
                conv1d_bias=cb_t.to(l_dev) if cb_t is not None else None,
                a_log=al_t.to(l_dev),
                dt_bias=db_t.to(l_dev),
                norm_w=nw_t.to(l_dev),
                gate_activation=cfg.output_gate_type,
            ).to(l_dev)
            assert isinstance(attn_mod, GatedDeltaNetLayer)
            trainable.append(
                (
                    f"{ak}.norm.weight",
                    attn_mod.norm_w,
                    _param_export(attn_mod.norm_w, tuple(nw_t.shape)),
                    nw_t.dtype,
                    False,
                    "norm",
                )
            )
        else:
            ak = f"{l_key}.self_attn"
            qn_t = _get_tensor(f"{ak}.q_norm.weight")
            kn_t = _get_tensor(f"{ak}.k_norm.weight")
            if qn_t is None or kn_t is None:
                raise KeyError(f"Missing QSA attention norm tensors under {ak}")
            indexer: SparseIndexerLite | None = None
            idx_k = f"{ak}.indexer"
            iqn_t = _get_tensor(f"{idx_k}.q_layernorm.weight")
            ikn_t = _get_tensor(f"{idx_k}.k_layernorm.weight")
            if iqn_t is not None and ikn_t is not None:
                idx_proj = _wrap_linear(f"{idx_k}.index_qk_proj", l_dev, group_tag="dense")
                indexer = SparseIndexerLite(
                    n_heads=cfg.indexer_n_heads,
                    head_dim=cfg.indexer_head_dim,
                    token_budget=cfg.indexer_budget,
                    compress_ratio=cfg.indexer_compress_ratio,
                    rms_eps=cfg.rms_norm_eps,
                    index_qk_proj=idx_proj,
                    q_norm_w=iqn_t.to(l_dev),
                    k_norm_w=ikn_t.to(l_dev),
                ).to(l_dev)
            attn_mod = QuerySparseAttentionLayer(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                rms_eps=cfg.rms_norm_eps,
                q_proj=_wrap_linear(f"{ak}.q_proj", l_dev, group_tag="dense"),
                k_proj=_wrap_linear(f"{ak}.k_proj", l_dev, group_tag="dense"),
                v_proj=_wrap_linear(f"{ak}.v_proj", l_dev, group_tag="dense"),
                o_proj=_wrap_linear(f"{ak}.o_proj", l_dev, group_tag="dense"),
                q_norm_w=qn_t.to(l_dev),
                k_norm_w=kn_t.to(l_dev),
                qsa_indexer=indexer,
                sparse_threshold=cfg.sparse_threshold,
            ).to(l_dev)
            trainable.append(
                (
                    f"{ak}.q_norm.weight",
                    attn_mod.q_norm_w,
                    _param_export(attn_mod.q_norm_w, tuple(qn_t.shape)),
                    qn_t.dtype,
                    False,
                    "norm",
                )
            )
            trainable.append(
                (
                    f"{ak}.k_norm.weight",
                    attn_mod.k_norm_w,
                    _param_export(attn_mod.k_norm_w, tuple(kn_t.shape)),
                    kn_t.dtype,
                    False,
                    "norm",
                )
            )

        mk = f"{l_key}.mlp"
        if cfg.use_moe:
            router_w = _get_tensor(f"{mk}.gate.weight")
            if router_w is None:
                raise KeyError(f"Missing MoE router weight {mk}.gate.weight")

            def _can_group_experts(
                _mk: str = mk, _l_dev: torch.device = l_dev
            ) -> tuple[bool, bool]:
                """Return (eligible, is_packed_exl3)."""
                if use_grouped_moe is False or cfg.num_experts <= 0:
                    return False, False
                all_packed = True
                all_dense = True
                for e_idx in range(cfg.num_experts):
                    for p_name in ("gate_proj", "up_proj", "down_proj"):
                        kp = f"{_mk}.experts.{e_idx}.{p_name}"
                        if f"{kp}.bias" in shard_map:
                            return False, False
                        has_p = (
                            f"{kp}.trellis" in shard_map
                            and f"{kp}.suh" in shard_map
                            and f"{kp}.svh" in shard_map
                        )
                        has_d = f"{kp}.weight" in shard_map
                        all_packed = all_packed and has_p
                        all_dense = all_dense and has_d
                if all_packed:
                    auto_ok = _HAS_RECONSTRUCT_HAD_BATCH and _l_dev.type == "cuda"
                    if not (auto_ok or use_grouped_moe is True):
                        return False, False
                    t0 = _get_tensor(f"{_mk}.experts.0.gate_proj.trellis")
                    t1 = _get_tensor(f"{_mk}.experts.0.down_proj.trellis")
                    if t0 is None or t1 is None:
                        return False, False
                    shapes_ok = (
                        t0.shape[0] * 16 % 128 == 0
                        and t0.shape[1] * 16 % 128 == 0
                        and t1.shape[0] * 16 % 128 == 0
                        and t1.shape[1] * 16 % 128 == 0
                    )
                    return shapes_ok, True
                if use_grouped_moe is True and all_dense:
                    return True, False
                return False, False

            can_group, grp_is_packed = _can_group_experts()
            experts: list[DenseSwiGLUMLP] = []
            grouped_mod: GroupedMoEExperts | None = None
            if can_group:
                grp_projs: dict[str, EXL3GroupedProjection] = {}
                for p_name in ("gate_proj", "up_proj", "down_proj"):
                    if grp_is_packed:
                        t_list: list[torch.Tensor] = []
                        svh_list: list[torch.Tensor] = []
                        suh_list: list[torch.Tensor] = []
                        kb_list: list[float] = []
                        mcg_list: list[bool] = []
                        mul1_list: list[bool] = []
                        row_keys: list[str] = []
                        orig_dt = torch.float16
                        for e_idx in range(cfg.num_experts):
                            kp = f"{mk}.experts.{e_idx}.{p_name}"
                            tr = _get_tensor(f"{kp}.trellis")
                            su = _get_tensor(f"{kp}.suh")
                            sv = _get_tensor(f"{kp}.svh")
                            assert tr is not None and su is not None and sv is not None
                            if e_idx == 0:
                                orig_dt = sv.dtype
                            t_list.append(tr)
                            suh_list.append(su)
                            svh_list.append(sv)
                            kb_list.append(float(tr.shape[2]) / 16.0)
                            mcg_flag = f"{kp}.mcg" in shard_map
                            mcg_list.append(mcg_flag)
                            mul1_list.append((f"{kp}.mul1" in shard_map) or (not mcg_flag))
                            row_keys.append(f"{kp}.svh")
                        g_proj = EXL3GroupedProjection(
                            t_list,
                            svh_list,
                            suh_list,
                            k_bits_list=kb_list,
                            mcg_list=mcg_list,
                            mul1_list=mul1_list,
                            is_rotated=True,
                            row_keys=row_keys,
                            device=l_dev,
                        )
                        used_compressed += cfg.num_experts
                        stack_key = f"{mk}.experts.{p_name}.svh_grouped"
                        exp_fn = g_proj.effective_svh
                        exp_fn_wrapped: Callable[[], torch.Tensor]

                        def _make_grouped_export(
                            _fn: Callable[[], torch.Tensor] = exp_fn,
                            _rk: tuple[str, ...] = tuple(row_keys),
                        ) -> Callable[[], torch.Tensor]:
                            def _export() -> torch.Tensor:
                                return _fn()

                            _export._row_keys = _rk  # type: ignore[attr-defined]
                            return _export

                        exp_fn_wrapped = _make_grouped_export()
                        trainable.append(
                            (stack_key, g_proj.svh_delta, exp_fn_wrapped, orig_dt, True, "expert")
                        )
                    else:
                        w_list: list[torch.Tensor] = []
                        svh_list = []
                        suh_list = []
                        for e_idx in range(cfg.num_experts):
                            kp = f"{mk}.experts.{e_idx}.{p_name}"
                            w_t = _get_tensor(f"{kp}.weight")
                            assert w_t is not None
                            w_kn = w_t.to(torch.float32).T.contiguous()
                            w_list.append(w_kn)
                            suh_list.append(torch.ones((w_kn.shape[0],), dtype=torch.float32))
                            svh_list.append(torch.ones((w_kn.shape[1],), dtype=torch.float32))
                        g_proj = EXL3GroupedProjection(
                            w_list,
                            svh_list,
                            suh_list,
                            is_rotated=False,
                            device=l_dev,
                        )
                    grp_projs[p_name] = g_proj
                grouped_mod = GroupedMoEExperts(
                    gate_proj=grp_projs["gate_proj"],
                    up_proj=grp_projs["up_proj"],
                    down_proj=grp_projs["down_proj"],
                )
            else:
                for e_idx in range(cfg.num_experts):
                    ek = f"{mk}.experts.{e_idx}"
                    experts.append(
                        DenseSwiGLUMLP(
                            gate_proj=_wrap_linear(f"{ek}.gate_proj", l_dev, group_tag="expert"),
                            up_proj=_wrap_linear(f"{ek}.up_proj", l_dev, group_tag="expert"),
                            down_proj=_wrap_linear(f"{ek}.down_proj", l_dev, group_tag="expert"),
                        )
                    )
            shared_mlp: DenseSwiGLUMLP | None = None
            sh_gate_w: torch.Tensor | None = None
            if (
                f"{mk}.shared_expert.gate_proj.trellis" in shard_map
                or f"{mk}.shared_expert.gate_proj.weight" in shard_map
            ):
                sk = f"{mk}.shared_expert"
                shared_mlp = DenseSwiGLUMLP(
                    gate_proj=_wrap_linear(f"{sk}.gate_proj", l_dev, group_tag="dense"),
                    up_proj=_wrap_linear(f"{sk}.up_proj", l_dev, group_tag="dense"),
                    down_proj=_wrap_linear(f"{sk}.down_proj", l_dev, group_tag="dense"),
                )
                sh_gate_w = _get_tensor(f"{mk}.shared_expert_gate.weight")
            mlp_mod: nn.Module = MoEMLPBlock(
                router_w=router_w.to(l_dev),
                top_k=cfg.num_experts_per_tok,
                experts=experts,
                shared_expert=shared_mlp,
                shared_expert_gate_w=sh_gate_w.to(l_dev) if sh_gate_w is not None else None,
                grouped_experts=grouped_mod,
            ).to(l_dev)
        else:
            mlp_mod = DenseSwiGLUMLP(
                gate_proj=_wrap_linear(f"{mk}.gate_proj", l_dev, group_tag="dense"),
                up_proj=_wrap_linear(f"{mk}.up_proj", l_dev, group_tag="dense"),
                down_proj=_wrap_linear(f"{mk}.down_proj", l_dev, group_tag="dense"),
            ).to(l_dev)

        blocks.append(
            TraitDecoderBlock(
                attn_hc=attn_hc,
                attn=attn_mod,
                mlp_hc=mlp_hc,
                mlp=mlp_mod,
                ple=ple_mod,
            )
        )

    final_key = f"{prefix}.hyper_connection_mixer"
    fnw = _get_tensor(f"{final_key}.hc_norm.weight")
    fdw = _get_tensor(f"{final_key}.input_mix_weight_down.weight")
    fuw = _get_tensor(f"{final_key}.input_mix_weight_up.weight")
    if fnw is None or fdw is None or fuw is None:
        raise KeyError(f"Missing final hyper_connection_mixer tensors under {final_key}")
    final_mixer = GatedResidualConnection(
        hc_mult=cfg.hc_mult,
        hidden_size=cfg.hidden_size,
        rms_eps=cfg.rms_norm_eps,
        norm_w=fnw.to(head_dev),
        down_w=fdw.to(head_dev),
        up_w=fuw.to(head_dev),
        inject_w=None,
        use_combine=False,
    ).to(head_dev)
    trainable.append(
        (
            f"{final_key}.hc_norm.weight",
            final_mixer.norm_w,
            _param_export(final_mixer.norm_w, tuple(fnw.shape)),
            fnw.dtype,
            False,
            "norm",
        )
    )

    lm_head_w = _get_tensor("lm_head.weight")
    if lm_head_w is None:
        lm_head_w = emb_w
    lm_head_w = lm_head_w.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    shard_cache.clear()
    gc.collect()
    return embed, blocks, final_mixer, lm_head_w, trainable, layer_devs, head_dev, used_compressed


def _resolve_trait_runtime_batching(
    dev: torch.device,
    grad_accum: int,
    micro_batch_size: int | None,
    checkpoint_stride: int | None,
    use_checkpoint: bool,
    *,
    free_vram_gib: float | None = None,
) -> tuple[int, int]:
    """Choose lossless microbatch size and checkpoint stride from available VRAM."""
    accum = max(1, int(grad_accum))
    free_gib = 0.0
    if free_vram_gib is not None:
        free_gib = float(free_vram_gib)
    elif dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            free_gib = float(free_bytes) / float(1024**3)
        except RuntimeError:
            free_gib = 0.0

    if micro_batch_size is not None:
        mbs = max(1, min(accum, int(micro_batch_size)))
    elif dev.type == "cuda" or free_vram_gib is not None:
        if free_gib >= 38.0:
            mbs = min(accum, 4)
        elif free_gib >= 20.0:
            mbs = min(accum, 2)
        else:
            mbs = 1
    else:
        mbs = 1

    if not use_checkpoint:
        stride = 0
    elif checkpoint_stride is not None:
        stride = max(1, int(checkpoint_stride))
    elif mbs == 1 and free_gib >= 24.0:
        stride = 2
    else:
        stride = 1
    return mbs, stride
