"""Device selection, footprint/preflight planning, doctor, verify, and hout preparation."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import pickle
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from ..allocate import (
    default_allowed_bits,
)
from ..bench.verify_metrics import evaluate_red_flags
from ..core.config import EFFORT_PRESETS, normalize_effort
from ..core.contract import (
    inspect_model_topology,
    min_cal_seqlen,
    read_safetensors_header,
    validate_export_contract,
)
from ..core.pool import probe_host
from ..core.specs import (
    POLISH_AUTO_MAX_BPW,
    POLISH_HARD_DISABLE_BPW,
    ArchTrait,
    DiagReport,
    HostProfile,
    ModelTopology,
    QuantJobConfig,
    parse_device_indices,
    resolve_polish_auto_action,
)

_DECODER_LINEAR_SUFFIXES = ("_proj.weight", ".w1.weight", ".w2.weight", ".w3.weight")
_DFLASH_DRAFT_TOP_LINEAR_KEYS = ("fc.weight", "encoder.fc.weight")
_DFLASH_DRAFT_LAYER_LINEAR_SUFFIXES = (".kernel_projection.weight",)


def parse_primary_device(devices: str | None) -> str:
    """Return the primary torch device string matching -d/--devices."""
    if not torch.cuda.is_available():
        return "cpu"
    idx = parse_device_indices(devices)[0]
    if 0 <= idx < torch.cuda.device_count():
        return f"cuda:{idx}"
    return "cuda:0"


def _select_hf_device_map(devices: str | None) -> Any:
    """Restrict AutoModelForCausalLM loading to the requested -d/--devices list."""
    if not torch.cuda.is_available():
        return {"": "cpu"}
    idxs = [i for i in parse_device_indices(devices) if 0 <= i < torch.cuda.device_count()]
    if not idxs:
        return {"": "cuda:0"}
    if len(idxs) == 1:
        return {"": f"cuda:{idxs[0]}"}
    # Restrict multi-GPU placement to the selected device indices (plus CPU overflow if needed).
    return "auto"


def _cal_cache_key(cal_data: Path | None) -> str:
    """Build a stable cache key separating stock calibration from user/SC traces."""
    if cal_data is None:
        return "stock"
    p = Path(cal_data)
    if not p.is_file():
        return f"missing:{p}"
    st = p.stat()
    return f"file:{p.resolve()}:{st.st_size}:{int(st.st_mtime)}"


def _hout_cache_valid(hout_dir: Path, expected_cal_key: str) -> bool:
    if not hout_dir.is_dir() or not any(hout_dir.glob("*.safetensors")):
        return False
    meta_path = hout_dir / "_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("cal_key") == expected_cal_key and int(meta.get("count", 0)) > 0
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _write_hout_meta(hout_dir: Path, cal_key: str, *, one_sided: bool) -> int:
    count = sum(1 for _ in hout_dir.glob("*.safetensors"))
    if count > 0:
        meta = {"cal_key": cal_key, "count": count, "one_sided": bool(one_sided)}
        (hout_dir / "_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return count


_LAYER_IDX_HDR_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def estimate_model_footprint(
    model_dir: Path | str,
    *,
    target_bpw: float = 4.0,
    head_bits: float = 6.0,
    embed_bits: int = 16,
    topo: ModelTopology | None = None,
) -> dict[str, Any]:
    """Estimate BF16 size, per-layer peak, and output EXL3 size from safetensors headers (0 VRAM)."""
    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shard_files = sorted({root / str(v) for v in wmap.values()})
        except Exception:
            shard_files = sorted(root.glob("*.safetensors"))
    else:
        shard_files = sorted(root.glob("*.safetensors"))

    existing_shards = [p for p in shard_files if p.is_file()]
    if not existing_shards:
        return {
            "has_weights": False,
            "total_params": 0,
            "bf16_gb": 0.0,
            "max_layer_bf16_gb": 0.0,
            "head_bf16_gb": 0.0,
            "embed_bf16_gb": 0.0,
            "decoder_linear_count": 0,
            "decoder_linear_numel": 0,
            "tensor_numels": {},
            "est_exl3_gb": 0.0,
        }

    total_params = 0
    layer_bytes: dict[int, int] = {}
    head_bytes = 0
    embed_bytes = 0
    tensor_numels: dict[str, int] = {}
    seen_keys: set[str] = set()
    is_dflash_draft = bool(topo is not None and topo.is_dflash_draft)

    for shard in existing_shards:
        try:
            header, _ = read_safetensors_header(shard)
        except (OSError, ValueError, TypeError, KeyError):
            continue
        for key, meta in header.items():
            if key == "__metadata__" or key in seen_keys:
                continue
            seen_keys.add(key)
            shape = meta.get("shape", ())
            dtype_str = str(meta.get("dtype", "BF16")).upper()
            numel = math.prod(int(d) for d in shape) if shape else 0
            total_params += numel
            if dtype_str == "U8" and key.endswith(".weight"):
                b_raw = numel
                b_bf16 = numel * 4  # packed MXFP4: 2 weights per byte
            elif dtype_str in ("F8_E4M3", "F8_E5M2"):
                b_raw = numel
                b_bf16 = numel * 2
            elif dtype_str == "F32":
                b_raw = numel * 4
                b_bf16 = numel * 2
            else:
                b_raw = numel * 2
                b_bf16 = numel * 2
            _ = b_raw
            m = _LAYER_IDX_HDR_RE.search(key)
            if m and not any(
                s in key
                for s in (
                    "vision_encoder",
                    "vision_tower",
                    "visual.",
                    "mtp",
                    "dfly_layers",
                    "dfly.",
                )
            ):
                l_idx = int(m.group(1))
                layer_bytes[l_idx] = layer_bytes.get(l_idx, 0) + b_bf16
            if "lm_head" in key or key in ("output.weight", "output.bias"):
                head_bytes += b_bf16
            if "embed_tokens" in key or "tok_embeddings" in key:
                embed_bytes += b_bf16
            if (
                len(shape) == 2
                and not any(
                    s in key
                    for s in (
                        "vision_tower",
                        "vision_encoder",
                        "visual.",
                        "multi_modal_projector",
                        "mtp_layers",
                        "mtp.",
                        "dfly_layers",
                        "dfly.",
                        ".beta_proj.",
                        ".decay_proj.",
                        ".indexer_weights_proj.",
                        ".indexer_wq_b.",
                        ".indexer_wk.",
                    )
                )
                and (
                    (
                        m is not None
                        and (
                            key.endswith(_DECODER_LINEAR_SUFFIXES)
                            or key.endswith(
                                (
                                    ".shared_w1.weight",
                                    ".shared_w2.weight",
                                    ".routed_expert_down_proj.weight",
                                    ".routed_expert_up_proj.weight",
                                    ".o_gate_proj.weight",
                                    ".linear_qkv.weight",
                                    ".linear_proj.weight",
                                    ".linear_fc1.weight",
                                    ".linear_fc2.weight",
                                )
                            )
                        )
                    )
                    or (
                        is_dflash_draft
                        and (
                            key in _DFLASH_DRAFT_TOP_LINEAR_KEYS
                            or (m is not None and key.endswith(_DFLASH_DRAFT_LAYER_LINEAR_SUFFIXES))
                        )
                    )
                )
            ):
                tensor_numels[key[:-7]] = numel * 2 if dtype_str == "U8" else numel

    gib = float(1024**3)
    bf16_gb = round(total_params * 2 / gib, 2)
    max_layer_gb = round(max(layer_bytes.values(), default=0) / gib, 2)
    head_gb = round(head_bytes / gib, 2)
    embed_gb = round(embed_bytes / gib, 2)
    lin_numel = sum(tensor_numels.values())
    est_exl3_gb = round(
        (lin_numel * (float(target_bpw) + 0.15) / 8.0) / gib
        + embed_gb * (float(embed_bits) / 16.0)
        + head_gb * (float(head_bits) / 16.0),
        2,
    )
    return {
        "has_weights": True,
        "total_params": total_params,
        "bf16_gb": bf16_gb,
        "max_layer_bf16_gb": max_layer_gb,
        "head_bf16_gb": head_gb,
        "embed_bf16_gb": embed_gb,
        "decoder_linear_count": len(tensor_numels),
        "decoder_linear_numel": lin_numel,
        "tensor_numels": tensor_numels,
        "est_exl3_gb": est_exl3_gb,
    }


def _resolve_polish_auto_action_compat(
    bpw: float,
    *,
    gpu_only_fits: bool,
    compressed_exl3_fits: bool,
    stage5_mode: str,
) -> tuple[str, str]:
    """Call resolve_polish_auto_action, passing compressed_exl3_fits only if supported."""
    kw: dict[str, Any] = {
        "gpu_only_fits": gpu_only_fits,
        "stage5_mode": stage5_mode,
    }
    if "compressed_exl3_fits" in inspect.signature(resolve_polish_auto_action).parameters:
        kw["compressed_exl3_fits"] = compressed_exl3_fits
    return resolve_polish_auto_action(bpw, **kw)


def plan_preflight(
    cfg: QuantJobConfig,
    topo: ModelTopology,
    host: HostProfile,
    footprint: dict[str, Any],
) -> dict[str, Any]:
    """Compute a 0-VRAM preflight plan and detect graceful auto-degrades before loading weights."""
    effort = normalize_effort(cfg.effort)
    sel_idxs = parse_device_indices(cfg.devices)
    gpu_by_idx = {g.index: g for g in host.gpus}
    selected_gpus = [gpu_by_idx[i] for i in sel_idxs if i in gpu_by_idx]
    selected_vram_gb = sum(
        (g.vram_free_gb if g.vram_free_gb > 0.0 else g.vram_gb) for g in selected_gpus
    )
    ram_avail_gb = host.ram_available_gb if host.ram_available_gb > 0.0 else host.ram_gb
    bf16_gb = float(footprint.get("bf16_gb", 0.0))
    est_exl3_gb = float(footprint.get("est_exl3_gb", 0.0))
    adjoint_req_gb = round(1.08 * bf16_gb + 4.0, 2) if bf16_gb > 0.0 else 0.0
    max_layer_gb = float(footprint.get("max_layer_bf16_gb", 0.0))
    head_gb = float(footprint.get("head_bf16_gb", 0.0))
    embed_gb = float(footprint.get("embed_bf16_gb", 0.0))
    eff_layer_gb = (
        max_layer_gb
        if max_layer_gb > 0.0
        else (bf16_gb / max(int(topo.num_layers), 1) if bf16_gb > 0.0 else 0.0)
    )
    stream_vram_req_gb = (
        round(max(eff_layer_gb, embed_gb) + head_gb + 3.0, 2) if bf16_gb > 0.0 else 0.0
    )
    stream_ram_req_gb = 4.0 if bf16_gb > 0.0 else 0.0
    gpu_only_fits = (not footprint.get("has_weights")) or (selected_vram_gb >= adjoint_req_gb)
    compressed_exl3_fits = (not footprint.get("has_weights")) or (
        est_exl3_gb > 0.0 and selected_vram_gb >= (1.15 * est_exl3_gb + 4.0)
    )
    stream_fits = (not footprint.get("has_weights")) or (
        selected_vram_gb >= stream_vram_req_gb and ram_avail_gb >= stream_ram_req_gb
    )
    bf16_fits = gpu_only_fits or stream_fits
    hout_mode = "resident" if gpu_only_fits else ("streamed" if stream_fits else "skip")

    prep_root_pf = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    adj_hout_pf = prep_root_pf / "hout_diag"
    has_cached_hout_pf = (
        adj_hout_pf.is_dir()
        and any(adj_hout_pf.glob("*.safetensors"))
        and (
            cfg.prep_dir is not None
            or (prep_root_pf / "block_kl.json").is_file()
            or (adj_hout_pf / "_meta.json").is_file()
        )
    )
    auto_degrades: list[str] = []
    if effort == "fast":
        hout_action = "skip (effort=fast)"
        if cfg.hessians_dir is not None:
            hout_action = f"use {cfg.hessians_dir}"
    elif cfg.hessians_dir is not None:
        hout_action = f"use {cfg.hessians_dir}"
    elif has_cached_hout_pf:
        hout_action = f"use cached {adj_hout_pf}"
    elif not cfg.enable_adjoint_alloc:
        hout_action = "disabled (--no-auto-hout)"
    elif not footprint.get("has_weights"):
        hout_action = "skip (no base safetensors)"
    elif hout_mode == "skip":
        hout_action = "skip (auto-degraded: insufficient VRAM+RAM)"
        auto_degrades.append(
            f"auto hout_diag needs ~{stream_vram_req_gb:.1f} GB VRAM + ~{stream_ram_req_gb:.1f} GB RAM "
            f"(have {selected_vram_gb:.1f} GB VRAM, {ram_avail_gb:.1f} GB RAM)"
        )
    elif hout_mode == "streamed":
        cal_src = "respects -cd" if cfg.cal_data else "standard_cal_data"
        hout_action = (
            f"auto 1-pass Fisher (layer-streamed, ~{stream_vram_req_gb:.1f} GB VRAM, {cal_src})"
        )
    else:
        hout_action = (
            "auto 1-pass Fisher (respects -cd)"
            if cfg.cal_data
            else "auto 1-pass Fisher (standard_cal_data)"
        )

    stream_tag = " (layer-streamed)" if hout_mode == "streamed" else ""
    if cfg.recipe_path is not None:
        recipe_action = f"user recipe ({cfg.recipe_path})"
    elif effort == "max":
        prep_root = cfg.prep_dir or (cfg.work_dir / "prep")
        alloc_mode = str(getattr(cfg, "alloc_mode", "auto")).lower()
        shaped_json = prep_root / "shaped_sens.json"
        if shaped_json.is_file():
            recipe_action = f"2-pt LDLQ-shaped MILP (cached {shaped_json})"
        elif (prep_root / "block_kl.json").is_file() and (prep_root / "hout_diag").is_dir():
            recipe_action = f"two-level Block-KL MILP (cached {prep_root})"
        elif (
            alloc_mode in ("auto", "shaped")
            and bf16_fits
            and footprint.get("has_weights")
            and (alloc_mode == "shaped" or not (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir())
        ):
            recipe_action = (
                f"2-pt LDLQ-shaped MILP{stream_tag} (probe-free, 0 GB disk -> {shaped_json})"
            )
        elif (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir() and bf16_fits:
            recipe_action = f"two-level Block-KL MILP{stream_tag} (probe={prep_root / f'probe_{cfg.probe_bpw:g}bpw'})"
        elif bf16_fits and footprint.get("has_weights"):
            recipe_action = f"two-level Block-KL MILP{stream_tag} (auto-builds probe_{cfg.probe_bpw:g}bpw once -> {prep_root})"
        else:
            recipe_action = "0-VRAM MoE hybrid" if topo.is_moe else "0-VRAM launch recipe"
    elif (
        effort == "fast"
        or not cfg.enable_adjoint_alloc
        or not bf16_fits
        or not footprint.get("has_weights")
    ):
        recipe_action = "0-VRAM MoE hybrid" if topo.is_moe else "0-VRAM launch recipe"
    else:
        recipe_action = f"1-pass Fisher MILP{stream_tag}"

    if cfg.polish_mode == "off":
        polish_action = "off"
    elif cfg.polish_mode == "ridge":
        polish_action = "closed-form ridge (< 4 GB VRAM)"
    elif cfg.polish_mode == "auto":
        stage5_lbl = str(EFFORT_PRESETS[effort]["polish_stage5_mode"])
        auto_act, _auto_rsn = _resolve_polish_auto_action_compat(
            cfg.target_bpw,
            gpu_only_fits=gpu_only_fits,
            compressed_exl3_fits=compressed_exl3_fits,
            stage5_mode=stage5_lbl,
        )
        if auto_act == "off":
            polish_action = f"auto -> off (bpw >= {POLISH_HARD_DISABLE_BPW:g})"
        elif auto_act == "ridge":
            polish_action = (
                "auto -> closed-form ridge (VRAM-safe fallback)"
                if cfg.target_bpw <= POLISH_AUTO_MAX_BPW
                else "auto -> closed-form ridge (< 4 GB VRAM)"
            )
        else:
            polish_action = f"auto -> Stage 5 ({auto_act}) with ridge fallback"
    else:
        polish_action = f"Stage 5 ({cfg.polish_mode})"

    if footprint.get("est_exl3_gb", 0.0) > 0.0 and host.disk_free_gb > 0.0:
        disk_req = 2.2 * float(footprint["est_exl3_gb"]) + 5.0
        if host.disk_free_gb < disk_req:
            auto_degrades.append(
                f"low disk free: {host.disk_free_gb:.1f} GB (recommended >= {disk_req:.1f} GB)"
            )

    return {
        "arch": topo.arch,
        "effort": effort,
        "target_bpw": float(cfg.target_bpw),
        "head_bits": cfg.head_bits,
        "devices": cfg.devices,
        "bf16_gb": bf16_gb,
        "est_exl3_gb": est_exl3_gb,
        "selected_gpus": [
            {"index": g.index, "name": g.name, "vram_gb": g.vram_gb, "vram_free_gb": g.vram_free_gb}
            for g in selected_gpus
        ],
        "selected_vram_gb": round(selected_vram_gb, 2),
        "ram_available_gb": round(ram_avail_gb, 2),
        "disk_free_gb": round(host.disk_free_gb, 2),
        "bf16_fits": bf16_fits,
        "gpu_only_fits": gpu_only_fits,
        "compressed_exl3_fits": compressed_exl3_fits,
        "stream_fits": stream_fits,
        "stream_vram_req_gb": stream_vram_req_gb,
        "hout_mode": hout_mode,
        "hout_action": hout_action,
        "recipe_action": recipe_action,
        "polish_action": polish_action,
        "auto_degrades": auto_degrades,
    }


def format_preflight_banner(plan: dict[str, Any]) -> str:
    """Format a compact, readable preflight summary for stderr."""
    gpu_desc = (
        ", ".join(
            f"{g['index']}:{g['name']} ({g['vram_gb']:.0f} GB)"
            for g in plan.get("selected_gpus", [])
        )
        or "CPU"
    )
    hb_txt = "recipe" if plan.get("head_bits") is None else f"{plan['head_bits']:g}"
    lines = [
        f"[pack-llama] {plan['arch']} (BF16 ~{plan['bf16_gb']:.1f} GB) -> {plan['target_bpw']:g} bpw (hb={hb_txt}) | effort={plan['effort']}",
        f"[pack-llama] host: {gpu_desc} | RAM avail {plan['ram_available_gb']:.1f} GB | disk free {plan['disk_free_gb']:.1f} GB",
        f"[pack-llama] plan: hout={plan['hout_action']} | recipe={plan['recipe_action']} | polish={plan['polish_action']}",
    ]
    for msg in plan.get("auto_degrades", []):
        lines.append(f"[pack-llama] note: {msg}")
    return "\n".join(lines)


def stamp_provenance(out_dir: Path | str, *, extra: dict[str, Any] | None = None) -> Path:
    """Stamp pack_llama_v2 provenance into quantization_config.json without altering stock EXL3 fields."""
    from ..core.contract import stamp_provenance as _stamp_provenance

    return _stamp_provenance(out_dir, extra=extra)


def _trait_names(traits: ArchTrait) -> list[str]:
    return [
        flag.name for flag in ArchTrait if flag != ArchTrait.NONE and (traits & flag) and flag.name
    ]


def inspect_model(
    model_path: Path | str,
    *,
    profile_out: Path | str | None = None,
) -> dict[str, Any]:
    """Stage 1: inspect model topology, traits, and optional checkpoint geometry (0 VRAM)."""
    from ..core.geometry import inspect_checkpoint
    from ..core.traits import inspect_topology

    p = Path(model_path)
    try:
        topo = inspect_topology(p)
    except (
        Exception
    ):  # ignore: fall back to lightweight config topology when safetensors incomplete
        topo = inspect_model_topology(model_path)

    detected_traits = topo.traits
    layers_geo: list[dict[str, Any]] = []
    pinned_bf16: list[str] = []
    scan_summary: dict[str, int] = {}
    if p.is_dir():
        try:
            try:
                _, scanned = inspect_checkpoint(p, summary_out=scan_summary)
            except TypeError:
                _, scanned = inspect_checkpoint(p)
            for item in scanned:
                entry = {
                    "name": item.name,
                    "role": item.role,
                    "layer_idx": item.layer_idx,
                    "in_dim": item.in_dim,
                    "out_dim": item.out_dim,
                    "r_max": item.r_max,
                    "block_energy_ratio": item.block_energy_ratio,
                    "diag_ratio": item.diag_ratio,
                    "force_bf16": item.force_bf16,
                }
                layers_geo.append(entry)
                if item.force_bf16:
                    pinned_bf16.append(item.name)
        except Exception:
            layers_geo = []

    profile: dict[str, Any] = {
        "arch": topo.arch,
        "num_layers": topo.num_layers,
        "hidden_size": topo.hidden_size,
        "intermediate_size": topo.intermediate_size,
        "vocab_size": topo.vocab_size,
        "head_dim": topo.head_dim,
        "num_q_heads": topo.num_q_heads,
        "num_kv_heads": topo.num_kv_heads,
        "num_experts": topo.num_experts,
        "num_experts_per_tok": topo.num_experts_per_tok,
        "is_moe": topo.is_moe,
        "is_hybrid": topo.is_hybrid,
        "has_vision": topo.has_vision,
        "has_mtp": topo.has_mtp,
        "has_dfly_mtp": topo.has_dfly_mtp,
        "has_qsa_indexer": topo.has_qsa_indexer,
        "has_gdn_or_mamba": topo.has_gdn_or_mamba,
        "nope_layers": list(topo.nope_layers),
        "min_cal_seqlen": min_cal_seqlen(topo),
        "traits": _trait_names(detected_traits),
        "layers_scanned": len(layers_geo),
        "total_tensors": int(scan_summary.get("total_tensors", len(layers_geo))),
        "sampled_expert_tensors": int(scan_summary.get("sampled_expert_tensors", 0)),
        "skipped_metadata_tensors": int(scan_summary.get("skipped_metadata_tensors", 0)),
        "pinned_bf16": pinned_bf16,
        "layers": layers_geo,
    }
    if profile_out is not None:
        out_p = Path(profile_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return profile


def run_doctor(work_dir: Path | str = ".") -> dict[str, Any]:
    """Probe host GPUs, RAM, /dev/shm, disk, exllamav3, cuda_patch, Triton, and Xet readiness."""
    profile = probe_host(work_dir)
    exl3_spec = importlib.util.find_spec("exllamav3")
    has_exllamav3 = exl3_spec is not None
    from ..ldlq.ext_kernels import verify_cuda_patch

    viterbi_v2_ready = False
    if has_exllamav3:
        origin = getattr(exl3_spec, "origin", None)
        if origin:
            qdir = Path(origin).parent / "exllamav3_ext" / "quant"
            if qdir.is_dir():
                status = verify_cuda_patch(qdir)
                viterbi_v2_ready = bool(status) and all(status.values())

    triton_gather_ready = False
    if importlib.util.find_spec("triton") is not None:
        try:
            triton_lang = importlib.import_module("triton.language")
            triton_gather_ready = hasattr(triton_lang, "gather")
        except Exception:
            triton_gather_ready = False

    from importlib.metadata import PackageNotFoundError, version

    try:
        exl3_version = version("exllamav3")
    except PackageNotFoundError:
        exl3_version = "missing"

    ext_symbols: dict[str, bool] = {}
    ext_spec = importlib.util.find_spec("exllamav3_ext")
    if ext_spec is not None:
        try:
            ext_mod = importlib.import_module("exllamav3_ext")
            for sym in (
                "quantize_tiles",
                "dequantize_tiles",
                "bc_gemm",
                "hgemm",
                "reconstruct_had_slice",
                "reconstruct_had_batch",
                "hgemm_recon",
            ):
                ext_symbols[sym] = hasattr(ext_mod, sym)
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"[pack-llama] warn: could not import exllamav3_ext: {exc}", file=sys.stderr)

    ram_avail_gb = profile.ram_gb
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                ram_avail_gb = round(int(line.split()[1]) / float(1024**2), 2)
                break
    except (OSError, ValueError):
        ram_avail_gb = profile.ram_gb

    gpu_vram_gb = [g.vram_gb for g in profile.gpus]
    cuda_ver = torch.version.cuda or "cpu"
    warnings: list[str] = []
    if not has_exllamav3:
        warnings.append(
            "exllamav3 is not installed; quant/ladder/polish/draft subcommands require it"
        )
    if not torch.cuda.is_available():
        warnings.append("CUDA is not available; GPU quantization and parity tests are unavailable")
    if ram_avail_gb < 16.0:
        warnings.append(
            f"low available RAM ({ram_avail_gb:.1f} GB); large MoE models may hit swap or OOM"
        )
    if profile.disk_free_gb < 20.0:
        warnings.append(f"low free disk space ({profile.disk_free_gb:.1f} GB) in {work_dir}")

    return {
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "vram_gb": g.vram_gb,
                "compute_cap": g.compute_cap,
                "numa_node": g.numa_node,
                "tile_tps": g.tile_tps,
            }
            for g in profile.gpus
        ],
        "gpu_count": profile.gpu_count,
        "gpu_vram_gb": gpu_vram_gb,
        "ram_gb": profile.ram_gb,
        "ram_avail_gb": ram_avail_gb,
        "shm_free_gb": profile.shm_free_gb,
        "disk_free_gb": profile.disk_free_gb,
        "has_xet": profile.has_xet,
        "heterogeneous": profile.is_heterogeneous,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "cuda_version": cuda_ver,
        "has_exllamav3": has_exllamav3,
        "exllamav3_version": exl3_version,
        "exllamav3_ext_symbols": ext_symbols,
        "viterbi_v2_ready": viterbi_v2_ready,
        "triton_gather_ready": triton_gather_ready,
        "polish_acceleration": importlib.import_module(
            "pack_llama.polish.triton_kernels"
        ).polish_acceleration_status(),
        "warnings": warnings,
    }


def run_verify(
    out_dir: Path | str,
    *,
    base_config: Path | str | None = None,
    report: DiagReport | None = None,
    stock_wiki2_med: float | None = None,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Stage 6 verification: stock exllamav3 export contract + optional diagnostic red-flag gate."""
    topo = inspect_model_topology(base_config) if base_config is not None else None
    violations = validate_export_contract(
        out_dir,
        topo=topo,
        require_provenance=require_provenance,
    )
    qcfg_path = Path(out_dir) / "quantization_config.json"
    if qcfg_path.is_file():
        stage5 = json.loads(qcfg_path.read_text(encoding="utf-8")).get("pack_llama_stage5", {})
        if stage5.get("requested") and stage5.get("status") not in ("accepted", "rejected"):
            detail = stage5.get("exception_message") or stage5.get("reason")
            violations.append(
                f"stage5 polish was requested but did not complete "
                f"(status={stage5.get('status')}): {detail}"
            )
    red_flags = (
        evaluate_red_flags(report, stock_wiki2_med=stock_wiki2_med) if report is not None else []
    )
    passed = (not violations) and (not red_flags)
    return {
        "out_dir": str(out_dir),
        "contract_ok": not violations,
        "violations": violations,
        "red_flags": red_flags,
        "passed": passed,
    }


def _dedup_token_rows(rows: list[torch.Tensor]) -> list[torch.Tensor]:
    """Deduplicate exact token rows preserving first-seen order (prevents wrapped train/val leakage)."""
    seen: set[bytes] = set()
    unique: list[torch.Tensor] = []
    for row in rows:
        key = row.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def _load_cal_rows_only(
    cal_path: Path,
    *,
    max_len: int = 2048,
    max_rows: int | None = None,
    topo: ModelTopology | None = None,
    dedup: bool = True,
) -> list[torch.Tensor]:
    """Load calibration rows from safetensors respecting input_ids and optional lengths (no split)."""
    from safetensors.torch import load_file as _st_load

    eff_max_len = max(int(max_len), min_cal_seqlen(topo)) if topo is not None else int(max_len)
    cal_tensors = _st_load(str(cal_path))
    ids = cal_tensors.get("input_ids")
    if ids is None:
        ids = next(iter(cal_tensors.values()))
    lengths = cal_tensors.get("lengths")
    n_rows = int(ids.shape[0])
    rows: list[torch.Tensor] = []
    for i in range(n_rows):
        row_len = min(int(ids.shape[1]), eff_max_len)
        if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
            row_len = min(row_len, int(lengths[i].item()))
        if row_len >= 2:
            rows.append(ids[i : i + 1, :row_len].contiguous())
    if not rows:
        rows = [
            ids[i : i + 1, : min(int(ids.shape[1]), eff_max_len)].contiguous()
            for i in range(n_rows)
        ]
    if dedup:
        rows = _dedup_token_rows(rows)
    if max_rows is not None and max_rows > 0 and len(rows) > max_rows:
        rows = rows[:max_rows]
    return rows


def _load_cal_split_rows(
    cal_path: Path,
    *,
    max_len: int = 2048,
    max_rows: int | None = None,
    topo: ModelTopology | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load deduplicated calibration rows respecting input_ids/lengths and split train/val."""
    rows = _load_cal_rows_only(cal_path, max_len=max_len, max_rows=None, topo=topo, dedup=True)
    n_valid = len(rows)
    g_shuf = torch.Generator(device="cpu").manual_seed(2026)
    perm = torch.randperm(n_valid, generator=g_shuf).tolist()
    shuffled = [rows[idx] for idx in perm]
    if max_rows is not None and max_rows > 0 and len(shuffled) > max_rows:
        shuffled = shuffled[:max_rows]
    n_eff = len(shuffled)
    val_n = min(16, max(1, n_eff // 10))
    train_n = max(1, n_eff - val_n)
    return shuffled[:train_n], shuffled[train_n:]


def _load_cal_tmask_tensors(
    cal_data_path: Path | str | None,
    *,
    prompt_token_weight: float = 0.15,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Load (input_ids, effective_token_weights, lengths) when tmask or token_weights exist."""
    if cal_data_path is None:
        return None, None, None
    path = Path(cal_data_path)
    if not path.is_file() or path.suffix.lower() != ".safetensors":
        return None, None, None
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = set(sf.keys())
            raw_w = sf.get_tensor("token_weights") if "token_weights" in keys else None
            raw_m = (
                sf.get_tensor("tmask")
                if "tmask" in keys
                else (sf.get_tensor("assistant_mask") if "assistant_mask" in keys else None)
            )
            if raw_w is None and raw_m is None:
                return None, None, None
            cal_ids = sf.get_tensor("input_ids") if "input_ids" in keys else None
            cal_lens = sf.get_tensor("lengths") if "lengths" in keys else None
    except (OSError, RuntimeError, ValueError, SafetensorError):
        return None, None, None
    p_w = max(0.0, float(prompt_token_weight))
    if raw_w is not None and raw_m is None:
        eff_w = raw_w.detach().to(dtype=torch.float32)
    elif raw_m is not None and raw_w is None:
        m_f = raw_m.detach().to(dtype=torch.float32)
        eff_w = torch.where(m_f > 0.5, torch.ones_like(m_f), torch.full_like(m_f, p_w))
    else:
        assert raw_w is not None and raw_m is not None
        w_f = raw_w.detach().to(dtype=torch.float32)
        m_f = raw_m.detach().to(dtype=torch.float32)
        n0 = min(int(w_f.shape[0]), int(m_f.shape[0]))
        n1 = min(int(w_f.shape[1]), int(m_f.shape[1])) if w_f.ndim >= 2 and m_f.ndim >= 2 else -1
        if n1 >= 0:
            scale = torch.where(
                m_f[:n0, :n1] > 0.5,
                torch.ones_like(m_f[:n0, :n1]),
                torch.full_like(m_f[:n0, :n1], p_w),
            )
            eff_w = w_f[:n0, :n1] * scale
        else:
            scale = torch.where(m_f > 0.5, torch.ones_like(m_f), torch.full_like(m_f, p_w))
            eff_w = w_f * scale
    eff_w = torch.nan_to_num(eff_w, nan=1.0, posinf=1.0, neginf=0.0).clamp(min=0.0).contiguous()
    return cal_ids, eff_w, cal_lens


def _polish_data_sources(cfg: QuantJobConfig) -> tuple[Path | None, Path | None, Path | None]:
    """Resolve the existing (train, val, general_val) packs; an unset or missing one is None."""
    train, cal, val, general = (
        Path(p) if p and Path(p).is_file() else None
        for p in (cfg.polish_train_data, cfg.cal_data, cfg.polish_val_data, cfg.polish_general_val)
    )
    return train or cal, val, general


def describe_polish_rows(
    cfg: QuantJobConfig,
    train: list[torch.Tensor],
    val: list[torch.Tensor],
    general_val: list[torch.Tensor] | None,
) -> dict[str, dict[str, Any]]:
    """Source, row count and token count of each set `_load_polish_bundle` returned for `cfg`."""
    tr_src, va_src, gva_src = _polish_data_sources(cfg)
    train_from = str(tr_src) if tr_src is not None else "bundled"
    # Without both packs, val is held out of the train source; general val defaults to val rows.
    val_from = str(va_src) if tr_src is not None and va_src is not None else train_from
    general_from = str(gva_src) if gva_src is not None else val_from
    return {
        name: {
            "source": source if rows else None,
            "rows": len(rows or ()),
            "tokens": sum(int(r.numel()) for r in rows or ()),
        }
        for name, source, rows in (
            ("train", train_from, train),
            ("val", val_from, val),
            ("general_val", general_from, general_val),
        )
    }


def _load_polish_bundle(
    cfg: QuantJobConfig,
    *,
    max_len: int,
    max_rows: int | None = None,
    load_auto_fn: Any = None,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor] | None,
    list[str] | None,
    list[torch.Tensor] | None,
]:
    """Load lockstep (train, val, token_weights, row_pool_labels, general_val) for Stage-5 and EPTP."""
    from ..polish.loss_stream import load_cal_aligned_rows

    tr_src, va_src, gva_src = _polish_data_sources(cfg)

    tr_rows: list[torch.Tensor]
    va_rows: list[torch.Tensor]
    tr_w: list[torch.Tensor] | None = None
    tr_lbl: list[str] | None = None
    va_lbl: list[str] | None = None

    if tr_src is not None and va_src is not None:
        tr_rows, tr_w, _, tr_lbl = load_cal_aligned_rows(
            tr_src, max_len=max_len, max_rows=max_rows, dedup=True
        )
        va_rows, _, _, va_lbl = load_cal_aligned_rows(
            va_src, max_len=max_len, max_rows=None, dedup=True
        )
        print(
            f"[pack-llama] polish split: train={len(tr_rows)} "
            f"disjoint_val={len(va_rows)} ({va_src})",
            flush=True,
        )
    elif tr_src is not None:
        rows, w_all, _, lbl_all = load_cal_aligned_rows(
            tr_src, max_len=max_len, max_rows=None, dedup=True
        )
        g_shuf = torch.Generator(device="cpu").manual_seed(2026)
        perm = torch.randperm(len(rows), generator=g_shuf).tolist()
        if max_rows is not None and max_rows > 0 and len(perm) > max_rows:
            perm = perm[:max_rows]
        n_eff = len(perm)
        val_n = min(16, max(1, n_eff // 10))
        train_n = max(1, n_eff - val_n)
        tr_idx = perm[:train_n]
        va_idx = perm[train_n:]
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        tr_w = [w_all[i] for i in tr_idx] if w_all is not None else None
        tr_lbl = [lbl_all[i] for i in tr_idx] if lbl_all is not None else None
        va_lbl = [lbl_all[i] for i in va_idx] if lbl_all is not None else None
    else:
        n_auto = 32 if max_rows is None else min(32, max_rows)
        if load_auto_fn is None:
            from .convert_args import _load_auto_cal_rows as load_auto_fn
        rows = load_auto_fn(
            cfg.in_dir,
            None,
            max_rows=n_auto,
            max_cols=max_len,
            exclude_random_tail=True,
            shuffle_seed=2026,
        )
        val_n = min(8, max(1, len(rows) // 4))
        train_n = max(1, len(rows) - val_n)
        tr_rows, va_rows = rows[:train_n], rows[train_n:]

    gva_rows: list[torch.Tensor] | None = None
    if gva_src is not None:
        loaded_gva, _, _, _ = load_cal_aligned_rows(
            gva_src, max_len=max_len, max_rows=16, dedup=True
        )
        gva_rows = loaded_gva or None
    elif va_lbl is not None:
        extracted = [r for r, lbl in zip(va_rows, va_lbl, strict=False) if lbl == "web_prose"][:16]
        gva_rows = extracted or None

    return tr_rows, va_rows, tr_w, tr_lbl, gva_rows


def _build_two_level_from_cached_prep(
    prep_root: Path,
    footprint: dict[str, Any],
    target_bpw: float,
    *,
    head_bits: int,
    recipe_path: Path,
    probe_bpw: float,
    topo: ModelTopology | None = None,
) -> bool:
    """Compile a two-level MILP recipe from cached block_kl.json + hout_diag."""
    block_kl_path = prep_root / "block_kl.json"
    hout_dir = prep_root / "hout_diag"
    tensor_numels: dict[str, int] = dict(footprint.get("tensor_numels", {}))
    if not block_kl_path.is_file() or not hout_dir.is_dir() or not tensor_numels:
        return False

    from safetensors import safe_open

    from ..allocate import build_two_level_tensor_milp_recipe

    raw_bkl = json.loads(block_kl_path.read_text(encoding="utf-8"))
    bkl_map = raw_bkl.get("block_kl", raw_bkl)
    block_kl = {str(k): float(v) for k, v in bkl_map.items()}
    fisher_map: dict[str, float] = {}
    for fisher_cand in (hout_dir / "_fisher_sens.json", prep_root / "fisher_sens.json"):
        if fisher_cand.is_file():
            try:
                loaded_f = json.loads(fisher_cand.read_text(encoding="utf-8"))
                if isinstance(loaded_f, dict):
                    fisher_map = {str(k): float(v) for k, v in loaded_f.items()}
                    break
            except (OSError, ValueError, TypeError):
                continue
    hin_map: dict[str, torch.Tensor] = {}
    if not fisher_map:
        for hin_cand in sorted(prep_root.glob("hin_diag*.pt")):
            try:
                loaded = torch.load(str(hin_cand), map_location="cpu", weights_only=True)
                if isinstance(loaded, dict):
                    hin_map = {str(k): v for k, v in loaded.items() if isinstance(v, torch.Tensor)}
                    break
            except (OSError, RuntimeError, ValueError, TypeError, pickle.UnpicklingError):
                continue

    tensor_fisher_sens: dict[str, float] = {}
    for tname, numel in tensor_numels.items():
        if tname in fisher_map:
            tensor_fisher_sens[tname] = max(float(fisher_map[tname]), 1e-18)
            continue
        ho_mean = 1.0
        ho_path = hout_dir / f"{tname}.safetensors"
        if ho_path.is_file():
            with safe_open(str(ho_path), framework="pt", device="cpu") as f:
                if "hout_diag" in f.keys():  # noqa: SIM118
                    t_ho = f.get_tensor("hout_diag").float()
                    ho_mean = max(float(t_ho.abs().mean().item()), 1e-12)
        hi_mean = 1.0
        if tname in hin_map:
            hi_mean = max(float(hin_map[tname].float().abs().mean().item()), 1e-12)
        tensor_fisher_sens[tname] = max(ho_mean * hi_mean * float(numel), 1e-12)

    allowed_bits = default_allowed_bits(target_bpw)
    build_two_level_tensor_milp_recipe(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        target_bpw=float(target_bpw),
        probe_bpw=float(probe_bpw),
        head_bits=int(head_bits),
        allowed_bits=allowed_bits,
        topo=topo,
        out_path=recipe_path,
    )
    return recipe_path.is_file()


def _measure_hout_diag_with_fallback(
    in_dir: Path,
    batches: Sequence[torch.Tensor],
    *,
    hout_dir: Path,
    export_full_hout: bool,
    device: Any,
    use_streamed: bool = True,
    hf_device_map: Any | None = None,
) -> None:
    """Run adjoint hout_diag measurement, falling back to native exllamav3 when transformers lacks the arch."""
    from .. import allocate as _alloc

    hf_model: Any = None
    try:
        if use_streamed:
            _alloc.measure_adjoint_sensitivities_streamed(
                in_dir,
                batches,
                hout_dir=hout_dir,
                export_full_hout=export_full_hout,
                device=device,
            )
        else:
            hf_model = _alloc._load_hf_model_resident(
                in_dir,
                dtype=torch.bfloat16,
                device_map=hf_device_map if hf_device_map is not None else {"": str(device)},
                trust_remote_code=True,
            )
            if hasattr(hf_model, "gradient_checkpointing_enable"):
                hf_model.gradient_checkpointing_enable()
            _alloc.measure_adjoint_sensitivities(
                hf_model,
                batches,
                hout_dir=hout_dir,
                export_full_hout=export_full_hout,
            )
    except Exception as exc:
        if not _alloc._is_hf_arch_unsupported_error(exc):
            raise
        if hf_model is not None:
            del hf_model
            hf_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[pack-llama] transformers unsupported ({exc}); falling back to native exllamav3 hout_diag",
            file=sys.stderr,
        )
        _alloc.measure_hout_diag_exl3_native(
            in_dir,
            batches,
            hout_dir=hout_dir,
            device=device,
        )
    finally:
        if hf_model is not None:
            del hf_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def maybe_normalize_consolidated_input(
    in_dir: Path | str,
    work_dir: Path | str,
    *,
    log: Any = None,
) -> Path:
    """Auto-normalize consolidated MXFP4/FP8 checkpoints into HF layout under work_dir."""
    from ..core.normalize import normalize_consolidated_checkpoint
    from ..core.traits import is_consolidated_mxfp4_checkpoint

    src = Path(in_dir)
    if not is_consolidated_mxfp4_checkpoint(src):
        return src
    dst = Path(work_dir) / "normalized_hf"
    if (dst / "config.json").is_file() and (dst / "model.safetensors.index.json").is_file():
        return dst
    normalize_consolidated_checkpoint(src, dst, log=log)
    return dst
