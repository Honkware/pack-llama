"""FR1: Stock exllamav3 v1.7.5 binary contract, topology detection, and safe shard patcher."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .specs import ModelTopology
from .traits import inspect_topology, read_safetensors_header

METHOD_ID = "pack_llama_v3"
LEGACY_METHOD_IDS: frozenset[str] = frozenset({"pack_llama_v2", "honkquant_v1"})
SUPPORTED_METHOD_IDS: frozenset[str] = frozenset({METHOD_ID, *LEGACY_METHOD_IDS})
CODEBOOK_LOCK = "mul1"
GLIMMER_EOS_TOKEN_ID = 200008
# Exact std of the 65,536-state mul1 Irwin-Hall codebook (stock quantize.py uses 3inst's 1.24371).
MUL1_CODEBOOK_STD = 1.00031
VALID_EXL3_BITS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0)
HALF_INT_BITS: frozenset[float] = frozenset({1.5, 2.5, 3.5})

# Adding a new .bias to any of these breaks MultiLinear, SlicedMultiLinear, or fused MoE in v1.7.5.
_FORBIDDEN_NEW_BIAS_RE = re.compile(
    r"(^|\.)(q_proj|k_proj|v_proj|g_proj|o_gate_proj|gate_proj|up_proj|qkv_proj|qkvz_proj|in_proj|in_proj_qkv|in_proj_z|w1|w3)\.bias$"
    r"|\.experts\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.bias$"
)
_SAFE_NEW_BIAS_RE = re.compile(
    r"(^|\.)(o_proj|out_proj|down_proj|shared_experts\.down_proj|shared_w2|w2"
    r"|routed_expert_down_proj|routed_expert_up_proj|lm_head"
    r"|conv1d|in_proj_a|in_proj_b|beta_proj|decay_proj)\.bias$"
)
_INTERM_BIAS_LEAVES: frozenset[str] = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "g_proj",
        "o_gate_proj",
        "gate_proj",
        "up_proj",
        "in_proj_qkv",
        "in_proj_z",
        "w1",
        "w3",
    }
)
_OUTPUT_BIAS_LEAVES: frozenset[str] = frozenset(
    {"o_proj", "out_proj", "down_proj", "w2", "shared_w2"}
)

_SAFETENSORS_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "I8": torch.int8,
}
if hasattr(torch, "float8_e4m3fn"):
    _SAFETENSORS_DTYPE_TO_TORCH["F8_E4M3"] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    _SAFETENSORS_DTYPE_TO_TORCH["F8_E5M2"] = torch.float8_e5m2


def inspect_model_topology(config_source: Path | str | dict[str, Any]) -> ModelTopology:
    """Inspect a checkpoint directory, config file, or dict via canonical traits.inspect_topology."""
    return inspect_topology(config_source)


def allow_global_r1(topo: ModelTopology) -> bool:
    """Global R1 breaks DFlash-2 taps, DFly MTP taps, PLE/AttnResidual, DSA LayerNorm, and mHC/GatedResidual."""
    return not (
        topo.has_dflash2
        or topo.is_dflash_draft
        or topo.has_dfly_mtp
        or topo.has_ple_or_attn_res
        or topo.has_qsa_indexer
        or topo.has_mhc
    )


def min_cal_seqlen(topo: ModelTopology) -> int:
    """Stock v1.7.5 attn.py:1032 skips QSA indexer when seqlen <= 2051; require >= 4096."""
    return 4096 if topo.has_qsa_indexer else 2048


def is_safe_new_bias_key(key: str) -> bool:
    if _FORBIDDEN_NEW_BIAS_RE.search(key):
        return False
    return bool(_SAFE_NEW_BIAS_RE.search(key))


def _pwrite_all(fd: int, data: bytes, offset: int, key: str) -> None:
    view = memoryview(data)
    written_total = 0
    total = len(view)
    while written_total < total:
        n = os.pwrite(fd, view[written_total:], offset + written_total)
        if n <= 0:
            raise OSError(f"short pwrite for {key}: {written_total} != {total}")
        written_total += n


def _break_hardlink_if_shared(path: Path) -> None:
    """Copy-on-write break hardlinks (st_nlink > 1) so immutable snapshots stay untouched."""
    if os.stat(path).st_nlink <= 1:
        return
    tmp = path.with_name(f".{path.name}.cow.{os.getpid()}.tmp")
    try:
        shutil.copy2(path, tmp)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def patch_tensor_in_place(
    shard_path: Path | str,
    key: str,
    tensor: torch.Tensor,
    header_cache: dict[Path, tuple[dict[str, Any], int]] | None = None,
) -> None:
    """Overwrite a single tensor's bytes in place inside an existing safetensors shard."""
    path = Path(shard_path)
    if header_cache is not None and path in header_cache:
        header, base = header_cache[path]
    else:
        header, base = read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (header, base)

    if key not in header:
        raise KeyError(f"tensor {key!r} not found in {path}")
    meta = header[key]
    expected_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(meta["dtype"])
    if expected_dtype is None:
        raise ValueError(f"unsupported safetensors dtype {meta['dtype']!r} for {key}")
    if list(tensor.shape) != list(meta["shape"]):
        raise ValueError(
            f"shape mismatch for {key}: got {list(tensor.shape)}, expected {meta['shape']}"
        )

    start, end = meta["data_offsets"]
    expected_nbytes = end - start
    arr = tensor.detach().to(device="cpu", dtype=expected_dtype).contiguous()
    # numpy does not support bfloat16 directly; view raw bytes via uint8.
    raw = arr.view(torch.uint8).numpy().tobytes()
    if len(raw) != expected_nbytes:
        raise ValueError(
            f"byte length mismatch for {key}: got {len(raw)}, expected {expected_nbytes}"
        )

    _break_hardlink_if_shared(path)
    fd = os.open(path, os.O_RDWR)
    try:
        _pwrite_all(fd, raw, base + start, key)
        os.fsync(fd)
    finally:
        os.close(fd)


def patch_tensors_in_place_batched(
    shard_path: Path | str,
    updates: dict[str, torch.Tensor],
    header_cache: dict[Path, tuple[dict[str, Any], int]] | None = None,
) -> int:
    """Overwrite multiple tensors in place inside one safetensors shard with a single fsync."""
    if not updates:
        return 0
    path = Path(shard_path)
    if header_cache is not None and path in header_cache:
        header, base = header_cache[path]
    else:
        header, base = read_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (header, base)

    prepared: list[tuple[str, int, bytes]] = []
    for key, tensor in updates.items():
        if key not in header:
            raise KeyError(f"tensor {key!r} not found in {path}")
        meta = header[key]
        expected_dtype = _SAFETENSORS_DTYPE_TO_TORCH.get(meta["dtype"])
        if expected_dtype is None:
            raise ValueError(f"unsupported safetensors dtype {meta['dtype']!r} for {key}")
        if list(tensor.shape) != list(meta["shape"]):
            raise ValueError(
                f"shape mismatch for {key}: got {list(tensor.shape)}, expected {meta['shape']}"
            )
        start, end = meta["data_offsets"]
        expected_nbytes = end - start
        arr = tensor.detach().to(device="cpu", dtype=expected_dtype).contiguous()
        raw = arr.view(torch.uint8).numpy().tobytes()
        if len(raw) != expected_nbytes:
            raise ValueError(
                f"byte length mismatch for {key}: got {len(raw)}, expected {expected_nbytes}"
            )
        prepared.append((key, base + start, raw))

    _break_hardlink_if_shared(path)
    fd = os.open(path, os.O_RDWR)
    try:
        for key, offset, raw in prepared:
            _pwrite_all(fd, raw, offset, key)
        os.fsync(fd)
    finally:
        os.close(fd)
    return len(prepared)


def _infer_exl3_bits(trellis_shape: list[int]) -> float:
    # trellis shape is [K/16, N/16, 16 * K_bits] stored as int16 (for half-bits, last dim is 16*K_bits).
    if len(trellis_shape) != 3:
        return 0.0
    return round(trellis_shape[2] / 16.0, 2)


def check_glimmer_eos(config: dict[str, Any]) -> bool:
    """Verify that a Glimmer config includes required EOS token id 200008."""
    eos = config.get("eos_token_id")
    if isinstance(eos, int):
        return eos == GLIMMER_EOS_TOKEN_ID
    if isinstance(eos, (list, tuple)):
        return GLIMMER_EOS_TOKEN_ID in eos
    return False


def _is_glimmer_checkpoint(root: Path, topo: ModelTopology | None) -> bool:
    if topo is not None and topo.is_dflash_draft:
        return False
    if topo is not None and "glimmer" in topo.arch.lower():
        return True
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    mtype = str(raw.get("model_type", "")).lower()
    arch_list = [str(a).lower() for a in (raw.get("architectures") or [])]
    if any("assistant" in a for a in arch_list):
        return False
    archs = " ".join(arch_list)
    return "glimmer" in mtype or "glimmer" in archs


def validate_export_contract(
    out_dir: Path | str,
    topo: ModelTopology | None = None,
    base_bias_keys: frozenset[str] | set[str] | None = None,
    require_provenance: bool = True,
) -> list[str]:
    """Inspect exported safetensors headers and config; return list of contract violations."""
    root = Path(out_dir)
    errors: list[str] = []

    qcfg_path = root / "quantization_config.json"
    if require_provenance:
        if not qcfg_path.exists():
            errors.append("missing quantization_config.json")
        else:
            qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
            method_tag = qcfg.get("pack_llama_method") or qcfg.get("honkquant_method")
            if method_tag not in SUPPORTED_METHOD_IDS:
                errors.append(
                    f"quantization_config.json method={method_tag!r}, "
                    f"expected one of {sorted(SUPPORTED_METHOD_IDS)}"
                )

    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        errors.append(f"no .safetensors files found in {root}")
        return errors

    all_meta: dict[str, dict[str, Any]] = {}
    for shard in shards:
        header, _ = read_safetensors_header(shard)
        for k, v in header.items():
            if k == "__metadata__":
                continue
            all_meta[k] = v

    # Collect per-module EXL3 descriptors keyed by module prefix.
    modules: dict[str, dict[str, Any]] = defaultdict(dict)
    known_base_biases = set(base_bias_keys or ())

    for key, meta in all_meta.items():
        if "ngram_embedding" in key:
            continue
        if key.endswith(".trellis"):
            prefix = key[: -len(".trellis")]
            modules[prefix]["trellis"] = meta
            if meta["dtype"] != "I16":
                errors.append(f"{key}: expected I16 dtype, got {meta['dtype']}")
            bits = _infer_exl3_bits(meta["shape"])
            if bits not in VALID_EXL3_BITS:
                errors.append(f"{key}: unsupported EXL3 bitrate {bits} from shape {meta['shape']}")
            modules[prefix]["bits"] = bits
        elif key.endswith(".suh"):
            prefix = key[: -len(".suh")]
            modules[prefix]["suh"] = meta
            if meta["dtype"] != "F16":
                errors.append(f"{key}: expected F16 dtype, got {meta['dtype']}")
        elif key.endswith(".svh"):
            prefix = key[: -len(".svh")]
            modules[prefix]["svh"] = meta
            if meta["dtype"] != "F16":
                errors.append(f"{key}: expected F16 dtype, got {meta['dtype']}")
        elif key.endswith(".mul1"):
            modules[key[: -len(".mul1")]]["codebook"] = "mul1"
        elif key.endswith(".mcg"):
            modules[key[: -len(".mcg")]]["codebook"] = "mcg"
        elif (
            key.endswith(".bias")
            and key not in known_base_biases
            and ".visual." not in key
            and ".vision_tower." not in key
            and _FORBIDDEN_NEW_BIAS_RE.search(key)
        ):
            errors.append(
                f"{key}: synthesized bias on fused projection disables stock v1.7.5 fast paths"
            )

    # Verify every EXL3 linear uses mul1 and has matching suh/svh (stock NG8 n-gram PLE shards use trellis-only layout).
    for prefix, info in modules.items():
        if "trellis" not in info or "ngram_embedding" in prefix:
            continue
        cb = info.get("codebook", "3inst")
        if cb != CODEBOOK_LOCK:
            errors.append(
                f"{prefix}: codebook is {cb!r}, must be {CODEBOOK_LOCK!r} to keep stock v1.7.5 fast paths"
            )
        if "suh" not in info or "svh" not in info:
            errors.append(f"{prefix}: missing suh or svh tensor alongside trellis")

    # Verify fused sibling parity: (k_proj, v_proj), (gate_proj, up_proj), (w1, w3), and MoE expert groups.
    layer_groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for prefix, info in modules.items():
        if "trellis" not in info or "ngram_embedding" in prefix:
            continue
        parent, _, leaf = prefix.rpartition(".")
        layer_groups[parent][leaf] = info

    for parent, leaves in layer_groups.items():
        for a, b in (
            ("k_proj", "v_proj"),
            ("gate_proj", "up_proj"),
            ("w1", "w3"),
            ("in_proj_qkv", "in_proj_z"),
        ):
            if (
                a in leaves
                and b in leaves
                and leaves[a].get("bits") == leaves[b].get("bits")
                and leaves[a].get("codebook") != leaves[b].get("codebook")
            ):
                errors.append(f"{parent}.{a}/{b}: codebook mismatch breaks MultiLinear fusion")

        # Hard K_gate == K_up lockstep constraint (exllamav3 MultiLinear / Issue #502).
        for g_leaf, u_leaf in (("gate_proj", "up_proj"), ("w1", "w3")):
            if (
                g_leaf in leaves
                and u_leaf in leaves
                and leaves[g_leaf].get("bits") != leaves[u_leaf].get("bits")
            ):
                errors.append(
                    f"{parent}.{g_leaf}/{u_leaf}: K_gate ({leaves[g_leaf].get('bits')}) != "
                    f"K_up ({leaves[u_leaf].get('bits')}) violates MultiLinear lockstep (Issue #502)"
                )

        # GDP3 / GatedDeltaNet split fusion requires {q_proj, k_proj, v_proj, o_gate_proj} to share identical EXL3 K.
        if "o_gate_proj" in leaves:
            gdp_sibs = [k for k in ("q_proj", "k_proj", "v_proj", "o_gate_proj") if k in leaves]
            gdp_bits = {leaves[k].get("bits") for k in gdp_sibs}
            if len(gdp_bits) > 1 or 16.0 in gdp_bits:
                errors.append(
                    f"{parent}: GDP3 sibling bitrates {sorted(b for b in gdp_bits if b is not None)} break BC_GatedDeltaNetSplit fusion"
                )

        # BC_GatedMLP pybind11 crash in stock v1.7.5 (mlp.py:908) when gate/up are EXL3 and down_proj is FP16.
        if ("gate_proj" in leaves or "up_proj" in leaves) and "down_proj" not in leaves:
            down_fp = f"{parent}.down_proj.weight"
            if down_fp in all_meta:
                errors.append(
                    f"{down_fp}: FP16 down_proj paired with EXL3 gate/up crashes stock BC_GatedMLP (use 8-bit EXL3)"
                )

        # QSA/DSA index_qk_proj double-trap: FP16 disables BC_Attention CUDA graphs; K != 8 risks sparse collapse;
        # and stock attn.py:554 multi_qkv_bc fuses {q_proj, k_proj, v_proj, indexer.index_qk_proj} when bitrates match.
        for idx_fp in (f"{parent}.index_qk_proj.weight", f"{parent}.indexer.index_qk_proj.weight"):
            if idx_fp in all_meta and any(
                k in leaves for k in ("q_proj", "k_proj", "v_proj", "o_proj")
            ):
                errors.append(
                    f"{idx_fp}: FP16 index_qk_proj disables stock BC_Attention CUDA graphs on QSA/DSA layers (pin to 8-bit EXL3)"
                )
        idx_leaf = leaves.get("index_qk_proj") or layer_groups.get(f"{parent}.indexer", {}).get(
            "index_qk_proj"
        )
        if idx_leaf is not None and not (
            parent.startswith(("mtp.", "dfly_layers.", "model.dfly_layers."))
            or ".mtp." in parent
            or ".dfly_layers." in parent
        ):
            idx_bits = idx_leaf.get("bits", 0.0)
            if idx_bits != 8.0:
                errors.append(
                    f"{parent}.index_qk_proj: quantized at {idx_bits} bpw (must be K=8 EXL3 to prevent sparse-indexer collapse)"
                )

        # Stock graph.cu:219-248 silent CUDA-graph OOB bug when BOTH an intermediate projection and an output
        # projection on the same block carry newly synthesized .bias tensors.
        new_interm_b = [
            k
            for k in _INTERM_BIAS_LEAVES
            if f"{parent}.{k}.bias" in all_meta and f"{parent}.{k}.bias" not in known_base_biases
        ]
        new_out_b = [
            k
            for k in _OUTPUT_BIAS_LEAVES
            if f"{parent}.{k}.bias" in all_meta and f"{parent}.{k}.bias" not in known_base_biases
        ]
        if new_interm_b and new_out_b:
            errors.append(
                f"{parent}: paired synthesized biases ({new_interm_b} + {new_out_b}) trigger stock graph.cu CUDA-graph OOB"
            )

    # Verify MoE experts keep uniform (K, codebook) within each role and K_gate == K_up (allowing K_down != K_gate).
    moe_roles: dict[tuple[str, str], set[tuple[float, str]]] = defaultdict(set)
    moe_re = re.compile(r"^(.*\.experts)\.\d+\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")
    for prefix, info in modules.items():
        m = moe_re.match(prefix)
        if m and "trellis" in info:
            moe_roles[(m.group(1), m.group(2))].add((info["bits"], info.get("codebook", "3inst")))
    for (root_key, role), combos in moe_roles.items():
        if len(combos) > 1:
            errors.append(
                f"{root_key}.*.{role}: non-uniform expert (K, codebook) {sorted(combos)} breaks fused MoE"
            )
    moe_roots = {r for r, _ in moe_roles}
    for root_key in sorted(moe_roots):
        for g_role, u_role in (("gate_proj", "up_proj"), ("w1", "w3")):
            if (
                (root_key, g_role) in moe_roles
                and (root_key, u_role) in moe_roles
                and moe_roles[(root_key, g_role)] != moe_roles[(root_key, u_role)]
            ):
                errors.append(
                    f"{root_key}: {g_role} vs {u_role} bitrate/codebook mismatch breaks fused exl3_moe_coop_dp4a"
                )

    if topo is not None and (topo.has_dflash2 or topo.is_dflash_draft) and qcfg_path.exists():
        qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg.get("spinquant_r1_applied"):
            errors.append(
                "spinquant_r1_applied=True on DFlash-2 target breaks stock DFlash-2 drafter taps"
            )

    # Enforce Glimmer EOS 200008 when checkpoint config or topology identifies Glimmer.
    if _is_glimmer_checkpoint(root, topo):
        checked_any = False
        eos_ok = False
        for fname in ("generation_config.json", "config.json"):
            fpath = root / fname
            if fpath.exists():
                checked_any = True
                data = json.loads(fpath.read_text(encoding="utf-8"))
                if "eos_token_id" in data:
                    if check_glimmer_eos(data):
                        eos_ok = True
                    else:
                        errors.append(
                            f"{fname}: Glimmer checkpoint missing required EOS token id {GLIMMER_EOS_TOKEN_ID} "
                            f"(got {data.get('eos_token_id')!r})"
                        )
        if checked_any and not eos_ok and not any("EOS token id" in e for e in errors):
            errors.append(
                f"Glimmer checkpoint missing required eos_token_id={GLIMMER_EOS_TOKEN_ID} in config.json/generation_config.json"
            )

    return errors


def assert_export_contract(
    out_dir: Path | str,
    topo: ModelTopology | None = None,
    base_bias_keys: frozenset[str] | set[str] | None = None,
    require_provenance: bool = True,
) -> None:
    violations = validate_export_contract(out_dir, topo, base_bias_keys, require_provenance)
    if violations:
        joined = "\n  - ".join(violations)
        raise RuntimeError(f"Stock exllamav3 v1.7.5 contract violation:\n  - {joined}")


def load_shard_map(model_dir: Path | str) -> dict[str, str]:
    """Return tensor_key -> relative shard filename map from index json or single safetensors shard."""
    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap = data.get("weight_map", {})
        if isinstance(wmap, dict):
            return {str(k): str(v) for k, v in wmap.items()}
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        return {}
    out: dict[str, str] = {}
    for shard in shards:
        hdr, _ = read_safetensors_header(shard)
        for k in hdr:
            if k != "__metadata__":
                out[str(k)] = shard.name
    return out


def _best_effort_git_sha() -> str:
    import subprocess

    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _package_version(dist_name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist_name)
    except PackageNotFoundError:
        return "missing"


def _hardware_summary() -> dict[str, Any]:
    import os
    import platform

    gpus: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "cc": f"{props.major}.{props.minor}",
                    "vram_gib": round(props.total_memory / float(1024**3), 2),
                }
            )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "gpu_count": len(gpus),
        "gpus": gpus,
    }


def stamp_provenance(
    out_dir: Path | str,
    *,
    extra: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Stamp pack_llama_v2 schema v2 provenance into quantization_config.json without altering stock EXL3 fields."""
    import hashlib
    from datetime import UTC, datetime

    qcfg_path = Path(out_dir) / "quantization_config.json"
    data = (
        json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg_path.exists()
        else {"quant_method": "exl3"}
    )
    cfg_digest: str | None = None
    if config is not None:
        canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
        cfg_digest = hashlib.sha256(canonical).hexdigest()

    data["pack_llama_method"] = METHOD_ID
    data["schema_version"] = 2
    data["package_version"] = _package_version("pack-llama")
    data["git_sha"] = _best_effort_git_sha()
    data["exllamav3_version"] = _package_version("exllamav3")
    data["torch_version"] = torch.__version__
    data["cuda_version"] = torch.version.cuda or "cpu"
    data["hardware"] = _hardware_summary()
    data["config_digest"] = cfg_digest
    data["created_at_utc"] = datetime.now(UTC).isoformat()
    if extra:
        data.update(extra)
    qcfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return qcfg_path


_MTP_HOT_PATCH_PREFIXES: tuple[str, ...] = ("mtp.", "model.mtp.", "model.dfly_layers.")


def _is_mtp_hot_patch_key(key: str) -> bool:
    return key.startswith(_MTP_HOT_PATCH_PREFIXES)


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _atomic_write_json(dest: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(dest, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _atomic_save_safetensors(
    dest: Path,
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
) -> None:
    from safetensors.torch import save_file

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    cpu_tensors = {k: v.detach().to(device="cpu").contiguous() for k, v in tensors.items()}
    try:
        save_file(cpu_tensors, str(tmp), metadata=metadata)
        _fsync_file(tmp)
        os.replace(tmp, dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _copy_file_atomic(src: Path, dest: Path) -> None:
    _atomic_write_bytes(dest, src.read_bytes())


def _rebuild_safetensors_index(root: Path) -> tuple[dict[str, str], int]:
    shards = sorted(root.glob("*.safetensors"))
    weight_map: dict[str, str] = {}
    total_size = 0
    for shard in shards:
        header, _ = read_safetensors_header(shard)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if key in weight_map:
                raise RuntimeError(
                    f"duplicate tensor key {key!r} across shards "
                    f"{weight_map[key]!r} and {shard.name!r}"
                )
            weight_map[key] = shard.name
            start, end = meta["data_offsets"]
            total_size += int(end) - int(start)
    idx_payload = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    _atomic_write_json(root / "model.safetensors.index.json", idx_payload)
    return weight_map, total_size


def hot_patch_mtp_tensors(
    quant_dir: Path | str,
    new_mtp_tensors: dict[str, torch.Tensor],
    *,
    mtp_bits: float | int | str,
    topo: ModelTopology | None = None,
    backup_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Atomically replace old MTP tensors across all shards with a standalone mtp.safetensors.

    Because exllamav3 SafetensorsCollection uses unsorted glob.glob("*.safetensors"),
    every shard holding old MTP keys (mtp.*, model.mtp.*, model.dfly_layers.*) must
    have those keys stripped so no duplicate keys exist after writing mtp.safetensors.
    """
    from safetensors import safe_open

    if not new_mtp_tensors:
        raise ValueError("new_mtp_tensors must be non-empty")

    root = Path(quant_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"quant_dir not found: {root}")

    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files found in {root}")

    affected_shards: dict[Path, list[str]] = {}
    non_mtp_keys: dict[str, str] = {}
    for shard in shards:
        header, _ = read_safetensors_header(shard)
        mtp_keys: list[str] = []
        for key in header:
            if key == "__metadata__":
                continue
            if _is_mtp_hot_patch_key(key):
                mtp_keys.append(key)
            else:
                non_mtp_keys[key] = shard.name
        if mtp_keys:
            affected_shards[shard] = mtp_keys

    # Reject collisions between new MTP keys and existing non-MTP keys before mutating disk.
    collisions = sorted(k for k in new_mtp_tensors if k in non_mtp_keys)
    if collisions:
        raise ValueError(f"new_mtp_tensors collide with non-MTP shard keys: {collisions[:8]}")

    mtp_dest = root / "mtp.safetensors"
    idx_path = root / "model.safetensors.index.json"
    cfg_path = root / "config.json"
    qcfg_path = root / "quantization_config.json"

    bdir: Path | None = Path(backup_dir) if backup_dir is not None else None
    backed_up_files: list[str] = []
    created_files: list[str] = []
    if bdir is not None:
        bdir.mkdir(parents=True, exist_ok=True)
        to_backup = list(affected_shards.keys())
        for extra in (mtp_dest, idx_path, cfg_path, qcfg_path):
            if extra.is_file() and extra not in to_backup:
                to_backup.append(extra)
        for src in to_backup:
            _copy_file_atomic(src, bdir / src.name)
            backed_up_files.append(src.name)
        if not mtp_dest.is_file():
            created_files.append(mtp_dest.name)
        if not idx_path.is_file():
            created_files.append(idx_path.name)
        if not qcfg_path.is_file():
            created_files.append(qcfg_path.name)
        _atomic_write_json(
            bdir / "mtp_backup_manifest.json",
            {
                "quant_dir": str(root),
                "backed_up_files": sorted(backed_up_files),
                "created_files": sorted(created_files),
            },
        )

    stripped_keys_count = 0
    rewritten_shards: list[str] = []
    removed_shards: list[str] = []
    for shard, old_keys in sorted(affected_shards.items(), key=lambda item: item[0].name):
        old_set = set(old_keys)
        stripped_keys_count += len(old_set)
        if shard == mtp_dest:
            # Replaced atomically below by the new mtp.safetensors.
            continue
        kept: dict[str, torch.Tensor] = {}
        meta: dict[str, str] | None = None
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            raw_meta = f.metadata()
            if raw_meta:
                meta = {str(k): str(v) for k, v in raw_meta.items()}
            for k in list(f.keys()):
                if k not in old_set:
                    kept[k] = f.get_tensor(k)
        if kept:
            _atomic_save_safetensors(shard, kept, metadata=meta)
            rewritten_shards.append(shard.name)
        else:
            shard.unlink()
            removed_shards.append(shard.name)

    _atomic_save_safetensors(mtp_dest, new_mtp_tensors, metadata={"format": "pt"})

    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        qblock = cfg_data.get("quantization_config")
        if not isinstance(qblock, dict):
            qblock = {}
            cfg_data["quantization_config"] = qblock
        qblock["mtp_bits"] = mtp_bits
        _atomic_write_json(cfg_path, cfg_data)

    qcfg_data = (
        json.loads(qcfg_path.read_text(encoding="utf-8"))
        if qcfg_path.is_file()
        else {"quant_method": "exl3", "pack_llama_method": METHOD_ID}
    )
    qcfg_data["mtp_bits"] = mtp_bits
    _atomic_write_json(qcfg_path, qcfg_data)

    weight_map, total_size = _rebuild_safetensors_index(root)
    assert_export_contract(root, topo=topo)

    return {
        "quant_dir": str(root),
        "mtp_file": str(mtp_dest),
        "mtp_bits": mtp_bits,
        "new_tensor_count": len(new_mtp_tensors),
        "stripped_old_keys": stripped_keys_count,
        "rewritten_shards": rewritten_shards,
        "removed_shards": removed_shards,
        "total_keys": len(weight_map),
        "total_size": total_size,
        "backup_dir": str(bdir) if bdir is not None else None,
    }


def rollback_mtp_hot_patch(
    quant_dir: Path | str,
    backup_dir: Path | str,
) -> dict[str, Any]:
    """Restore shards, index, and configs backed up before hot_patch_mtp_tensors."""
    root = Path(quant_dir)
    bdir = Path(backup_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"backup_dir not found: {bdir}")

    manifest_path = bdir / "mtp_backup_manifest.json"
    restored: list[str] = []
    removed: list[str] = []

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        backed_up = [str(n) for n in manifest.get("backed_up_files", ())]
        created = [str(n) for n in manifest.get("created_files", ())]
    else:
        backed_up = sorted(
            p.name for p in bdir.iterdir() if p.is_file() and p.name != manifest_path.name
        )
        created = []

    for name in backed_up:
        src = bdir / name
        if not src.is_file():
            raise FileNotFoundError(f"missing backup file: {src}")
        _copy_file_atomic(src, root / name)
        restored.append(name)

    for name in created:
        if name in backed_up:
            continue
        target = root / name
        if target.is_file():
            target.unlink()
            removed.append(name)

    return {
        "quant_dir": str(root),
        "backup_dir": str(bdir),
        "restored_files": restored,
        "removed_files": removed,
    }
