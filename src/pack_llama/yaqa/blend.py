"""Additive domain Hessian blending with trace normalization, dead-mask intersection, and SHA-256 provenance."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .shrinkage import _packed_diag_indices

_DEAD_NEURONS_FILE = "_dead_neurons.safetensors"
_MANIFEST_FILE = "_blend_manifest.json"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_packed_dim(numel: int) -> int:
    """Return integer n such that n * (n + 1) // 2 == numel, or 0 if not a triangular number."""
    if numel <= 0:
        return 0
    disc = 1 + 8 * numel
    root = int(disc**0.5)
    if root * root != disc:
        return 0
    n = (root - 1) // 2
    return n if n * (n + 1) // 2 == numel else 0


def _tensor_trace(t: torch.Tensor, *, diag_hint: torch.Tensor | None = None) -> float:
    """Compute trace of a 1D diag, 2D square, or 1D packed upper-triangular Hessian tensor."""
    if diag_hint is not None:
        return float(diag_hint.detach().to(torch.float64).sum().item())
    if t.ndim == 2 and t.shape[0] == t.shape[1]:
        return float(torch.diagonal(t).detach().to(torch.float64).sum().item())
    if t.ndim == 1:
        n = _infer_packed_dim(int(t.numel()))
        if n > 0:
            idx = _packed_diag_indices(n, t.device)
            return float(t.index_select(0, idx).detach().to(torch.float64).sum().item())
        return float(t.detach().to(torch.float64).sum().item())
    return float(t.detach().to(torch.float64).sum().item())


def _blend_tensor_group(
    items: list[tuple[torch.Tensor, float, float]],
    *,
    trace_normalize: bool,
) -> torch.Tensor:
    """Convex-blend `(tensor, weight, trace)` entries with optional trace normalization.

    When `trace_normalize=True`, each active source is scaled to the convex target trace
    `sum_j alpha_j * tr_j`, guaranteeing exact convex endpoint identity (`alpha=0`/`alpha=1`).
    """
    active = [(t, w, tr) for t, w, tr in items if w > 0.0]
    if not active:
        return items[0][0].detach().cpu().contiguous()
    if len(active) == 1 and abs(active[0][1] - 1.0) <= 1e-6:
        return active[0][0].detach().cpu().contiguous()

    w_sum = sum(w for _, w, _ in active)
    norm_active = [(t, w / w_sum, tr) for t, w, tr in active]
    out_dtype = norm_active[0][0].dtype
    acc = torch.zeros_like(norm_active[0][0], dtype=torch.float64, device="cpu")

    if trace_normalize:
        target_tr = sum(w * tr for _, w, tr in norm_active)
        for t, w, tr in norm_active:
            scale = (target_tr / tr) if (tr > 1e-12 and target_tr > 0.0) else 1.0
            acc.add_(t.detach().to(device="cpu", dtype=torch.float64) * (w * scale))
    else:
        for t, w, _tr in norm_active:
            acc.add_(t.detach().to(device="cpu", dtype=torch.float64) * w)
    return acc.to(dtype=out_dtype).contiguous()


def blend_yaqa_hessian_dirs(
    sources: Sequence[tuple[Path | str, float]],
    out_dir: Path | str,
    *,
    trace_normalize: bool = True,
) -> dict[str, Any]:
    """Convex-blend multiple domain YAQA Hessian directories into `out_dir`.

    Supports `hout`, `hout_diag`, `hin_hz`, `hin_hz_diag`, and `lm_head` diagonal shards, applies
    conservative `dead_mask` intersection (and `act_max_abs` elementwise max) across active sources
    when `_dead_neurons.safetensors` is present, writes shards atomically, and persists a JSON
    provenance manifest (`_blend_manifest.json`) containing source SHA-256 digests.
    """
    if not sources:
        raise ValueError("blend_yaqa_hessian_dirs requires at least one (dir, weight) source")

    norm_sources: list[tuple[Path, float]] = []
    weight_total = 0.0
    for raw_dir, raw_w in sources:
        w = float(raw_w)
        if not (w >= 0.0) or w != w:
            raise ValueError(f"Blend weights must be finite and non-negative, got {raw_w!r}")
        p = Path(raw_dir)
        if not p.is_dir():
            raise FileNotFoundError(f"Source Hessian directory not found: {p}")
        norm_sources.append((p, w))
        weight_total += w

    if abs(weight_total - 1.0) > 1e-6:
        raise ValueError(f"Convex blend weights must sum to 1.0, got {weight_total:.8f}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Collect per-source shard sets and SHA-256 provenance digests.
    src_shard_maps: list[dict[str, Path]] = []
    src_provenance: list[dict[str, Any]] = []
    all_shard_names: set[str] = set()
    dead_neuron_files: list[tuple[Path, float]] = []

    for src_dir, w in norm_sources:
        shard_map: dict[str, Path] = {}
        digests: dict[str, str] = {}
        for fpath in sorted(src_dir.glob("*.safetensors")):
            if fpath.name == _DEAD_NEURONS_FILE:
                dead_neuron_files.append((fpath, w))
                digests[fpath.name] = _file_sha256(fpath)
                continue
            shard_map[fpath.name] = fpath
            digests[fpath.name] = _file_sha256(fpath)
            all_shard_names.add(fpath.name)
        src_shard_maps.append(shard_map)
        src_provenance.append(
            {
                "path": str(src_dir.resolve()),
                "weight": w,
                "shard_count": len(shard_map),
                "sha256": digests,
            }
        )

    if not all_shard_names:
        raise FileNotFoundError("No .safetensors Hessian shards found across source directories")

    written_shards: list[str] = []
    for shard_name in sorted(all_shard_names):
        loaded_entries: list[tuple[dict[str, torch.Tensor], float]] = []
        for (src_dir, w), smap in zip(norm_sources, src_shard_maps, strict=True):
            fpath_opt = smap.get(shard_name)
            if fpath_opt is not None:
                loaded_entries.append((load_file(str(fpath_opt), device="cpu"), w))
            elif w > 0.0:
                raise FileNotFoundError(
                    f"Missing shard {shard_name} in active source directory {src_dir}"
                )

        tensor_keys = sorted({k for td, _ in loaded_entries for k in td})
        out_tensors: dict[str, torch.Tensor] = {}
        for tk in tensor_keys:
            group: list[tuple[torch.Tensor, float, float]] = []
            for td, w in loaded_entries:
                if tk not in td:
                    continue
                t_val = td[tk]
                diag_hint = (
                    t_val
                    if tk.endswith("_diag")
                    else (td.get("hout_diag") if tk == "hout" else None)
                )
                tr = _tensor_trace(t_val, diag_hint=diag_hint)
                group.append((t_val, w, tr))
            if group:
                out_tensors[tk] = _blend_tensor_group(group, trace_normalize=trace_normalize)

        tmp = out_path / f"{shard_name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        dst = out_path / shard_name
        save_file(out_tensors, str(tmp))
        os.replace(tmp, dst)
        written_shards.append(shard_name)

    dead_mask_keys: list[str] = []
    active_dead_files = [fp for fp, w in dead_neuron_files if w > 0.0]
    if active_dead_files:
        loaded_dead = [load_file(str(fp), device="cpu") for fp in active_dead_files]
        common_keys = sorted(set.intersection(*(set(d.keys()) for d in loaded_dead)))
        out_dead: dict[str, torch.Tensor] = {}
        for dk in common_keys:
            if dk.endswith(".dead_mask"):
                inter = loaded_dead[0][dk].to(torch.bool).clone()
                for d_map in loaded_dead[1:]:
                    inter &= d_map[dk].to(torch.bool)
                out_dead[dk] = inter.to(torch.uint8).contiguous()
                dead_mask_keys.append(dk)
            elif dk.endswith(".act_max_abs"):
                max_act = loaded_dead[0][dk].to(torch.float32).clone()
                for d_map in loaded_dead[1:]:
                    max_act = torch.maximum(max_act, d_map[dk].to(torch.float32))
                out_dead[dk] = max_act.contiguous()
        if out_dead:
            dn_tmp = out_path / f"{_DEAD_NEURONS_FILE}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            dn_dst = out_path / _DEAD_NEURONS_FILE
            save_file(out_dead, str(dn_tmp))
            os.replace(dn_tmp, dn_dst)

    manifest: dict[str, Any] = {
        "trace_normalize": bool(trace_normalize),
        "out_dir": str(out_path.resolve()),
        "sources": src_provenance,
        "output_shards": written_shards,
        "dead_mask_keys": dead_mask_keys,
    }
    m_tmp = out_path / f"{_MANIFEST_FILE}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    m_dst = out_path / _MANIFEST_FILE
    m_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(m_tmp, m_dst)
    return manifest


__all__ = ["blend_yaqa_hessian_dirs"]
