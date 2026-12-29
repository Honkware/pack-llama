"""External M_final SHA-256 manifest loader and eval-vs-calibration disjointness checker."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..calibration.decontam import build_ngram_index, find_ngram_overlaps, tokenize_words

DEFAULT_MANIFEST_REPO = "Honkware/pack-llama-checkpoints"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _is_inside_repo(path: Path) -> bool:
    try:
        resolved = path.resolve()
        resolved.relative_to(_REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def compute_file_sha256(path: Path | str) -> str:
    """Return hex SHA-256 digest of a file streamed in 1 MiB chunks."""
    p = Path(path)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_canonical_sha256(payload: dict[str, Any]) -> str:
    """Compute SHA-256 over sorted-key canonical JSON excluding self-digest fields."""
    filtered = {
        k: v
        for k, v in payload.items()
        if k not in ("canonical_sha256", "payload_sha256", "manifest_sha256")
    }
    raw = json.dumps(filtered, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def load_m_final_manifest(
    manifest_path: Path | str | None = None,
    *,
    manifest_repo: str | None = None,
    filename: str = "m_final_manifest.json",
    revision: str | None = None,
    verify_hashes: bool = True,
    base_dir: Path | str | None = None,
    allow_repo_path: bool = False,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Load and verify an external M_final SHA-256 manifest kept outside pack-llama.

    Supports either a local filesystem path outside the pack-llama repository or a private
    Hugging Face dataset repo (default convention: Honkware/pack-llama-checkpoints) loaded via
    lazy huggingface_hub import.
    """
    resolved_path: Path
    source_label: str

    if manifest_path is not None:
        resolved_path = Path(manifest_path).expanduser().resolve()
        if not allow_repo_path and _is_inside_repo(resolved_path):
            raise ValueError(
                f"M_final manifest must live outside the pack-llama repository: {resolved_path}"
            )
        if not resolved_path.is_file():
            raise FileNotFoundError(f"M_final manifest not found: {resolved_path}")
        source_label = str(resolved_path)
    elif manifest_repo is not None:
        repo_id = str(manifest_repo).strip()
        if not repo_id:
            raise ValueError("manifest_repo must be a non-empty repo id")
        if hf_api is not None:
            dl_path = hf_api.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
            )
        else:
            from huggingface_hub import hf_hub_download

            dl_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision,
            )
        resolved_path = Path(dl_path).expanduser().resolve()
        source_label = f"hf://datasets/{repo_id}/{filename}"
    else:
        raise ValueError(
            "Provide either manifest_path (local file outside pack-llama) or manifest_repo "
            f"(e.g. {DEFAULT_MANIFEST_REPO})"
        )

    raw_bytes = resolved_path.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"M_final manifest must be a JSON object: {source_label}")

    verified_files: list[str] = []
    if verify_hashes:
        expected_canonical = (
            payload.get("canonical_sha256")
            or payload.get("payload_sha256")
            or payload.get("manifest_sha256")
        )
        if expected_canonical is not None:
            actual_canonical = compute_canonical_sha256(payload)
            if str(expected_canonical).lower() != actual_canonical.lower():
                raise ValueError(
                    f"M_final manifest canonical SHA-256 mismatch for {source_label}: "
                    f"expected {expected_canonical}, got {actual_canonical}"
                )

        files_map = payload.get("files")
        if isinstance(files_map, dict) and files_map:
            root = (
                Path(base_dir).expanduser().resolve()
                if base_dir is not None
                else resolved_path.parent
            )
            for rel_name, expected_hex in files_map.items():
                if not isinstance(expected_hex, str):
                    raise ValueError(f"Invalid SHA-256 entry for {rel_name!r} in {source_label}")
                target = (root / str(rel_name)).resolve()
                if not target.is_file():
                    raise FileNotFoundError(
                        f"Manifest-listed artifact missing for SHA-256 verification: {target}"
                    )
                actual_hex = compute_file_sha256(target)
                if actual_hex.lower() != expected_hex.lower():
                    raise ValueError(
                        f"SHA-256 mismatch for {rel_name}: expected {expected_hex}, got {actual_hex}"
                    )
                verified_files.append(str(rel_name))

    return {
        "source": source_label,
        "manifest_file_sha256": file_sha256,
        "verified_hashes": bool(verify_hashes),
        "verified_files": verified_files,
        "manifest": payload,
    }


def _extract_sequence(item: Any) -> tuple[str | int, ...] | None:
    if isinstance(item, dict):
        if "input_ids" in item and item["input_ids"] is not None:
            ids = item["input_ids"]
            return tuple(int(x) for x in ids)
        if "text" in item and isinstance(item["text"], str):
            return tokenize_words(item["text"])
        return None
    if isinstance(item, str):
        return tokenize_words(item)
    if isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
        if len(item) == 0:
            return ()
        if isinstance(item[0], (int,)):
            return tuple(int(x) for x in item)
        return tuple(str(x) for x in item)
    return None


def verify_eval_disjoint_from_cal(
    eval_items: Sequence[Any],
    cal_items: Sequence[Any],
    *,
    ngram_sizes: Sequence[int] = (13, 16),
) -> dict[str, Any]:
    """Verify evaluation items share zero exact 13-gram/16-gram overlaps with calibration rows."""
    sizes = sorted({int(n) for n in ngram_sizes if int(n) > 0})
    if not sizes:
        raise ValueError("ngram_sizes must contain at least one positive integer")

    cal_seqs = [s for s in (_extract_sequence(x) for x in cal_items) if s]
    eval_seqs = [(_extract_sequence(x) or ()) for x in eval_items]

    index = build_ngram_index(cal_seqs, ngram_sizes=sizes)
    overlapping_indices: list[int] = []
    hit_counts_by_n: dict[str, int] = {str(n): 0 for n in sizes}

    for idx, seq in enumerate(eval_seqs):
        if not seq:
            continue
        hits = find_ngram_overlaps(seq, index)
        row_hit = False
        for n, count in hits.items():
            if count > 0:
                hit_counts_by_n[str(n)] += int(count)
                row_hit = True
        if row_hit:
            overlapping_indices.append(idx)

    return {
        "disjoint": len(overlapping_indices) == 0,
        "overlap_count": len(overlapping_indices),
        "eval_count": len(eval_seqs),
        "cal_count": len(cal_seqs),
        "ngram_sizes": sizes,
        "overlapping_indices": overlapping_indices,
        "hit_counts_by_n": hit_counts_by_n,
    }
