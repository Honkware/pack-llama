"""Benchmark decontamination (13-gram, 16-gram, and MinHash LSH) with signed audit manifests."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
_MERSENNE_PRIME = (1 << 61) - 1


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for stable n-gram/shingle hashing."""
    lowered = text.lower()
    stripped = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", stripped).strip()


def tokenize_words(text: str) -> tuple[str, ...]:
    norm = normalize_text(text)
    if not norm:
        return ()
    return tuple(norm.split(" "))


def _hash_ngram_bytes(items: Sequence[str | int]) -> bytes:
    joined = "\x1f".join(str(x) for x in items).encode("utf-8", errors="ignore")
    return hashlib.blake2b(joined, digest_size=8).digest()


def build_ngram_index(
    sequences: Iterable[Sequence[str | int]],
    *,
    ngram_sizes: Sequence[int] = (13, 16),
) -> dict[int, set[bytes]]:
    """Build exact n-gram digest sets for each requested n (default 13-gram AND 16-gram)."""
    sizes = sorted({int(n) for n in ngram_sizes if int(n) > 0})
    index: dict[int, set[bytes]] = {n: set() for n in sizes}
    for seq in sequences:
        items = list(seq)
        length = len(items)
        for n in sizes:
            if length < n:
                continue
            bucket = index[n]
            for i in range(length - n + 1):
                bucket.add(_hash_ngram_bytes(items[i : i + n]))
    return index


def find_ngram_overlaps(
    seq: Sequence[str | int],
    ngram_index: dict[int, set[bytes]],
) -> dict[int, int]:
    """Return hit counts per n-gram size present in ``ngram_index``."""
    items = list(seq)
    length = len(items)
    hits: dict[int, int] = {}
    for n, bucket in ngram_index.items():
        if not bucket or length < n:
            hits[n] = 0
            continue
        count = 0
        for i in range(length - n + 1):
            if _hash_ngram_bytes(items[i : i + n]) in bucket:
                count += 1
        hits[n] = count
    return hits


def has_ngram_overlap(
    seq: Sequence[str | int],
    ngram_index: dict[int, set[bytes]],
) -> bool:
    """Return True if ``seq`` shares any n-gram of any indexed size."""
    items = list(seq)
    length = len(items)
    for n, bucket in ngram_index.items():
        if not bucket or length < n:
            continue
        for i in range(length - n + 1):
            if _hash_ngram_bytes(items[i : i + n]) in bucket:
                return True
    return False


def _word_shingles(text: str, shingle_size: int = 5) -> set[int]:
    words = tokenize_words(text)
    if not words:
        return set()
    if len(words) < shingle_size:
        digest = hashlib.blake2b(" ".join(words).encode("utf-8"), digest_size=8).digest()
        return {int.from_bytes(digest, "little") % _MERSENNE_PRIME}
    out: set[int] = set()
    for i in range(len(words) - shingle_size + 1):
        raw = " ".join(words[i : i + shingle_size]).encode("utf-8")
        digest = hashlib.blake2b(raw, digest_size=8).digest()
        out.add(int.from_bytes(digest, "little") % _MERSENNE_PRIME)
    return out


def _make_hash_coeffs(num_perm: int, seed: int = 2026) -> list[tuple[int, int]]:
    coeffs: list[tuple[int, int]] = []
    for i in range(num_perm):
        h_a = hashlib.blake2b(f"a:{seed}:{i}".encode(), digest_size=8).digest()
        h_b = hashlib.blake2b(f"b:{seed}:{i}".encode(), digest_size=8).digest()
        a = (int.from_bytes(h_a, "little") % (_MERSENNE_PRIME - 1)) + 1
        b = int.from_bytes(h_b, "little") % _MERSENNE_PRIME
        coeffs.append((a, b))
    return coeffs


def _minhash_signature(shingles: set[int], coeffs: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    if not shingles:
        return tuple(0 for _ in coeffs)
    sig: list[int] = []
    for a, b in coeffs:
        best = min((a * s + b) % _MERSENNE_PRIME for s in shingles)
        sig.append(best)
    return tuple(sig)


class MinHashLSHIndex:
    """Pure-Python MinHash LSH with exact shingle-Jaccard verification."""

    def __init__(
        self,
        *,
        num_perm: int = 128,
        num_bands: int = 32,
        shingle_size: int = 5,
        jaccard_threshold: float = 0.75,
        seed: int = 2026,
    ) -> None:
        if num_perm <= 0 or num_bands <= 0 or num_perm % num_bands != 0:
            raise ValueError("num_perm must be a positive multiple of num_bands")
        self.num_perm = int(num_perm)
        self.num_bands = int(num_bands)
        self.rows_per_band = self.num_perm // self.num_bands
        self.shingle_size = int(shingle_size)
        self.jaccard_threshold = float(jaccard_threshold)
        self._coeffs = _make_hash_coeffs(self.num_perm, seed=seed)
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [
            defaultdict(list) for _ in range(self.num_bands)
        ]
        self._shingles: list[set[int]] = []
        self._doc_ids: list[str] = []

    def __len__(self) -> int:
        return len(self._shingles)

    def add(self, doc_id: str, text: str) -> None:
        shingles = _word_shingles(text, shingle_size=self.shingle_size)
        if not shingles:
            return
        idx = len(self._shingles)
        self._shingles.append(shingles)
        self._doc_ids.append(str(doc_id))
        sig = _minhash_signature(shingles, self._coeffs)
        r = self.rows_per_band
        for band in range(self.num_bands):
            key = sig[band * r : (band + 1) * r]
            self._buckets[band][key].append(idx)

    def query(self, text: str) -> tuple[bool, str | None, float]:
        """Return (is_match, matched_doc_id, exact_jaccard)."""
        shingles = _word_shingles(text, shingle_size=self.shingle_size)
        if not shingles or not self._shingles:
            return False, None, 0.0
        sig = _minhash_signature(shingles, self._coeffs)
        r = self.rows_per_band
        candidates: set[int] = set()
        for band in range(self.num_bands):
            key = sig[band * r : (band + 1) * r]
            hit_list = self._buckets[band].get(key)
            if hit_list:
                candidates.update(hit_list)
        if not candidates:
            return False, None, 0.0
        best_j = 0.0
        best_id: str | None = None
        for idx in candidates:
            ref = self._shingles[idx]
            inter = len(shingles & ref)
            if inter == 0:
                continue
            union = len(shingles | ref)
            j = inter / max(union, 1)
            if j > best_j:
                best_j = j
                best_id = self._doc_ids[idx]
        return best_j >= self.jaccard_threshold, best_id, best_j


@dataclass
class BenchmarkRecord:
    name: str
    status: str  # "checked" | "skipped_gated" | "missing_local"
    num_items: int = 0
    note: str = ""


@dataclass
class BenchmarkDecontamIndex:
    """Combined 13-gram + 16-gram + MinHash LSH decontamination index."""

    ngram_sizes: tuple[int, ...] = (13, 16)
    jaccard_threshold: float = 0.75
    shingle_size: int = 5
    num_perm: int = 128
    num_bands: int = 32
    _word_ngrams: dict[int, set[bytes]] = field(init=False)
    _token_ngrams: dict[int, set[bytes]] = field(init=False)
    _lsh: MinHashLSHIndex = field(init=False)
    records: dict[str, BenchmarkRecord] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sizes = tuple(sorted({int(n) for n in self.ngram_sizes if int(n) > 0}))
        self.ngram_sizes = sizes
        self._word_ngrams = {n: set() for n in sizes}
        self._token_ngrams = {n: set() for n in sizes}
        self._lsh = MinHashLSHIndex(
            num_perm=self.num_perm,
            num_bands=self.num_bands,
            shingle_size=self.shingle_size,
            jaccard_threshold=self.jaccard_threshold,
        )

    def add_benchmark_texts(self, name: str, texts: Iterable[str], *, note: str = "") -> int:
        count = 0
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                continue
            words = tokenize_words(text)
            for n in self.ngram_sizes:
                if len(words) >= n:
                    bucket = self._word_ngrams[n]
                    for i in range(len(words) - n + 1):
                        bucket.add(_hash_ngram_bytes(words[i : i + n]))
            self._lsh.add(f"{name}:{idx}", text)
            count += 1
        self.records[name] = BenchmarkRecord(
            name=name, status="checked", num_items=count, note=note
        )
        return count

    def add_benchmark_tokens(
        self,
        name: str,
        token_rows: Iterable[Sequence[int]],
        *,
        note: str = "",
    ) -> int:
        count = 0
        for row in token_rows:
            items = [int(x) for x in row]
            if not items:
                continue
            for n in self.ngram_sizes:
                if len(items) >= n:
                    bucket = self._token_ngrams[n]
                    for i in range(len(items) - n + 1):
                        bucket.add(_hash_ngram_bytes(items[i : i + n]))
            count += 1
        prev = self.records.get(name)
        if prev is not None and prev.status == "checked":
            prev.num_items += count
            if note and note not in prev.note:
                prev.note = f"{prev.note}; {note}".strip("; ")
        else:
            self.records[name] = BenchmarkRecord(
                name=name, status="checked", num_items=count, note=note
            )
        return count

    def mark_skipped_gated(self, name: str, reason: str = "gated_dataset_no_access") -> None:
        """Explicitly record a gated benchmark as unchecked rather than silently clean."""
        self.records[name] = BenchmarkRecord(
            name=name, status="skipped_gated", num_items=0, note=reason
        )

    def mark_missing_local(self, name: str, reason: str = "not_provided") -> None:
        self.records[name] = BenchmarkRecord(
            name=name, status="missing_local", num_items=0, note=reason
        )

    def check_text(self, text: str) -> tuple[bool, str]:
        """Return (is_contaminated, reason_string)."""
        words = tokenize_words(text)
        if words:
            hits = find_ngram_overlaps(words, self._word_ngrams)
            hit_str = ",".join(f"{n}g:{c}" for n, c in sorted(hits.items()) if c > 0)
            if hit_str:
                return True, f"word_ngram({hit_str})"
        is_dup, doc_id, jac = self._lsh.query(text)
        if is_dup:
            return True, f"minhash_lsh({doc_id},j={jac:.3f})"
        return False, ""

    def check_tokens(self, token_ids: Sequence[int]) -> tuple[bool, str]:
        items = [int(x) for x in token_ids]
        if items:
            hits = find_ngram_overlaps(items, self._token_ngrams)
            hit_str = ",".join(f"{n}g:{c}" for n, c in sorted(hits.items()) if c > 0)
            if hit_str:
                return True, f"token_ngram({hit_str})"
        return False, ""

    def filter_texts(self, texts: Iterable[str]) -> tuple[list[str], dict[str, Any]]:
        kept: list[str] = []
        dropped = 0
        reasons: dict[str, int] = defaultdict(int)
        for text in texts:
            bad, reason = self.check_text(text)
            if bad:
                dropped += 1
                key = reason.split("(", 1)[0]
                reasons[key] += 1
            else:
                kept.append(text)
        return kept, {
            "total_in": len(kept) + dropped,
            "kept": len(kept),
            "dropped": dropped,
            "drop_reasons": dict(reasons),
        }

    def filter_token_rows(
        self, rows: Iterable[Sequence[int]]
    ) -> tuple[list[list[int]], dict[str, Any]]:
        kept: list[list[int]] = []
        dropped = 0
        for row in rows:
            seq = [int(x) for x in row]
            bad, _reason = self.check_tokens(seq)
            if bad:
                dropped += 1
            else:
                kept.append(seq)
        return kept, {
            "total_in": len(kept) + dropped,
            "kept": len(kept),
            "dropped": dropped,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "ngram_sizes": list(self.ngram_sizes),
            "jaccard_threshold": self.jaccard_threshold,
            "shingle_size": self.shingle_size,
            "benchmarks": {
                k: {
                    "status": v.status,
                    "num_items": v.num_items,
                    "note": v.note,
                }
                for k, v in sorted(self.records.items())
            },
            "checked_count": sum(1 for v in self.records.values() if v.status == "checked"),
            "skipped_gated_count": sum(
                1 for v in self.records.values() if v.status == "skipped_gated"
            ),
        }


def _is_gated_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("gated", "401", "403", "unauthorized", "forbidden", "accept the conditions")
    )


def build_standard_decontam_index(
    *,
    extra_text_benchmarks: dict[str, Iterable[str]] | None = None,
    extra_token_benchmarks: dict[str, Iterable[Sequence[int]]] | None = None,
    load_remote: bool = False,
    include_gpqa_check: bool = True,
    ngram_sizes: Sequence[int] = (13, 16),
    jaccard_threshold: float = 0.75,
    shingle_size: int = 5,
    dataset_loader: Any | None = None,
) -> BenchmarkDecontamIndex:
    """Build a decontamination index for standard quant eval sets."""
    idx = BenchmarkDecontamIndex(
        ngram_sizes=tuple(ngram_sizes),
        jaccard_threshold=jaccard_threshold,
        shingle_size=shingle_size,
    )
    if extra_text_benchmarks:
        for name, texts in extra_text_benchmarks.items():
            idx.add_benchmark_texts(name, texts, note="provided_text")
    if extra_token_benchmarks:
        for name, rows in extra_token_benchmarks.items():
            idx.add_benchmark_tokens(name, rows, note="provided_tokens")

    if not load_remote:
        for bname in ("wikitext2_test", "owt_10k"):
            if bname not in idx.records:
                idx.mark_missing_local(bname, "load_remote=False")
        if include_gpqa_check and "gpqa_diamond" not in idx.records:
            idx.mark_skipped_gated("gpqa_diamond", "skipped_offline")
        return idx

    if dataset_loader is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "datasets package is required when load_remote=True; install pack-llama[bench]"
            ) from exc
        loader = load_dataset
    else:
        loader = dataset_loader

    if "wikitext2_test" not in idx.records:
        try:
            ds = loader("wikitext", "wikitext-2-raw-v1", split="test")
            idx.add_benchmark_texts(
                "wikitext2_test",
                (str(r.get("text", "")) for r in ds),
                note="wikitext/wikitext-2-raw-v1:test",
            )
        except Exception as exc:
            if _is_gated_error(exc):
                idx.mark_skipped_gated("wikitext2_test", str(exc)[:160])
            else:
                raise

    if "owt_10k" not in idx.records:
        try:
            ds_owt = loader("stas/openwebtext-10k", split="train")
            idx.add_benchmark_texts(
                "owt_10k",
                (str(r.get("text", "")) for r in ds_owt),
                note="stas/openwebtext-10k:train",
            )
        except Exception as exc:
            if _is_gated_error(exc):
                idx.mark_skipped_gated("owt_10k", str(exc)[:160])
            else:
                raise

    if include_gpqa_check and "gpqa_diamond" not in idx.records:
        try:
            ds_gpqa = loader("Idavidrein/gpqa", "gpqa_diamond", split="train")
            idx.add_benchmark_texts(
                "gpqa_diamond",
                (str(r.get("Question", "")) for r in ds_gpqa),
                note="Idavidrein/gpqa:gpqa_diamond",
            )
        except Exception as exc:
            if _is_gated_error(exc):
                idx.mark_skipped_gated("gpqa_diamond", f"gated_no_access: {str(exc)[:120]}")
            else:
                idx.mark_skipped_gated("gpqa_diamond", f"unavailable: {str(exc)[:120]}")
    return idx


def _canonical_payload_digest(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def write_decontam_manifest(
    out_path: Path | str,
    index: BenchmarkDecontamIndex,
    *,
    filter_stats: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a SHA-256 signed decontamination audit manifest JSON."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "index": index.summary(),
        "filter_stats": filter_stats or {},
        "metadata": metadata or {},
    }
    payload["manifest_sha256"] = _canonical_payload_digest(payload)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def verify_decontam_manifest(manifest_path: Path | str) -> tuple[bool, dict[str, Any]]:
    """Verify SHA-256 integrity of a decontamination audit manifest."""
    path = Path(manifest_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, {}
    if not isinstance(payload, dict):
        return False, {}
    recorded = str(payload.get("manifest_sha256", ""))
    computed = _canonical_payload_digest(payload)
    return bool(recorded) and (recorded == computed), payload
