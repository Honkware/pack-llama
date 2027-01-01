"""Six-pool orthogonal calibration corpus loader, QA filter, VLM descriptors, and multi-scale bucketing."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CORE_POOL_NAMES: tuple[str, ...] = (
    "web_prose",
    "code",
    "math_think",
    "agent_tool",
    "multilingual",
    "long_ctx",
)

VLM_POOL_NAMES: tuple[str, ...] = (
    "natural_scenes",
    "ocr_docvqa",
    "chart_ai2d",
    "ui_stem",
)

DEFAULT_STAGE1_LENGTHS: tuple[tuple[int, float], ...] = (
    (2048, 0.40),
    (4096, 0.40),
    (8192, 0.20),
)

DEFAULT_STAGE5_LENGTHS: tuple[tuple[int, float], ...] = (
    (2048, 0.50),
    (4096, 0.40),
    (8192, 0.10),
)

_WIKI_URL_RE = re.compile(r"wikipedia\.org|wikimedia\.org", flags=re.IGNORECASE)
_TRUNCATION_MARKERS: tuple[str, ...] = (
    "[truncated]",
    "<truncated>",
    "... (truncated)",
)


@dataclass(frozen=True)
class PoolSourceSpec:
    pool_name: str
    dataset_id: str
    config: str | None = None
    split: str = "train"
    text_field: str = "text"
    url_field: str | None = None
    exclude_wiki_urls: bool = False
    require_non_latin_frac: float = 0.0
    min_chars: int = 80


CORE_POOL_SPECS: dict[str, tuple[PoolSourceSpec, ...]] = {
    "web_prose": (
        PoolSourceSpec(
            pool_name="web_prose",
            dataset_id="HuggingFaceFW/fineweb-edu",
            config="sample-10BT",
            text_field="text",
            url_field="url",
            exclude_wiki_urls=True,
            min_chars=200,
        ),
        PoolSourceSpec(
            pool_name="web_prose",
            dataset_id="allenai/c4",
            config="en",
            text_field="text",
            url_field="url",
            exclude_wiki_urls=True,
            min_chars=200,
        ),
    ),
    "code": (
        PoolSourceSpec(
            pool_name="code",
            dataset_id="codeparrot/codeparrot-clean-valid",
            config=None,
            text_field="content",
            min_chars=120,
        ),
        PoolSourceSpec(
            pool_name="code",
            dataset_id="ise-uiuc/Magicoder-OSS-Instruct-75K",
            config=None,
            text_field="solution",
            min_chars=120,
        ),
    ),
    "math_think": (
        PoolSourceSpec(
            pool_name="math_think",
            dataset_id="HuggingFaceTB/finemath",
            config="finemath-4plus",
            text_field="text",
            min_chars=120,
        ),
    ),
    "agent_tool": (
        PoolSourceSpec(
            pool_name="agent_tool",
            dataset_id="interstellarninja/hermes_reasoning_tool_use",
            config=None,
            text_field="conversations",
            min_chars=80,
        ),
        PoolSourceSpec(
            pool_name="agent_tool",
            dataset_id="NousResearch/hermes-function-calling-v1",
            config="func_calling",
            text_field="conversations",
            min_chars=80,
        ),
        PoolSourceSpec(
            pool_name="agent_tool",
            dataset_id="HuggingFaceTB/smoltalk",
            config="smol-constraints",
            text_field="messages",
            min_chars=80,
        ),
    ),
    "multilingual": (
        PoolSourceSpec(
            pool_name="multilingual",
            dataset_id="HuggingFaceFW/fineweb-2",
            config="cmn_Hani",
            text_field="text",
            require_non_latin_frac=0.55,
            min_chars=120,
        ),
        PoolSourceSpec(
            pool_name="multilingual",
            dataset_id="HuggingFaceFW/fineweb-2",
            config="jpn_Jpan",
            text_field="text",
            require_non_latin_frac=0.55,
            min_chars=120,
        ),
        PoolSourceSpec(
            pool_name="multilingual",
            dataset_id="HuggingFaceFW/fineweb-2",
            config="rus_Cyrl",
            text_field="text",
            require_non_latin_frac=0.55,
            min_chars=120,
        ),
        PoolSourceSpec(
            pool_name="multilingual",
            dataset_id="HuggingFaceFW/fineweb-2",
            config="arb_Arab",
            text_field="text",
            require_non_latin_frac=0.55,
            min_chars=120,
        ),
    ),
    "long_ctx": (
        PoolSourceSpec(
            pool_name="long_ctx",
            dataset_id="zai-org/LongAlign-10k",
            config=None,
            text_field="messages",
            min_chars=1200,
        ),
    ),
}

VLM_POOL_SPECS: dict[str, tuple[PoolSourceSpec, ...]] = {
    "natural_scenes": (
        PoolSourceSpec(
            pool_name="natural_scenes",
            dataset_id="HuggingFaceM4/the_cauldron",
            config="vqav2",
            text_field="texts",
            min_chars=10,
        ),
    ),
    "ocr_docvqa": (
        PoolSourceSpec(
            pool_name="ocr_docvqa",
            dataset_id="HuggingFaceM4/the_cauldron",
            config="docvqa",
            text_field="texts",
            min_chars=10,
        ),
    ),
    "chart_ai2d": (
        PoolSourceSpec(
            pool_name="chart_ai2d",
            dataset_id="HuggingFaceM4/the_cauldron",
            config="chartqa",
            text_field="texts",
            min_chars=10,
        ),
        PoolSourceSpec(
            pool_name="chart_ai2d",
            dataset_id="HuggingFaceM4/the_cauldron",
            config="ai2d",
            text_field="texts",
            min_chars=10,
        ),
    ),
    "ui_stem": (
        PoolSourceSpec(
            pool_name="ui_stem",
            dataset_id="HuggingFaceM4/the_cauldron",
            config="scienceqa",
            text_field="texts",
            min_chars=10,
        ),
    ),
}


def non_latin_alpha_fraction(text: str) -> float:
    """Fraction of alphabetic characters outside basic/extended Latin blocks."""
    alpha_total = 0
    non_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        alpha_total += 1
        if ord(ch) > 0x024F:
            non_latin += 1
    if alpha_total == 0:
        return 0.0
    return non_latin / alpha_total


def _extract_record_text(row: dict[str, Any], text_field: str) -> str:
    val = row.get(text_field)
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                role = item.get("role") or item.get("from") or ""
                content = item.get("content") or item.get("value") or item.get("user") or ""
                assistant = item.get("assistant") or ""
                if role and content:
                    parts.append(f"{role}: {content}")
                elif content and assistant:
                    parts.append(f"user: {content}\nassistant: {assistant}")
                elif content:
                    parts.append(str(content))
        return "\n".join(parts)
    if val is None:
        return ""
    return str(val)


def has_repetition_loop(
    seq: Sequence[int | str],
    *,
    window: int = 32,
    max_repeats: int = 4,
) -> bool:
    """Detect whether any ``window``-sized span repeats at least ``max_repeats`` times."""
    n = len(seq)
    if window <= 0 or max_repeats <= 1 or n < window * max_repeats:
        return False
    counts: dict[tuple[int | str, ...], int] = {}
    for i in range(n - window + 1):
        span = tuple(seq[i : i + window])
        c = counts.get(span, 0) + 1
        if c >= max_repeats:
            return True
        counts[span] = c
    return False


def filter_on_policy_traces(
    traces: Iterable[str],
    *,
    tokenizer: Callable[[str], Sequence[int]] | None = None,
    loop_window: int = 32,
    loop_max_repeats: int = 4,
) -> tuple[list[str], dict[str, int]]:
    """Filter on-policy generations: drop unclosed <think>, truncation markers, and 32-tok >=4x loops."""
    kept: list[str] = []
    stats = {
        "total_in": 0,
        "kept": 0,
        "dropped_empty": 0,
        "dropped_unclosed_think": 0,
        "dropped_truncated": 0,
        "dropped_loop": 0,
    }
    for text in traces:
        stats["total_in"] += 1
        if not text or not text.strip():
            stats["dropped_empty"] += 1
            continue
        low = text.lower()
        if any(m in low for m in _TRUNCATION_MARKERS):
            stats["dropped_truncated"] += 1
            continue
        open_count = low.count("<think>")
        close_count = low.count("</think>")
        last_open = low.rfind("<think>")
        last_close = low.rfind("</think>")
        if open_count > close_count or (last_open != -1 and last_open > last_close):
            stats["dropped_unclosed_think"] += 1
            continue
        seq: Sequence[int | str]
        seq = tokenizer(text) if tokenizer is not None else text.split()
        if has_repetition_loop(seq, window=loop_window, max_repeats=loop_max_repeats):
            stats["dropped_loop"] += 1
            continue
        kept.append(text)
        stats["kept"] += 1
    return kept, stats


def parse_length_distribution(spec: str) -> tuple[tuple[int, float], ...]:
    """Parse CLI length distribution string like '2048:0.4,4096:0.4,8192:0.2'."""
    pairs: list[tuple[int, float]] = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid length spec entry '{tok}'; expected 'len:frac'")
        len_s, frac_s = tok.split(":", 1)
        length = int(len_s.strip())
        frac = float(frac_s.strip())
        if length <= 0 or frac < 0.0:
            raise ValueError(f"Invalid length/frac values in '{tok}'")
        pairs.append((length, frac))
    total = sum(f for _, f in pairs)
    if not pairs or total <= 0.0:
        raise ValueError(f"Length distribution '{spec}' must have positive total weight")
    return tuple((length, frac / total) for length, frac in pairs)


def bucket_rows_multiscale(
    rows: Sequence[Sequence[int]],
    total_rows: int,
    *,
    length_distribution: Sequence[tuple[int, float]] = DEFAULT_STAGE1_LENGTHS,
    min_tokens: int = 16,
) -> list[list[int]]:
    """Slice candidate token rows to match target multi-scale length distribution (pos-0 aligned)."""
    if total_rows <= 0 or not rows:
        return []
    total_w = sum(max(float(w), 0.0) for _, w in length_distribution)
    if total_w <= 0.0:
        raise ValueError("length_distribution weights must sum to > 0")
    norm_dist = [(int(length), max(float(w), 0.0) / total_w) for length, w in length_distribution]

    quotas: list[tuple[int, int]] = []
    assigned = 0
    for idx, (length, frac) in enumerate(norm_dist):
        if idx == len(norm_dist) - 1:
            q = max(0, total_rows - assigned)
        else:
            q = min(max(0, total_rows - assigned), int(round(total_rows * frac)))
            assigned += q
        quotas.append((length, q))

    # Build a clean pool sorted descending by length so longest (8K) buckets get genuinely long rows.
    pool = [list(int(t) for t in r) for r in rows if len(r) >= min_tokens]
    if not pool:
        return []
    used = [False] * len(pool)
    out: list[list[int]] = []

    for target_len, q in sorted(quotas, key=lambda x: x[0], reverse=True):
        if q <= 0:
            continue
        picked = 0
        # First pass: rows long enough to fill target_len cleanly from position 0.
        for i, row in enumerate(pool):
            if picked >= q:
                break
            if used[i]:
                continue
            if len(row) >= target_len:
                out.append(row[:target_len])
                used[i] = True
                picked += 1
        # Second pass: pack remaining longest unused rows truncated to target_len (pos-0 preserved).
        if picked < q:
            order = sorted(
                (i for i in range(len(pool)) if not used[i]),
                key=lambda i: len(pool[i]),
                reverse=True,
            )
            for i in order:
                if picked >= q:
                    break
                out.append(pool[i][:target_len])
                used[i] = True
                picked += 1
    return out


def default_pool_cache_dir() -> Path:
    return Path.home() / ".cache" / "pack_llama" / "cal_pools"


def _load_single_pool_live(
    pool_name: str,
    specs: Sequence[PoolSourceSpec],
    *,
    max_samples: int,
    dataset_loader: Callable[..., Any] | None = None,
) -> list[str]:
    if dataset_loader is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "datasets package is required to fetch calibration pools live; "
                "install pack-llama[bench] or populate cache_dir"
            ) from exc
        loader = load_dataset
    else:
        loader = dataset_loader

    collected: list[str] = []
    per_spec = max(1, (max_samples + len(specs) - 1) // len(specs))
    errors: list[str] = []

    for spec in specs:
        if len(collected) >= max_samples:
            break
        try:
            kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
            if spec.config is not None:
                ds = loader(spec.dataset_id, spec.config, **kwargs)
            else:
                ds = loader(spec.dataset_id, **kwargs)
        except Exception as exc:
            errors.append(f"{spec.dataset_id}({spec.config}): {exc}")
            continue

        added = 0
        for row in ds:
            if len(collected) >= max_samples or added >= per_spec:
                break
            if not isinstance(row, dict):
                continue
            if spec.exclude_wiki_urls and spec.url_field:
                url = str(row.get(spec.url_field, ""))
                if _WIKI_URL_RE.search(url):
                    continue
            text = _extract_record_text(row, spec.text_field)
            if len(text) < spec.min_chars:
                continue
            if (
                spec.require_non_latin_frac > 0.0
                and non_latin_alpha_fraction(text) < spec.require_non_latin_frac
            ):
                continue
            collected.append(text)
            added += 1

    if not collected:
        joined = "; ".join(errors) if errors else "no matching rows yielded"
        raise RuntimeError(f"Core calibration pool '{pool_name}' failed to load: {joined}")
    return collected[:max_samples]


def load_core_cal_pools(
    *,
    pool_names: Sequence[str] = CORE_POOL_NAMES,
    max_samples_per_pool: int = 128,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    extra_local_pools: dict[str, Sequence[str]] | None = None,
    dataset_loader: Callable[..., Any] | None = None,
) -> dict[str, list[str]]:
    """Load the 6 orthogonal core calibration pools with disk cache and fail-loud semantics."""
    cdir = Path(cache_dir) if cache_dir is not None else default_pool_cache_dir()
    out: dict[str, list[str]] = {}
    for name in pool_names:
        if extra_local_pools and name in extra_local_pools:
            rows = [t for t in extra_local_pools[name] if t and t.strip()]
            if not rows:
                raise RuntimeError(f"Local override for core pool '{name}' is empty")
            out[name] = rows[:max_samples_per_pool]
            continue
        if name not in CORE_POOL_SPECS:
            raise ValueError(f"Unknown core calibration pool '{name}'")
        cpath = cdir / f"{name}_n{int(max_samples_per_pool)}.jsonl"
        if use_cache and cpath.is_file():
            with cpath.open("r", encoding="utf-8") as f:
                cached = [json.loads(line)["text"] for line in f if line.strip()]
            if cached:
                out[name] = cached[:max_samples_per_pool]
                continue
        texts = _load_single_pool_live(
            name,
            CORE_POOL_SPECS[name],
            max_samples=max_samples_per_pool,
            dataset_loader=dataset_loader,
        )
        if use_cache:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            with cpath.open("w", encoding="utf-8") as f:
                for text in texts:
                    f.write(json.dumps({"text": text}, ensure_ascii=True) + "\n")
        out[name] = texts
    return out


def _deserialize_vlm_image_item(entry: dict[str, Any], pool_dir: Path) -> Any:
    if "__vlm_image_file__" in entry:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "Pillow is required to load cached PNG images from VLM calibration pool cache"
            ) from exc
        img_path = pool_dir / str(entry["__vlm_image_file__"])
        with Image.open(img_path) as im:
            return im.copy()
    if "__vlm_bytes_file__" in entry:
        return (pool_dir / str(entry["__vlm_bytes_file__"])).read_bytes()
    return entry.get("__vlm_json__")


def _read_cached_vlm_pool(pool_dir: Path) -> list[dict[str, Any]] | None:
    meta_path = pool_dir / "records.jsonl"
    if not meta_path.is_file():
        return None
    rows: list[dict[str, Any]] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        encoded_imgs = rec.get("images", [])
        decoded_imgs = [_deserialize_vlm_image_item(e, pool_dir) for e in encoded_imgs]
        images_val: Any = (
            decoded_imgs
            if rec.get("images_is_list", True)
            else (decoded_imgs[0] if decoded_imgs else None)
        )
        rows.append({"pool": rec["pool"], "images": images_val, "text": rec["text"]})
    return rows if rows else None


def _write_cached_vlm_pool(pool_dir: Path, rows: Sequence[dict[str, Any]]) -> None:
    pool_dir.mkdir(parents=True, exist_ok=True)
    meta_path = pool_dir / "records.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for row_idx, row in enumerate(rows):
            raw_imgs = row.get("images")
            is_list = isinstance(raw_imgs, list)
            img_list: list[Any] = (
                raw_imgs
                if isinstance(raw_imgs, list)
                else ([raw_imgs] if raw_imgs is not None else [])
            )
            encoded: list[dict[str, Any]] = []
            for img_idx, img in enumerate(img_list):
                if hasattr(img, "save") and hasattr(img, "size"):
                    rel = f"img_{row_idx}_{img_idx}.png"
                    img.save(pool_dir / rel, format="PNG")
                    encoded.append({"__vlm_image_file__": rel})
                elif isinstance(img, (bytes, bytearray)):
                    rel = f"img_{row_idx}_{img_idx}.bin"
                    (pool_dir / rel).write_bytes(bytes(img))
                    encoded.append({"__vlm_bytes_file__": rel})
                else:
                    encoded.append({"__vlm_json__": img})
            rec = {
                "pool": row["pool"],
                "text": row["text"],
                "images_is_list": is_list,
                "images": encoded,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_single_vlm_pool_live(
    pool_name: str,
    specs: Sequence[PoolSourceSpec],
    *,
    max_samples: int,
    dataset_loader: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    if dataset_loader is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "datasets package is required for VLM calibration pools; "
                "install pack-llama[bench] or populate cache_dir"
            ) from exc
        loader = load_dataset
    else:
        loader = dataset_loader

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    per_spec = max(1, (max_samples + len(specs) - 1) // len(specs))
    for spec in specs:
        if len(rows) >= max_samples:
            break
        try:
            ds = loader(spec.dataset_id, spec.config, split=spec.split, streaming=True)
        except Exception as exc:
            errors.append(f"{spec.dataset_id}({spec.config}): {exc}")
            continue
        added = 0
        for item in ds:
            if len(rows) >= max_samples or added >= per_spec:
                break
            if not isinstance(item, dict):
                continue
            images = item.get("images") or item.get("image")
            text = _extract_record_text(item, spec.text_field)
            if not images or len(text) < spec.min_chars:
                continue
            rows.append({"pool": pool_name, "images": images, "text": text})
            added += 1
    if not rows:
        joined = "; ".join(errors) if errors else "no matching rows yielded"
        raise RuntimeError(f"VLM calibration pool '{pool_name}' failed to load: {joined}")
    return rows[:max_samples]


def load_vlm_cal_pools(
    *,
    pool_names: Sequence[str] = VLM_POOL_NAMES,
    max_samples_per_pool: int = 32,
    cache_dir: Path | str | None = None,
    use_cache: bool = True,
    extra_local_pools: dict[str, Sequence[dict[str, Any]]] | None = None,
    dataset_loader: Callable[..., Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Load multimodal VLM calibration samples with disk caching and fail-loud semantics."""
    cdir = Path(cache_dir) if cache_dir is not None else default_pool_cache_dir() / "vlm"
    out: dict[str, list[dict[str, Any]]] = {}
    for name in pool_names:
        if extra_local_pools and name in extra_local_pools:
            rows = [dict(r) for r in extra_local_pools[name] if r.get("images") and r.get("text")]
            if not rows:
                raise RuntimeError(f"Local override for VLM pool '{name}' is empty")
            out[name] = rows[:max_samples_per_pool]
            continue
        if name not in VLM_POOL_SPECS:
            raise ValueError(f"Unknown VLM calibration pool '{name}'")
        pdir = cdir / f"vlm_{name}_n{int(max_samples_per_pool)}"
        if use_cache:
            cached = _read_cached_vlm_pool(pdir)
            if cached is not None:
                out[name] = cached[:max_samples_per_pool]
                continue
        rows = _load_single_vlm_pool_live(
            name,
            VLM_POOL_SPECS[name],
            max_samples=max_samples_per_pool,
            dataset_loader=dataset_loader,
        )
        if use_cache:
            _write_cached_vlm_pool(pdir, rows)
        out[name] = rows
    return out
