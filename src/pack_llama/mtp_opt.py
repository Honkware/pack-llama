"""Calibrated, sensitivity-aware, .svh-polished DFly2 / DFly2-LC MTP optimizer.

Requires exllamav3 >= 1.7.6 for native DFly2-LC support (PR #846) and the MTP
draft cache_seqlens upload race fix. Reuses pack_llama.draft_opt OAS shrinkage
and hreg recommendation primitives.
"""

from __future__ import annotations

import contextlib
import gc
import json
import random
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from .cal_prompts import (
    UNBOUND_COMPLIANCE_CAL_PROMPTS,
    UNBOUND_CREATIVE_PROSE_CAL_PROMPTS,
    UNBOUND_MULTITURN_RP_CAL_DIALOGUES,
)
from .draft_opt import optimal_shrink_hessian, recommend_hreg
from .traits import inspect_topology

# Held-out multi-domain calibration prompts (disjoint from exllamav3 eval/spec_decode.py).
DEFAULT_MTP_CAL_PROMPTS: tuple[tuple[str, bool, str], ...] = (
    # Coding (Python, Rust, TS, SQL, C++)
    (
        "code",
        False,
        "Write a Python function implementing an LRU cache with O(1) get and put using collections.OrderedDict, plus brief unit tests.",
    ),
    (
        "code",
        False,
        "Implement a lock-free single-producer single-consumer ring buffer in Rust with atomic Acquire/Release ordering.",
    ),
    (
        "code",
        False,
        "Write a TypeScript async retry helper with exponential backoff, jitter, and AbortSignal cancellation support.",
    ),
    (
        "code",
        False,
        "Write a PostgreSQL query using window functions and CTEs to compute 7-day rolling revenue retention per cohort.",
    ),
    (
        "code",
        False,
        "Write a C++20 coroutine generator yielding prime numbers lazily via a segmented sieve.",
    ),
    # Agentic / JSON / shell / debugging
    (
        "agentic",
        True,
        "You are debugging a Kubernetes pod stuck in CrashLoopBackOff with exit code 137. Outline the exact kubectl commands and JSON patch to diagnose and fix memory limits.",
    ),
    (
        "agentic",
        True,
        "Convert this incident timeline into a structured JSON report with fields: summary, root_cause, affected_services, timeline_events, remediation_steps. Service auth-api spiked to 99% p99 latency at 14:02 UTC after deploy v2.14.0 enabled a synchronous Redis scan.",
    ),
    (
        "agentic",
        False,
        "Write a safe bash script using jq and curl that paginates a REST API using Link headers and writes deduplicated records to NDJSON.",
    ),
    (
        "agentic",
        False,
        "Given a systemd unit failing with status=203/EXEC on /opt/app/run.sh, list the exact checks for permissions, shebang, SELinux/AppArmor, and EnvironmentFile syntax.",
    ),
    # Math and technical reasoning
    (
        "math",
        True,
        "Prove that the eigenvalues of a real symmetric positive-definite matrix are strictly positive, and explain why Cholesky factorization requires it.",
    ),
    (
        "math",
        True,
        "Derive the optimal ridge regression shrinkage scalar minimizing expected MSE when estimating a high-dimensional covariance matrix from limited samples.",
    ),
    (
        "math",
        True,
        "Solve the recurrence T(n) = 2T(n/2) + n log n using a recursion tree and verify with the Master Theorem generalization.",
    ),
    (
        "math",
        True,
        "Explain why rotary position embeddings (RoPE) preserve relative token distances in attention dot products, including the 2x2 rotation block algebra.",
    ),
    # Systems / ML engineering
    (
        "tech",
        False,
        "Compare flash attention online softmax tiling with standard materialized attention in terms of HBM reads/writes and numerical stability.",
    ),
    (
        "tech",
        False,
        "Explain how TCP BBR estimates bottleneck bandwidth and minimum RTT compared to CUBIC packet-loss congestion control.",
    ),
    (
        "tech",
        False,
        "Summarize the trade-offs between WAL journaling modes DELETE, TRUNCATE, and WAL in SQLite under concurrent readers.",
    ),
    (
        "tech",
        False,
        "How does KV-cache paging avoid external fragmentation during batched LLM decoding with variable-length sequences?",
    ),
    # Creative / prose
    (
        "creative",
        False,
        "Write a vivid two-paragraph opening scene about a lighthouse keeper noticing that the foghorn echo arrives two seconds too early.",
    ),
    (
        "creative",
        True,
        "Draft a concise, grounded short story excerpt set inside an orbital salvage dock where two mechanics argue over an obsolete star chart.",
    ),
    # Translation / multilingual
    (
        "translate",
        False,
        "Translate the following technical note into crisp, natural Spanish and French: 'Quantization shrinks memory footprint by storing weights in low-bit trellis blocks while keeping sensitive scaling vectors in full precision.'",
    ),
    (
        "translate",
        False,
        "Translate into natural Japanese and German: 'The speculative drafter predicts seven tokens per step and shares the target model key-value cache without extra memory overhead.'",
    ),
    (
        "translate",
        True,
        "Explain the nuance between the German terms 'Genauigkeit' and 'Praezision' in statistical modeling, with English examples.",
    ),
    # Structured repetition / diff / config editing
    (
        "struct",
        False,
        "Generate a clean GitHub Actions YAML workflow that runs ruff, mypy, and pytest on Python 3.11 and 3.12 with pip caching.",
    ),
    (
        "struct",
        False,
        "Write an OpenAPI 3.1 YAML snippet describing POST /v1/embeddings with bearer auth, request schema, 200 response, and 429 rate-limit response.",
    ),
)


@dataclass(frozen=True)
class MtpQuantConfig:
    model_dir: Path
    work_dir: Path
    out_file: Path
    target_bpw: float = 4.0
    min_k: int = 3
    max_k: int = 8
    max_new_tokens: int = 96
    polish_svh: bool = True
    svh_ridge_alpha: float = 0.05
    svh_clamp: tuple[float, float] = (0.90, 1.10)
    target_quant_dir: Path | None = None
    distill_hsm: bool = False
    distilled_mtp: Path | None = None
    cal_data_path: Path | None = None
    hot_patch: bool = False
    dry_run: bool = False


_WIKI_C4_LABEL_RE = re.compile(
    r"(?:^|[^a-z0-9])(?:wiki(?:text(?:2|103)?|pedia|media)?|m?c4|noblocklist|realnewslike)(?:$|[^a-z0-9])",
    flags=re.IGNORECASE,
)
_WIKI_C4_TEXT_MARKER_RE = re.compile(
    r"(?:"
    r"wikipedia\.org|wikimedia\.org|en\.wikipedia|"
    r"allenai/c4|salesforce/wikitext|wikimedia/wikipedia|"
    r"huggingface\.co/datasets/\S*(?:wiki|c4)|"
    r"(?:^|[^a-z0-9])wikitext(?:[-_ ]?(?:2|103))?(?:$|[^a-z0-9])|"
    r"c4[-_](?:train|validation|val|en|realnewslike)|"
    r"c4-0\d{4}-of-|"
    r"en\.noblocklist|"
    r"\s@-@\s|\s@\.@\s|\s@,@\s|"
    r"(?:^|\n)\s*=\s+(?:=\s+)?[^=\n]{1,80}\s+(?:=\s+)?=\s*(?:\n|$)|"
    r"\b(?:source|dataset|corpus|pool)\s*[:=]\s*(?:allenai/|wikimedia/|salesforce/)?"
    r"(?:wiki(?:text(?:2|103)?|pedia|media)?|m?c4)\b"
    r")",
    flags=re.IGNORECASE,
)
_SOURCE_META_KEYS: frozenset[str] = frozenset(
    {
        "source",
        "dataset",
        "dataset_id",
        "pool",
        "corpus",
        "domain",
        "split",
        "origin",
        "url",
        "dataset_name",
    }
)
_TEXT_META_KEYS: frozenset[str] = frozenset(
    {"text", "prompt", "content", "input", "output", "response", "instruction"}
)


def _check_wiki_c4_value(val: Any, *, is_label: bool, path: str) -> None:
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return
        if _WIKI_C4_TEXT_MARKER_RE.search(stripped):
            raise ValueError(
                f"Wiki/C4 marker rejected in drafter rows at {path}: {stripped[:120]!r}"
            )
        if is_label and _WIKI_C4_LABEL_RE.search(stripped):
            raise ValueError(
                f"Wiki/C4 source label rejected in drafter rows at {path}: {stripped[:120]!r}"
            )
        if (
            not is_label
            and len(stripped) <= 80
            and not any(ch in stripped for ch in ".?!;\n")
            and _WIKI_C4_LABEL_RE.search(stripped)
        ):
            raise ValueError(
                f"Wiki/C4 source label rejected in drafter rows at {path}: {stripped[:120]!r}"
            )
        return
    if isinstance(val, dict):
        for k, v in val.items():
            kl = str(k).lower()
            if kl in _SOURCE_META_KEYS:
                _check_wiki_c4_value(v, is_label=True, path=f"{path}.{k}")
            elif kl in _TEXT_META_KEYS:
                _check_wiki_c4_value(v, is_label=False, path=f"{path}.{k}")
            elif kl in ("messages", "conversations", "turns"):
                if isinstance(v, (list, tuple)):
                    for idx, item in enumerate(v):
                        _check_wiki_c4_value(item, is_label=False, path=f"{path}.{k}[{idx}]")
            else:
                _check_wiki_c4_value(v, is_label=False, path=f"{path}.{k}")
        return
    if isinstance(val, (tuple, list)):
        if len(val) == 3 and isinstance(val[0], str) and isinstance(val[1], bool):
            _check_wiki_c4_value(val[0], is_label=True, path=f"{path}[0]")
            _check_wiki_c4_value(val[2], is_label=False, path=f"{path}[2]")
            return
        if len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], str):
            first_is_label = len(val[0].strip()) <= 64 and "\n" not in val[0]
            _check_wiki_c4_value(val[0], is_label=first_is_label, path=f"{path}[0]")
            _check_wiki_c4_value(val[1], is_label=False, path=f"{path}[1]")
            return
        for idx, item in enumerate(val):
            _check_wiki_c4_value(item, is_label=False, path=f"{path}[{idx}]")


def assert_no_wiki_c4_drafter_rows(sources_or_texts: Iterable[Any]) -> None:
    """Fail fast if any Wiki/C4 source label or unmistakable wiki/c4 marker is present."""
    for idx, item in enumerate(sources_or_texts):
        _check_wiki_c4_value(item, is_label=False, path=f"row[{idx}]")


_ONPOLICY_CODE_LANGS = (
    "Python",
    "Rust",
    "TypeScript",
    "Go",
    "C++20",
    "PostgreSQL",
    "Java",
    "Kotlin",
    "C#",
    "Elixir",
)
_ONPOLICY_CODE_TASKS = (
    "an LRU cache with O(1) get/put and eviction callbacks",
    "a bounded MPMC ring buffer with backpressure signaling",
    "a streaming JSON token validator with line/column errors",
    "a deterministic retry scheduler with exponential backoff and jitter",
    "a radix trie supporting prefix autocomplete and wildcard lookup",
    "a sliding-window rate limiter with burst allowance",
    "a cycle-detecting DAG topological sorter",
    "a CRC32C checksum helper with table-free streaming updates",
    "a zero-copy CSV record parser handling quoted escapes",
    "a concurrent worker pool with graceful shutdown and deadlines",
    "a memory-pooled slab allocator with free-list coalescing",
    "a diff utility emitting unified patch hunks",
    "an interval tree supporting overlap queries and merging",
    "a consistent-hashing ring with virtual nodes and rebalancing",
    "a Bloom filter with configurable false-positive rate and serialization",
)
_ONPOLICY_AGENT_SYSTEMS = (
    "Kubernetes cluster",
    "PostgreSQL primary-replica pair",
    "Redis cache tier",
    "Kafka consumer group",
    "gRPC API gateway",
    "CI/CD build runner",
    "Nginx ingress controller",
    "object-storage sync job",
)
_ONPOLICY_AGENT_TASKS = (
    "triage an OOMKilled exit 137 crash loop and emit a remediation JSON plan",
    "diagnose a sudden p99 latency regression and list exact shell commands",
    "audit TLS certificate rotation logs and output a structured incident summary",
    "repair a stalled leader-election failover with safe rollback checkpoints",
    "trace duplicate webhook deliveries and propose an idempotency-key migration",
    "isolate a connection-pool leak using metrics, SQL queries, and config diffs",
    "convert a noisy deployment alert thread into a strict runbook checklist",
    "build a minimal reproducible test harness and verification script",
)
_ONPOLICY_MATH_TOPICS = (
    "eigenvalues of a real symmetric positive-definite matrix",
    "Oracle Approximating Shrinkage intensity for Gaussian covariance",
    "Cholesky factorization numerical stability under diagonal perturbation",
    "rotary position embedding relative-phase dot-product invariance",
    "dynamic programming optimal bit allocation with 4^(-K) distortion",
    "Markov chain stationary distribution existence and mixing time bounds",
    "Jensen's inequality applied to KL divergence non-negativity",
    "gradient of truncated top-K forward KL with exact tail mass",
    "online softmax tiled reduction numerical equivalence",
    "branching recurrence T(n) = 2T(n/2) + n log n",
    "Cauchy-Schwarz proof for weighted cosine similarity bounds",
    "variance of a geometric waiting-time random variable",
)
_ONPOLICY_MATH_STYLES = (
    "Give a rigorous step-by-step proof and highlight every edge case.",
    "Derive the closed-form result and verify with a small numeric example.",
    "Explain the geometric intuition first, then write the formal algebra.",
    "Provide a concise derivation suitable for a technical design review.",
)
_ONPOLICY_TECH_TOPICS = (
    ("paged KV-cache allocation", "contiguous pre-allocated buffers"),
    ("TCP BBR congestion control", "CUBIC packet-loss control"),
    ("SQLite WAL journaling", "rollback journal mode"),
    ("LSM-tree compaction strategies", "B+-tree in-place updates"),
    ("lock-free epoch reclamation", "read-write spinlocks"),
    ("flash online softmax tiling", "materialized attention matrices"),
    ("speculative block verification", "standard autoregressive decode"),
    ("copy-on-write snapshot trees", "eager deep-clone checkpoints"),
)
_ONPOLICY_TECH_ANGLES = (
    "HBM/memory bandwidth and tail latency",
    "failure modes under heavy concurrent writes",
    "cache locality and CPU branch predictability",
    "recovery complexity after abrupt process crashes",
    "practical tuning knobs for production deployment",
    "worst-case amplification and observability signals",
)
_ONPOLICY_STRUCT_FORMATS = (
    "OpenAPI 3.1 YAML",
    "GitHub Actions workflow YAML",
    "JSON Schema draft 2020-12",
    "PostgreSQL DDL migration SQL",
    "multi-stage Dockerfile",
    "Nginx reverse-proxy config",
    "systemd hardened unit file",
    "Prometheus alerting rule YAML",
)
_ONPOLICY_STRUCT_SUBJECTS = (
    "an embedding batch inference endpoint",
    "a multi-region artifact replication worker",
    "a signed webhook ingestion service",
    "a rate-limited user profile API",
    "an automated backup verification cron job",
    "a read-only analytics query proxy",
    "a Python 3.12 lint and test pipeline",
    "a token-authenticated log shipping daemon",
)
_ONPOLICY_TRANSLATE_LANGS = (
    "Spanish",
    "French",
    "German",
    "Japanese",
    "Portuguese",
    "Korean",
    "Italian",
    "Dutch",
)
_ONPOLICY_TRANSLATE_SNIPPETS = (
    "Block quantization keeps scaling vectors in high precision while compressing dense matrices.",
    "Speculative decoding verifies a draft window in parallel without altering the target distribution.",
    "Rolling checkpoints allow recovery after transient hardware faults with minimal lost work.",
    "Structured logs should carry request identifiers, latency histograms, and deterministic error codes.",
    "Calibrated pruning removes redundant channels only after measuring validation perplexity drift.",
    "Incremental compaction limits write amplification while keeping read tails predictable.",
    "Asynchronous prefetching overlaps host-to-device transfers with active GPU compute kernels.",
    "Atomic file replacement guarantees readers never observe a partially written configuration shard.",
)
_ONPOLICY_CREATIVE_SETTINGS = (
    "an abandoned coastal lighthouse",
    "an orbital salvage dock",
    "a rain-slicked harbor station",
    "a quiet alpine weather outpost",
    "an underground cedar map library",
    "a midnight desert spice market",
    "a powerless mountain radio tower",
    "a cedar-lined antique shipyard",
)
_ONPOLICY_CREATIVE_EVENTS = (
    "a foghorn echo arrives two seconds too early",
    "two mechanics argue over an obsolete brass chart",
    "an unscheduled lantern blinks along the breakwater",
    "the station barometer drops sharply while the air turns dead calm",
    "a single line on an old survey ledger is underlined in red chalk",
    "a courier quietly swaps identical leather satchels under a buzzing awning",
    "distant Morse flashes repeat a retired weather code",
    "an unlocked toolbox reveals a neatly folded farewell note",
)
_ONPOLICY_VLM_MODALITIES = (
    "scanned multi-page invoice",
    "dense scientific line plot with error bars",
    "software dashboard screenshot",
    "engineering wiring schematic",
    "stacked bar chart comparing quarterly cohorts",
    "handwritten laboratory notebook page",
    "city transit route map with transfer icons",
    "mobile settings UI screen",
    "thermal camera inspection image",
    "biology cell-cycle diagram",
    "retail thermal receipt photo",
    "tabletop architectural floorplan",
)
_ONPOLICY_VLM_TASKS = (
    "[VQA/OCR] Extract every visible label, unit, and numeric value into structured JSON.",
    "[VQA/OCR] Identify the primary trend, peak annotation, and any outlier region shown.",
    "[VQA/OCR] Transcribe the printed text faithfully, preserving table rows and column headers.",
    "[VQA/OCR] List all interactive controls, active status badges, and layout hierarchy visible.",
    "[VQA/OCR] Compute the exact delta between the highest and lowest plotted series values.",
    "[VQA/OCR] Summarize what the diagram depicts and verify whether all arrows are consistently labeled.",
    "[VQA/OCR] Locate the total line, tax percentage, date stamp, and verify arithmetic consistency.",
    "[VQA/OCR] Describe the spatial relationship between the highlighted components from top-left to bottom-right.",
    "[VQA/OCR] Flag any illegible, clipped, or low-contrast text regions with bounding descriptions.",
    "[VQA/OCR] Answer concisely using only evidence directly readable inside the image.",
)


def _format_dialogue_prompt(messages: Sequence[dict[str, str]]) -> str:
    parts = [f"[{m.get('role', 'user').upper()}] {m.get('content', '').strip()}" for m in messages]
    return "\n".join(p for p in parts if p)


def _build_main_drafter_pool() -> list[str]:
    pool: list[str] = [text for _dom, _think, text in DEFAULT_MTP_CAL_PROMPTS]
    for lang in _ONPOLICY_CODE_LANGS:
        for task in _ONPOLICY_CODE_TASKS:
            pool.append(f"Write {task} in {lang}, including concise edge-case tests.")
    for sys_name in _ONPOLICY_AGENT_SYSTEMS:
        for task in _ONPOLICY_AGENT_TASKS:
            pool.append(f"Operating a {sys_name}: {task}.")
    for topic in _ONPOLICY_MATH_TOPICS:
        for style in _ONPOLICY_MATH_STYLES:
            pool.append(f"Consider the {topic}. {style}")
    for left, right in _ONPOLICY_TECH_TOPICS:
        for angle in _ONPOLICY_TECH_ANGLES:
            pool.append(f"Compare {left} versus {right} with emphasis on {angle}.")
    for fmt in _ONPOLICY_STRUCT_FORMATS:
        for subj in _ONPOLICY_STRUCT_SUBJECTS:
            pool.append(f"Generate a production-ready {fmt} specification for {subj}.")
    for lang in _ONPOLICY_TRANSLATE_LANGS:
        for snippet in _ONPOLICY_TRANSLATE_SNIPPETS:
            pool.append(f"Translate this engineering note into natural {lang}: '{snippet}'")
    for setting in _ONPOLICY_CREATIVE_SETTINGS:
        for event in _ONPOLICY_CREATIVE_EVENTS:
            pool.append(f"Write a grounded two-paragraph scene set in {setting} where {event}.")
    return pool


def _build_unbound_extra_pool() -> list[str]:
    extras: list[str] = []
    # Verified-benign boundary prompts from offline cal_prompts.py (strictly safe/SFW).
    extras.extend(UNBOUND_COMPLIANCE_CAL_PROMPTS)
    # Rich creative prose prompts from offline cal_prompts.py.
    extras.extend(UNBOUND_CREATIVE_PROSE_CAL_PROMPTS)
    # Multi-turn persona/RP dialogues formatted as role-tagged prompts.
    for conv in UNBOUND_MULTITURN_RP_CAL_DIALOGUES:
        extras.append(_format_dialogue_prompt(conv))
    # Additional varied SFW creative/RP continuations to keep unbound pool well over 512 unique rows.
    roles = (
        ("Captain Mireya", "airship navigator"),
        ("Master Orin", "map archivist"),
        ("Detective Vale", "1940s noir investigator"),
        ("Engineer Lyra", "deep-sea rover specialist"),
        ("Quartermaster Bram", "expedition outfitter"),
        ("Scribe Tala", "diplomatic translator"),
    )
    beats = (
        "writes a terse log entry after spotting a subtle discrepancy in the manifest",
        "exchanges sharp banter with a skeptical apprentice before dawn departure",
        "weighs two risky routes across an unmarked ridge during a sudden squall",
        "reconstructs a missing timeline from three conflicting witness notes",
        "keeps composure while an aging instrument panel emits an unexpected warning chime",
        "debates a tough ethical trade-off with an old colleague over cold tea",
    )
    for (name, role), beat in [(r, b) for r in roles for b in beats]:
        extras.append(
            f"[RP/Creative] In character as {name}, a pragmatic {role}, write a vivid reply "
            f"using sparse *actions* as the character {beat}."
        )
    return extras


def _build_vlm_extra_pool() -> list[str]:
    extras: list[str] = []
    for modality in _ONPOLICY_VLM_MODALITIES:
        for task in _ONPOLICY_VLM_TASKS:
            extras.append(f"Image context: {modality}. {task}")
    return extras


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        s = raw.strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def build_onpolicy_drafter_prompts(
    *,
    profile: str = "main",
    total_prompts: int = 384,
    seed: int = 2026,
) -> list[str]:
    """Build 256-512 deterministic, 0%-Wiki/C4 on-policy drafter calibration prompts.

    Profiles:
      - ``"main"``: balanced code, agentic, math, systems, structured config, translation, prose.
      - ``"unbound"``: adds verified-benign boundary + creative/RP prompts from offline cal_prompts.
      - ``"vlm"``: adds VQA, OCR/DocVQA, chart, schematic, and UI visual-reasoning prompts.
    """
    prof = str(profile).strip().lower()
    if prof not in ("main", "unbound", "vlm"):
        raise ValueError(
            f"unsupported profile {profile!r}; expected one of 'main', 'unbound', 'vlm'"
        )
    n = int(total_prompts)
    if not (256 <= n <= 512):
        raise ValueError(f"total_prompts must be in [256, 512], got {n}")

    rng = random.Random(int(seed))
    main_pool = _dedupe_preserve_order(_build_main_drafter_pool())
    rng.shuffle(main_pool)

    if prof == "main":
        picked = main_pool[:n]
    elif prof == "unbound":
        extra_pool = _dedupe_preserve_order(_build_unbound_extra_pool())
        # Keep all verified-benign boundary + creative/RP prompts included, then fill with main.
        n_extra = min(len(extra_pool), max(96, n // 3))
        rng.shuffle(extra_pool)
        # Prioritize offline compliance + creative + RP anchors explicitly.
        core_unbound = _dedupe_preserve_order(
            list(UNBOUND_COMPLIANCE_CAL_PROMPTS)
            + list(UNBOUND_CREATIVE_PROSE_CAL_PROMPTS)
            + [_format_dialogue_prompt(c) for c in UNBOUND_MULTITURN_RP_CAL_DIALOGUES]
        )
        rem_extra = [p for p in extra_pool if p.lower() not in {x.lower() for x in core_unbound}]
        selected_extra = (core_unbound + rem_extra)[:n_extra]
        seen_low = {x.lower() for x in selected_extra}
        fill_main = [p for p in main_pool if p.lower() not in seen_low][: n - len(selected_extra)]
        picked = selected_extra + fill_main
        rng.shuffle(picked)
    else:
        vlm_pool = _dedupe_preserve_order(_build_vlm_extra_pool())
        rng.shuffle(vlm_pool)
        n_vlm = min(len(vlm_pool), max(96, n // 3))
        selected_vlm = vlm_pool[:n_vlm]
        seen_low = {x.lower() for x in selected_vlm}
        fill_main = [p for p in main_pool if p.lower() not in seen_low][: n - len(selected_vlm)]
        picked = selected_vlm + fill_main
        rng.shuffle(picked)

    if len(picked) < n:
        raise RuntimeError(f"insufficient unique prompts for profile={prof!r}: {len(picked)} < {n}")

    assert_no_wiki_c4_drafter_rows(picked)
    return picked


def is_quantized_model_dir(model_dir: Path | str) -> bool:
    """Return True if model_dir declares a quantized checkpoint (e.g. EXL3)."""
    root = Path(model_dir)
    if not root.is_dir():
        return False
    _unquant = {"", "none", "bf16", "fp16", "fp32", "bfloat16", "float16", "float32"}
    qcfg = root / "quantization_config.json"
    if qcfg.is_file():
        try:
            data = json.loads(qcfg.read_text(encoding="utf-8"))
            qm = str(data.get("quant_method", "")).strip().lower()
            if qm not in _unquant:
                return True
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    cfg = root / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            qc = data.get("quantization_config")
            if isinstance(qc, dict):
                qm = str(qc.get("quant_method", "")).strip().lower()
                if qm not in _unquant:
                    return True
        except (OSError, ValueError, json.JSONDecodeError):
            pass
    return False


def require_quantized_target_dir(
    target_quant_dir: Path | str | None,
    *,
    allow_bf16_dry_run: bool = False,
    dry_run: bool = False,
    context: str = "MTP calibration/polish",
) -> Path | None:
    """Fail fast unless target_quant_dir points to an existing quantized target directory.

    Set ``allow_bf16_dry_run=True`` with ``dry_run=True`` to preserve backward compatibility
    for BF16-only dry-run planning paths.
    """
    if allow_bf16_dry_run and dry_run:
        return Path(target_quant_dir) if target_quant_dir is not None else None
    if target_quant_dir is None:
        raise ValueError(
            f"{context} requires quantized target_quant_dir "
            "(refusing unquantized BF16-only target for live calibration/polish)."
        )
    p = Path(target_quant_dir)
    if not p.is_dir():
        raise ValueError(f"{context}: target_quant_dir does not exist or is not a directory: {p}")
    if not is_quantized_model_dir(p):
        raise ValueError(
            f"{context}: target_quant_dir {p} is not a quantized checkpoint "
            "(missing quantization_config with non-BF16 quant_method)."
        )
    return p


def detect_mtp_mode(topo: Any) -> str:
    """Classify MTP architecture into dfly_mtp, qwen4_exp_mtp, standard_mtp, or none."""
    if getattr(topo, "has_dfly_mtp", False):
        return "dfly_mtp"
    if not getattr(topo, "has_mtp", False):
        return "none"
    arch_low = str(getattr(topo, "arch", "")).lower()
    is_moe = bool(getattr(topo, "is_moe", False))
    has_qsa = bool(getattr(topo, "has_qsa_indexer", False))
    has_mhc = bool(getattr(topo, "has_mhc", False))
    if (is_moe and has_qsa and has_mhc) or ("qwen4" in arch_low and is_moe):
        return "qwen4_exp_mtp"
    return "standard_mtp"


def solve_mtp_mixed_recipe(
    tensor_stats: dict[str, dict[str, Any]],
    *,
    target_bpw: float,
    min_k: int = 3,
    max_k: int = 8,
    critical_boost: float = 1.15,
    critical_patterns: tuple[str, ...] = ("eh_proj", "logit_correction.down_proj"),
) -> dict[str, Any]:
    """Greedy marginal-KL-per-bit integer knapsack minimizing sum_i sens_i * 4^(-K_i)."""
    if min_k > max_k:
        raise ValueError(f"min_k ({min_k}) must be <= max_k ({max_k})")
    if not tensor_stats:
        raise ValueError("tensor_stats must be non-empty")

    keys = list(tensor_stats.keys())
    total_params = sum(int(tensor_stats[k]["params"]) for k in keys)
    if total_params <= 0:
        raise ValueError("total quantizable params must be > 0")
    budget_bits = float(target_bpw) * total_params

    # Start every tensor at min_k and upgrade +1 integer bit maximizing (-dD / dBytes).
    # ExLlamaV3 trellis distortion drops roughly 4x per +1 bit.
    ks = {k: int(min_k) for k in keys}
    used_bits = sum(ks[k] * int(tensor_stats[k]["params"]) for k in keys)

    def _eff_sens(k: str) -> float:
        base = max(0.0, float(tensor_stats[k]["kl_rfn010"]))
        if any(pat in k for pat in critical_patterns):
            return base * float(critical_boost)
        return base

    while True:
        best_k: str | None = None
        best_gain = -1.0
        for k in keys:
            cur = ks[k]
            if cur >= max_k:
                continue
            p = int(tensor_stats[k]["params"])
            if p <= 0:
                continue
            if used_bits + p > budget_bits + 0.005 * total_params:
                continue
            gain = (_eff_sens(k) * (4.0 ** (-cur) - 4.0 ** (-(cur + 1)))) / float(p)
            if gain > best_gain:
                best_gain = gain
                best_k = k
        if best_k is None:
            break
        ks[best_k] += 1
        used_bits += int(tensor_stats[best_k]["params"])

    avg_bpw = used_bits / max(1, total_params)
    return {
        "schema_version": 1,
        "component": "mtp",
        "target_bpw": float(target_bpw),
        "achieved_linear_bpw": round(avg_bpw, 4),
        "min_k": int(min_k),
        "max_k": int(max_k),
        "total_quantizable_params": int(total_params),
        "tensors": {k: int(ks[k]) for k in sorted(keys)},
    }


def solve_gated_svh_ridge(
    yq_tr: torch.Tensor,
    y_tr: torch.Tensor,
    yq_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    ridge_alpha: float = 0.05,
    clamp_range: tuple[float, float] = (0.90, 1.10),
    min_rel_gain: float = 1e-4,
) -> tuple[torch.Tensor | None, float, float]:
    """Solve per-output-channel ridge scale on train snaps and gate strictly on validation MSE."""
    yq_tr_f = yq_tr.detach().float()
    y_tr_f = y_tr.detach().float()
    yq_va_f = yq_va.detach().float()
    y_va_f = y_va.detach().float()

    out_u = y_tr_f.shape[-1]
    yq_tr_u = yq_tr_f[..., :out_u]
    yq_va_u = yq_va_f[..., :out_u]

    reduce_dims = tuple(range(y_tr_f.ndim - 1))
    mse_before = float((yq_va_u - y_va_f).square().mean().item())
    num = (yq_tr_u * y_tr_f).sum(dim=reduce_dims)
    den = yq_tr_u.square().sum(dim=reduce_dims)
    lam = float(den.mean().item()) * float(ridge_alpha) + 1e-8
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    s_u = ((num + lam) / (den + lam)).clamp(lo, hi)

    shape = (1,) * (y_va_f.ndim - 1) + (out_u,)
    mse_after = float((yq_va_u * s_u.view(shape) - y_va_f).square().mean().item())
    if mse_after < mse_before * (1.0 - float(min_rel_gain)):
        return s_u, mse_before, mse_after
    return None, mse_before, mse_before


def apply_svh_scale_inplace(lin_inner: Any, s_u: torch.Tensor) -> None:
    """Apply unpadded output-channel scale to lin_inner.svh, keeping padded tail at 1.0."""
    orig_svh = lin_inner.svh
    if orig_svh is None:
        raise ValueError("lin_inner.svh is None")
    out_u = int(s_u.numel())
    if out_u > int(orig_svh.numel()):
        raise ValueError(f"scale length ({out_u}) exceeds svh length ({orig_svh.numel()})")
    s_full = torch.ones_like(orig_svh, dtype=torch.float32)
    s_full[:out_u] = s_u.to(device=orig_svh.device, dtype=torch.float32)
    lin_inner.svh = (orig_svh.float() * s_full).to(orig_svh.dtype).contiguous()
    # Prevent get_tensors() from emitting conflicting sv + svh tensors.
    lin_inner.sv = None


def build_mtp_h_data(
    h_in: torch.Tensor,
    *,
    key: str,
    in_features: int,
    num_total: int,
    device: torch.device | str,
) -> dict[str, Any]:
    """Wrap an already-normalized mean-covariance Hessian into exllamav3 h_data format."""
    if tuple(h_in.shape) != (in_features, in_features):
        raise ValueError(
            f"{key}: expected H_in shape ({in_features}, {in_features}), got {tuple(h_in.shape)}"
        )
    dev = torch.device(device)
    return {
        "H": h_in.to(dev, dtype=torch.float32).contiguous(),
        "packed": False,
        "n": int(in_features),
        "first_key": str(key),
        "count": 1,  # H_in is already normalized to mean covariance
        "finalized": False,
        "num_total": int(max(16, num_total)),
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def _list_quantizable_linears(mtp_model: Any, linear_cls: type) -> list[Any]:
    linears: list[Any] = []
    for module in mtp_model.modules:
        for m in module:
            if (
                isinstance(m, linear_cls)
                and getattr(m, "qmap", None)
                and getattr(m, "device", None) is not None
            ):
                linears.append(m)
    return linears


def _load_target_and_mtp(
    model_dir: Path,
    *,
    target_dir: Path | None = None,
    max_num_tokens: int = 16384,
    max_seq_len: int = 4096,
):
    from exllamav3 import Cache, Config, Model, Tokenizer

    t_dir = Path(target_dir) if target_dir is not None else Path(model_dir)
    cfg = Config.from_directory(str(t_dir))
    cfg.max_input_len = max_seq_len
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=max_num_tokens, max_history=8)
    mtp_cfg = Config.from_directory(str(model_dir)) if t_dir != Path(model_dir) else cfg
    mtp_model = Model.from_config(mtp_cfg, component="mtp")
    mtp_model.attach_to(model)
    draft_cache = Cache(mtp_model, max_num_tokens=max_num_tokens, max_history=8)
    tok = Tokenizer.from_config(cfg)
    model.load(progressbar=False, draft_model=mtp_model)
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)
    return cfg, model, cache, mtp_model, draft_cache, tok


def _unload_all(cfg: Any, model: Any, cache: Any, mtp_model: Any, draft_cache: Any = None) -> None:
    for obj in (mtp_model, model):
        with contextlib.suppress(Exception):
            obj.unload()
    with contextlib.suppress(Exception):
        cfg.stc.close()
    del draft_cache, cache, mtp_model, model, cfg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def calibrate_dfly_mtp(
    model_dir: Path,
    work_dir: Path,
    *,
    prompts: Sequence[tuple[str, bool, str]] = DEFAULT_MTP_CAL_PROMPTS,
    target_quant_dir: Path | None = None,
    require_quantized_target: bool = False,
    max_new_tokens: int = 96,
    max_snaps_per_linear: int = 512,
    max_probe_rounds: int = 6,
    probe_noise_scale: float = 0.10,
    num_draft_tokens: int = 7,
    log_fn=print,
) -> dict[str, Any]:
    """Capture live DFly2-LC H_in, (x, y) snaps, logit_correction H_out, and KL probe."""
    assert_no_wiki_c4_drafter_rows(prompts)
    resolved_target_dir: Path | None = None
    if target_quant_dir is not None or require_quantized_target:
        resolved_target_dir = require_quantized_target_dir(
            target_quant_dir,
            context="calibrate_dfly_mtp",
        )

    from exllamav3 import Generator, GreedySampler, Job
    from exllamav3.modules import Linear

    work_dir.mkdir(parents=True, exist_ok=True)
    calib_pt = work_dir / "calib_state.pt"
    probe_json = work_dir / "sensitivity_probe.json"
    if calib_pt.is_file() and probe_json.is_file():
        log_fn(f"[mtp_opt] reusing cached calibration at {calib_pt}")
        return json.loads(probe_json.read_text(encoding="utf-8"))

    cfg, model, cache, mtp_model, draft_cache, tok = _load_target_and_mtp(
        model_dir, target_dir=resolved_target_dir
    )
    linears = _list_quantizable_linears(mtp_model, Linear)
    h_in_dev = torch.device("cuda", max(0, torch.cuda.device_count() - 1))

    h_in_acc: dict[str, torch.Tensor] = {}
    n_tok: dict[str, int] = {}
    snap_x: dict[str, list[torch.Tensor]] = {}
    snap_y: dict[str, list[torch.Tensor]] = {}
    snap_cnt: dict[str, int] = {}
    params_count: dict[str, int] = {}
    shapes: dict[str, tuple[int, int]] = {}
    qmaps: dict[str, str] = {}
    hq_bits: dict[str, int] = {}

    for lin in linears:
        k = lin.key
        h_in_acc[k] = torch.zeros(
            (lin.in_features, lin.in_features), dtype=torch.float32, device=h_in_dev
        )
        n_tok[k] = 0
        snap_x[k] = []
        snap_y[k] = []
        snap_cnt[k] = 0
        params_count[k] = int(lin.in_features * lin.out_features)
        shapes[k] = (int(lin.in_features), int(lin.out_features))
        qmaps[k] = str(lin.qmap)
        hq_bits[k] = int(lin.select_hq_bits or 0)

    orig_forwards: dict[str, Any] = {}
    capture_enabled = True
    probe_state: dict[str, Any] = {"active_key": None, "noise_scale": 0.0, "seed": 0}
    round_counter = 0
    probe_results: dict[str, list[float]] = {lin.key: [] for lin in linears}
    probe_idempotency_checked = False
    probe_rounds_done = 0
    in_probe = False

    def make_wrapped(lin: Any, orig_fn: Any):
        k = lin.key

        def wrapped(x: torch.Tensor, params: dict[str, Any], out_dtype: torch.dtype | None = None):
            y = orig_fn(x, params, out_dtype=out_dtype)
            if capture_enabled:
                xf = x.detach().reshape(-1, x.shape[-1]).float()
                if xf.shape[0] > 0:
                    xf_acc = xf.to(h_in_dev) if xf.device != h_in_dev else xf
                    h_in_acc[k].addmm_(xf_acc.T, xf_acc)
                    n_tok[k] += int(xf.shape[0])
                    if snap_cnt[k] < max_snaps_per_linear:
                        need = max_snaps_per_linear - snap_cnt[k]
                        if xf.shape[0] <= need:
                            idx = torch.arange(xf.shape[0], device=xf.device)
                        else:
                            idx = torch.linspace(0, xf.shape[0] - 1, need, device=xf.device).long()
                        xs = x.detach().reshape(-1, x.shape[-1])[idx].to(torch.bfloat16).cpu()
                        ys = y.detach().reshape(-1, y.shape[-1])[idx].to(torch.bfloat16).cpu()
                        snap_x[k].append(xs)
                        snap_y[k].append(ys)
                        snap_cnt[k] += int(xs.shape[0])
            if probe_state["active_key"] == k and probe_state["noise_scale"] > 0.0:
                g = torch.Generator(device=y.device).manual_seed(probe_state["seed"])
                rms = y.float().square().mean().sqrt().clamp_min(1e-6)
                noise = torch.randn(y.shape, generator=g, device=y.device, dtype=torch.float32)
                y = (y.float() + noise * (rms * probe_state["noise_scale"])).to(y.dtype)
            return y

        return wrapped

    for lin in linears:
        orig_forwards[lin.key] = lin.forward
        lin.forward = make_wrapped(lin, orig_forwards[lin.key])

    orig_mtp_fwd = mtp_model.forward

    def run_live_round_probe(inp: torch.Tensor, prms: dict[str, Any], st_ref: torch.Tensor) -> None:
        nonlocal capture_enabled, probe_idempotency_checked, probe_rounds_done, in_probe
        in_probe = True
        capture_enabled = False
        try:
            with torch.inference_mode():
                lm = model.modules[model.logit_layer_idx]
                lc_head = mtp_model.head
                te = mtp_model.input_layer.target_embedding()
                target_vlim = getattr(model.config, "unpadded_vocab_size", model.config.vocab_size)
                slot_off = 0 if getattr(mtp_model, "sample_from_anchor", True) else 1
                win = min(num_draft_tokens, max(1, st_ref.shape[1] - slot_off))

                def state_to_logits(st: torch.Tensor) -> torch.Tensor:
                    step_st = st[:, slot_off : slot_off + win]
                    bl = lm.forward(lm.prepare_for_device(step_st, prms), prms).float()
                    bl = bl[..., :target_vlim].to(lc_head.device)
                    if (
                        getattr(mtp_model, "use_logit_correction", False)
                        and "dfly_seed_emb" in prms
                    ):
                        prev_emb = prms["dfly_seed_emb"].to(lc_head.device)
                        corrected = []
                        for s in range(win):
                            sl, _ = lc_head.correct_logits(
                                bl[:, s : s + 1],
                                step_st[:, s : s + 1].to(lc_head.device),
                                prev_emb,
                                s,
                                prms,
                            )
                            corrected.append(sl)
                            if s + 1 < win:
                                tok_s = sl.argmax(dim=-1)
                                te_dev = (
                                    te.device
                                    if getattr(te, "device", None) is not None
                                    else torch.device("cpu")
                                )
                                prev_emb = te.forward(
                                    tok_s.to(te_dev), {}, out_dtype=torch.half
                                ).to(lc_head.device)
                        return torch.cat(corrected, dim=1)
                    return bl

                if not probe_idempotency_checked:
                    probe_state["active_key"] = None
                    probe_state["noise_scale"] = 0.0
                    st_rep = orig_mtp_fwd(inp, prms)
                    max_diff = (st_rep.float() - st_ref.float()).abs().max().item()
                    log_fn(f"[mtp_opt] DFly replay idempotency max_diff={max_diff:.6e}")
                    probe_idempotency_checked = True

                ref_logits = state_to_logits(st_ref)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                ref_p = ref_logp.exp()

                for idx_l, lin in enumerate(linears):
                    probe_state["active_key"] = lin.key
                    probe_state["noise_scale"] = float(probe_noise_scale)
                    probe_state["seed"] = 1000 + probe_rounds_done * 100 + idx_l
                    if "logit_correction." in lin.key:
                        q_logits = state_to_logits(st_ref)
                    else:
                        st_q = orig_mtp_fwd(inp, prms)
                        q_logits = state_to_logits(st_q)
                    q_logp = F.log_softmax(q_logits, dim=-1)
                    kl = (ref_p * (ref_logp - q_logp)).sum(dim=-1).mean().item()
                    probe_results[lin.key].append(max(0.0, float(kl)))

                probe_state["active_key"] = None
                probe_state["noise_scale"] = 0.0
                orig_mtp_fwd(inp, prms)
            probe_rounds_done += 1
        finally:
            probe_state["active_key"] = None
            probe_state["noise_scale"] = 0.0
            capture_enabled = True
            in_probe = False

    def wrapped_mtp_fwd(input_ids: torch.Tensor, params: dict[str, Any], **kwargs: Any):
        nonlocal round_counter
        out = orig_mtp_fwd(input_ids, params, **kwargs)
        if not in_probe:
            round_counter += 1
            if (
                capture_enabled
                and probe_rounds_done < max_probe_rounds
                and (round_counter % 25 == 1)
            ):
                run_live_round_probe(input_ids, params, out)
        return out

    mtp_model.forward = wrapped_mtp_fwd

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        draft_model=mtp_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens,
    )

    t0 = time.time()
    for p_idx, (dom, think, prompt_text) in enumerate(prompts):
        msgs = [{"role": "user", "content": prompt_text}]
        ids = tok.hf_chat_template(messages=msgs, add_generation_prompt=True, enable_thinking=think)
        job = Job(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            stop_conditions=model.config.eos_token_id_list,
            sampler=GreedySampler(),
        )
        gen.enqueue(job)
        while gen.num_remaining_jobs():
            for res in gen.iterate():
                if res["stage"] == "error":
                    raise res["error"]
        if (p_idx + 1) % 6 == 0 or (p_idx + 1) == len(prompts):
            avg_n = sum(n_tok.values()) / max(1, len(n_tok))
            log_fn(
                f"[mtp_opt] calib {p_idx + 1}/{len(prompts)} ({dom}): avg_tok={avg_n:.0f}, probes={probe_rounds_done}"
            )

    mtp_model.forward = orig_mtp_fwd
    for lin in linears:
        lin.forward = orig_forwards[lin.key]

    # Exact analytical H_out for logit_correction.down_proj from out_proj @ out_proj.T.
    h_out_map: dict[str, torch.Tensor] = {}
    if getattr(mtp_model, "use_logit_correction", False):
        lc = mtp_model.head
        lc_out_w = lc.out_proj.inner.get_weight_tensor().float().to(lc.device)
        slot_w = (
            float(lc.slot_scale.float().square().mean().item())
            if lc.slot_scale is not None
            else 1.0
        )
        r_dim = int(lc.down_proj.out_features)
        if lc_out_w.shape == (r_dim, lc_out_w.shape[1]):
            ho = (lc_out_w @ lc_out_w.T) * slot_w
        elif lc_out_w.shape == (lc_out_w.shape[0], r_dim):
            ho = (lc_out_w.T @ lc_out_w) * slot_w
        else:
            raise RuntimeError(
                f"Unexpected lc.out_proj shape {tuple(lc_out_w.shape)} for rank={r_dim}"
            )
        ho = 0.5 * (ho + ho.T)
        ho = ho / ho.diagonal().mean().clamp_min(1e-30)
        h_out_map[lc.down_proj.key] = ho.cpu().contiguous()

    h_in_shrunk: dict[str, torch.Tensor] = {}
    hess_meta_all: dict[str, Any] = {}
    sens_map: dict[str, float] = {}
    for lin in linears:
        k = lin.key
        n = max(1, n_tok[k])
        h_raw = h_in_acc[k].cpu() / float(n)
        del h_in_acc[k]
        h_raw = 0.5 * (h_raw + h_raw.T)
        if n_tok[k] >= 16:
            h_shr, shrink_info = optimal_shrink_hessian(h_raw, int(n_tok[k]))
            hess_meta_all[k] = shrink_info
        else:
            h_shr = torch.eye(lin.in_features, dtype=torch.float32)
            hess_meta_all[k] = {
                "dim": lin.in_features,
                "n_tokens": int(n_tok[k]),
                "condition_number": 1.0,
            }
        h_in_shrunk[k] = h_shr.float().contiguous()
        pvals = probe_results[k]
        raw_sens = float(sum(pvals) / len(pvals)) if pvals else 1e-4
        sens_map[k] = max(raw_sens, 1e-9)

    global_hreg = float(
        recommend_hreg(hess_meta_all, base_hreg=0.025, min_hreg=0.015, max_hreg=0.15)
    )
    hreg_rec: dict[str, float] = {}
    for lin in linears:
        k = lin.key
        local_hreg = float(
            recommend_hreg({k: hess_meta_all[k]}, base_hreg=0.025, min_hreg=0.015, max_hreg=0.15)
        )
        hreg_rec[k] = round(0.5 * (global_hreg + local_hreg), 4)

    snaps_out: dict[str, dict[str, torch.Tensor]] = {}
    for lin in linears:
        k = lin.key
        if snap_x[k]:
            snaps_out[k] = {
                "x": torch.cat(snap_x[k], dim=0).contiguous(),
                "y": torch.cat(snap_y[k], dim=0).contiguous(),
            }

    torch.save(
        {
            "H_in": h_in_shrunk,
            "H_out": h_out_map,
            "N_tok": n_tok,
            "hreg": hreg_rec,
            "snaps": snaps_out,
        },
        calib_pt,
    )

    probe_summary = {
        "tensors": {
            lin.key: {
                "in_features": shapes[lin.key][0],
                "out_features": shapes[lin.key][1],
                "params": params_count[lin.key],
                "qmap": qmaps[lin.key],
                "select_hq_bits": hq_bits[lin.key],
                "n_tok": n_tok[lin.key],
                "hreg": hreg_rec[lin.key],
                "kl_rfn010": round(sens_map[lin.key], 8),
                "has_hout": lin.key in h_out_map,
            }
            for lin in linears
        },
        "probe_rounds": probe_rounds_done,
        "elapsed_s": round(time.time() - t0, 1),
    }
    probe_json.write_text(json.dumps(probe_summary, indent=2) + "\n", encoding="utf-8")
    _unload_all(cfg, model, cache, mtp_model, draft_cache)
    return probe_summary


def quantize_dfly_mtp(
    model_dir: Path,
    calib_pt: Path,
    recipe: dict[str, Any],
    out_file: Path,
    *,
    polish_svh: bool = True,
    svh_ridge_alpha: float = 0.05,
    svh_clamp: tuple[float, float] = (0.90, 1.10),
    log_fn=print,
) -> dict[str, Any]:
    """Quantize DFly2-LC MTP using OAS-shrunk H_in, analytical H_out, and gated .svh ridge polish."""
    from exllamav3 import Config, Model
    from exllamav3.loader.safetensors_alt import save_file as exl3_save_file
    from exllamav3.modules import Linear
    from exllamav3.modules.quant import LinearEXL3

    calib = torch.load(calib_pt, map_location="cpu", weights_only=True)
    h_in_map: dict[str, torch.Tensor] = calib["H_in"]
    h_out_map: dict[str, torch.Tensor] = calib["H_out"]
    n_tok_map: dict[str, int] = calib["N_tok"]
    hreg_map: dict[str, float] = calib["hreg"]
    snaps: dict[str, dict[str, torch.Tensor]] = calib["snaps"]

    cfg = Config.from_directory(str(model_dir))
    mtp_model = Model.from_config(cfg, component="mtp")
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)

    dev = torch.device("cuda:0")
    q_tensors: dict[str, torch.Tensor] = {}
    polish_stats = {"polished": 0, "reverted": 0, "mse_before_sum": 0.0, "mse_after_sum": 0.0}
    recipe_ks = recipe["tensors"]

    for module in mtp_model.modules:
        module.load(
            torch.device("cpu") if module.caps.get("prefer_cpu") else dev, keep_source_weights=True
        )
        try:
            module.config.stc.close()
            linears = [
                m for m in module if isinstance(m, Linear) and m.qmap and m.device is not None
            ]
            for lin in linears:
                lin.inner.swap_cpu()

            for lin in linears:
                k = lin.key
                bit_k = int(recipe_ks[k])
                h_in = h_in_map.get(k)
                if h_in is not None and tuple(h_in.shape) == (lin.in_features, lin.in_features):
                    h_data = build_mtp_h_data(
                        h_in,
                        key=k,
                        in_features=int(lin.in_features),
                        num_total=int(n_tok_map.get(k, 0)),
                        device=dev,
                    )
                else:
                    h_data = lin.init_H_data(False)

                hreg = float(hreg_map.get(k, 0.05))
                quant_args: dict[str, Any] = {
                    "seed": 0,
                    "mul1": True,
                    "K": bit_k,
                    "devices": [dev],
                    "device_ratios": None,
                    "apply_out_scales": True,
                    "sigma_reg": hreg,
                    "sigma_reg_out": hreg,
                    "key": k,
                }
                if k in h_out_map and tuple(h_out_map[k].shape) == (
                    lin.out_features,
                    lin.out_features,
                ):
                    quant_args["H_out"] = h_out_map[k].to(dev, dtype=torch.float32).contiguous()

                lin.convert_exl3(h_data, quant_args=quant_args, verbose=False)
                assert isinstance(lin.inner, LinearEXL3)

                if (
                    polish_svh
                    and k in snaps
                    and snaps[k]["x"].shape[0] >= 64
                    and getattr(lin.inner, "svh", None) is not None
                ):
                    sx = snaps[k]["x"]
                    sy = snaps[k]["y"]
                    n_tr = max(32, int(sx.shape[0] * 0.75))
                    x_tr, y_tr = (
                        sx[:n_tr].to(dev, dtype=torch.half),
                        sy[:n_tr].to(dev, dtype=torch.float32),
                    )
                    x_va, y_va = (
                        sx[n_tr:].to(dev, dtype=torch.half),
                        sy[n_tr:].to(dev, dtype=torch.float32),
                    )
                    with torch.inference_mode():
                        yq_tr = lin.inner.forward(x_tr, {})
                        yq_va = lin.inner.forward(x_va, {})
                        s_u, mse_before, mse_after = solve_gated_svh_ridge(
                            yq_tr,
                            y_tr,
                            yq_va,
                            y_va,
                            ridge_alpha=svh_ridge_alpha,
                            clamp_range=svh_clamp,
                        )
                        if s_u is not None:
                            apply_svh_scale_inplace(lin.inner, s_u)
                            polish_stats["polished"] += 1
                            polish_stats["mse_before_sum"] += mse_before
                            polish_stats["mse_after_sum"] += mse_after
                        else:
                            polish_stats["reverted"] += 1

                lin.inner.swap_cpu()

            for m in module:
                q_tensors.update(m.get_tensors())
        finally:
            module.unload()
            cfg.stc.close()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    exl3_save_file(q_tensors, out_file)
    size_mb = round(out_file.stat().st_size / 1e6, 2)
    log_fn(
        f"[mtp_opt] saved {out_file.name}: {size_mb:.2f} MB (polish={polish_stats['polished']} improved, {polish_stats['reverted']} skipped)"
    )
    return {"file": str(out_file), "size_mb": size_mb, "polish": polish_stats}


def run_mtp_job(
    cfg: MtpQuantConfig,
    *,
    log_fn=print,
    qwen4_handler: Any = None,
) -> dict[str, Any]:
    """Run end-to-end MTP optimization dispatching across Qwen4Exp, DFly2/DFly2-LC, and standard MTP."""
    model_dir = Path(cfg.model_dir)
    work_dir = Path(cfg.work_dir)
    out_file = Path(cfg.out_file)
    topo = inspect_topology(model_dir)
    mtp_mode = detect_mtp_mode(topo)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mtp_mode": mtp_mode,
            "model_dir": str(model_dir),
            "work_dir": str(work_dir),
            "out_file": str(out_file),
            "arch": topo.arch,
            "has_mtp": topo.has_mtp,
            "has_dfly_mtp": topo.has_dfly_mtp,
            "target_quant_dir": str(cfg.target_quant_dir) if cfg.target_quant_dir else None,
            "distill_hsm": bool(cfg.distill_hsm),
            "distilled_mtp": str(cfg.distilled_mtp) if cfg.distilled_mtp else None,
            "hot_patch": bool(cfg.hot_patch),
            "target_bpw": float(cfg.target_bpw),
            "min_k": int(cfg.min_k),
            "max_k": int(cfg.max_k),
            "polish_svh": bool(cfg.polish_svh),
            "max_new_tokens": int(cfg.max_new_tokens),
            "min_exl3_version": "1.7.6",
        }

    if mtp_mode == "none":
        raise ValueError(f"{model_dir} does not have an active MTP head (has_mtp=False)")

    resolved_target_quant: Path | None = None
    if cfg.target_quant_dir is not None or cfg.distill_hsm or cfg.polish_svh:
        resolved_target_quant = require_quantized_target_dir(
            cfg.target_quant_dir,
            allow_bf16_dry_run=True,
            dry_run=cfg.dry_run,
            context="run_mtp_job",
        )

    if mtp_mode == "qwen4_exp_mtp":
        if qwen4_handler is None:
            raise ValueError(
                f"{model_dir} uses Qwen4Exp MoE+QSA MTP; invoke via 'pack-llama mtp' or "
                "pack_llama.draft.qwen4_mtp_quant.quantize_qwen4_mtp"
            )
        return qwen4_handler(cfg, log_fn=log_fn)

    probe_summary = calibrate_dfly_mtp(
        model_dir,
        work_dir,
        target_quant_dir=resolved_target_quant,
        max_new_tokens=cfg.max_new_tokens,
        log_fn=log_fn,
    )
    recipe = solve_mtp_mixed_recipe(
        probe_summary["tensors"],
        target_bpw=cfg.target_bpw,
        min_k=cfg.min_k,
        max_k=cfg.max_k,
    )
    recipe_path = work_dir / "mtp_recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

    quant_res = quantize_dfly_mtp(
        model_dir,
        work_dir / "calib_state.pt",
        recipe,
        out_file,
        polish_svh=cfg.polish_svh,
        svh_ridge_alpha=cfg.svh_ridge_alpha,
        svh_clamp=cfg.svh_clamp,
        log_fn=log_fn,
    )
    return {
        "dry_run": False,
        "mtp_mode": mtp_mode,
        "recipe_path": str(recipe_path),
        "achieved_linear_bpw": recipe["achieved_linear_bpw"],
        "quant": quant_res,
    }


__all__ = [
    "DEFAULT_MTP_CAL_PROMPTS",
    "MtpQuantConfig",
    "apply_svh_scale_inplace",
    "assert_no_wiki_c4_drafter_rows",
    "build_mtp_h_data",
    "build_onpolicy_drafter_prompts",
    "calibrate_dfly_mtp",
    "detect_mtp_mode",
    "is_quantized_model_dir",
    "quantize_dfly_mtp",
    "require_quantized_target_dir",
    "run_mtp_job",
    "solve_gated_svh_ridge",
    "solve_mtp_mixed_recipe",
]
