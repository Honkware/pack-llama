"""On-policy multi-domain drafter prompt pools and anti-wiki/c4 disjointness guards."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...calibration.prompts import (
    UNBOUND_COMPLIANCE_CAL_PROMPTS,
    UNBOUND_CREATIVE_PROSE_CAL_PROMPTS,
    UNBOUND_MULTITURN_RP_CAL_DIALOGUES,
)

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
