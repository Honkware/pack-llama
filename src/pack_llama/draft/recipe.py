"""DFlash-2 drafter profiling, prompt suites, job config, and MILP recipe builder."""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..allocate import TensorGroupSens, solve_joint_milp
from ..core.contract import (
    inspect_model_topology,
    read_safetensors_header,
)
from ..core.geometry import classify_tensor_role
from ..core.specs import ModelTopology

DRAFT_CACHE_MAX_BYTES = 6 * 1024**3
DEFAULT_DRAFT_BPW = 6.0

_PINNED_16BIT_ROLES: frozenset[str] = frozenset({"dflash_selector", "norm", "conv1d"})
_HIGH_FLOOR_ROLES: frozenset[str] = frozenset({"dflash_fc", "attn_k", "attn_v"})
_QUANTIZABLE_DRAFT_ROLES: frozenset[str] = frozenset(
    {
        "dflash_fc",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_o",
        "attn_gate",
        "attn_qkv",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    }
)
_VALID_DRAFT_BITS: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)

# Role sensitivity priors used when no target-coupled sensitivity map is provided yet.
_ROLE_SENS_PRIORS: dict[str, float] = {
    "dflash_fc": 4.0,
    "attn_k": 3.5,
    "attn_v": 3.5,
    "attn_q": 2.2,
    "attn_o": 2.0,
    "attn_gate": 1.8,
    "attn_qkv": 2.8,
    "ffn_up": 1.15,
    "ffn_down": 1.1,
    "ffn_gate": 1.0,
}

_PROTECTED_DRAFT_TENSOR_RE = re.compile(
    r"(?:candidate_selector|dynamic_?conv|dyn_?conv|kernel_projection|"
    r"attention_conv|attn_conv|mlp_conv|conv_proj|conv1d|(?:^|[._])conv(?:[._]|$))",
    flags=re.IGNORECASE,
)


def is_protected_drafter_tensor(name: str) -> bool:
    """Return True for selector and dynamic conv tensors pinned at FP16 (>= 8.0 bpw)."""
    return bool(_PROTECTED_DRAFT_TENSOR_RE.search(str(name)))


# Fixed 8-prompt suite (2 code, 2 math, 2 reasoning, 2 chat) for calibration and tau benchmarking.
DRAFT_PROMPT_SUITE: tuple[dict[str, str], ...] = (
    {
        "id": "code_lru",
        "category": "code",
        "prompt": (
            "Write a clean, thread-safe Python LRU cache class with get(key), put(key, value), "
            "and O(1) operations using OrderedDict and Lock. Include brief docstrings."
        ),
    },
    {
        "id": "code_parser",
        "category": "code",
        "prompt": (
            "Implement a Python function parse_duration(s) that parses strings like '1h30m15s', "
            "'2d4h', and '45s' into total seconds and raises ValueError on invalid input."
        ),
    },
    {
        "id": "math_primes",
        "category": "math",
        "prompt": (
            "Prove that there are infinitely many primes congruent to 3 mod 4, "
            "checking every edge case cleanly."
        ),
    },
    {
        "id": "math_ev",
        "category": "math",
        "prompt": (
            "A fair six-sided die is rolled repeatedly until a 6 appears. "
            "What is the expected number of rolls given that all prior rolls were even?"
        ),
    },
    {
        "id": "reasoning_bridge",
        "category": "reasoning",
        "prompt": (
            "Four hikers cross a bridge at night in 1, 2, 5, and 10 minutes with one torch. "
            "At most two cross together at the slower pace. Find the minimum time and justify it."
        ),
    },
    {
        "id": "reasoning_cache",
        "category": "reasoning",
        "prompt": (
            "A web service sees p99 latency spike every 5 minutes even though average CPU is 35%. "
            "List the top four root causes and the exact metric to check for each."
        ),
    },
    {
        "id": "chat_thunder",
        "category": "chat",
        "prompt": (
            "Explain why nearby thunder sounds like a sharp crack while distant thunder rolls "
            "and rumbles, in two short paragraphs: one intuitive and one technical."
        ),
    },
    {
        "id": "chat_trip",
        "category": "chat",
        "prompt": (
            "Outline a practical 5-day Kyoto and Osaka itinerary optimized for transit efficiency, "
            "early morning quiet spots, and local food recommendations."
        ),
    },
)

# Disjoint 50-prompt suite (10 code, 10 math, 10 reasoning, 10 chat, 10 structured) for no-regression gating.
DRAFT_EVAL_SUITE_50: tuple[dict[str, str], ...] = (
    # Code (10)
    {
        "id": "eval_code_01",
        "category": "code",
        "prompt": "Write a Python function to merge overlapping integer intervals sorted in ascending order.",
    },
    {
        "id": "eval_code_02",
        "category": "code",
        "prompt": "Implement an iterative binary search in Rust that returns Option<usize> for the leftmost match.",
    },
    {
        "id": "eval_code_03",
        "category": "code",
        "prompt": "Write a TypeScript generic debounce utility with cancel() and flush() methods.",
    },
    {
        "id": "eval_code_04",
        "category": "code",
        "prompt": "Write a Python context manager that atomically replaces a target file using a temp file and os.replace.",
    },
    {
        "id": "eval_code_05",
        "category": "code",
        "prompt": "Implement topological sort with cycle detection using Kahn's algorithm in Python.",
    },
    {
        "id": "eval_code_06",
        "category": "code",
        "prompt": "Write a Go HTTP middleware that logs method, path, status code, and duration in milliseconds.",
    },
    {
        "id": "eval_code_07",
        "category": "code",
        "prompt": "Implement a circular ring buffer of fixed capacity in C with push and pop returning bool.",
    },
    {
        "id": "eval_code_08",
        "category": "code",
        "prompt": "Write a Python decorator that retries a function on transient exceptions with exponential backoff and jitter.",
    },
    {
        "id": "eval_code_09",
        "category": "code",
        "prompt": "Implement a trie data structure in Python supporting insert, search, and starts_with.",
    },
    {
        "id": "eval_code_10",
        "category": "code",
        "prompt": "Write a bash function that safely trims leading and trailing whitespace without spawning awk or sed.",
    },
    # Math (10)
    {
        "id": "eval_math_01",
        "category": "math",
        "prompt": "Compute the eigenvalues and normalized eigenvectors of the matrix [[4, 1], [1, 4]].",
    },
    {
        "id": "eval_math_02",
        "category": "math",
        "prompt": "Prove by induction that the sum of the first n odd positive integers equals n squared.",
    },
    {
        "id": "eval_math_03",
        "category": "math",
        "prompt": "Find the integral of x * e^(2x) dx using integration by parts and verify by differentiating.",
    },
    {
        "id": "eval_math_04",
        "category": "math",
        "prompt": "How many distinct 5-card poker hands contain exactly one pair? Show the combinatorial derivation.",
    },
    {
        "id": "eval_math_05",
        "category": "math",
        "prompt": "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2 and a_1 = 5.",
    },
    {
        "id": "eval_math_06",
        "category": "math",
        "prompt": "Show that sqrt(3) is irrational using a concise proof by contradiction.",
    },
    {
        "id": "eval_math_07",
        "category": "math",
        "prompt": "Compute 7^100 mod 13 using Fermat's little theorem and show every reduction step.",
    },
    {
        "id": "eval_math_08",
        "category": "math",
        "prompt": "A coin lands heads with probability p. Derive the variance of the number of flips until the first head.",
    },
    {
        "id": "eval_math_09",
        "category": "math",
        "prompt": "Find the minimum distance from the point (2, 3) to the line 3x + 4y - 10 = 0.",
    },
    {
        "id": "eval_math_10",
        "category": "math",
        "prompt": "Explain why the harmonic series diverges using Cauchy's grouping comparison test.",
    },
    # Reasoning (10)
    {
        "id": "eval_reas_01",
        "category": "reasoning",
        "prompt": "Three switches outside a closed room control three incandescent bulbs inside. You may enter once. How do you identify each switch?",
    },
    {
        "id": "eval_reas_02",
        "category": "reasoning",
        "prompt": "A database replica lags behind primary every night at 2 AM during low user traffic. List four likely causes and how to verify each.",
    },
    {
        "id": "eval_reas_03",
        "category": "reasoning",
        "prompt": "You have 12 coins and one counterfeit coin of unknown weight (lighter or heavier). Outline a 3-weighing balance scale plan.",
    },
    {
        "id": "eval_reas_04",
        "category": "reasoning",
        "prompt": "Compare optimistic locking and pessimistic locking for a high-contention inventory checkout service.",
    },
    {
        "id": "eval_reas_05",
        "category": "reasoning",
        "prompt": "A microservice shows rising RSS memory over days despite flat heap usage in the language profiler. Diagnose the top suspects.",
    },
    {
        "id": "eval_reas_06",
        "category": "reasoning",
        "prompt": "Explain the trade-offs between write-through, write-back, and write-around caching for an analytics dashboard.",
    },
    {
        "id": "eval_reas_07",
        "category": "reasoning",
        "prompt": "Two trains start 180 km apart toward each other at 40 km/h and 50 km/h. A bird flies back and forth at 80 km/h until they meet. Total bird distance?",
    },
    {
        "id": "eval_reas_08",
        "category": "reasoning",
        "prompt": "A distributed job queue processes some tasks twice after a network partition. Explain how to make the consumer idempotent.",
    },
    {
        "id": "eval_reas_09",
        "category": "reasoning",
        "prompt": "Why does adding an index speed up SELECT queries yet slow down high-throughput INSERT workloads?",
    },
    {
        "id": "eval_reas_10",
        "category": "reasoning",
        "prompt": "You deploy a new model version and latency improves 20%, yet conversion drops 2%. Design an investigation checklist.",
    },
    # Chat (10)
    {
        "id": "eval_chat_01",
        "category": "chat",
        "prompt": "Give three practical tips for adjusting to a 9-hour eastward jet lag shift over a long weekend.",
    },
    {
        "id": "eval_chat_02",
        "category": "chat",
        "prompt": "Explain how noise-canceling headphones work to a curious middle-school student in plain language.",
    },
    {
        "id": "eval_chat_03",
        "category": "chat",
        "prompt": "Write a brief, polite email declining a meeting invite while proposing an async written update.",
    },
    {
        "id": "eval_chat_04",
        "category": "chat",
        "prompt": "Compare cast iron, carbon steel, and stainless steel skillets for everyday home cooking.",
    },
    {
        "id": "eval_chat_05",
        "category": "chat",
        "prompt": "Suggest a balanced beginner 3-day-per-week bodyweight strength routine requiring no equipment.",
    },
    {
        "id": "eval_chat_06",
        "category": "chat",
        "prompt": "Why do stars twinkle at night while planets usually appear to shine steadily?",
    },
    {
        "id": "eval_chat_07",
        "category": "chat",
        "prompt": "Outline the core steps to brew a clean pour-over coffee using a V60 dripper.",
    },
    {
        "id": "eval_chat_08",
        "category": "chat",
        "prompt": "Give five concise editing habits that make technical documentation easier to scan and trust.",
    },
    {
        "id": "eval_chat_09",
        "category": "chat",
        "prompt": "Explain the difference between weather and climate using one concrete everyday analogy.",
    },
    {
        "id": "eval_chat_10",
        "category": "chat",
        "prompt": "Recommend a packing checklist for a 3-day rainy mountain cabin trip with limited car space.",
    },
    # Structured (10)
    {
        "id": "eval_str_01",
        "category": "structured",
        "prompt": "Return a JSON object describing a REST endpoint for creating an invoice with fields path, method, request_body, and response_codes.",
    },
    {
        "id": "eval_str_02",
        "category": "structured",
        "prompt": "Write a SQL query using a CTE and window function to find the top 3 earners per department.",
    },
    {
        "id": "eval_str_03",
        "category": "structured",
        "prompt": "Write a valid GitHub Actions YAML workflow that runs pytest and ruff on pull requests to main.",
    },
    {
        "id": "eval_str_04",
        "category": "structured",
        "prompt": "Convert this sentence into JSON with keys person, action, location, and date: 'Alice presented the Q4 audit in Seattle on January 14.'",
    },
    {
        "id": "eval_str_05",
        "category": "structured",
        "prompt": "Write a PostgreSQL DDL table definition for orders with UUID primary key, foreign key to customers, status check constraint, and created_at.",
    },
    {
        "id": "eval_str_06",
        "category": "structured",
        "prompt": "Write a concise Dockerfile for a multi-stage Python 3.12 application running as a non-root user.",
    },
    {
        "id": "eval_str_07",
        "category": "structured",
        "prompt": "Provide a Markdown table comparing SQLite, PostgreSQL, and DuckDB across concurrency, hosting model, and best use case.",
    },
    {
        "id": "eval_str_08",
        "category": "structured",
        "prompt": "Write a JSON Schema (draft 2020-12) validating a user profile with required username, email, and optional integer age >= 0.",
    },
    {
        "id": "eval_str_09",
        "category": "structured",
        "prompt": "Write a SQL query to detect duplicate emails in a users table and return each email with its occurrence count.",
    },
    {
        "id": "eval_str_10",
        "category": "structured",
        "prompt": "Write a clean nginx server block proxying /api/ to localhost:8000 with standard forwarded headers.",
    },
)


@dataclass(frozen=True, slots=True)
class DrafterProfile:
    """Architecture-neutral drafter metadata (DFlash-2 first; extensible to EAGLE-3 / causal drafts)."""

    family: str
    version: int
    arch: str
    num_layers: int
    target_layer_ids: tuple[int, ...]
    block_size: int
    pinned_16bit_roles: frozenset[str] = _PINNED_16BIT_ROLES
    high_floor_roles: frozenset[str] = _HIGH_FLOOR_ROLES
    quantizable_roles: frozenset[str] = _QUANTIZABLE_DRAFT_ROLES


@dataclass(frozen=True, slots=True)
class DraftTargetCache:
    """Single-pass cached target aux_hidden_states and compact acceptance weights."""

    cache_dir: Path
    meta_path: Path
    aux_hidden_path: Path
    input_ids_path: Path
    target_probs_path: Path
    num_rows: int
    seq_len: int
    target_source: str
    target_format: str
    target_layer_ids: tuple[int, ...]
    bytes_used: int
    reused_cache: bool


@dataclass(frozen=True, slots=True)
class DraftJobConfig:
    """Configuration for a standalone pack-llama draft quantization job."""

    draft_dir: Path
    work_dir: Path
    out_dir: Path
    target_bpw: float = DEFAULT_DRAFT_BPW
    target_dir: Path | None = None
    no_target: bool = False
    cal_data: Path | None = None
    cal_rows: int = 32
    cal_cols: int = 1024
    cache_max_bytes: int = DRAFT_CACHE_MAX_BYTES
    devices: str = "0"
    effort: str = "max"
    polish_mode: str = "ridge"
    run_bench: bool = True
    compare_draft: Path | None = None
    hess_dir: Path | None = None
    eval_suite: str = "quick"
    skip_fc_hin: bool = True
    out_scales: str = "auto"
    h1: bool = False
    hreg: float | None = None
    shard_size_mb: int = 8192
    no_swap: bool = False
    resume: bool = False
    dry_run: bool = False


def resolve_drafter_profile(
    draft_dir: Path | str,
    topo: ModelTopology | None = None,
) -> DrafterProfile:
    """Inspect a draft checkpoint config and return its DrafterProfile."""
    root = Path(draft_dir)
    t = topo if topo is not None else inspect_model_topology(root)
    if not t.is_dflash_draft:
        raise ValueError(
            f"{root} (arch={t.arch}) is not recognized as a standalone DFlash draft model. "
            "Use `pack-llama quant` for target checkpoints."
        )

    raw_cfg: dict[str, Any] = {}
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dflash_cfg = (
        raw_cfg.get("dflash_config") if isinstance(raw_cfg.get("dflash_config"), dict) else {}
    )

    tids_raw = (dflash_cfg or {}).get("target_layer_ids") or raw_cfg.get("target_layer_ids") or ()
    target_layer_ids = tuple(int(x) for x in tids_raw)
    block_size = int((dflash_cfg or {}).get("block_size") or raw_cfg.get("block_size") or 16)
    version = int(t.dflash_version or 2)
    family = f"dflash{version}"

    return DrafterProfile(
        family=family,
        version=version,
        arch=t.arch,
        num_layers=int(t.num_layers),
        target_layer_ids=target_layer_ids,
        block_size=block_size,
    )


def _snap_draft_rate(bits: float) -> int | float:
    best = min(_VALID_DRAFT_BITS, key=lambda v: (abs(v - float(bits)), -v))
    return int(best) if float(best).is_integer() else best


def _is_exl3_dir(model_dir: Path) -> bool:
    qcfg = model_dir / "quantization_config.json"
    if qcfg.is_file():
        try:
            data = json.loads(qcfg.read_text(encoding="utf-8"))
            if str(data.get("quant_method", "")).lower() == "exl3":
                return True
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"[pack-llama] warn: ignoring unreadable quantization_config.json: {exc}",
                file=sys.stderr,
            )
    cfg = model_dir / "config.json"
    if cfg.is_file():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            qc = data.get("quantization_config") or {}
            if str(qc.get("quant_method", "")).lower() == "exl3":
                return True
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[pack-llama] warn: ignoring unreadable config.json: {exc}", file=sys.stderr)
    return False


def _scan_draft_tensors(draft_dir: Path) -> dict[str, int]:
    """Return {tensor_prefix: numel} for all 2D weight tensors in draft safetensors headers (0 VRAM)."""
    idx_path = draft_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted({draft_dir / str(v) for v in wmap.values()})
        except Exception:
            shards = sorted(draft_dir.glob("*.safetensors"))
    else:
        shards = sorted(draft_dir.glob("*.safetensors"))

    out: dict[str, int] = {}
    seen: set[str] = set()
    for shard in shards:
        if not shard.is_file():
            continue
        header, _ = read_safetensors_header(shard)
        for key, meta in header.items():
            if key == "__metadata__" or key in seen or not key.endswith(".weight"):
                continue
            seen.add(key)
            shape = meta.get("shape", ())
            if len(shape) == 2:
                out[key[:-7]] = int(math.prod(int(d) for d in shape))
    return out


def _draft_high_floor(target_bpw: float) -> float:
    """Compute desired floor for fc/k/v: target + 2 capped in [5, 8]."""
    return float(_snap_draft_rate(min(8.0, max(5.0, float(target_bpw) + 2.0))))


def _draft_allowed_rates(target_bpw: float) -> tuple[float, ...]:
    tb = float(target_bpw)
    lo = max(2.0, round((tb - 1.5) * 2.0) / 2.0)
    hi = min(8.0, round((tb + 2.5) * 2.0) / 2.0)
    rates = tuple(b for b in _VALID_DRAFT_BITS if lo <= b <= hi)
    return rates if len(rates) >= 2 else _VALID_DRAFT_BITS


def _extract_layer_index(name: str) -> int | None:
    parts = name.split(".")
    for i, tok in enumerate(parts):
        if tok == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def build_draft_recipe(
    draft_dir: Path | str,
    target_bpw: float,
    profile: DrafterProfile,
    *,
    sens_by_tensor: dict[str, float] | None = None,
    tensor_numels: dict[str, int] | None = None,
    hess_meta: dict[str, Any] | None = None,
    layer_depth_prior: float | None = None,
) -> tuple[str, dict[str, float]]:
    """Build a draft-safe EXL3 YAML recipe with 16-bit pinned conv/selector and MILP-allocated weights.

    Fragile glue tensors (conv.kernel_projection, candidate_selector, norms) are pinned to 16-bit.
    Quantizable projections (fc, q/k/v/o, gate/up/down) are solved via HiGHS MILP with high floors
    on fc/k/v (target + 2 capped at 6-8), relaxing floors gracefully if budget is infeasible on tiny
    test models. When ``hess_meta`` (from ``capture_draft_hessians_prefill``) is provided, applies
    per-layer geometric error-amplification sensitivity (early layers feed all downstream layers)
    and optional empirical Hessian trace/importance modulation.
    """
    numels = tensor_numels if tensor_numels is not None else _scan_draft_tensors(Path(draft_dir))
    if not numels:
        raise ValueError(f"no 2D weight tensors found in draft checkpoint {draft_dir}")

    pinned_16: list[str] = []
    quant_items: list[tuple[str, str, int]] = []
    for name, n in sorted(numels.items()):
        role, _ = classify_tensor_role(f"{name}.weight")
        if is_protected_drafter_tensor(name) or role in profile.pinned_16bit_roles:
            pinned_16.append(name)
        elif role in profile.quantizable_roles:
            quant_items.append((name, role, n))
        else:
            # Protect unrecognized small glue tensors at 16-bit for safety.
            pinned_16.append(name)

    if not quant_items:
        raise ValueError(f"no quantizable linear tensors found in draft checkpoint {draft_dir}")

    base_rates = _draft_allowed_rates(target_bpw)
    desired_floor = _draft_high_floor(target_bpw)
    sens_map = sens_by_tensor or {}
    hm = hess_meta or {}
    depth_gamma = (0.15 if hm else 0.0) if layer_depth_prior is None else float(layer_depth_prior)
    max_layers = max(1, int(profile.num_layers))

    # Median mean_diag across available Hessian entries for dimensionless energy scaling.
    diag_vals = sorted(
        float(v["mean_diag"])
        for k, v in hm.items()
        if not k.startswith("_")
        and isinstance(v, dict)
        and float(v.get("mean_diag", 0.0) or 0.0) > 0.0
    )
    med_diag = diag_vals[len(diag_vals) // 2] if diag_vals else 0.0

    # Back off the high floor only if the fixed floor exceeds the total target budget.
    chosen_floor = desired_floor
    total_q_numel = sum(n for _, _, n in quant_items)
    high_numel = sum(n for _, r, n in quant_items if r in profile.high_floor_roles)
    low_numel = total_q_numel - high_numel
    lo_min = min(base_rates)
    while chosen_floor > lo_min and (high_numel * chosen_floor + low_numel * lo_min) > (
        total_q_numel * float(target_bpw) + 1e-6
    ):
        below = [b for b in _VALID_DRAFT_BITS if b < chosen_floor]
        chosen_floor = below[-1] if below else lo_min

    groups: list[TensorGroupSens] = []
    for name, role, n in quant_items:
        prior = _ROLE_SENS_PRIORS.get(role, 1.0)
        if name in sens_map:
            sens = max(1e-12, float(sens_map[name]))
        else:
            sens = prior
            l_idx = _extract_layer_index(name)
            if l_idx is not None and depth_gamma != 0.0 and max_layers > 1:
                # Early draft layers amplify error through every downstream block.
                frac_early = float(max(0, max_layers - 1 - l_idx)) / float(max(1, max_layers - 1))
                sens *= 1.0 + depth_gamma * frac_early
            h_entry = hm.get(name)
            if isinstance(h_entry, dict):
                # Optional explicit importance or bounded log-ratio of input trace energy.
                if "importance" in h_entry and float(h_entry["importance"]) > 0.0:
                    sens *= max(0.5, min(2.5, float(h_entry["importance"])))
                elif med_diag > 0.0 and float(h_entry.get("mean_diag", 0.0) or 0.0) > 0.0:
                    e_ratio = float(h_entry["mean_diag"]) / med_diag
                    sens *= max(0.75, min(1.5, math.pow(e_ratio, 0.15)))
                # Extra protection if the tensor carries real output Fisher hout_diag.
                if h_entry.get("has_hout_diag"):
                    sens *= 1.05
            sens = max(1e-12, float(sens))
        if role in profile.high_floor_roles:
            allowed = tuple(b for b in base_rates if b >= chosen_floor)
            if not allowed:
                allowed = (max(base_rates),)
        else:
            allowed = base_rates
        # 2nd-order EXL3 error scaling ~ 2^(-2*b) per weight.
        kl_map = {b: sens * float(n) * (4.0 ** (-(b - 3.0))) for b in allowed}
        coupled: str | None = None
        if "gate_proj" in name and ".self_attn." not in name:
            coupled = name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in name:
            coupled = name.replace("up_proj", "mlp_swiglu")
        groups.append(
            TensorGroupSens(
                name=name,
                numel=n,
                kl_by_bits=kl_map,
                allowed_bits=allowed,
                coupled_group=coupled,
                is_head=False,
            )
        )

    sol = solve_joint_milp(groups, float(target_bpw), default_head_bits=16)
    bits_map: dict[str, float] = {}
    lines = [
        f"# pack-llama draft recipe ({profile.family}, target={target_bpw:g} bpw, high_floor={chosen_floor:g})",
        f"target_bpw: {float(target_bpw):g}",
        "head_bits: 16",
        "tensors:",
    ]
    for name in pinned_16:
        bits_map[name] = 16.0
        # candidate_selector.hidden_projection has qmap=None in exllamav3 v1.7.5 (unbudgeted);
        # omitting it from YAML prevents allocation.py unknown-key errors while keeping it 16-bit.
        if "candidate_selector" in name:
            continue
        lines.append(f'  "{name}": 16')
    for name, _, _ in quant_items:
        b = _snap_draft_rate(sol.bits_by_group[name])
        bits_map[name] = float(b)
        lines.append(f'  "{name}": {b:g}')

    for name, b_val in bits_map.items():
        if is_protected_drafter_tensor(name) and float(b_val) < 8.0:
            raise ValueError(
                f"protected drafter tensor {name!r} received {b_val} bpw (< 8.0 floor)"
            )

    return "\n".join(lines) + "\n", bits_map
