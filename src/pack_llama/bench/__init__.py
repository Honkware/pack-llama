"""Tier-4 streamlined standard quantization benchmark suite."""

from __future__ import annotations

from .manifest import (
    DEFAULT_MANIFEST_REPO,
    compute_canonical_sha256,
    compute_file_sha256,
    load_m_final_manifest,
    verify_eval_disjoint_from_cal,
)
from .runners import (
    DEFAULT_KV_MODES,
    EXTENDED_SUITES,
    LONG_8K_SLICE,
    LONG_8K_SUITE,
    STANDARD_SUITES,
    check_baseline_bpw_parity,
    evaluate_kv_modes_from_logits,
    evaluate_suite_from_logits,
    evaluate_vlm_batches,
    lazy_load_exl3_backend,
    load_cal_rows,
    load_selfgen_trace,
    slice_suite_window,
    verify_selfgen_trace_sha256,
    write_release_summary,
)
from .stats import (
    block_bootstrap_ci,
    compute_conversation_bootstrap_ci,
    compute_hm_flip_from_logits,
    compute_think_health,
    evaluate_release_tier,
    paired_mcnemar_test,
    summarize_logit_metrics,
)
from .tier1 import render_standard_bench_markdown, run_standard_bench

__all__ = [
    "DEFAULT_KV_MODES",
    "DEFAULT_MANIFEST_REPO",
    "EXTENDED_SUITES",
    "LONG_8K_SLICE",
    "LONG_8K_SUITE",
    "STANDARD_SUITES",
    "block_bootstrap_ci",
    "check_baseline_bpw_parity",
    "compute_canonical_sha256",
    "compute_conversation_bootstrap_ci",
    "compute_file_sha256",
    "compute_hm_flip_from_logits",
    "compute_think_health",
    "evaluate_kv_modes_from_logits",
    "evaluate_release_tier",
    "evaluate_suite_from_logits",
    "evaluate_vlm_batches",
    "lazy_load_exl3_backend",
    "load_cal_rows",
    "load_m_final_manifest",
    "load_selfgen_trace",
    "paired_mcnemar_test",
    "render_standard_bench_markdown",
    "run_standard_bench",
    "slice_suite_window",
    "summarize_logit_metrics",
    "verify_eval_disjoint_from_cal",
    "verify_selfgen_trace_sha256",
    "write_release_summary",
]
