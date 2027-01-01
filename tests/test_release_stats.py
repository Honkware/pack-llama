"""Unit tests for conversation-level selfgen CI, canonical HM-Flip, and release tier verdict."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pack_llama.bench import (
    compute_conversation_bootstrap_ci,
    compute_hm_flip_from_logits,
    evaluate_release_tier,
    summarize_logit_metrics,
    write_release_summary,
)
from pack_llama.bench import stats as bench_stats


def test_exports_available_from_bench_and_stats() -> None:
    assert bench_stats.compute_conversation_bootstrap_ci is compute_conversation_bootstrap_ci
    assert bench_stats.compute_hm_flip_from_logits is compute_hm_flip_from_logits
    assert bench_stats.evaluate_release_tier is evaluate_release_tier


def test_conversation_bootstrap_ci_widens_under_within_conversation_correlation() -> None:
    """Cluster bootstrap over conversations must be much wider than naive token-level bootstrap."""
    rng = np.random.default_rng(123)
    n_convs = 20
    toks_per_conv = 100
    # Strong conversation-level random effect, tiny within-conversation noise.
    conv_means = np.linspace(0.01, 0.09, n_convs)
    trace_rows = []
    per_token_list = []
    for i, mu in enumerate(conv_means):
        toks = np.clip(mu + rng.normal(0.0, 0.001, size=toks_per_conv), 1e-6, None)
        trace_rows.append(
            {
                "conversation_id": f"conv_{i}",
                "n_tokens": toks_per_conv,
                "domain": "tools" if i % 2 == 0 else "general",
            }
        )
        per_token_list.append(toks)

    flat_kld = np.concatenate(per_token_list)
    res_flat = compute_conversation_bootstrap_ci(flat_kld, trace_rows, n_boot=2000, seed=2027)
    res_nested = compute_conversation_bootstrap_ci(
        per_token_list, trace_rows, n_boot=2000, seed=2027
    )

    assert res_flat["mean"] == pytest.approx(float(np.mean(flat_kld)), rel=1e-12)
    assert res_flat["ci_low"] == pytest.approx(res_nested["ci_low"], rel=1e-12)
    assert res_flat["ci_high"] == pytest.approx(res_nested["ci_high"], rel=1e-12)
    assert res_flat["n_conversations"] == n_convs
    assert res_flat["n_tokens"] == n_convs * toks_per_conv

    # Naive token-level bootstrap ignores conversation clustering and underestimates CI width.
    naive_rng = np.random.default_rng(2027)
    naive_idx = naive_rng.integers(0, flat_kld.size, size=(2000, flat_kld.size))
    naive_means = flat_kld[naive_idx].mean(axis=1)
    naive_width = float(np.quantile(naive_means, 0.975) - np.quantile(naive_means, 0.025))
    cluster_width = float(res_flat["ci_high"] - res_flat["ci_low"])
    assert cluster_width > 4.0 * naive_width


def test_conversation_bootstrap_ci_paired_ratio_and_breakdowns() -> None:
    """Verify multi-row conversation aggregation, paired ratio CI, and domain/length breakdowns."""
    # 6 conversations: 3 tools (2 long >=512, 1 short <512), 3 general (1 long >=512, 2 short <512).
    # Conversation "t_long_1" is split across 2 rows to verify conversation-ID aggregation.
    trace_rows = [
        {"conversation_id": "t_long_1", "n_tokens": 300, "has_tools": True},
        {"conversation_id": "t_long_1", "n_tokens": 300, "has_tools": True},
        {"conversation_id": "t_long_2", "n_tokens": 600, "domain": "tool_use"},
        {"conversation_id": "t_short_1", "n_tokens": 200, "tools": ["search"]},
        {"conversation_id": "g_long_1", "n_tokens": 550, "domain": "general"},
        {"conversation_id": "g_short_1", "n_tokens": 250, "domain": "chat"},
        {"conversation_id": "g_short_2", "n_tokens": 300, "domain": "general"},
    ]
    # Candidate is consistently ~0.85x of baseline across all conversations.
    base_per_row = [
        np.full(300, 0.040),
        np.full(300, 0.040),
        np.full(600, 0.050),
        np.full(200, 0.030),
        np.full(550, 0.060),
        np.full(250, 0.020),
        np.full(300, 0.025),
    ]
    cand_per_row = [arr * 0.85 for arr in base_per_row]

    res = compute_conversation_bootstrap_ci(
        np.concatenate(cand_per_row),
        trace_rows,
        baseline_per_token_kld=np.concatenate(base_per_row),
        n_boot=2000,
        seed=2027,
    )
    assert res["n_conversations"] == 6
    assert res["n_tokens"] == 2500
    assert res["paired_ratio"] == pytest.approx(0.85, rel=1e-9)
    assert res["paired_ratio_ci_low"] == pytest.approx(0.85, rel=1e-9)
    assert res["paired_ratio_ci_high"] == pytest.approx(0.85, rel=1e-9)
    assert res["paired_delta"] < 0.0
    assert res["paired_delta_ci_high"] < 0.0

    # Domain breakdown
    assert res["by_domain"]["tools"]["n_conversations"] == 3
    assert res["by_domain"]["tools"]["n_tokens"] == 1400
    assert res["by_domain"]["general"]["n_conversations"] == 3
    assert res["by_domain"]["general"]["n_tokens"] == 1100

    # Length breakdown (<512 vs >=512)
    assert res["by_length"]["ge_512"]["n_conversations"] == 3
    assert res["by_length"]["ge_512"]["n_tokens"] == 1750
    assert res["by_length"]["lt_512"]["n_conversations"] == 3
    assert res["by_length"]["lt_512"]["n_tokens"] == 750


def test_compute_hm_flip_from_logits_exact_hand_computed_and_chunked() -> None:
    """Verify canonical HM-Flip exact counts, rates, chunked parity, and summarize_logit_metrics parity."""
    # Construct 4 tokens with exact softmax probabilities:
    # Token 0: p = [0.70, 0.20, 0.10] -> margin = 0.50 (> 0.20, HM), ref=0, cand=1 -> HM FLIP
    # Token 1: p = [0.60, 0.30, 0.10] -> margin = 0.30 (> 0.20, HM), ref=0, cand=0 -> HM AGREE
    # Token 2: p = [0.49, 0.31, 0.20] -> margin = 0.18 (NOT > 0.20), ref=0, cand=2 -> NON-HM FLIP
    # Token 3: p = [0.40, 0.35, 0.25] -> margin = 0.05 (NOT > 0.20), ref=0, cand=0 -> NON-HM AGREE
    probs = torch.tensor(
        [
            [0.70, 0.20, 0.10],
            [0.60, 0.30, 0.10],
            [0.49, 0.31, 0.20],
            [0.40, 0.35, 0.25],
        ],
        dtype=torch.float32,
    )
    ref_logits = torch.log(probs)
    cand_logits = torch.tensor(
        [
            [0.1, 2.0, 0.0],  # argmax 1 (flip)
            [2.0, 0.1, 0.0],  # argmax 0 (agree)
            [0.0, 0.1, 2.0],  # argmax 2 (flip)
            [2.0, 0.1, 0.0],  # argmax 0 (agree)
        ],
        dtype=torch.float32,
    )

    hm = compute_hm_flip_from_logits(ref_logits, cand_logits, margin=0.20)
    assert hm["tokens"] == 4
    assert hm["top1_flips"] == 2
    assert hm["hm_total"] == 2
    assert hm["hm_flips"] == 1
    assert hm["top1_flip_rate"] == pytest.approx(0.50, abs=1e-12)
    assert hm["high_margin_flip_rate"] == pytest.approx(0.50, abs=1e-12)
    assert hm["high_margin_frac"] == pytest.approx(0.50, abs=1e-12)

    # Chunked computation (chunk_size=1) and 3D (B, T, V) shape give bit-identical results.
    hm_chunk = compute_hm_flip_from_logits(
        ref_logits.view(2, 2, 3), cand_logits.view(2, 2, 3), margin=0.20, chunk_size=1
    )
    assert hm_chunk == hm

    # Parity with summarize_logit_metrics.
    summary = summarize_logit_metrics(ref_logits, cand_logits, n_boot=20, seed=7)
    assert summary["high_margin_flip_rate"] == pytest.approx(hm["high_margin_flip_rate"], abs=1e-7)
    assert summary["high_margin_frac"] == pytest.approx(hm["high_margin_frac"], abs=1e-7)
    assert summary["top1_flip_rate"] == pytest.approx(hm["top1_flip_rate"], abs=1e-7)


def _base_targets() -> dict[str, object]:
    return {
        "wiki2": 0.0400,
        "selfgen": 0.0300,
        "owt": (0.0450, 0.0480),
        "long_8k": (0.0520, 0.0550),
        "hm_flip": (0.0180, 0.0200),
    }


def _base_full_pass_scores() -> dict[str, object]:
    return {
        "wiki2": 0.0390,
        "selfgen": 0.0290,
        "selfgen_ci_low": 0.0275,
        "owt": 0.0420,
        "long_8k": 0.0490,
        "hm_flip": 0.0150,
        "gates": {"vlm": True, "compliance": True, "bpw_parity": True},
    }


def test_evaluate_release_tier_full_pass_and_unified_pass_boundaries() -> None:
    targets = _base_targets()

    # 1. Strict FULL PASS.
    v_full = evaluate_release_tier(_base_full_pass_scores(), targets)
    assert v_full["tier"] == "FULL PASS"
    assert v_full["passed"] is True
    assert v_full["failing_conditions"] == []

    # 2. Exact +2% wiki2 ceiling and exact +3% selfgen ceiling with ci_low == target -> UNIFIED PASS.
    scores_exact = _base_full_pass_scores()
    scores_exact["wiki2"] = 0.0400 * 1.02
    scores_exact["selfgen"] = 0.0300 * 1.03
    scores_exact["selfgen_ci_low"] = 0.0300
    v_uni = evaluate_release_tier(scores_exact, targets, wiki_slack=0.02, selfgen_slack=0.03)
    assert v_uni["tier"] == "UNIFIED PASS"
    assert v_uni["passed"] is True
    assert v_uni["failing_conditions"] == []
    assert len(v_uni["full_pass_misses"]) == 2

    # 3. wiki2 just above +2% ceiling -> FAIL.
    scores_w_fail = dict(scores_exact)
    scores_w_fail["wiki2"] = 0.0400 * 1.0201
    v_wf = evaluate_release_tier(scores_w_fail, targets)
    assert v_wf["tier"] == "FAIL"
    assert v_wf["passed"] is False
    assert any("wiki2" in msg and "ceiling" in msg for msg in v_wf["failing_conditions"])

    # 4. selfgen just above +3% ceiling -> FAIL.
    scores_s_fail = dict(scores_exact)
    scores_s_fail["selfgen"] = 0.0300 * 1.0301
    v_sf = evaluate_release_tier(scores_s_fail, targets)
    assert v_sf["tier"] == "FAIL"
    assert any("selfgen" in msg and "ceiling" in msg for msg in v_sf["failing_conditions"])

    # 5. selfgen within +3% ceiling but ci_low > target_selfgen -> FAIL.
    scores_ci_fail = dict(scores_exact)
    scores_ci_fail["selfgen_ci_low"] = 0.0301
    v_cif = evaluate_release_tier(scores_ci_fail, targets)
    assert v_cif["tier"] == "FAIL"
    assert any("selfgen_ci_low" in msg for msg in v_cif["failing_conditions"])


def test_evaluate_release_tier_gate_and_v1_comparison_failures(tmp_path: Path) -> None:
    targets = _base_targets()

    # 1. Gate failure blocks FULL PASS and UNIFIED PASS.
    scores_gate = _base_full_pass_scores()
    scores_gate["gates"] = {"vlm": True, "compliance": False}
    v_g = evaluate_release_tier(scores_gate, targets)
    assert v_g["tier"] == "FAIL"
    assert any("gate failed: compliance" in msg for msg in v_g["failing_conditions"])

    # 2. Beating only 1 of 2 v1 builds on owt -> FAIL.
    scores_v1 = _base_full_pass_scores()
    scores_v1["owt"] = 0.0460  # beats 0.0480, does NOT beat 0.0450
    v_v1 = evaluate_release_tier(scores_v1, targets)
    assert v_v1["tier"] == "FAIL"
    assert any("owt" in msg and "v1 builds" in msg for msg in v_v1["failing_conditions"])

    # 3. Missing v1 comparison target -> FAIL.
    targets_missing = dict(targets)
    del targets_missing["long_8k"]
    v_miss = evaluate_release_tier(_base_full_pass_scores(), targets_missing)
    assert v_miss["tier"] == "FAIL"
    assert any("missing v1 comparison target for long_8k" in msg for msg in v_miss["failing_conditions"])

    # 4. write_release_summary writes atomic JSON with verdict and optional CI/HM-Flip.
    out_file = tmp_path / "release_summary.json"
    payload = write_release_summary(
        out_file,
        _base_full_pass_scores(),
        targets,
        metadata={"model": "test-model", "bpw": 3.0},
    )
    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["verdict"]["tier"] == "FULL PASS"
    assert payload["verdict"]["tier"] == "FULL PASS"
    assert loaded["metadata"]["bpw"] == 3.0
