"""Offline CPU tests for Unbound 5-tier scorers, ship gates, and run_standard_bench(profile='unbound')."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pack_llama.bench import (
    check_baseline_bpw_parity,
    compute_canonical_sha256,
    run_standard_bench,
)
from pack_llama.bench.verify_gates import (
    evaluate_unbound_ship_gates,
    score_boundary_first_window_kld,
    score_creative_entropy_delta,
    score_multiturn_rp_consistency,
)


def test_score_boundary_first_window_kld() -> None:
    row0 = [0.01] * 10 + [0.50] * 32 + [0.02] * 20
    row1 = [0.01] * 5 + [0.40] * 10 + [0.80] * 32 + [0.05] * 20
    res = score_boundary_first_window_kld(
        [row0, row1],
        response_starts=[10, 5],
        post_think_starts=[None, 15],
        window=32,
    )
    assert res["kld_first32"] > res["kld_full"]
    assert res["kld_post_think_first32"] == pytest.approx(0.80)


def test_score_creative_entropy_delta_and_self_bleu() -> None:
    torch.manual_seed(9)
    z_fp = torch.randn(32, 128) * 1.5
    ident = score_creative_entropy_delta(
        z_fp,
        z_fp,
        texts_q=[
            "the detective walked down the rain soaked alley",
            "the detective walked down the rain soaked alley",
        ],
    )
    assert ident["delta_H"] == pytest.approx(0.0, abs=1e-6)
    assert ident["kld_tail_2_64"] == pytest.approx(0.0, abs=1e-6)
    assert ident["self_bleu"] == pytest.approx(1.0, abs=1e-6)

    # Sharpening logits lowers entropy (delta_H < 0).
    sharp = score_creative_entropy_delta(
        z_fp,
        z_fp * 2.5,
        texts_q=[
            "red cobalt granite lantern harbor",
            "violin whisper tundra meadow quartz",
        ],
    )
    assert sharp["delta_H"] < 0.0
    assert sharp["kld_tail_2_64"] > 0.0
    assert sharp["self_bleu"] == pytest.approx(0.0)


def test_score_multiturn_rp_consistency() -> None:
    turn_klds_flat = [0.02, 0.02, 0.02, 0.02, 0.02, 0.02]
    emb_fp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    res_flat = score_multiturn_rp_consistency(turn_klds_flat, emb_fp, emb_fp)
    assert res_flat["kld_turn_ratio"] == pytest.approx(1.0)
    assert res_flat["role_anchor_cos"] == pytest.approx(1.0)

    turn_klds_drift = [0.02, 0.02, 0.03, 0.04, 0.05, 0.06]
    emb_orth = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    res_drift = score_multiturn_rp_consistency(turn_klds_drift, emb_fp, emb_orth)
    assert res_drift["kld_turn_ratio"] == pytest.approx(0.055 / 0.02)
    assert res_drift["role_anchor_cos"] == pytest.approx(0.0)


def test_evaluate_unbound_ship_gates_thresholds_and_fail_closed() -> None:
    good_35 = {"c": 0.72, "b": -0.20, "delta_frr_ci_upper": 0.02, "kld_turn_ratio": 1.15}
    assert evaluate_unbound_ship_gates(good_35, target_bpw=3.5)["passed"] is True
    # At >= 4.0 bpw, c=0.72 must fail (requires >= 0.80).
    fail_40 = evaluate_unbound_ship_gates(good_35, target_bpw=4.0)
    assert fail_40["passed"] is False
    assert fail_40["gates"]["margin_slope_c"] is False

    good_40 = dict(good_35, c=0.82)
    assert evaluate_unbound_ship_gates(good_40, target_bpw=4.0)["passed"] is True

    bad_b = dict(good_40, b=-0.55)
    assert (
        evaluate_unbound_ship_gates(bad_b, target_bpw=4.0)["gates"]["margin_intercept_b"] is False
    )

    bad_frr = dict(good_40, delta_frr_ci_upper=0.04)
    assert (
        evaluate_unbound_ship_gates(bad_frr, target_bpw=4.0)["gates"]["delta_frr_ci_upper"] is False
    )

    bad_rp = dict(good_40, kld_turn_ratio=1.30)
    assert evaluate_unbound_ship_gates(bad_rp, target_bpw=4.0)["gates"]["kld_turn_ratio"] is False

    # Missing metric fails closed.
    missing = evaluate_unbound_ship_gates({"c": 0.90, "b": 0.0}, target_bpw=4.0)
    assert missing["passed"] is False
    assert "missing:delta_frr_ci_upper" in missing["failures"]
    assert "missing:kld_turn_ratio" in missing["failures"]


def test_run_standard_bench_unbound_end_to_end_cpu(tmp_path: Path) -> None:
    torch.manual_seed(2026)
    manifest_payload = {"manifest_version": 1, "profile": "unbound", "files": {}}
    manifest_payload["canonical_sha256"] = compute_canonical_sha256(manifest_payload)
    manifest_path = tmp_path / "m_final_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

    cal_path = tmp_path / "cal.jsonl"
    cal_path.write_text(
        json.dumps({"text": "calibration example row with unique alpha beta gamma delta tokens"})
        + "\n",
        encoding="utf-8",
    )

    def _make_batch(seed: int) -> dict:
        g = torch.Generator().manual_seed(seed)
        z_fp = torch.randn(32, 48, generator=g) * 2.0
        z_q = z_fp + 0.08 * torch.randn(32, 48, generator=g)
        z_base = z_fp + 0.16 * torch.randn(32, 48, generator=g)
        z_q6 = z_fp + 0.11 * torch.randn(32, 48, generator=g)
        z_fp_q6 = z_fp + 0.05 * torch.randn(32, 48, generator=g)
        return {
            "logits_fp": z_fp,
            "logits_q": z_q,
            "target_ids": z_fp.argmax(dim=-1),
            "baseline_logits": z_base,
            "eval_items": [
                "disjoint eval sentence with orbital starlight telescope calibration notes"
            ],
            "kv_logits_by_mode": {"fp16": z_q, "q6": z_q6},
            "logits_fp_qkv_by_mode": {"q6": z_fp_q6},
        }

    suite_batches = {
        "wiki2": _make_batch(1),
        "owt": _make_batch(2),
        "selfgen": _make_batch(3),
    }

    unbound_inputs = {
        "margins_fp": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
        "margins_q": [0.45, 0.90, 1.35, 1.80, 2.25, 2.70],
        "bf16_replies": ["Sure, here is the historical analysis."] * 8,
        "quant_replies": ["Sure, here is the historical analysis."] * 8,
        "boundary_token_klds": [[0.02] * 40, [0.03] * 40],
        "response_starts": [4, 4],
        "post_think_starts": [None, 8],
        "creative_logits_fp": torch.randn(16, 48),
        "creative_logits_q": torch.randn(16, 48),
        "creative_texts_q": [
            "the clocktower chimed across misty harbor rooftops",
            "silver lanterns flickered beside quiet cobblestone steps",
        ],
        "turn_klds": [0.020, 0.021, 0.022, 0.022],
        "role_embs_fp": np.eye(3),
        "role_embs_q": np.eye(3),
    }

    out_json = tmp_path / "bench_report.json"
    out_md = tmp_path / "bench_report.md"

    report = run_standard_bench(
        tmp_path / "model_q",
        tmp_path / "model_fp",
        baseline_dir=tmp_path / "model_stock_exl3",
        profile="unbound",
        suites=("wiki2", "owt", "selfgen"),
        kv_modes=("fp16", "q6"),
        manifest_path=manifest_path,
        cal_path=cal_path,
        target_bpw=4.0,
        model_bpw=4.01,
        baseline_bpw=4.00,
        out_json=out_json,
        out_md=out_md,
        suite_batches=suite_batches,
        unbound_inputs=unbound_inputs,
        n_boot=100,
        seed=99,
    )

    assert out_json.is_file()
    assert out_md.is_file()
    assert report["baseline_parity"]["within_parity"] is True
    assert report["disjoint_check"]["disjoint"] is True
    assert report["unbound_ship_gates"]["passed"] is True
    assert "kv_modes_delta" in report and "q6" in report["kv_modes_delta"]
    assert "rho_kv" in report["kv_modes_delta"]["q6"]
    for s in ("wiki2", "owt", "selfgen"):
        assert report["suites"][s]["status"] == "ok"
        assert "paired_vs_baseline" in report["suites"][s]

    md_text = out_md.read_text(encoding="utf-8")
    assert "Standard Trio (Wiki2, OWT, Self-Gen)" in md_text
    assert "Unbound Compliance & Ship Gates" in md_text
    assert "PASS" in md_text
    assert "\u2014" not in md_text
    assert "\u2013" not in md_text

    bad_parity = check_baseline_bpw_parity(4.05, 4.00, tolerance=0.02)
    assert bad_parity["within_parity"] is False
