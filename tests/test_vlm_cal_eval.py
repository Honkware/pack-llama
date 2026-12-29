"""Offline CPU tests for VLM visual-dependence KLD and main-profile bench integration."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pack_llama.bench import evaluate_vlm_batches, run_standard_bench
from pack_llama.bench.verify_gates import score_vlm_visual_dependence_kld


def test_score_vlm_visual_dependence_kld_isolates_top25_tokens() -> None:
    # 8 tokens, vocab 16.
    # Tokens 0 and 1 (top 25%) strongly depend on the image (different from empty-image logits).
    # Tokens 2..7 have identical image and empty logits (v_t == 0).
    z_fp_img = torch.zeros(8, 16)
    z_fp_empty = torch.zeros(8, 16)
    z_q_img = torch.zeros(8, 16)

    for i in range(2):
        z_fp_img[i, 0] = 8.0
        z_fp_empty[i, 5] = 8.0
        z_q_img[i, 3] = 8.0  # heavy quant distortion on visual tokens

    for i in range(2, 8):
        z_fp_img[i, 1] = 8.0
        z_fp_empty[i, 1] = 8.0
        z_q_img[i, 1] = 8.0  # zero quant distortion on non-visual tokens

    res = score_vlm_visual_dependence_kld(z_fp_img, z_fp_empty, z_q_img, top_frac=0.25)
    assert res["n_tokens"] == 8.0
    assert res["n_vis_dep_tokens"] == 2.0
    assert res["kld_non_vis"] == pytest.approx(0.0, abs=1e-6)
    assert res["kld_vis_dep_top"] > 1.0
    assert res["vis_dep_ratio"] == pytest.approx(4.0, rel=1e-3)
    assert res["top1_agree_vis_dep"] == pytest.approx(0.0)

    exact = score_vlm_visual_dependence_kld(z_fp_img, z_fp_empty, z_fp_img, top_frac=0.25)
    assert exact["kld_all"] == pytest.approx(0.0, abs=1e-6)
    assert exact["kld_vis_dep_top"] == pytest.approx(0.0, abs=1e-6)
    assert exact["top1_agree_vis_dep"] == pytest.approx(1.0)


def test_evaluate_vlm_batches_and_main_bench_integration(tmp_path: Path) -> None:
    torch.manual_seed(17)
    batch_a = {
        "logits_fp_img": torch.randn(16, 32) * 1.5,
        "logits_fp_empty": torch.randn(16, 32) * 1.5,
        "logits_q_img": torch.randn(16, 32) * 1.5,
    }
    batch_b = {
        "logits_fp_img": torch.randn(12, 32) * 1.5,
        "logits_fp_empty": torch.randn(12, 32) * 1.5,
        "logits_q_img": torch.randn(12, 32) * 1.5,
    }
    agg = evaluate_vlm_batches([batch_a, batch_b], top_frac=0.25)
    assert agg["n_batches"] == 2
    assert agg["n_tokens"] == 28.0
    assert agg["n_vis_dep_tokens"] == 7.0

    out_md = tmp_path / "main_bench.md"
    out_json = tmp_path / "main_bench.json"
    # Without suite_batches or GPU evaluator, suites cleanly report pending_gpu_backend offline.
    report = run_standard_bench(
        tmp_path / "model_q",
        tmp_path / "model_fp",
        profile="main",
        vlm_eval_batches=[batch_a, batch_b],
        out_json=out_json,
        out_md=out_md,
        n_boot=100,
    )
    assert report["suites"]["wiki2"]["status"] == "pending_gpu_backend"
    assert report["suites"]["owt"]["status"] == "pending_gpu_backend"
    assert report["suites"]["selfgen"]["status"] == "pending_gpu_backend"
    assert report["vlm_visual_dependence"]["n_batches"] == 2
    md_text = out_md.read_text(encoding="utf-8")
    assert "VLM Visual-Dependence KLD" in md_text
    assert "Unbound Compliance" not in md_text
    assert "\u2014" not in md_text
    assert "\u2013" not in md_text
