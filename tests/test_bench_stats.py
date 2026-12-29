"""Offline CPU tests for bench.stats, bench.manifest, and bench/ DAG & hygiene rules."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pack_llama.bench import (
    block_bootstrap_ci,
    compute_canonical_sha256,
    compute_file_sha256,
    compute_think_health,
    load_m_final_manifest,
    paired_mcnemar_test,
    summarize_logit_metrics,
    verify_eval_disjoint_from_cal,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "src" / "pack_llama"


def test_block_bootstrap_ci_determinism_and_coverage() -> None:
    rng = np.random.default_rng(7)
    vals = rng.normal(loc=0.5, scale=0.1, size=200)
    vals = vals - np.mean(vals) + 0.5
    ci1 = block_bootstrap_ci(vals, block_size=8, n_boot=400, seed=123)
    ci2 = block_bootstrap_ci(vals, block_size=8, n_boot=400, seed=123)
    assert ci1 == ci2
    assert ci1["ci_low"] <= ci1["estimate"] <= ci1["ci_high"]
    assert ci1["ci_low"] <= 0.5 <= ci1["ci_high"]
    expected_se = float(np.std(vals, ddof=1) / np.sqrt(len(vals)))
    assert 0.5 * expected_se <= ci1["se"] <= 2.0 * expected_se

    med = block_bootstrap_ci(vals, n_boot=200, stat="median", seed=42)
    assert med["ci_low"] <= med["estimate"] <= med["ci_high"]

    single = block_bootstrap_ci([3.14], n_boot=50)
    assert single["estimate"] == pytest.approx(3.14)
    assert single["ci_low"] == pytest.approx(3.14)
    assert single["ci_high"] == pytest.approx(3.14)


def test_paired_mcnemar_test_symmetry_and_significance() -> None:
    same = [1, 0, 1, 1, 0, 1]
    res_same = paired_mcnemar_test(same, same)
    assert res_same["b_only_a"] == 0.0
    assert res_same["c_only_b"] == 0.0
    assert res_same["p_value"] == pytest.approx(1.0)

    a = [1] * 25 + [0] * 5
    b = [1] * 5 + [0] * 25
    res_ab = paired_mcnemar_test(a, b)
    res_ba = paired_mcnemar_test(b, a)
    assert res_ab["b_only_a"] == 20.0
    assert res_ab["c_only_b"] == 0.0
    assert res_ab["p_value"] < 1e-4
    assert res_ab["p_value"] == pytest.approx(res_ba["p_value"])
    assert res_ab["chi2_cc"] == pytest.approx(res_ba["chi2_cc"])
    assert res_ab["diff"] == pytest.approx(-res_ba["diff"])


def test_summarize_logit_metrics_zero_and_stratified_diagnostics() -> None:
    torch.manual_seed(11)
    logits = torch.randn(64, 32) * 2.0
    targets = logits.argmax(dim=-1)

    ident = summarize_logit_metrics(logits, logits, target_ids=targets, n_boot=100, seed=5)
    assert ident["kld_mean"] == pytest.approx(0.0, abs=1e-6)
    assert ident["reverse_kl_mean"] == pytest.approx(0.0, abs=1e-6)
    assert ident["tvd_mean"] == pytest.approx(0.0, abs=1e-6)
    assert ident["top1_agree"] == pytest.approx(1.0)
    assert ident["top1_flip_rate"] == pytest.approx(0.0)
    assert ident["ppl_ratio"] == pytest.approx(1.0, abs=1e-5)

    # Construct explicit low-entropy (p_max >= 0.95), high-entropy (H > 1.0), and high-margin flip tokens.
    z_fp = torch.zeros(30, 16)
    z_q = torch.zeros(30, 16)
    # 10 sharp confident tokens with teacher top-1 at 0, student flipped to 1 (margin > 0.20).
    z_fp[:10, 0] = 10.0
    z_q[:10, 1] = 10.0
    # 10 high-entropy tokens (uniform teacher) with slight perturbation.
    z_fp[10:20, :] = 0.0
    z_q[10:20, 0] = 1.5
    # 10 agreeing sharp tokens.
    z_fp[20:, 2] = 10.0
    z_q[20:, 2] = 10.0

    diag = summarize_logit_metrics(
        z_fp, z_q, target_ids=torch.zeros(30, dtype=torch.long), n_boot=100
    )
    assert diag["low_entropy_frac"] == pytest.approx(20.0 / 30.0)
    assert diag["high_entropy_frac"] == pytest.approx(10.0 / 30.0)
    assert diag["high_margin_flip_rate"] == pytest.approx(0.5)
    assert diag["kld_low_entropy_mean"] > diag["kld_high_entropy_mean"]
    assert diag["kld_p99"] >= diag["kld_p95"] >= diag["kld_median"]
    for key in ("kld_mean", "reverse_kl_mean", "tvd_mean", "top1_flip_rate"):
        ci = diag["ci_95"][key]
        assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]


def test_compute_think_health_ctir_truncation_and_16gram_loops() -> None:
    open_id, close_id, eos_id = 100, 101, 2
    good = [open_id, 10, 11, 12, close_id, 20, 21, eos_id]
    unclosed = [open_id, 10, 11, 12, 13, 14, 15, 16]
    phrase = list(range(300, 316))
    looped = [open_id, close_id] + phrase * 3 + [eos_id]

    health = compute_think_health(
        [good, unclosed, looped],
        think_open_id=open_id,
        think_close_id=close_id,
        eos_token_ids=(eos_id,),
        max_new_tokens=64,
        loop_ngram=16,
        loop_repeats=3,
    )
    assert health["n_samples"] == 3.0
    assert health["ctir"] == pytest.approx(2.0 / 3.0)
    assert health["truncation_rate"] == pytest.approx(1.0 / 3.0)
    assert health["loop_rate_16gram"] == pytest.approx(1.0 / 3.0)


def test_manifest_loader_external_only_and_sha256_verification(tmp_path: Path) -> None:
    artifact = tmp_path / "trace.jsonl"
    artifact.write_text('{"id": 1}\n', encoding="utf-8")
    file_hash = compute_file_sha256(artifact)

    payload = {
        "manifest_version": 1,
        "suite": "m_final_external",
        "files": {"trace.jsonl": file_hash},
    }
    payload["canonical_sha256"] = compute_canonical_sha256(payload)
    manifest_file = tmp_path / "m_final_manifest.json"
    manifest_file.write_text(json.dumps(payload), encoding="utf-8")

    loaded = load_m_final_manifest(manifest_file, verify_hashes=True)
    assert loaded["verified_files"] == ["trace.jsonl"]
    assert loaded["manifest"]["suite"] == "m_final_external"

    # Mock private HF dataset download path (100% offline).
    fake_api = SimpleNamespace(
        hf_hub_download=lambda repo_id, filename, repo_type, revision=None: str(manifest_file)
    )
    from_hf = load_m_final_manifest(
        manifest_repo="Honkware/pack-llama-checkpoints",
        hf_api=fake_api,
        verify_hashes=True,
    )
    assert from_hf["source"].startswith("hf://datasets/Honkware/pack-llama-checkpoints/")

    # Reject manifest path inside the pack-llama code repo.
    inside_path = REPO_ROOT / "README.md"
    with pytest.raises(ValueError, match="outside the pack-llama repository"):
        load_m_final_manifest(inside_path)

    # Reject tampered artifact SHA-256.
    artifact.write_text('{"id": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_m_final_manifest(manifest_file, verify_hashes=True)


def test_verify_eval_disjoint_from_cal_strings_and_token_ids() -> None:
    cal_texts = [
        "the quick brown fox jumps over the lazy dog near the sunlit river bank today",
        "matrix factorization preserves singular values during low rank approximation passes",
    ]
    eval_clean = [
        "astronauts calibrated the orbital telescope mirrors before observing distant nebulae",
    ]
    eval_overlap = [
        "prefix text the quick brown fox jumps over the lazy dog near the sunlit river bank today suffix",
    ]

    ok = verify_eval_disjoint_from_cal(eval_clean, cal_texts)
    assert ok["disjoint"] is True
    assert ok["overlap_count"] == 0

    bad = verify_eval_disjoint_from_cal(eval_overlap, cal_texts)
    assert bad["disjoint"] is False
    assert bad["overlap_count"] == 1
    assert bad["hit_counts_by_n"]["13"] > 0

    cal_ids = [list(range(100, 140))]
    eval_ids_bad = [[5, 6] + list(range(105, 125)) + [999]]
    bad_ids = verify_eval_disjoint_from_cal(eval_ids_bad, cal_ids, ngram_sizes=(13, 16))
    assert bad_ids["disjoint"] is False
    assert bad_ids["hit_counts_by_n"]["16"] > 0


def test_verify_never_imports_bench_and_bench_internal_dag_is_acyclic() -> None:
    for vname in ("verify_metrics.py", "verify_gates.py"):
        verify_tree = ast.parse((PKG_ROOT / "bench" / vname).read_text(encoding="utf-8"))
        for node in ast.walk(verify_tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = node.module.split(".")[0]
                assert target not in ("runners", "tier1"), f"{vname} imports {target}"

    bench_dir = PKG_ROOT / "bench"
    allowed = {
        "verify_metrics": set(),
        "verify_gates": {"verify_metrics"},
        "stats": {"verify_metrics"},
        "manifest": set(),
        "runners": {"stats", "manifest", "verify_metrics", "verify_gates"},
        "tier1": {"stats", "manifest", "runners", "verify_gates"},
    }
    for name, max_deps in allowed.items():
        tree = ast.parse((bench_dir / f"{name}.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = node.module.split(".")[0]
                assert target in max_deps, (
                    f"bench/{name}.py forbidden intra-package import: {target}"
                )


def test_zero_em_or_en_dashes_in_owned_files() -> None:
    owned = [
        PKG_ROOT / "bench" / "verify_metrics.py",
        PKG_ROOT / "bench" / "verify_gates.py",
        PKG_ROOT / "bench" / "__init__.py",
        PKG_ROOT / "bench" / "stats.py",
        PKG_ROOT / "bench" / "manifest.py",
        PKG_ROOT / "bench" / "runners.py",
        PKG_ROOT / "bench" / "tier1.py",
        REPO_ROOT / "tests" / "test_bench_stats.py",
        REPO_ROOT / "tests" / "test_unbound_m_spec.py",
        REPO_ROOT / "tests" / "test_vlm_cal_eval.py",
    ]
    for path in owned:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {path}"
        assert "\u2013" not in text, f"en dash found in {path}"
