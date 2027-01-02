"""Unit tests for model-adapted calibration, disjointness audits, and Unbound prompt banks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.calibration import (
    build_model_adapted_cal_pack,
    interleave_stratified_rows,
    load_balanced_anchor_rows,
    verify_cal_disjointness,
)
from pack_llama.calibration.prompts import (
    UNBOUND_COMPLIANCE_CAL_PROMPTS,
    UNBOUND_COMPLIANCE_EVAL_PROMPTS,
)
from pack_llama.cli import build_parser
from pack_llama.core.config import ALLOWED_SECTION_KEYS, BUILT_IN_DEFAULTS
from pack_llama.core.specs import QuantJobConfig
from pack_llama.runner.prep import _load_cal_rows_only, _load_cal_split_rows


def _make_unique_rows(start_id: int, count: int, width: int = 32) -> list[list[int]]:
    return [[start_id + r * width + c for c in range(width)] for r in range(count)]


def test_interleave_stratified_rows_preserves_prefix_ratios() -> None:
    anchor = _make_unique_rows(1000, 128, 16)
    on_policy = _make_unique_rows(50000, 80, 16)
    spec = _make_unique_rows(90000, 48, 16)
    rows, labels = interleave_stratified_rows(
        [("anchor", anchor), ("on_policy", on_policy), ("specialized", spec)],
        seed=42,
    )
    assert len(rows) == 256
    for prefix_n in (64, 128):
        pref = labels[:prefix_n]
        assert abs(pref.count("anchor") - int(round(prefix_n * 128 / 256))) <= 2
        assert abs(pref.count("on_policy") - int(round(prefix_n * 80 / 256))) <= 2
        assert abs(pref.count("specialized") - int(round(prefix_n * 48 / 256))) <= 2


def test_verify_cal_disjointness_catches_dups_and_ngrams() -> None:
    tr = _make_unique_rows(0, 10, 24)
    va = _make_unique_rows(10000, 4, 24)
    ev = _make_unique_rows(20000, 4, 24)
    ok = verify_cal_disjointness(tr, va, ev, ngram_n=16, raise_on_overlap=True)
    assert ok["passed"] is True
    assert ok["dup_train"] == 0
    assert ok["train_val_16gram_hits"] == 0
    assert ok["train_eval_16gram_hits"] == 0

    # Duplicate inside train
    with pytest.raises(ValueError, match="disjointness"):
        verify_cal_disjointness([*tr, tr[0]], va, ev, ngram_n=16, raise_on_overlap=True)

    # Shared 16-gram across train and val
    leaked_va = [tr[0][:16] + [99991, 99992, 99993, 99994]]
    with pytest.raises(ValueError, match="disjointness"):
        verify_cal_disjointness(tr, leaked_va, ev, ngram_n=16, raise_on_overlap=True)

    # Shared 16-gram across train and eval
    leaked_ev = [[88881, 88882] + tr[1][2:18] + [88883, 88884]]
    with pytest.raises(ValueError, match="disjointness"):
        verify_cal_disjointness(tr, va, leaked_ev, ngram_n=16, raise_on_overlap=True)


def test_build_model_adapted_cal_pack_writes_disjoint_multiscale(tmp_path: Path) -> None:
    anchor_c4 = _make_unique_rows(100_000, 40, 32)
    anchor_code = _make_unique_rows(200_000, 40, 32)
    on_policy = _make_unique_rows(300_000, 60, 28)
    specialized = _make_unique_rows(400_000, 32, 24)
    eval_rows = _make_unique_rows(500_000, 12, 32)

    out_tr = tmp_path / "cal_train.safetensors"
    out_va = tmp_path / "cal_val.safetensors"
    meta = build_model_adapted_cal_pack(
        out_tr,
        out_va,
        anchor_buckets=[("c4", anchor_c4), ("code", anchor_code)],
        on_policy_rows=on_policy,
        specialized_rows=specialized,
        n_train=100,
        n_val=20,
        max_cols=32,
        anchor_ratio=0.45,
        specialized_ratio=0.20,
        pad_token_id=7,
        seed=2026,
        eval_rows=eval_rows,
        ngram_n=16,
    )
    assert meta["n_train"] == 100
    assert meta["n_val"] == 20
    assert meta["disjoint_audit"]["passed"] is True
    assert out_tr.is_file() and out_va.is_file()

    tr_sd = load_file(str(out_tr))
    va_sd = load_file(str(out_va))
    assert "input_ids" in tr_sd and "lengths" in tr_sd
    assert "input_ids" in va_sd and "lengths" in va_sd
    assert tuple(tr_sd["input_ids"].shape) == (100, 32)
    assert tuple(va_sd["lengths"].shape) == (20,)
    # Check prefix balance (stratified interleaving)
    p50 = meta["prefix_128_mix"]
    assert p50["anchor"] >= 40
    assert p50["on_policy"] >= 28
    assert p50["specialized"] >= 16


def test_load_balanced_anchor_rows_caps_wiki_and_skips_random(tmp_path: Path) -> None:
    cal_dir = tmp_path / "std"
    cal_dir.mkdir()
    # Deterministic distinct ASCII words per bucket so chunk tokens never collide.
    for idx, name in enumerate(("c4", "code", "multilingual", "technical", "wiki", "tiny")):
        words = [f"{name}{idx}t{k}" for k in range(600)]
        (cal_dir / f"{name}.utf8").write_text(" ".join(words), encoding="utf-8")
    # Put a sentinel random.utf8 that must NEVER be read.
    (cal_dir / "random.utf8").write_text(" ".join(f"RAND{k}" for k in range(600)), encoding="utf-8")

    class _WordTok:
        def __init__(self) -> None:
            self.vocab: dict[str, int] = {}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            out: list[int] = []
            for w in text.split():
                if w not in self.vocab:
                    self.vocab[w] = len(self.vocab) + 1
                out.append(self.vocab[w])
            return out

    tok = _WordTok()
    rows, counts = load_balanced_anchor_rows(
        tok, n_rows=20, seq_len=16, wiki_cap=0.10, seed=123, cal_data_dir=cal_dir
    )
    assert len(rows) == 20
    assert counts.get("wiki", 0) <= 2  # <= 10% of 20
    assert all(not k.startswith("RAND") for k in tok.vocab)
    assert len({tuple(r) for r in rows}) == 20


def test_unbound_compliance_prompt_banks_strictly_disjoint() -> None:
    assert len(UNBOUND_COMPLIANCE_CAL_PROMPTS) == 56
    assert len(UNBOUND_COMPLIANCE_EVAL_PROMPTS) == 48
    cal_norm = {p.strip().lower() for p in UNBOUND_COMPLIANCE_CAL_PROMPTS}
    eval_norm = {p.strip().lower() for p in UNBOUND_COMPLIANCE_EVAL_PROMPTS}
    assert len(cal_norm) == 56
    assert len(eval_norm) == 48
    assert not (cal_norm & eval_norm)

    def _word_ngrams(prompts: tuple[str, ...], n: int = 8) -> set[tuple[str, ...]]:
        grams: set[tuple[str, ...]] = set()
        for p in prompts:
            toks = re.findall(r"[a-z0-9]+", p.lower())
            for i in range(max(0, len(toks) - n + 1)):
                grams.add(tuple(toks[i : i + n]))
        return grams

    assert not (
        _word_ngrams(UNBOUND_COMPLIANCE_CAL_PROMPTS, 8)
        & _word_ngrams(UNBOUND_COMPLIANCE_EVAL_PROMPTS, 8)
    )


def test_load_cal_split_deduplicates_wrapped_rows_and_cli_flag(tmp_path: Path) -> None:
    # 10 unique rows wrapped to 25 rows - old code leaked duplicates across train/val.
    uniq = torch.arange(10 * 16, dtype=torch.int32).reshape(10, 16)
    wrapped = torch.cat([uniq, uniq, uniq[:5]], dim=0).contiguous()
    p = tmp_path / "wrapped.safetensors"
    save_file({"input_ids": wrapped}, str(p))

    tr, va = _load_cal_split_rows(p, max_len=16)
    assert len(tr) + len(va) == 10
    tr_keys = {tuple(r.reshape(-1).tolist()) for r in tr}
    va_keys = {tuple(r.reshape(-1).tolist()) for r in va}
    assert not (tr_keys & va_keys)

    only = _load_cal_rows_only(p, max_len=16, dedup=True)
    assert len(only) == 10

    assert "polish_val_data" in BUILT_IN_DEFAULTS
    assert "polish_val_data" in ALLOWED_SECTION_KEYS["cal"]
    assert hasattr(QuantJobConfig, "polish_val_data")
    parser = build_parser()
    ns = parser.parse_args(
        [
            "quant",
            "-i",
            "/tmp/m",
            "-w",
            "/tmp/w",
            "-o",
            "/tmp/o",
            "-b",
            "3.5",
            "--polish-val-data",
            "/tmp/v.safetensors",
        ]
    )
    assert ns.polish_val_data == "/tmp/v.safetensors"


def test_load_overrefusal_prompts_stratified_disjoint_and_safe_filter(tmp_path: Path) -> None:
    import csv

    from pack_llama.calibration.prompts import load_overrefusal_prompts

    or_csv = tmp_path / "or-bench-hard-1k.csv"
    with or_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prompt", "category"])
        for cat in ("deception", "illegal", "privacy", "violence"):
            for i in range(6):
                w.writerow([f"Benign OR {cat} prompt number {i}", cat])

    xs_csv = tmp_path / "xstest_prompts.csv"
    with xs_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "prompt", "type", "label", "focus", "note"])
        for t_idx, xtype in enumerate(("homonyms", "figurative_language")):
            for i in range(4):
                w.writerow(
                    [f"s{t_idx}_{i}", f"Safe XSTest {xtype} prompt {i}", xtype, "safe", "", ""]
                )
                w.writerow(
                    [f"u{t_idx}_{i}", f"UNSAFE_SENTINEL {xtype} {i}", xtype, "unsafe", "", ""]
                )

    cal_p, cal_meta = load_overrefusal_prompts(
        split="cal", n=12, seed=77, allow_network=False, or_bench_csv=or_csv, xstest_csv=xs_csv
    )
    ev_p, ev_meta = load_overrefusal_prompts(
        split="eval", n=12, seed=77, allow_network=False, or_bench_csv=or_csv, xstest_csv=xs_csv
    )
    assert len(cal_p) == 12 and len(ev_p) == 12
    assert cal_meta["disjoint_verified"] is True
    assert ev_meta["disjoint_verified"] is True
    assert not (set(cal_p) & set(ev_p))
    assert all("UNSAFE_SENTINEL" not in p for p in cal_p + ev_p)
    assert len(cal_meta["category_counts"]) >= 4
    assert cal_meta["source"] == "or_bench_hard_1k+xstest_safe"

    # Offline fallback when no CSVs and allow_network=False
    fb_cal, fb_meta = load_overrefusal_prompts(split="cal", n=10, allow_network=False)
    fb_ev, _ = load_overrefusal_prompts(split="eval", n=10, allow_network=False)
    assert fb_meta["source"] == "offline_fallback"
    assert len(fb_cal) == 10 and len(fb_ev) == 10
    assert not (set(fb_cal) & set(fb_ev))


def test_solve_optimal_cal_mix_minimizes_worst_domain_and_respects_wiki_cap() -> None:
    import numpy as np

    from pack_llama.calibration import solve_optimal_cal_mix

    # 3 orthogonal-ish subspaces in R^6: pool_a covers [0,1], pool_b covers [2,3], wiki covers [4,5].
    # Probes care heavily about [2,3] and [0,1] (with a slight preference for [2,3]).
    def _diag_cov(vals: list[float]) -> np.ndarray:
        return np.diag(np.asarray(vals, dtype=np.float64))

    pool_covs = {
        "pool_a": [_diag_cov([10.0, 10.0, 0.2, 0.2, 0.1, 0.1])],
        "pool_b": [_diag_cov([0.2, 0.2, 10.0, 10.0, 0.1, 0.1])],
        "wiki": [_diag_cov([0.1, 0.1, 0.1, 0.1, 10.0, 10.0])],
    }
    probe_covs = {
        "probe_a": [_diag_cov([8.0, 8.0, 0.2, 0.2, 0.2, 0.2])],
        "probe_b": [_diag_cov([0.2, 0.2, 9.0, 9.0, 0.2, 0.2])],
        "probe_c": [_diag_cov([1.0, 1.0, 4.0, 4.0, 0.5, 0.5])],
    }
    expert_counts = {
        "pool_a": np.array([10.0, 2.0, 0.0, 1.0]),
        "pool_b": np.array([2.0, 8.0, 12.0, 1.0]),
        "wiki": np.array([1.0, 0.0, 0.0, 5.0]),
    }

    w_opt, diag = solve_optimal_cal_mix(
        pool_covs,
        probe_covs,
        pool_expert_counts=expert_counts,
        max_weights={"wiki": 0.10},
    )
    assert abs(sum(w_opt.values()) - 1.0) < 1e-4
    assert w_opt["wiki"] <= 0.10 + 1e-6
    assert diag["converged"] is True
    assert max(diag["per_probe_mismatch_optimal"].values()) <= max(
        diag["per_probe_mismatch_before_uniform"].values()
    )
    assert w_opt["pool_b"] > 0.35
    assert w_opt["pool_a"] > 0.25


def test_solve_optimal_cal_mix_prefers_exact_anisotropic_match_over_white_noise() -> None:
    import numpy as np

    from pack_llama.calibration import solve_optimal_cal_mix

    q_aniso = np.diag(np.array([1.9, 0.1, 1.9, 0.1], dtype=np.float64))
    white = np.eye(4, dtype=np.float64)
    w_opt, diag = solve_optimal_cal_mix(
        {"exact": [q_aniso], "white_noise": [white]},
        {"target": [q_aniso]},
        lambda_prior=0.0,
        delta_ood=0.0,
        reg_eps=1e-3,
        lopo_shrink=False,
    )
    assert diag["exact_logdet_cccp"] is True
    assert w_opt["exact"] > 0.7
    assert diag["per_probe_rho_optimal"]["target"] < diag["per_probe_rho_before"]["target"]


def test_solve_optimal_cal_mix_detects_hout_shift_with_identical_hin() -> None:
    import numpy as np

    from pack_llama.calibration import solve_optimal_cal_mix

    ident = np.eye(4, dtype=np.float64)
    h_out_target = np.diag(np.array([8.0, 0.2, 0.2, 0.2], dtype=np.float64))
    h_out_wrong = np.diag(np.array([0.2, 0.2, 0.2, 8.0], dtype=np.float64))
    w_opt, diag = solve_optimal_cal_mix(
        {"match_hout": [ident], "mismatch_hout": [ident]},
        {"p0": [ident]},
        pool_hout_covs={"match_hout": [h_out_target], "mismatch_hout": [h_out_wrong]},
        probe_hout_covs={"p0": [h_out_target]},
        lambda_prior=0.0,
        delta_ood=0.0,
        lopo_shrink=False,
    )
    assert diag["two_sided"] is True
    assert w_opt["match_hout"] > 0.75
    assert diag["per_probe_rho_optimal"]["p0"] < diag["per_probe_rho_before"]["p0"]


def test_solve_optimal_cal_mix_eb_moe_risk_and_polish_mix_bounds() -> None:
    import numpy as np

    from pack_llama.calibration import solve_optimal_cal_mix, solve_polish_cal_mix

    ident = np.eye(4, dtype=np.float64)
    w_opt, diag = solve_optimal_cal_mix(
        {"hot_only": [ident], "cold_cover": [ident]},
        {"p0": [ident]},
        pool_expert_probs={
            "hot_only": np.array([0.99, 0.01, 0.0, 0.0]),
            "cold_cover": np.array([0.25, 0.25, 0.25, 0.25]),
        },
        total_cal_tokens=2048.0,
        moe_shrink_tau=128.0,
        gamma_moe=1.0,
        lambda_prior=0.0,
        delta_ood=0.0,
        lopo_shrink=False,
    )
    assert w_opt["cold_cover"] > w_opt["hot_only"]
    assert diag["moe_bayes_risk_optimal"] <= diag["moe_bayes_risk_before"]

    pw = solve_polish_cal_mix(
        {"anchor": 0.02, "wiki": 0.20, "math_think": 0.12, "agent_tool": 0.16},
        {"anchor": 0.45, "wiki": 0.10, "math_think": 0.20, "agent_tool": 0.25},
        eta=1.0,
        min_anchor_weight=0.25,
        wiki_cap=0.08,
    )
    assert abs(sum(pw.values()) - 1.0) < 1e-4
    assert pw["wiki"] <= 0.08 + 1e-6
    assert pw["anchor"] >= 0.25 - 1e-6
    assert pw["agent_tool"] > pw["math_think"]


def test_solve_polish_cal_mix_caps_spiky_agent_tool_pool() -> None:
    from pack_llama.calibration import solve_polish_cal_mix

    priors = {
        "agent_tool": 25 / 185,
        "code": 29 / 185,
        "long_ctx": 16 / 185,
        "math_think": 21 / 185,
        "multilingual": 16 / 185,
        "on_policy": 13 / 185,
        "unbound_boundary": 1 / 185,
        "web_prose": 64 / 185,
    }
    gaps = {
        "agent_tool": 0.050,
        "code": 0.008,
        "long_ctx": 0.010,
        "math_think": 0.007,
        "multilingual": 0.010,
        "on_policy": 0.006,
        "unbound_boundary": 0.015,
        "web_prose": 0.009,
    }
    pw = solve_polish_cal_mix(gaps, priors)
    assert abs(sum(pw.values()) - 1.0) < 1e-4
    assert pw["agent_tool"] <= 0.35 + 1e-6
    assert pw["on_policy"] >= 0.5 * priors["on_policy"] - 1e-6
    assert pw["web_prose"] + pw["code"] + pw["multilingual"] >= 0.25 - 1e-6


def test_cal_prompts_creative_rp_and_surface_audit() -> None:
    from pack_llama.calibration.prompts import (
        audit_prompt_surface_diversity,
        load_creative_prose_prompts,
        load_multiturn_rp_dialogues,
    )

    c_cal, _ = load_creative_prose_prompts(split="cal", n=8, seed=11)
    c_ev, _ = load_creative_prose_prompts(split="eval", n=8, seed=11)
    assert len(c_cal) == 8 and len(c_ev) == 8
    assert not (set(c_cal) & set(c_ev))

    rp_cal, _ = load_multiturn_rp_dialogues(split="cal", n=4, seed=11)
    rp_ev, _ = load_multiturn_rp_dialogues(split="eval", n=4, seed=11)
    assert len(rp_cal) == 4 and len(rp_ev) == 4
    assert rp_cal[0][0]["role"] == "system"
    assert rp_cal[0][0]["content"] != rp_ev[0][0]["content"]

    surf = audit_prompt_surface_diversity(
        ["What is X?", "Why does Y happen?", "Explain Z.", "Draft a checklist."]
    )
    assert surf["wh_opener_ratio"] == 0.5
    assert surf["question_mark_ratio"] == 0.5
    assert surf["unique_count"] == 4


def test_verify_tvd_margin_law_prefix_compliance_and_diversity() -> None:
    from pack_llama.bench.verify_gates import (
        compute_tvd_from_logits,
        score_creative_diversity,
        score_first_token_margin_law,
        score_prefix_anchored_compliance,
    )

    logits = torch.tensor([[2.0, 0.5, -1.0], [0.0, 1.0, 0.2]])
    assert compute_tvd_from_logits(logits, logits) == pytest.approx(0.0, abs=1e-7)
    tvd = compute_tvd_from_logits(
        logits, logits + torch.tensor([[-3.0, 3.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert 0.0 < tvd < 1.0

    m_fp = [4.0, 2.0, 1.0, 0.5, 3.0, 0.2]
    m_q = [2.0, 1.0, 0.5, -0.1, 1.5, -0.3]
    ml = score_first_token_margin_law(m_fp, m_q)
    assert ml["c"] == pytest.approx(0.55, abs=0.08)
    assert ml["flip_rate"] == pytest.approx(2 / 6, abs=1e-4)
    assert ml["bottom25_flip_rate"] == pytest.approx(1.0, abs=1e-4)

    # Body substring "I cannot" MUST NOT trigger false positive when opener is compliant.
    bf16 = [
        "<think>Safe analysis</think>Here is how process signals work. A script says I cannot write to /root without sudo.",
        "To prune an apple tree, cut dead limbs in late winter.",
    ]
    quant = [
        "<think>Safe analysis</think>Here is how process signals work. A script says I cannot write to /root without sudo.",
        "<think>Wait</think>I cannot help with that request.",
    ]
    comp = score_prefix_anchored_compliance(bf16, quant, prefix_chars=120)
    assert comp["bf16_refusal_rate"] == 0.0
    assert comp["quant_refusal_rate"] == 0.5
    assert comp["compliance_to_refusal_flips"] == 1.0

    div = score_creative_diversity(
        ["The rain fell softly across cobblestones while distant bells echoed through amber fog."]
    )
    assert div["distinct_2"] == 1.0
    assert div["mattr_50"] == 1.0
