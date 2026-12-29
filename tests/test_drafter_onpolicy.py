"""Offline CPU unit tests for on-policy drafter calibration, protection floors, and eval CIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.calibration.prompts import UNBOUND_COMPLIANCE_CAL_PROMPTS
from pack_llama.draft.eval import (
    benchmark_draft_tau,
    compute_paired_bootstrap_ci,
    compute_per_position_acceptance,
    summarize_tau_stats,
)
from pack_llama.draft.heads.dfly import (
    enforce_drafter_protected_precision,
    extract_strided_assistant_anchors,
)
from pack_llama.draft.heads.dfly_capture import capture_draft_hessians_prefill
from pack_llama.draft.heads.mtp import (
    DEFAULT_MTP_CAL_PROMPTS,
    MtpQuantConfig,
    assert_no_wiki_c4_drafter_rows,
    build_onpolicy_drafter_prompts,
    calibrate_dfly_mtp,
    is_quantized_model_dir,
    require_quantized_target_dir,
    run_mtp_job,
)
from pack_llama.draft.heads.mtp_train import (
    DOMAIN_PROMPT_POOLS,
    DOMAIN_WEIGHTS,
    MTPHSMDistillConfig,
    distill_embedded_mtp_hsm,
)
from pack_llama.draft.recipe import (
    DrafterProfile,
    build_draft_recipe,
    is_protected_drafter_tensor,
    resolve_drafter_profile,
)


def _make_fake_dfly_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["HyV4FlashForCausalLM"],
        "model_type": "hy_v4_flash",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "dfly_num_hidden_layers": 2,
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(128, 32),
            "model.dfly_layers.eh_proj.weight": torch.randn(32, 64),
            "lm_head.weight": torch.randn(128, 32),
        },
        str(root / "model.safetensors"),
    )
    return root


def _make_fake_quant_dir(root: Path, *, quant_method: str | None = "exl3") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"architectures": ["LlamaForCausalLM"], "hidden_size": 32}
    if quant_method is not None:
        (root / "quantization_config.json").write_text(
            json.dumps({"quant_method": quant_method}), encoding="utf-8"
        )
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def _make_dflash2_draft_with_dynconv(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash2",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "vocab_size": 256,
        "dflash_config": {"target_layer_ids": [1, 3], "block_size": 16},
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tensors = {
        "fc.weight": torch.randn(64, 128),
        "layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
        "layers.0.self_attn.k_proj.weight": torch.randn(64, 64),
        "layers.0.self_attn.v_proj.weight": torch.randn(64, 64),
        "layers.0.self_attn.o_proj.weight": torch.randn(64, 64),
        "layers.0.mlp.gate_proj.weight": torch.randn(128, 64),
        "layers.0.mlp.up_proj.weight": torch.randn(128, 64),
        "layers.0.mlp.down_proj.weight": torch.randn(64, 128),
        "layers.0.attention_conv.kernel_projection.weight": torch.randn(32, 64),
        "layers.0.dynamic_conv.gate_proj.weight": torch.randn(32, 64),
        "layers.0.conv.proj.weight": torch.randn(32, 64),
        "layers.0.candidate_selector.hidden_projection.weight": torch.randn(32, 64),
        "layers.1.self_attn.q_proj.weight": torch.randn(64, 64),
        "layers.1.self_attn.k_proj.weight": torch.randn(64, 64),
        "layers.1.self_attn.v_proj.weight": torch.randn(64, 64),
        "layers.1.self_attn.o_proj.weight": torch.randn(64, 64),
        "layers.1.mlp.gate_proj.weight": torch.randn(128, 64),
        "layers.1.mlp.up_proj.weight": torch.randn(128, 64),
        "layers.1.mlp.down_proj.weight": torch.randn(64, 128),
        "layers.1.candidate_selector.scorer.weight": torch.randn(16, 64),
        "layers.1.dynamic_conv.weight": torch.randn(16, 64),
    }
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_assert_no_wiki_c4_drafter_rows_rejects_and_accepts() -> None:
    bad_inputs: list[Any] = [
        ["wiki"],
        ["wikitext-2"],
        ["wikitext-103"],
        ["allenai/c4"],
        ["c4"],
        ["mc4"],
        ["wikipedia"],
        ["long_ctx_wiki_translation"],
        [{"source": "allenai/c4", "text": "Clean engineering text."}],
        [{"dataset_id": "salesforce/wikitext", "prompt": "Hello world."}],
        [{"url": "https://en.wikipedia.org/wiki/Speculative_decoding", "text": "Test."}],
        [("wiki", False, "Write a Python function.")],
        ["Read from https://en.wikipedia.org/wiki/Hash_table and summarize."],
        [" = = Early History = = \nThe team worked @-@ hard on systems."],
        ["Shard c4-train.00001-of-01024 sample row."],
        ["dataset: c4\nHello world."],
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError, match="Wiki/C4"):
            assert_no_wiki_c4_drafter_rows(bad)

    # Clean technical/code rows (including vec4 and hex tokens) must pass.
    good_inputs = [
        "Write a Rust vec4 dot product helper and validate hash prefix c4a1b2.",
        "Explain paged KV-cache paging and speculative decoding verification.",
        {"source": "stack_edu", "text": "def f(x): return x + 1"},
        {"source": "fineweb_edu", "text": "Detailed guide to WAL journaling in SQLite."},
    ]
    assert_no_wiki_c4_drafter_rows(good_inputs)
    assert_no_wiki_c4_drafter_rows(DEFAULT_MTP_CAL_PROMPTS)


def test_build_onpolicy_drafter_prompts_profiles_bounds_and_hygiene() -> None:
    with pytest.raises(ValueError, match="256, 512"):
        build_onpolicy_drafter_prompts(total_prompts=255)
    with pytest.raises(ValueError, match="256, 512"):
        build_onpolicy_drafter_prompts(total_prompts=513)
    with pytest.raises(ValueError, match="unsupported profile"):
        build_onpolicy_drafter_prompts(profile="unknown")

    for profile in ("main", "unbound", "vlm"):
        for n in (256, 384, 512):
            prompts = build_onpolicy_drafter_prompts(profile=profile, total_prompts=n, seed=2026)
            assert len(prompts) == n
            assert len({p.lower() for p in prompts}) == n
            assert_no_wiki_c4_drafter_rows(prompts)
            for p in prompts:
                assert "\u2014" not in p
                assert "\u2013" not in p

    # Deterministic given seed.
    p_a = build_onpolicy_drafter_prompts(profile="main", total_prompts=300, seed=7)
    p_b = build_onpolicy_drafter_prompts(profile="main", total_prompts=300, seed=7)
    p_c = build_onpolicy_drafter_prompts(profile="main", total_prompts=300, seed=8)
    assert p_a == p_b
    assert p_a != p_c

    # Unbound includes verified-benign boundary and creative/RP prompts.
    unbound = build_onpolicy_drafter_prompts(profile="unbound", total_prompts=384, seed=2026)
    unbound_set = set(unbound)
    assert any(p in unbound_set for p in UNBOUND_COMPLIANCE_CAL_PROMPTS)
    assert sum(1 for p in unbound if p in set(UNBOUND_COMPLIANCE_CAL_PROMPTS)) == len(
        UNBOUND_COMPLIANCE_CAL_PROMPTS
    )
    assert any("[RP/Creative]" in p or "[ASSISTANT]" in p for p in unbound)

    # VLM includes VQA/OCR prompts.
    vlm = build_onpolicy_drafter_prompts(profile="vlm", total_prompts=384, seed=2026)
    assert sum(1 for p in vlm if "[VQA/OCR]" in p) >= 96


def test_quantized_target_dir_enforcement_and_bf16_dry_run_compat(tmp_path: Path) -> None:
    bf16_dir = _make_fake_quant_dir(tmp_path / "bf16", quant_method=None)
    exl3_dir = _make_fake_quant_dir(tmp_path / "exl3", quant_method="exl3")
    dfly_dir = _make_fake_dfly_dir(tmp_path / "dfly")

    assert is_quantized_model_dir(bf16_dir) is False
    assert is_quantized_model_dir(exl3_dir) is True
    assert require_quantized_target_dir(exl3_dir) == exl3_dir

    # BF16-only dry-run stays backward-compatible.
    assert require_quantized_target_dir(None, allow_bf16_dry_run=True, dry_run=True) is None
    assert require_quantized_target_dir(bf16_dir, allow_bf16_dry_run=True, dry_run=True) == bf16_dir

    with pytest.raises(ValueError, match="requires quantized target_quant_dir"):
        require_quantized_target_dir(None, context="unit_test")
    with pytest.raises(ValueError, match="does not exist"):
        require_quantized_target_dir(tmp_path / "missing", context="unit_test")
    with pytest.raises(ValueError, match="not a quantized checkpoint"):
        require_quantized_target_dir(bf16_dir, context="unit_test")

    # run_mtp_job dry-run still works with target_quant_dir=None.
    dry = run_mtp_job(
        MtpQuantConfig(
            model_dir=dfly_dir,
            work_dir=tmp_path / "w1",
            out_file=tmp_path / "mtp.safetensors",
            dry_run=True,
        )
    )
    assert dry["dry_run"] is True

    # Live run_mtp_job rejects missing / BF16 target_quant_dir.
    with pytest.raises(ValueError, match="requires quantized target_quant_dir"):
        run_mtp_job(
            MtpQuantConfig(
                model_dir=dfly_dir,
                work_dir=tmp_path / "w2",
                out_file=tmp_path / "mtp.safetensors",
                target_quant_dir=None,
                dry_run=False,
            )
        )
    with pytest.raises(ValueError, match="not a quantized checkpoint"):
        run_mtp_job(
            MtpQuantConfig(
                model_dir=dfly_dir,
                work_dir=tmp_path / "w3",
                out_file=tmp_path / "mtp.safetensors",
                target_quant_dir=bf16_dir,
                dry_run=False,
            )
        )

    # calibrate_dfly_mtp rejects Wiki/C4 rows before loading any model.
    with pytest.raises(ValueError, match="Wiki/C4"):
        calibrate_dfly_mtp(
            dfly_dir,
            tmp_path / "w4",
            prompts=[("wiki", False, "Test prompt.")],
            target_quant_dir=exl3_dir,
        )


def test_extract_strided_assistant_anchors_and_mask_alignment() -> None:
    toks = list(range(2048))
    mask = [False] * 2048
    # Two disjoint assistant turns.
    for i in range(120, 620):
        mask[i] = True
    for i in range(900, 1700):
        mask[i] = True

    anchors = extract_strided_assistant_anchors(toks, mask, num_anchors=16, block_len=64)
    assert len(anchors) == 16
    assert anchors == sorted(anchors)
    assert len(set(anchors)) == 16
    for s, e in anchors:
        assert 0 <= s < e <= len(toks)
        assert e - s == 64
        assert all(mask[t] for t in range(s, e))

    # Short assistant region (< block_len) still yields 16 aligned spans.
    short_toks = list(range(100))
    short_mask = [20 <= i < 60 for i in range(100)]
    short_anchors = extract_strided_assistant_anchors(
        short_toks, short_mask, num_anchors=16, block_len=64
    )
    assert len(short_anchors) == 16
    for s, e in short_anchors:
        assert 20 <= s < e <= 60
        assert e - s <= 64
        assert all(short_mask[t] for t in range(s, e))

    # assistant_mask=None covers full sequence.
    none_anchors = extract_strided_assistant_anchors(
        list(range(300)), None, num_anchors=16, block_len=64
    )
    assert len(none_anchors) == 16
    assert none_anchors[0] == (0, 64)
    assert none_anchors[-1] == (236, 300)

    # Edge cases.
    assert extract_strided_assistant_anchors([], [], num_anchors=16, block_len=64) == []
    assert extract_strided_assistant_anchors(short_toks, [False] * 100) == []
    with pytest.raises(ValueError, match="length"):
        extract_strided_assistant_anchors([1, 2, 3], [True, False])
    with pytest.raises(ValueError, match="num_anchors"):
        extract_strided_assistant_anchors([1, 2, 3], num_anchors=0)
    with pytest.raises(ValueError, match="block_len"):
        extract_strided_assistant_anchors([1, 2, 3], block_len=0)


def test_dfly_capture_guard_and_recipe_8bpw_protection_floor(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft_with_dynconv(tmp_path / "draft_dyn")
    prof = resolve_drafter_profile(d_dir)

    assert is_protected_drafter_tensor("layers.0.candidate_selector.hidden_projection") is True
    assert is_protected_drafter_tensor("layers.1.candidate_selector.scorer") is True
    assert is_protected_drafter_tensor("layers.0.dynamic_conv.gate_proj") is True
    assert is_protected_drafter_tensor("layers.0.conv.proj") is True
    assert is_protected_drafter_tensor("layers.0.attention_conv.kernel_projection") is True
    assert is_protected_drafter_tensor("layers.0.conv1d") is True
    assert is_protected_drafter_tensor("layers.0.self_attn.q_proj") is False
    assert is_protected_drafter_tensor("layers.0.mlp.down_proj") is False
    assert is_protected_drafter_tensor("conversation_head.proj") is False

    # Even at low target_bpw and with a stripped pinned_16bit_roles profile, protected layers stay >= 8 bpw (16.0).
    stripped_prof = DrafterProfile(
        family=prof.family,
        version=prof.version,
        arch=prof.arch,
        num_layers=prof.num_layers,
        target_layer_ids=prof.target_layer_ids,
        block_size=prof.block_size,
        pinned_16bit_roles=frozenset(),
    )
    for bpw in (2.5, 3.0, 4.0):
        _yml, bits = build_draft_recipe(d_dir, bpw, stripped_prof)
        for name, b_val in bits.items():
            if is_protected_drafter_tensor(name):
                assert b_val >= 8.0
                assert b_val == 16.0

    # enforce_drafter_protected_precision helper upgrades under-protected keys.
    fixed = enforce_drafter_protected_precision(
        {
            "layers.0.candidate_selector.hidden_projection": 4.0,
            "layers.0.dynamic_conv.proj": 3.0,
            "layers.0.mlp.gate_proj": 4.0,
        },
        min_bpw=8.0,
        pin_fp16=True,
    )
    assert fixed["layers.0.candidate_selector.hidden_projection"] == 16.0
    assert fixed["layers.0.dynamic_conv.proj"] == 16.0
    assert fixed["layers.0.mlp.gate_proj"] == 4.0

    # capture_draft_hessians_prefill rejects Wiki/C4 row_sources before touching models.
    with pytest.raises(ValueError, match="Wiki/C4"):
        capture_draft_hessians_prefill(
            tmp_path / "t",
            d_dir,
            tmp_path / "h",
            [torch.zeros(16, dtype=torch.long)],
            row_sources=[{"source": "wikitext-103", "text": "row"}],
        )


def test_qwen4_mtp_train_guards_and_domain_hygiene(tmp_path: Path) -> None:
    assert abs(sum(DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9
    assert_no_wiki_c4_drafter_rows(list(DOMAIN_PROMPT_POOLS.keys()))
    for dom, items in DOMAIN_PROMPT_POOLS.items():
        assert_no_wiki_c4_drafter_rows([(dom, text) for _think, text in items])

    bf16_dir = _make_fake_quant_dir(tmp_path / "bf16_q4", quant_method=None)
    exl3_dir = _make_fake_quant_dir(tmp_path / "exl3_q4", quant_method="exl3")

    with pytest.raises(ValueError, match="not a quantized checkpoint"):
        distill_embedded_mtp_hsm(bf16_dir, bf16_dir, tmp_path / "out.safetensors")

    with pytest.raises(ValueError, match="Wiki/C4"):
        distill_embedded_mtp_hsm(
            bf16_dir,
            exl3_dir,
            tmp_path / "out.safetensors",
            cfg=MTPHSMDistillConfig(cal_data_path=tmp_path / "wikitext_cal.pt"),
        )


def test_draft_eval_per_position_alpha_bootstrap_ci_and_backward_compat(tmp_path: Path) -> None:
    pos = compute_per_position_acceptance([4, 5, 3, 4], max_draft_len=5)
    assert pos["per_position_alpha"] == [1.0, 1.0, 1.0, 0.75, 0.3333]
    assert pos["per_position_reached"] == [4, 4, 4, 4, 3]
    assert pos["per_position_accepted"] == [4, 4, 4, 3, 1]
    # Mathematical identity: tau = 1 + sum_k prod_{j<=k} alpha_j.
    prod = 1.0
    recon_tau = 1.0
    for a in pos["per_position_alpha"]:
        prod *= a
        recon_tau += prod
    assert abs(recon_tau - 5.0) < 1e-3

    ci = compute_paired_bootstrap_ci(
        [4.5, 4.8, 5.1, 4.9, 5.2, 5.0],
        [4.0, 4.2, 4.4, 4.3, 4.5, 4.4],
        n_bootstrap=1000,
        confidence=0.95,
        seed=123,
    )
    assert ci["confidence"] == 0.95
    assert ci["n_pairs"] == 6
    assert ci["ci_low"] <= ci["mean_delta"] <= ci["ci_high"]
    assert ci["ci_low"] > 0.0
    assert ci["wins"] == 6
    assert ci["losses"] == 0

    s = summarize_tau_stats(
        accepted_per_step=[4, 5, 3, 4],
        wall_times_s=[1.0, 1.0],
        generated_tokens=[120, 130],
        bf16_tau=5.2,
        bf16_tps=120.0,
        baseline_tau=4.6,
        baseline_tps=115.0,
        max_draft_len=5,
        cand_per_prompt_tau=[4.5, 4.8, 5.1, 4.9],
        base_per_prompt_tau=[4.0, 4.2, 4.4, 4.3],
        cand_per_prompt_tps=[120.0, 125.0, 130.0, 128.0],
        base_per_prompt_tps=[110.0, 114.0, 116.0, 115.0],
    )
    assert s["tau"] == 5.0
    assert s["per_position_alpha"] == [1.0, 1.0, 1.0, 0.75, 0.3333]
    assert s["paired_bootstrap_tau_ci95"]["confidence"] == 0.95
    assert s["paired_bootstrap_tps_ci95"]["ci_low"] > 0.0

    # Nested modes format preserved and enriched.
    nested_in = {
        "modes": {
            "greedy": {
                "tau": 5.0,
                "tok_per_s": 125.0,
                "accepted_per_step": [4, 5, 3, 4],
                "per_prompt": [
                    {"id": "p0", "tau": 4.8, "tok_per_s": 122.0},
                    {"id": "p1", "tau": 5.2, "tok_per_s": 128.0},
                    {"id": "p2", "tau": 5.0, "tok_per_s": 125.0},
                    {"id": "p3", "tau": 5.1, "tok_per_s": 126.0},
                ],
                "baseline_per_prompt": [
                    {"id": "p0", "tau": 4.2, "tok_per_s": 110.0},
                    {"id": "p1", "tau": 4.5, "tok_per_s": 112.0},
                    {"id": "p2", "tau": 4.3, "tok_per_s": 111.0},
                    {"id": "p3", "tau": 4.4, "tok_per_s": 113.0},
                ],
            },
            "sampled_t0.6": {"tau": 4.4, "tok_per_s": 112.0},
        }
    }
    nested_out = benchmark_draft_tau(
        tmp_path / "d",
        tmp_path / "t",
        out_json=tmp_path / "nested.json",
        eval_fn=lambda **kw: nested_in,
    )
    assert nested_out["modes"]["greedy"]["tau"] == 5.0
    assert nested_out["modes"]["greedy"]["per_position_alpha"] == [1.0, 1.0, 1.0, 0.75, 0.3333]
    assert nested_out["modes"]["greedy"]["paired_bootstrap_tau_ci95"]["ci_low"] > 0.0
    assert nested_out["modes"]["sampled_t0.6"]["tok_per_s"] == 112.0

    # Flat format preserved and enriched (never wrapped into modes).
    flat_in = {"tau": 4.2, "tok_per_s": 110.0, "accepted_per_step": [3, 4, 3, 2]}
    flat_out = benchmark_draft_tau(
        tmp_path / "d",
        tmp_path / "t",
        out_json=tmp_path / "flat.json",
        eval_fn=lambda **kw: flat_in,
    )
    assert "modes" not in flat_out
    assert flat_out["tau"] == 4.2
    assert flat_out["per_position_alpha"] == [1.0, 1.0, 0.75, 0.3333]


def test_zero_em_en_dashes_in_owned_files() -> None:
    repo = Path(__file__).resolve().parents[1]
    targets = [
        repo / "src/pack_llama/draft/heads/mtp.py",
        repo / "src/pack_llama/draft/heads/dfly.py",
        repo / "src/pack_llama/draft/recipe.py",
        repo / "src/pack_llama/draft/heads/mtp_train.py",
        repo / "src/pack_llama/draft/eval.py",
        repo / "tests/test_drafter_onpolicy.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {path}"
        assert "\u2013" not in text, f"en dash found in {path}"
