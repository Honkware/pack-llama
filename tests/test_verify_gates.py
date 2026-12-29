"""Tests for pack-llama v3 verify_metrics, verify_gates, and cli subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pack_llama.allocate import TensorGroupSens
from pack_llama.bench.verify_metrics import (
    append_bench_ledger,
    detect_layer_spikes,
    evaluate_red_flags,
    kv_amplification_ratio,
    plan_exact_bpw_swap,
    score_logit_axis,
    should_accept_repair,
)
from pack_llama.cli import SUBCOMMANDS, build_parser
from pack_llama.cli import main as cli_main
from pack_llama.core.specs import BenchRecord, DiagReport


def _sample_report(bits: float = 3.5, **overrides) -> DiagReport:
    base = dict(
        bits=bits,
        chat_med_kl=0.004,
        chat_p95_kl=0.025,
        chat_p99_kl=0.080,
        cvar90_kl=0.030,
        flip_crit=0.012,
        kld_crit=0.015,
        delta_h_hi=-0.02,
        t_eff=0.99,
        wiki2_mean_kl=0.014,
        wiki2_med_kl=0.005,
        wiki2_ppl=6.10,
        needle_kld=0.010,
        needle_flip=0.01,
        needle_nll_delta=0.02,
        max_attn_drift=0.015,
        kv_q6_6_kl=0.006,
        kv_q4_6_kl=0.007,
        kv_q4_4_kl=0.012,
        rho_kv_6_6=1.05,
        rho_kv_4_4=1.10,
    )
    base.update(overrides)
    return DiagReport(**base)


def test_verify_scorers_kv_ratio_and_mad_spike_detector() -> None:
    torch.manual_seed(30)
    z_p = torch.randn((128, 64)) * 2.5
    z_q = z_p + 0.15 * torch.randn_like(z_p)
    scores = score_logit_axis(z_p, z_q)
    assert scores["kld_median"] > 0.0
    assert scores["kld_p99"] >= scores["kld_p95"] >= scores["kld_median"]
    assert scores["cvar90_kl"] >= scores["kld_median"]

    assert abs(kv_amplification_ratio(0.012, 0.006, 0.004) - 1.5) < 1e-9
    spikes = detect_layer_spikes([0.02, 0.04, 0.06, 0.08, 0.25, 0.27, 0.29])
    assert 4 in spikes


def test_self_heal_exact_bpw_swap_and_rollback_gate(tmp_path: Path) -> None:
    clean = _sample_report(3.5)
    assert evaluate_red_flags(clean, stock_wiki2_med=0.005) == []

    broken = _sample_report(3.5, rho_kv_6_6=1.60, needle_flip=0.18, layer_rfn_spikes=(46,))
    flags = evaluate_red_flags(broken)
    assert "kv_cache_fragility" in flags
    assert "long_context_needle" in flags
    assert any(f.startswith("layer_rfn_spikes") for f in flags)

    def _c(v: float) -> dict[float, float]:
        return {b: v * (1.96 ** (-2.0 * (b - 3.5))) for b in (2.5, 3.0, 3.5, 4.0, 5.0)}

    groups = [
        TensorGroupSens(
            name="L46.v_proj",
            numel=100,
            kl_by_bits=_c(0.05),
            allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0),
        ),
        TensorGroupSens(
            name="L18.mlp", numel=100, kl_by_bits=_c(0.002), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)
        ),
        TensorGroupSens(
            name="L20.mlp", numel=100, kl_by_bits=_c(0.003), allowed_bits=(2.5, 3.0, 3.5, 4.0, 5.0)
        ),
    ]
    cur = {"L46.v_proj": 3.5, "L18.mlp": 3.5, "L20.mlp": 3.5}
    swapped, bpw_delta = plan_exact_bpw_swap(["L46.v_proj"], groups, cur, delta_k=0.5)
    assert swapped["L46.v_proj"] == 4.0
    assert swapped["L18.mlp"] == 3.0
    assert abs(bpw_delta) < 1e-6

    repaired = _sample_report(3.5, rho_kv_6_6=1.08, needle_flip=0.02, kv_q6_6_kl=0.006)
    ok, _ = should_accept_repair(broken, repaired, "needle_flip", bpw_delta)
    assert ok is True

    regressed = _sample_report(3.5, needle_flip=0.02, wiki2_med_kl=0.0065)
    ok_bad, _ = should_accept_repair(broken, regressed, "needle_flip", bpw_delta)
    assert ok_bad is False

    ledger = tmp_path / "bench.jsonl"
    append_bench_ledger(
        ledger,
        BenchRecord("r1", "org/m", 3.5, 900.0, 300.0, 3.0, 0.04, 0.025, 0.625, True, 14000.0),
    )
    assert ledger.exists() and '"speedup": 3.0' in ledger.read_text(encoding="utf-8")


def test_pack_llama_cli_subcommands(tmp_path: Path) -> None:
    assert SUBCOMMANDS == (
        "doctor",
        "inspect",
        "calibrate",
        "yaqa",
        "quant",
        "ladder",
        "polish",
        "draft",
        "bench",
    )
    assert cli_main(["doctor"]) == 0

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 256,
                "intermediate_size": 512,
                "vocab_size": 1024,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["inspect", "-i", str(cfg_path)]) == 0

    parser = build_parser()
    q_default = parser.parse_args(["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "3.0"])
    assert q_default.stock_cal is False
    q_stock = parser.parse_args(
        ["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "3.0", "--stock-cal"]
    )
    assert q_stock.stock_cal is True

    lad_args = parser.parse_args(
        ["ladder", "-i", "m", "-w", "w", "-o", "o", "-b", "2.5,3.0", "--sc-recipe"]
    )
    assert lad_args.sc_recipe is True

    b_args = parser.parse_args(["bench", "--gate", "--model-dir", "o"])
    assert b_args.gate is True
