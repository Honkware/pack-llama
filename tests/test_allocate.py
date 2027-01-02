"""Tests for Tier 3 allocate.py (GA-EB, NatScale, 2D SwiGLU, Balas-Zemel HiGHS MILP, AF-QContext, floors, recipes)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from pack_llama.allocate import (
    TensorGroupSens,
    af_qcontext_alpha,
    antithetic_cv_estimate,
    apply_af_qcontext_adjoint,
    build_swiglu_2d_candidates,
    compute_structural_floors,
    decide_sc_auto,
    exl3_adjoint_kl_second_order,
    ga_eb_anchor,
    generate_recipe,
    james_stein_shrink,
    natscale_calibrate_weights,
    plan_rung,
    solve_joint_milp,
    solve_mckp_highs_pruned,
    write_recipe_yaml,
)
from pack_llama.core.specs import LayerGeometry
from pack_llama.core.traits import inspect_topology


def test_exl3_adjoint_law_matches_direct_hessian_trace() -> None:
    rng = np.random.default_rng(11)
    sv = rng.uniform(0.5, 2.0, size=(32,))
    g_out = rng.uniform(0.1, 3.0, size=(32,))
    kl = exl3_adjoint_kl_second_order(0.04, 0.85, 12.5, sv * sv, g_out)
    oracle = 0.5 * 0.04 * 0.85 * 12.5 * float(np.sum((sv**2) * g_out))
    assert abs(kl - oracle) < 1e-12


def test_antithetic_cv_slashes_odd_order_noise_variance() -> None:
    rng = np.random.default_rng(19)
    n = 64
    q_true = rng.normal(loc=0.05, scale=0.015, size=n)
    odd_cubic = rng.normal(loc=0.0, scale=0.03, size=n)
    kl_pos = q_true + odd_cubic + rng.normal(0.0, 0.001, size=n)
    kl_neg = q_true - odd_cubic + rng.normal(0.0, 0.001, size=n)

    raw_var = float(np.var(kl_pos, ddof=1) / n / (np.mean(kl_pos) ** 2))
    mean_kl, cv_var, asym = antithetic_cv_estimate(kl_pos, kl_neg, q_vals=q_true, mu_q=0.05)
    assert abs(mean_kl - 0.05) < 0.002
    assert cv_var < raw_var / 25.0
    assert asym > 0.1


def test_james_stein_prevents_winners_curse_on_flat_noisy_dense_model() -> None:
    rng = np.random.default_rng(31)
    n = 24
    true_sens = np.full(n, 1e-4)
    rel_var = np.full(n, 0.25)
    obs = true_sens * np.exp(rng.normal(0.0, 0.5, size=n))
    shrunk, snr = james_stein_shrink(obs, rel_var, np.ones(n))
    assert snr < 2.0
    raw_err = float(np.mean((np.log(obs) - np.log(true_sens)) ** 2))
    shrunk_err = float(np.mean((np.log(shrunk) - np.log(true_sens)) ** 2))
    assert shrunk_err < raw_err


def test_ga_eb_kills_front_heavy_prompt_kl_illusion() -> None:
    layers = np.arange(20)
    geom_prior = np.full(20, 1.0)
    sc_kl = np.full(20, 2.0)
    # Inject a 17x front-heavy prompt-KL illusion on layers 0-2.
    sc_kl[:3] = 34.0

    anchored = ga_eb_anchor(sc_kl, geom_prior, layers, interior_min_layer=5, huber_delta=0.85)
    # Interior layers stay anchored at 2.0.
    assert np.allclose(anchored[5:], 2.0, rtol=1e-9)
    # Front-heavy layers are Huber-clipped to 2.0 * exp(0.85) ~= 4.68, not 34.0.
    assert np.allclose(anchored[:3], 2.0 * math.exp(0.85), rtol=1e-6)


def test_natscale_jeffreys_calibration_and_exact_kl_bypass() -> None:
    g = np.array([0.01, 0.05, 0.2, 1.0, 5.0, 20.0], dtype=np.float64)
    cal, p_star = natscale_calibrate_weights(g, tau=1.0, is_exact_kl=False)
    assert p_star != 1.0
    # Verify achieved Jeffreys divergence to uniform matches tau=1.0.
    q = cal / np.sum(cal)
    u = 1.0 / len(q)
    j_div = float(np.sum((q - u) * (np.log(q) - np.log(u))))
    assert abs(j_div - 1.0) < 1e-4

    # Exact KL probe bypasses calibration.
    exact, p_exact = natscale_calibrate_weights(g, tau=1.0, is_exact_kl=True)
    assert p_exact == 1.0
    assert np.allclose(exact, g)


def test_af_qcontext_strict_zero_above_3bpw_and_smooth_below() -> None:
    assert af_qcontext_alpha(3.0) == 0.0
    assert af_qcontext_alpha(3.5) == 0.0
    assert af_qcontext_alpha(4.0) == 0.0
    assert 0.0 < af_qcontext_alpha(2.5) < af_qcontext_alpha(2.0) < af_qcontext_alpha(1.5)

    base = np.ones(16, dtype=np.float64)
    layers = np.arange(16)
    out_hi = apply_af_qcontext_adjoint(base, layers, num_layers=16, target_bpw=3.0)
    assert np.array_equal(out_hi, base)

    out_lo = apply_af_qcontext_adjoint(base, layers, num_layers=16, target_bpw=2.0)
    assert out_lo[0] > out_lo[-1]
    assert abs(float(np.mean(out_lo)) - 1.0) < 1e-9


def test_solve_mckp_highs_pruned_and_2d_swiglu_coupling() -> None:
    # 1. Exact 2D SwiGLU candidates enforce K_gate == K_up while K_down varies.
    bits = (2.0, 2.5, 3.0, 3.5, 4.0)
    gate_kl = {b: 0.02 * (4.0 ** (-(b - 2.0))) for b in bits}
    up_kl = {b: 0.03 * (4.0 ** (-(b - 2.0))) for b in bits}
    down_kl = {b: 0.40 * (4.0 ** (-(b - 2.0))) for b in bits}
    pairs, c2d, s2d = build_swiglu_2d_candidates(gate_kl, up_kl, down_kl, 1000, 1000, 1000, bits)
    assert len(pairs) == len(bits) * len(bits)

    # Solve 30 SwiGLU blocks (exceeds 2 * core_radius = 24 to exercise Balas-Zemel core reduction).
    rng = np.random.default_rng(7)
    costs = [c2d * rng.uniform(0.5, 2.0) for _ in range(30)]
    sizes = [s2d.copy() for _ in range(30)]
    budget = 30 * 3000 * 3.0
    chosen = solve_mckp_highs_pruned(costs, sizes, budget, core_radius=12)
    assert chosen.shape == (30,)
    used = sum(float(sizes[i][chosen[i]]) for i in range(30))
    assert used <= budget * (1.0 + 1e-6)
    # Down projection is 8x more sensitive than gate+up, so mean K_down must exceed mean K_gu.
    mean_k_gu = float(np.mean([pairs[int(idx)][0] for idx in chosen]))
    mean_k_down = float(np.mean([pairs[int(idx)][1] for idx in chosen]))
    assert mean_k_down > mean_k_gu


def test_structural_floors_glimmer_hybrid_nope_and_spiky_vit() -> None:
    topo = inspect_topology(
        {
            "architectures": ["GenericHybridVLM"],
            "model_type": "generic_vlm",
            "num_hidden_layers": 52,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "vocab_size": 32000,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(52)
            ],
            "vision_config": {"depth": 16},
            "index_n_heads": 4,
        }
    )
    geoms = [
        LayerGeometry("lm_head.weight", "lm_head", -1, 2048, 32000),
        LayerGeometry("model.layers.3.self_attn.q_proj.weight", "attn_q", 3, 2048, 2048),
        LayerGeometry("model.layers.0.linear_attn.out_proj.weight", "gdn_out", 0, 2048, 2048),
        LayerGeometry("model.layers.0.input_layernorm.weight", "norm", 0, 1, 2048, force_bf16=True),
        LayerGeometry("v.blk.0.attn.qkv.weight", "vit_qkv", 0, 1024, 3072),
        LayerGeometry("v.blk.3.mlp.fc1.weight", "vit_fc1", 3, 1024, 4096),
        LayerGeometry("v.blk.6.mlp.fc1.weight", "vit_fc1", 6, 1024, 4096),
        LayerGeometry("v.blk.14.mlp.fc2.weight", "vit_fc2", 14, 4096, 1024),
    ]
    floors = compute_structural_floors(topo, geoms, target_bpw=3.0)
    assert floors["lm_head.weight"] == 8.0
    assert floors["model.layers.3.self_attn.q_proj.weight"] == 4.0  # NoPE +1.0 over 3.0 bpw
    assert "model.layers.0.linear_attn.out_proj.weight" not in floors
    assert floors["model.layers.0.input_layernorm.weight"] == 16.0
    assert floors["v.blk.0.attn.qkv.weight"] == 8.0
    assert floors["v.blk.3.mlp.fc1.weight"] == 8.0
    assert floors["v.blk.6.mlp.fc1.weight"] == 6.0
    assert floors["v.blk.14.mlp.fc2.weight"] == 4.5


def test_highs_milp_minimax_auto_gate_and_recipe_yaml(tmp_path: Path) -> None:
    topo_moe = inspect_topology(
        {
            "architectures": ["GenericMoE"],
            "model_type": "generic_moe",
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "num_experts": 16,
        }
    )

    def _curve(base_kl: float) -> dict[float, float]:
        return {
            b: base_kl * (1.96 ** (-2.0 * (b - 3.0)))
            for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        }

    groups = [
        TensorGroupSens(
            name="attn_0",
            numel=100,
            kl_by_bits=_curve(0.05),
            long_kl_by_bits=_curve(0.08),
            row_rel_var=0.002,
        ),
        TensorGroupSens(
            name="attn_1",
            numel=100,
            kl_by_bits=_curve(0.04),
            long_kl_by_bits=_curve(0.07),
            row_rel_var=0.002,
        ),
        TensorGroupSens(
            name="exp_0",
            numel=2000,
            kl_by_bits=_curve(0.01),
            long_kl_by_bits=_curve(0.005),
            row_rel_var=0.002,
        ),
        TensorGroupSens(
            name="exp_1",
            numel=2000,
            kl_by_bits=_curve(0.01),
            long_kl_by_bits=_curve(0.005),
            row_rel_var=0.002,
        ),
        TensorGroupSens(
            name="lm_head",
            numel=200,
            kl_by_bits=_curve(0.02),
            allowed_bits=(4.0, 5.0, 6.0, 8.0),
            is_head=True,
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=3.0, default_head_bits=8, long_nonreg_eps=0.02)
    assert sol.bits_by_group["attn_0"] > sol.bits_by_group["exp_0"]
    assert sol.rel_gain > 0.25

    dec_moe, plan_moe = decide_sc_auto(groups, target_bpw=3.0, topo=topo_moe)
    assert dec_moe.mode == "sc"
    assert plan_moe.alloc_mode == "sc"
    assert plan_moe.polish_mode == "full"
    assert len(plan_moe.polish_mask) >= 1

    # Flat noisy dense model at 5.0 bpw must pick "flat" and disable polish.
    topo_dense = inspect_topology(
        {
            "architectures": ["GenericDense"],
            "model_type": "generic_dense",
            "num_hidden_layers": 8,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "vocab_size": 32000,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
        }
    )
    flat_groups = [
        TensorGroupSens(
            name=f"mlp_{i}",
            numel=1000,
            kl_by_bits=_curve(0.01 * (1.0 + 0.02 * i)),
            row_rel_var=0.15,
        )
        for i in range(6)
    ]
    dec_flat, plan_flat = decide_sc_auto(flat_groups, target_bpw=5.0, topo=topo_dense)
    assert dec_flat.mode == "flat"
    assert plan_flat.use_h_ref is True
    assert plan_flat.polish_mode == "off"

    # plan_rung + generate_recipe + write_recipe_yaml roundtrip with K_gate == K_up lockstep.
    rung = plan_rung(topo_moe, target_bpw=3.0)
    assert rung.head_bits == 8
    assert rung.codebook == "mul1"

    recipe = generate_recipe(
        {
            "model.layers.0.mlp.gate_proj": 2.5,
            "model.layers.0.mlp.up_proj": 3.5,
            "model.layers.0.mlp.down_proj": 4.0,
        },
        head_bits=8,
        target_bpw=3.0,
    )
    assert recipe["overrides"]["model.layers.0.mlp.gate_proj"] == 3.5
    assert recipe["overrides"]["model.layers.0.mlp.up_proj"] == 3.5
    assert recipe["overrides"]["model.layers.0.mlp.down_proj"] == 4.0

    out_yaml = write_recipe_yaml(recipe, tmp_path / "recipe.yml")
    loaded = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert loaded["head_bits"] == 8
    assert loaded["codebook"] == "mul1"
    assert loaded["overrides"]["model.layers.0.mlp.gate_proj"] == 3.5


def test_milp_pinned_qsa_and_asymmetric_moe_gate_up_coupling() -> None:
    def _rd(scale: float) -> dict[float, float]:
        return {
            b: scale * (4.0 ** (-(b - 2.0))) for b in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
        }

    groups = [
        TensorGroupSens(
            name="l0.index_qk_proj",
            numel=100,
            kl_by_bits=_rd(0.001),
            allowed_bits=(2.0, 4.0, 8.0),
            pinned_bits=8.0,
        ),
        TensorGroupSens(
            name="l0.experts.gate_proj",
            numel=1000,
            kl_by_bits=_rd(0.02),
            coupled_group="l0_gu",
        ),
        TensorGroupSens(
            name="l0.experts.up_proj",
            numel=1000,
            kl_by_bits=_rd(0.05),
            coupled_group="l0_gu",
        ),
        TensorGroupSens(
            name="l0.experts.down_proj",
            numel=1000,
            kl_by_bits=_rd(0.30),
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=2.5, default_head_bits=8)
    assert sol.bits_by_group["l0.index_qk_proj"] == 8.0
    assert sol.bits_by_group["l0.experts.gate_proj"] == sol.bits_by_group["l0.experts.up_proj"]
    assert sol.bits_by_group["l0.experts.down_proj"] > sol.bits_by_group["l0.experts.gate_proj"]


def test_adjoint_milp_recipe_end_to_end(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    from pack_llama.allocate import build_adjoint_milp_recipe

    torch.manual_seed(7)

    class _TinyBlock(nn.Module):
        def __init__(self, d: int, scale: float) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)
            with torch.no_grad():
                self.gate_proj.weight.mul_(scale)
                self.up_proj.weight.mul_(scale)
                self.down_proj.weight.mul_(scale)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 128)
            self.layers = nn.ModuleList([_TinyBlock(128, 1.5), _TinyBlock(128, 0.2)])
            self.lm_head = nn.Linear(128, 64, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(h)

    model = _TinyLM()
    batches = [torch.randint(0, 64, (2, 16), dtype=torch.long) for _ in range(2)]
    out_yaml = tmp_path / "adjoint_rcp.yaml"
    recipe, sol = build_adjoint_milp_recipe(
        model, batches, target_bpw=3.0, head_bits=8, out_path=out_yaml
    )

    assert out_yaml.is_file()
    assert sol.rel_gain >= 0.0
    ov = recipe["overrides"]
    assert "layers.0.gate_proj" in ov and "layers.0.up_proj" in ov
    assert ov["layers.0.gate_proj"] == ov["layers.0.up_proj"]
    assert ov["layers.1.gate_proj"] == ov["layers.1.up_proj"]
    # Whole bitrates must be serialized as Python int (not float 4.0) for exllamav3 pybind11
    for v in ov.values():
        if abs(float(v) - round(float(v))) < 1e-6:
            assert isinstance(v, int)
    assert recipe["head_bits"] == 8


def test_build_moe_hybrid_recipe_budget_and_schema(tmp_path) -> None:
    from pack_llama.allocate import build_moe_hybrid_recipe

    # Synthetic 12-layer hybrid Conv/Attn + 8-expert MoE
    numels: dict[str, int] = {}
    for i in range(12):
        if i % 3 == 0:
            for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                numels[f"model.layers.{i}.self_attn.{p}"] = 100
        else:
            numels[f"model.layers.{i}.conv.in_proj"] = 100
            numels[f"model.layers.{i}.conv.out_proj"] = 100
        if i < 2:
            for p in ("w1", "w2", "w3"):
                numels[f"model.layers.{i}.feed_forward.{p}"] = 300
        else:
            for e in range(8):
                for p in ("w1", "w2", "w3"):
                    numels[f"model.layers.{i}.feed_forward.experts.{e}.{p}"] = 200

    out_yaml = tmp_path / "moe_hybrid.yaml"
    recipe, eff_bpw, info = build_moe_hybrid_recipe(
        numels, target_bpw=2.5, head_bits=8, out_path=out_yaml
    )

    assert out_yaml.is_file()
    assert eff_bpw <= 2.5 + 1e-6
    assert recipe["target_bpw"] == 2.5
    tensors = recipe["tensors"]
    assert recipe["head_bits"] == 8 and isinstance(recipe["head_bits"], int)
    assert tensors["model.layers.0.self_attn.q_proj"] == 5
    assert tensors["model.layers.1.conv.in_proj"] == 4
    assert tensors["model.layers.0.feed_forward.w1"] == 4
    # Center MoE layers trimmed to 2.0 while early/late MoE layers stay at 2.5
    assert info["trimmed_expert_layers"]
    assert tensors["model.layers.2.feed_forward.experts.0.w1"] == 2.5
    assert tensors["model.layers.11.feed_forward.experts.0.w1"] == 2.5


def test_stratified_fisher_lwqis_two_level_milp_and_head_gate(tmp_path) -> None:
    import torch
    import torch.nn as nn
    from safetensors.torch import load_file

    from pack_llama.allocate import (
        build_two_level_tensor_milp_recipe,
        disaggregate_block_kl_to_tensors,
        gate_lm_head_bits,
        measure_adjoint_sensitivities,
    )
    from pack_llama.ldlq.hessian import unpack_upper_tri

    torch.manual_seed(11)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 128)
            self.q = nn.Linear(128, 128, bias=False)
            self.lm_head = nn.Linear(128, 32, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = torch.tanh(self.q(self.emb(ids)))
            return self.lm_head(h)

    model = _TinyLM()
    batches = [torch.randint(0, 32, (2, 16), dtype=torch.long) for _ in range(3)]
    hout_dir = tmp_path / "hout"
    groups = measure_adjoint_sensitivities(
        model,
        batches,
        hout_dir=hout_dir,
        export_full_hout=True,
        fisher_mode="model_stratified",
        apply_lw_qis=True,
        final_logit_softcapping=20.0,
    )
    # Softcap auto-extraction from model.config matches explicit final_logit_softcapping.
    import types

    model.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
    groups_auto = measure_adjoint_sensitivities(
        model,
        batches,
        fisher_mode="model_stratified",
        apply_lw_qis=True,
    )
    assert len(groups_auto) == 1 and groups_auto[0].name == "q"
    assert abs(groups_auto[0].kl_by_bits[2.5] - groups[0].kl_by_bits[2.5]) < 1e-6

    assert len(groups) == 1 and groups[0].name == "q"
    st = load_file(str(hout_dir / "q.safetensors"))
    assert "hout_diag" in st and "hout" in st
    h_mat = unpack_upper_tri(st["hout"], 128)
    eigvals = torch.linalg.eigvalsh(h_mat.double())
    assert float(eigvals.min().item()) > 0.0  # Strictly PSD via LW-QIS

    # Disaggregation preserves block KL sum and honors exact_tensor_kl overrides.
    from pack_llama.allocate import _block_group_key

    assert (
        _block_group_key("model.language_model.layers.0.self_attn.q_proj")
        == "model.language_model.layers.0.self_attn"
    )
    assert (
        _block_group_key("model.language_model.layers.2.feed_forward.experts.3.w1")
        == "model.language_model.layers.2.feed_forward.experts"
    )
    assert _block_group_key("model.layers.0.self_attn.q_proj") == "model.layers.0.self_attn"
    numels = {
        "model.layers.0.self_attn.q_proj": 128 * 128,
        "model.layers.0.self_attn.o_proj": 128 * 128,
        "model.layers.0.mlp.gate_proj": 128 * 256,
        "model.layers.0.mlp.up_proj": 128 * 256,
        "model.layers.0.mlp.down_proj": 256 * 128,
    }
    block_kl = {"model.layers.0.self_attn": 0.10, "model.layers.0.mlp": 0.20}
    long_block_kl = {"model.layers.0.self_attn": 0.40, "model.layers.0.mlp": 0.10}
    fisher_sens = {
        "model.layers.0.self_attn.q_proj": 1.0,
        "model.layers.0.self_attn.o_proj": 3.0,
        "model.layers.0.mlp.gate_proj": 1.0,
        "model.layers.0.mlp.up_proj": 1.0,
        "model.layers.0.mlp.down_proj": 2.0,
    }
    tkl_lin = disaggregate_block_kl_to_tensors(block_kl, numels, fisher_sens, damp_power=1.0)
    assert abs(tkl_lin["model.layers.0.self_attn.q_proj"] - 0.025) < 1e-6
    assert abs(tkl_lin["model.layers.0.self_attn.o_proj"] - 0.075) < 1e-6
    tkl = disaggregate_block_kl_to_tensors(block_kl, numels, fisher_sens)
    exp_q = 0.10 * (1.0 / (1.0 + 3.0**0.5))
    assert abs(tkl["model.layers.0.self_attn.q_proj"] - exp_q) < 1e-6
    assert abs(tkl["model.layers.0.self_attn.o_proj"] - (0.10 - exp_q)) < 1e-6

    rcp_path = tmp_path / "two_level.yaml"
    recipe, sol, _ = build_two_level_tensor_milp_recipe(
        block_kl,
        numels,
        fisher_sens,
        target_bpw=3.0,
        head_bits=6,
        long_block_kl=long_block_kl,
        out_path=rcp_path,
    )
    assert rcp_path.is_file()
    assert (
        recipe["tensors"]["model.layers.0.mlp.gate_proj"]
        == recipe["tensors"]["model.layers.0.mlp.up_proj"]
    )
    assert (
        sol.bits_by_group["model.layers.0.self_attn.o_proj"]
        >= sol.bits_by_group["model.layers.0.self_attn.q_proj"]
    )

    # lm_head gate: return 6 when decoder gain exceeds head KL cost with margin, else 8
    assert gate_lm_head_bits(0.00010, 0.00005, 1000, marginal_kl_per_bit=1e-6) == 6
    assert gate_lm_head_bits(0.01000, 0.00005, 1000, marginal_kl_per_bit=1e-6) == 8


def test_streamed_adjoint_matches_resident_and_keeps_single_layer_resident(tmp_path: Path) -> None:
    import types

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file

    from pack_llama.allocate import (
        measure_adjoint_sensitivities,
        measure_adjoint_sensitivities_streamed,
    )

    class _Rotary(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.rotary_emb = _Rotary(d)
            self.q_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
            # Exercise non-persistent buffer on device to verify _init_empty_parameters preserves it.
            buf_scale = 1.0 + 0.01 * self.rotary_emb.inv_freq.mean()
            h = hidden_states + buf_scale * self.o_proj(torch.tanh(self.q_proj(hidden_states)))
            return (h + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h)),)

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
            self.embed_tokens = nn.Embedding(48, 128)
            self.layers = nn.ModuleList([_Block(128), _Block(128), _Block(128)])
            self.norm = nn.LayerNorm(128)
            self.lm_head = nn.Linear(128, 48, bias=False)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(hidden_states=h)[0]
            return self.lm_head(self.norm(h))

    torch.manual_seed(17)
    ref_model = _LM()
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    save_file(
        {k: v.detach().cpu() for k, v in ref_model.state_dict().items()},
        str(ref_dir / "model.safetensors"),
    )

    # (a) Equal-length batches (exercises micro-batch packing for model_stratified).
    eq_batches = [
        torch.randint(0, 48, (1, 12), dtype=torch.long),
        torch.randint(0, 48, (1, 12), dtype=torch.long),
    ]
    hout_res = tmp_path / "hout_res"
    hout_str = tmp_path / "hout_str"
    tracker: dict[str, int] = {}

    torch.manual_seed(123)
    g_res = measure_adjoint_sensitivities(
        ref_model, eq_batches, hout_dir=hout_res, export_full_hout=True
    )
    # Match exact RNG consumption order: packed batch draws one multinomial call across both rows.
    torch.manual_seed(123)
    g_str = measure_adjoint_sensitivities_streamed(
        ref_dir,
        eq_batches,
        hout_dir=hout_str,
        export_full_hout=True,
        device="cpu",
        model_factory=lambda _d: _LM(),
        _resident_tracker=tracker,
    )
    assert tracker["max_resident"] == 1
    assert tracker["current_resident"] == 0
    assert {g.name for g in g_res} == {g.name for g in g_str}
    assert sorted(p.name for p in hout_res.glob("*.safetensors")) == sorted(
        p.name for p in hout_str.glob("*.safetensors")
    )

    # Compare exact single-batch equivalence (identical RNG draw) for tight tolerance check.
    single_batch = [torch.randint(0, 48, (2, 12), dtype=torch.long)]
    hout_res_1 = tmp_path / "hout_res_1"
    hout_str_1 = tmp_path / "hout_str_1"
    torch.manual_seed(321)
    g_res_1 = measure_adjoint_sensitivities(
        ref_model, single_batch, hout_dir=hout_res_1, export_full_hout=True
    )
    torch.manual_seed(321)
    g_str_1 = measure_adjoint_sensitivities_streamed(
        ref_dir,
        single_batch,
        hout_dir=hout_str_1,
        export_full_hout=True,
        device="cpu",
        model_factory=lambda _d: _LM(),
    )
    res_map = {g.name: g for g in g_res_1}
    str_map = {g.name: g for g in g_str_1}
    for name in res_map:
        st_r = load_file(str(hout_res_1 / f"{name}.safetensors"))
        st_s = load_file(str(hout_str_1 / f"{name}.safetensors"))
        assert torch.allclose(st_r["hout_diag"], st_s["hout_diag"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(st_r["hout"], st_s["hout"], rtol=1e-4, atol=1e-5)
        assert abs(res_map[name].kl_by_bits[2.5] - str_map[name].kl_by_bits[2.5]) <= (
            1e-4 * abs(res_map[name].kl_by_bits[2.5]) + 1e-5
        )

    # (b) Variable-length SC-style batches stay unpadded and match resident exactly.
    var_batches = [
        torch.randint(0, 48, (1, 7), dtype=torch.long),
        torch.randint(0, 48, (1, 13), dtype=torch.long),
    ]
    hout_res_v = tmp_path / "hout_res_v"
    hout_str_v = tmp_path / "hout_str_v"
    torch.manual_seed(777)
    measure_adjoint_sensitivities(
        ref_model, var_batches, hout_dir=hout_res_v, export_full_hout=False
    )
    torch.manual_seed(777)
    measure_adjoint_sensitivities_streamed(
        ref_dir,
        var_batches,
        hout_dir=hout_str_v,
        export_full_hout=False,
        device="cpu",
        model_factory=lambda _d: _LM(),
    )
    for p in hout_res_v.glob("*.safetensors"):
        sr = load_file(str(p))
        ss = load_file(str(hout_str_v / p.name))
        assert torch.allclose(sr["hout_diag"], ss["hout_diag"], rtol=1e-4, atol=1e-5)

    # (c) Tied lm_head fallback when lm_head.weight is omitted from safetensors.
    tied_dir = tmp_path / "tied_ref"
    tied_dir.mkdir()
    tied_sd = {
        k: v.detach().cpu() for k, v in ref_model.state_dict().items() if k != "lm_head.weight"
    }
    save_file(tied_sd, str(tied_dir / "model.safetensors"))
    tied_tracker: dict[str, int] = {}
    g_tied = measure_adjoint_sensitivities_streamed(
        tied_dir,
        single_batch,
        device="cpu",
        model_factory=lambda _d: _LM(),
        _resident_tracker=tied_tracker,
    )
    assert len(g_tied) == len(g_res_1)
    assert tied_tracker["max_resident"] == 1


def test_streamed_block_kl_matches_resident_multi_wave(tmp_path: Path, monkeypatch) -> None:
    import types

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file

    from pack_llama import polish as polish_mod
    from pack_llama.allocate import measure_exact_block_kl_recipe

    class _Attn(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.o_proj(torch.tanh(self.q_proj(x)))

    class _MLP(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Block(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = _Attn(d)
            self.mlp = _MLP(d)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
            h = x + self.self_attn(x)
            return (h + self.mlp(h),)

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(output_multiplier=1.0, final_logit_softcapping=20.0)
            self.embed_tokens = nn.Embedding(48, 128)
            self.layers = nn.ModuleList([_Block(128), _Block(128), _Block(128)])
            self.norm = nn.LayerNorm(128)
            self.lm_head = nn.Linear(128, 48, bias=False)

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(h)[0]
            return self.lm_head(self.norm(h))

    torch.manual_seed(29)
    ref_model = _LM()
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    save_file(
        {k: v.detach().cpu() for k, v in ref_model.state_dict().items()},
        str(ref_dir / "model.safetensors"),
    )

    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    probe_tensors: dict[str, torch.Tensor] = {}
    for name, mod in ref_model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            # Store deterministic synthetic EXL3 metadata plus a scaled identity marker in suh.
            probe_tensors[f"{name}.trellis"] = torch.zeros((8, 8, 40), dtype=torch.int16)
            probe_tensors[f"{name}.suh"] = torch.full((128,), 0.85, dtype=torch.float16)
            probe_tensors[f"{name}.svh"] = torch.full((128,), 1.0, dtype=torch.float16)
            probe_tensors[f"{name}.mul1"] = torch.tensor([1], dtype=torch.int32)
    save_file(probe_tensors, str(probe_dir / "model.safetensors"))

    def _fake_recon(trellis, suh, *, k_bits, mcg=False, mul1=True, slice_cols=2048):
        scale = suh.float().mean().item()
        eye = torch.eye(trellis.shape[0] * 16, device=trellis.device, dtype=torch.float16)
        return eye * scale

    monkeypatch.setattr(polish_mod, "_reconstruct_exl3_unit_weight", _fake_recon)

    eval_batches = [
        torch.randint(0, 48, (1, 10), dtype=torch.long),
        torch.randint(0, 48, (1, 10), dtype=torch.long),
    ]
    rcp_res, _sol_res, bkl_res = measure_exact_block_kl_recipe(
        ref_dir,
        probe_dir,
        eval_batches,
        target_bpw=3.5,
        head_bits=6,
        device="cpu",
        streaming=False,
        model_factory=lambda _d: _LM(),
    )
    # max_wave_gb=1e-6 forces wave_size=1 (multi-wave fan-out across all 6 blocks).
    rcp_str, _sol_str, bkl_str = measure_exact_block_kl_recipe(
        ref_dir,
        probe_dir,
        eval_batches,
        target_bpw=3.5,
        head_bits=6,
        device="cpu",
        streaming=True,
        max_wave_gb=1e-6,
        model_factory=lambda _d: _LM(),
    )
    assert set(bkl_res.keys()) == set(bkl_str.keys())
    assert len(bkl_res) == 6
    for bkey in bkl_res:
        assert abs(bkl_res[bkey] - bkl_str[bkey]) <= 1e-4 * abs(bkl_res[bkey]) + 1e-6
    assert rcp_res["overrides"] == rcp_str["overrides"]


def test_default_allowed_bits_high_bpw_and_7_rd_entry() -> None:
    from pack_llama.allocate import _EMPIRICAL_EXL3_RD, default_allowed_bits

    assert 7.0 in _EMPIRICAL_EXL3_RD
    assert _EMPIRICAL_EXL3_RD[6.0] > _EMPIRICAL_EXL3_RD[7.0] > _EMPIRICAL_EXL3_RD[8.0]
    b295 = default_allowed_bits(2.95)
    assert 2.0 in b295 and 5.0 in b295
    b425 = default_allowed_bits(4.25)
    assert 3.5 in b425 and 6.0 in b425
    b50 = default_allowed_bits(5.0)
    assert 4.0 in b50 and 7.0 in b50
    b60 = default_allowed_bits(6.0)
    assert 5.0 in b60 and 7.0 in b60 and 8.0 in b60


def test_two_level_milp_hybrid_full_attn_floor() -> None:
    from pack_llama.allocate import build_two_level_tensor_milp_recipe
    from pack_llama.core.specs import ModelTopology

    topo = ModelTopology(
        arch="GenericHybrid",
        num_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        nope_layers=(3,),
        sliding_layers=(0, 1, 2),
    )
    tensor_numels = {}
    block_kl = {}
    fisher = {}
    for lidx in range(4):
        attn_kl = 0.0001 if lidx == 3 else 0.0020
        block_kl[f"model.layers.{lidx}.self_attn"] = attn_kl
        block_kl[f"model.layers.{lidx}.mlp"] = 0.0015
        for proj, n in (
            ("self_attn.q_proj", 256 * 256),
            ("self_attn.k_proj", 128 * 256),
            ("self_attn.v_proj", 128 * 256),
            ("self_attn.o_proj", 256 * 256),
            ("self_attn.gate_proj", 256 * 256),
            ("mlp.gate_proj", 512 * 256),
            ("mlp.up_proj", 512 * 256),
            ("mlp.down_proj", 256 * 512),
        ):
            name = f"model.layers.{lidx}.{proj}"
            tensor_numels[name] = n
            fisher[name] = 1.0 if lidx != 3 else 0.2

    _rcp, sol, _ = build_two_level_tensor_milp_recipe(
        block_kl,
        tensor_numels,
        fisher,
        target_bpw=4.25,
        head_bits=8,
        topo=topo,
    )
    # Global NoPE layer 3 must keep k/v >= target+1.0 (5.25 -> >=6.0) and q/o/gate >= target (4.25 -> >=5.0).
    assert sol.bits_by_group["model.layers.3.self_attn.k_proj"] >= 5.25
    assert sol.bits_by_group["model.layers.3.self_attn.v_proj"] >= 5.25
    assert sol.bits_by_group["model.layers.3.self_attn.q_proj"] >= 4.25
    assert sol.bits_by_group["model.layers.3.self_attn.o_proj"] >= 4.25
    assert sol.bits_by_group["model.layers.3.self_attn.gate_proj"] >= 4.25
    # MLP gate/up remain locked together.
    assert (
        sol.bits_by_group["model.layers.3.mlp.gate_proj"]
        == sol.bits_by_group["model.layers.3.mlp.up_proj"]
    )
    assert abs(sol.total_bits - 4.25) <= 0.15


def test_collect_shaped_targets_dense_unties_qkv_and_moe_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from pack_llama.allocate.shaped_ldlq import _collect_shaped_targets

    class _FakeLinear:
        def __init__(self, key: str) -> None:
            self.key = key
            self.qmap = f"qmap.{key}"
            self.qbits_key = "bits"
            self.modules: list[object] = []

    class _FakeAttention:
        def __init__(self, key: str) -> None:
            self.key = key
            self.q_proj = _FakeLinear(f"{key}.q_proj")
            self.k_proj = _FakeLinear(f"{key}.k_proj")
            self.v_proj = _FakeLinear(f"{key}.v_proj")
            self.o_proj = _FakeLinear(f"{key}.o_proj")
            self.modules = [self.q_proj, self.k_proj, self.v_proj, self.o_proj]

    class _FakeGatedMLP:
        def __init__(self, key: str) -> None:
            self.key = key
            self.gates = [_FakeLinear(f"{key}.gate_proj")]
            self.ups = [_FakeLinear(f"{key}.up_proj")]
            self.down = _FakeLinear(f"{key}.down_proj")
            self.modules = [*self.gates, *self.ups, self.down]

    class _FakeBlockSparseMLP:
        def __init__(self, key: str) -> None:
            self.key = key
            self.gates = [_FakeLinear(f"{key}.experts.0.gate_proj")]
            self.ups = [_FakeLinear(f"{key}.experts.0.up_proj")]
            self.downs = [_FakeLinear(f"{key}.experts.0.down_proj")]
            self.modules = [*self.gates, *self.ups, *self.downs]

    fake_mods = types.ModuleType("exllamav3.modules")
    fake_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    fake_mods.Attention = _FakeAttention  # type: ignore[attr-defined]
    fake_mods.SlidingAttention = ()  # type: ignore[attr-defined]
    fake_mods.GatedDeltaNet = ()  # type: ignore[attr-defined]
    fake_mods.GatedMLP = _FakeGatedMLP  # type: ignore[attr-defined]
    fake_mods.BlockSparseMLP = _FakeBlockSparseMLP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)

    dense_layer = types.SimpleNamespace(
        key="model.layers.0",
        modules=[
            _FakeAttention("model.layers.0.self_attn"),
            _FakeGatedMLP("model.layers.0.mlp"),
        ],
    )
    dense_names = [name for name, _, _ in _collect_shaped_targets(dense_layer)]
    assert "model.layers.0.self_attn.qkv" not in dense_names
    assert "model.layers.0.self_attn.q_proj" in dense_names
    assert "model.layers.0.self_attn.k_proj" in dense_names
    assert "model.layers.0.self_attn.v_proj" in dense_names
    assert "model.layers.0.mlp.gate_up" in dense_names

    moe_layer = types.SimpleNamespace(
        key="model.layers.0",
        modules=[
            _FakeAttention("model.layers.0.self_attn"),
            _FakeBlockSparseMLP("model.layers.0.mlp"),
        ],
    )
    moe_names = [name for name, _, _ in _collect_shaped_targets(moe_layer)]
    assert "model.layers.0.self_attn.qkv" in moe_names
    assert "model.layers.0.mlp.experts.w1" in moe_names
    assert "model.layers.0.mlp.experts.w2" in moe_names


def test_measure_shaped_noise_hc_flush_anchor_rfn_and_ctrl_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    import torch

    from pack_llama.allocate.shaped_ldlq import measure_shaped_noise_sensitivities

    torch.manual_seed(0)
    calls: dict[str, int] = {"hc_flush": 0, "quant_preserve_dict": 0, "stale_triggered": 0}
    w0 = torch.randn((16, 16), dtype=torch.float32) * 0.1
    # Heavy outlier column that previously inflated anchor_rfn via crest/2.8.
    w0[:, 0] *= 20.0
    w_head = torch.randn((16, 12), dtype=torch.float32) * 0.1

    class _FakeLinear:
        def __init__(self, key: str, weight: torch.Tensor) -> None:
            self.key = key
            self.qmap = f"qmap.{key}"
            self.qbits_key = "bits"
            self.inner = types.SimpleNamespace(weight=weight.clone(), bias=None)
            self.modules: list[object] = []
            self.caps: dict[str, object] = {}
            self.post_scale = 1.0
            self.pre_scale = 1.0
            self.softcap = 0.0
            self._loaded = False

        def load(self, dev: object) -> None:
            self._loaded = True

        def unload(self) -> None:
            self._loaded = False

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            if "quant_preserve" in params and isinstance(params["quant_preserve"], dict):
                calls["quant_preserve_dict"] += 1
            if "capture" in params:
                cap = params["capture"]
                assert isinstance(cap, dict)
                cap[self.qmap] = {"dummy": True}
            y = x.float() @ self.inner.weight.float()
            params["hc_pending"] = y
            return y

    class _FakeStep1:
        def __init__(self) -> None:
            self.key = "model.layers.1.mlp.down_proj"
            self.qmap = None
            self.modules: list[object] = []
            self.caps: dict[str, object] = {}
            self.load_count = 0

        def load(self, dev: object) -> None:
            self.load_count += 1

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            # Force a single resident-cache violation when load_count > 1 on CUDA-like paths.
            if self.load_count == 2 and calls["stale_triggered"] == 0:
                calls["stale_triggered"] = 1
                return x * 2.0
            return x

    def _fake_hc_flush(params: dict[str, object]) -> None:
        calls["hc_flush"] += 1
        params.pop("hc_pending", None)

    l0 = _FakeLinear("model.layers.0.mlp.down_proj", w0)
    l1 = _FakeStep1()
    head = _FakeLinear("lm_head", w_head)

    class _FakeModel:
        def __init__(self) -> None:
            self.fwd_modules = [(l0, 0), (l1, 1), (head, 2)]
            self.logit_layer_idx = 2

        @classmethod
        def from_config(cls, cfg: object) -> _FakeModel:
            return cls()

    class _FakeConfig:
        stc = None

        @classmethod
        def from_directory(cls, path: str) -> _FakeConfig:
            return cls()

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]

    fake_mods = types.ModuleType("exllamav3.modules")
    fake_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    fake_mods.Attention = ()  # type: ignore[attr-defined]
    fake_mods.SlidingAttention = ()  # type: ignore[attr-defined]
    fake_mods.GatedDeltaNet = ()  # type: ignore[attr-defined]
    fake_mods.GatedMLP = ()  # type: ignore[attr-defined]
    fake_mods.BlockSparseMLP = ()  # type: ignore[attr-defined]

    fake_hc = types.ModuleType("exllamav3.modules.hyperconnections")
    fake_hc.hc_flush = _fake_hc_flush  # type: ignore[attr-defined]

    fake_q = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    fake_q.finalize_capture_H = lambda h_data, qargs, _f: (True, None, None, None, None)  # type: ignore[attr-defined]
    fake_q.get_hadamard_dt = lambda k, dev, dt, sc: torch.eye(k, device=dev, dtype=dt)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.hyperconnections", fake_hc)
    monkeypatch.setitem(
        sys.modules, "exllamav3.modules.quant", types.ModuleType("exllamav3.modules.quant")
    )
    monkeypatch.setitem(
        sys.modules,
        "exllamav3.modules.quant.exl3_lib",
        types.ModuleType("exllamav3.modules.quant.exl3_lib"),
    )
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", fake_q)

    # Pass float hidden states as eval batches (simulating post-embed rows).
    eval_rows = [torch.randn((1, 4, 16), dtype=torch.float32)]
    out_json = tmp_path / "shaped_sens.json"
    payload = measure_shaped_noise_sensitivities(
        tmp_path,
        eval_rows,
        out_path=out_json,
        devices="0",
    )
    assert payload["rfn_hi"] == 0.29
    assert payload["rfn_lo"] == pytest.approx(0.145)
    assert payload["results"][0]["anchor_rfn"] == 0.15
    assert calls["hc_flush"] > 0
    assert calls["quant_preserve_dict"] > 0


def test_measure_hout_diag_exl3_native_routing_gate_and_rms_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    import torch

    from pack_llama.allocate.sensitivity import measure_hout_diag_exl3_native

    torch.manual_seed(7)
    d = 16
    interm = 16
    vocab = 32
    seen_router: list[str] = []

    class _Lin:
        def __init__(self, key: str, in_f: int, out_f: int, qmap: str | None = "q") -> None:
            self.key = key
            self.in_features = in_f
            self.out_features = out_f
            self.qmap = qmap
            self.inner = types.SimpleNamespace(
                weight=torch.randn((in_f, out_f), dtype=torch.float32) * 0.25
            )
            self.modules: list[object] = []

    class _TrackedRouter(_Lin):
        def __init__(self, key: str, in_f: int, out_f: int) -> None:
            super().__init__(key, in_f, out_f, qmap=None)

        @property
        def weight(self) -> torch.Tensor:
            seen_router.append(self.key)
            return self.inner.weight

    class _Embed:
        vocab_size = vocab

        def __init__(self) -> None:
            self.key = "model.embed_tokens"
            self.caps: dict[str, object] = {}
            self.modules: list[object] = []
            self.emb = torch.randn((vocab, d), dtype=torch.float32) * 0.1

        def load(self, dev: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return self.emb[x.long()]

    class _Head:
        vocab_size = vocab
        in_features = d
        out_features = vocab

        def __init__(self) -> None:
            self.key = "lm_head"
            self.caps: dict[str, object] = {}
            self.modules: list[object] = []
            self.inner = types.SimpleNamespace(
                weight=torch.randn((d, vocab), dtype=torch.float32) * 0.1
            )

        def load(self, dev: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x @ self.inner.weight

    class _MoeBlock:
        def __init__(self, idx: int) -> None:
            self.key = f"model.layers.{idx}"
            self.caps: dict[str, object] = {}
            # Deliberately expose routing_gate (not gate) to verify fallback lookup.
            rg = _TrackedRouter(f"{self.key}.mlp.routing_gate", d, 2)
            # Remove inner so weight property is read via _get_exl3_linear_weight.
            del rg.inner
            rg.w_raw = torch.randn((d, 2), dtype=torch.float32)
            gates = [_Lin(f"{self.key}.mlp.experts.{e}.gate_proj", d, interm) for e in range(2)]
            ups = [_Lin(f"{self.key}.mlp.experts.{e}.up_proj", d, interm) for e in range(2)]
            downs = [_Lin(f"{self.key}.mlp.experts.{e}.down_proj", interm, d) for e in range(2)]
            self.mlp = types.SimpleNamespace(
                num_experts=2,
                num_experts_per_tok=1,
                activation_fn="silu",
                routing_gate=types.SimpleNamespace(
                    key=rg.key,
                    in_features=d,
                    out_features=2,
                    inner=types.SimpleNamespace(
                        get_weight_tensor=lambda _rg=rg: seen_router.append(_rg.key) or _rg.w_raw
                    ),
                ),
                gates=gates,
                ups=ups,
                downs=downs,
            )
            self.modules = [*gates, *ups, *downs]

        def load(self, dev: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

    layers = [_MoeBlock(i) for i in range(6)]
    steps = [_Embed(), *layers, _Head()]

    class _FakeModel:
        fwd_modules = steps
        logit_layer_idx = len(steps) - 1

        @classmethod
        def from_config(cls, cfg: object) -> _FakeModel:
            return cls()

    class _FakeCfg:
        stc = None

        @classmethod
        def from_directory(cls, path: str) -> _FakeCfg:
            return cls()

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeCfg  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)

    hout_dir = tmp_path / "hout"
    groups = measure_hout_diag_exl3_native(
        tmp_path,
        [torch.randint(0, vocab, (1, 8), dtype=torch.long)],
        hout_dir=hout_dir,
        device="cpu",
    )
    assert len(groups) > 0
    assert any("routing_gate" in k for k in seen_router)
    from safetensors.torch import load_file

    rms_0 = float(
        load_file(str(hout_dir / "model.layers.0.mlp.experts.0.down_proj.safetensors"))["hout_diag"]
        .float()
        .square()
        .mean()
        .sqrt()
        .item()
    )
    rms_5 = float(
        load_file(str(hout_dir / "model.layers.5.mlp.experts.0.down_proj.safetensors"))["hout_diag"]
        .float()
        .square()
        .mean()
        .sqrt()
        .item()
    )
    # Without RMS normalization, 6 layers of +0.25 would grow by ~3.8x.
    assert 0.5 * rms_5 <= rms_0 <= 2.0 * rms_5


def test_shaped_sens_reuses_secondary_worker_model_handle_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import threading
    import types

    import torch

    from pack_llama.allocate.shaped_ldlq import measure_shaped_noise_sensitivities

    torch.manual_seed(0)
    lock = threading.Lock()
    stats: dict[str, object] = {
        "cfg_created": 0,
        "model_created": 0,
        "stc_closed": 0,
        "models": [],
    }
    fail_on_sec_wave = {"armed": False, "fired": False}

    class _FakeStc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.close_count = 0

        def close(self) -> None:
            with lock:
                self.close_count += 1
                stats["stc_closed"] = int(stats["stc_closed"]) + 1  # type: ignore[arg-type]

    class _FakeLinear:
        def __init__(self, key: str, w: torch.Tensor, *, with_bias: bool = False) -> None:
            self.key = key
            self.qmap = f"qmap.{key}"
            self.qbits_key = "bits"
            self.inner = types.SimpleNamespace(
                weight=w.clone(),
                bias=torch.zeros((w.shape[1],), dtype=torch.float32) if with_bias else None,
            )
            self.modules: list[object] = []
            self.caps: dict[str, object] = {}
            self.post_scale = 1.0
            self.pre_scale = 1.0
            self.softcap = 0.0
            self.load_count = 0
            self.unload_count = 0
            self.is_loaded = False

        def load(self, dev: object) -> None:
            self.load_count += 1
            self.is_loaded = True

        def unload(self) -> None:
            self.unload_count += 1
            self.is_loaded = False

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            if (
                fail_on_sec_wave["armed"]
                and not fail_on_sec_wave["fired"]
                and self.key == "model.layers.2.mlp.down_proj"
                and self.load_count >= 1
            ):
                # Trigger only on the secondary worker handle (model index 1).
                models_list: list[_FakeModel] = stats["models"]  # type: ignore[assignment]
                if len(models_list) >= 2 and self in [m for m, _ in models_list[1].fwd_modules]:
                    fail_on_sec_wave["fired"] = True
                    raise RuntimeError("injected wave error")
            if "capture" in params:
                cap = params["capture"]
                assert isinstance(cap, dict)
                cap[self.qmap] = {"dummy": True}
            return x.float() @ self.inner.weight.float()

    base_weights = [torch.randn((8, 8), dtype=torch.float32) * 0.1 for _ in range(4)]

    class _FakeModel:
        def __init__(self, mid: int) -> None:
            self.mid = mid
            layers = [
                _FakeLinear(f"model.layers.{i}.mlp.down_proj", base_weights[i]) for i in range(3)
            ]
            # Set bias so _head_fast_spec returns None and _eval_wave_kls runs full forward.
            head = _FakeLinear("lm_head", base_weights[3], with_bias=True)
            self.fwd_modules = [(m, i) for i, m in enumerate([*layers, head])]
            self.logit_layer_idx = 3

        @classmethod
        def from_config(cls, cfg: object) -> _FakeModel:
            with lock:
                mid = int(stats["model_created"])  # type: ignore[arg-type]
                stats["model_created"] = mid + 1
                m = cls(mid)
                stats["models"].append(m)  # type: ignore[attr-defined]
                return m

    class _FakeConfig:
        def __init__(self, idx: int) -> None:
            self.stc = _FakeStc(idx)

        @classmethod
        def from_directory(cls, path: str) -> _FakeConfig:
            with lock:
                idx = int(stats["cfg_created"])  # type: ignore[arg-type]
                stats["cfg_created"] = idx + 1
                return cls(idx)

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    fake_mods = types.ModuleType("exllamav3.modules")
    fake_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    fake_mods.Attention = ()  # type: ignore[attr-defined]
    fake_mods.SlidingAttention = ()  # type: ignore[attr-defined]
    fake_mods.GatedDeltaNet = ()  # type: ignore[attr-defined]
    fake_mods.GatedMLP = ()  # type: ignore[attr-defined]
    fake_mods.BlockSparseMLP = ()  # type: ignore[attr-defined]
    fake_q = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    fake_q.finalize_capture_H = lambda h_data, qargs, _f: (True, None, None, None, None)  # type: ignore[attr-defined]
    fake_q.get_hadamard_dt = lambda k, dev, dt, sc: torch.eye(k, device=dev, dtype=dt)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(
        sys.modules, "exllamav3.modules.quant", types.ModuleType("exllamav3.modules.quant")
    )
    monkeypatch.setitem(
        sys.modules,
        "exllamav3.modules.quant.exl3_lib",
        types.ModuleType("exllamav3.modules.quant.exl3_lib"),
    )
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", fake_q)

    # Simulate 2 CUDA devices with plenty of VRAM headroom on CPU.
    orig_to = torch.Tensor.to

    def _cpu_safe_to(self: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        new_args = list(args)
        if new_args and isinstance(new_args[0], torch.device) and new_args[0].type == "cuda":
            new_args[0] = torch.device("cpu")
        elif new_args and isinstance(new_args[0], str) and new_args[0].startswith("cuda"):
            new_args[0] = "cpu"
        dev_kw = kwargs.get("device")
        if isinstance(dev_kw, torch.device) and dev_kw.type == "cuda":
            kwargs["device"] = torch.device("cpu")
        elif isinstance(dev_kw, str) and dev_kw.startswith("cuda"):
            kwargs["device"] = "cpu"
        return orig_to(self, *new_args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (80 * 1024**3, 96 * 1024**3))
    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)

    eval_rows = [torch.randn((1, 4, 8), dtype=torch.float32)]
    payload = measure_shaped_noise_sensitivities(tmp_path, eval_rows, devices="0,1")
    assert len(payload["results"]) == 4
    # Exactly 1 primary + 1 secondary handle created across all 3 replay waves.
    assert stats["cfg_created"] == 2
    assert stats["model_created"] == 2
    models_done: list[_FakeModel] = stats["models"]  # type: ignore[assignment]
    sec_mod2, _ = models_done[1].fwd_modules[2]
    sec_head, _ = models_done[1].fwd_modules[3]
    # Secondary tail layers stayed resident and loaded only once across waves.
    assert sec_mod2.load_count == 1
    assert sec_head.load_count == 1
    # Both handles unloaded every resident layer and closed stc on exit.
    for m_obj in models_done:
        for mod_obj, _ in m_obj.fwd_modules:
            assert mod_obj.is_loaded is False
    assert int(stats["stc_closed"]) >= 2  # type: ignore[arg-type]

    # Verify cleanup still runs when a wave raises on the secondary worker.
    stats["cfg_created"] = 0
    stats["model_created"] = 0
    stats["stc_closed"] = 0
    stats["models"] = []
    fail_on_sec_wave["armed"] = True
    fail_on_sec_wave["fired"] = False
    with pytest.raises(RuntimeError, match="injected wave error"):
        measure_shaped_noise_sensitivities(tmp_path, eval_rows, devices="0,1")
    assert fail_on_sec_wave["fired"] is True
    for m_obj in stats["models"]:  # type: ignore[attr-defined]
        for mod_obj, _ in m_obj.fwd_modules:
            assert mod_obj.is_loaded is False
    assert int(stats["stc_closed"]) >= 2  # type: ignore[arg-type]


def test_solve_joint_milp_multiple_collapsible_coupled_groups_no_stale_cname() -> None:
    """Verify multiple collapsible coupled_groups each use their own common_b (no stale cname bug)."""
    # Group A allows only {2.0, 2.5}; Group B allows only {4.0, 5.0}.
    # With the stale cname bug, Group A tried to read Group B's rates (4.0, 5.0) and raised KeyError.
    groups = [
        TensorGroupSens(
            name="model.layers.0.mlp.gate_proj",
            numel=1024,
            kl_by_bits={2.0: 0.40, 2.5: 0.20},
            allowed_bits=(2.0, 2.5),
            coupled_group="l0.gate_up",
        ),
        TensorGroupSens(
            name="model.layers.0.mlp.up_proj",
            numel=1024,
            kl_by_bits={2.0: 0.40, 2.5: 0.20},
            allowed_bits=(2.0, 2.5),
            coupled_group="l0.gate_up",
        ),
        TensorGroupSens(
            name="model.layers.1.mlp.gate_proj",
            numel=1024,
            kl_by_bits={4.0: 0.08, 5.0: 0.02},
            allowed_bits=(4.0, 5.0),
            coupled_group="l1.gate_up",
        ),
        TensorGroupSens(
            name="model.layers.1.mlp.up_proj",
            numel=1024,
            kl_by_bits={4.0: 0.08, 5.0: 0.02},
            allowed_bits=(4.0, 5.0),
            coupled_group="l1.gate_up",
        ),
    ]
    sol = solve_joint_milp(groups, target_bpw=3.5, polish_budget=0.0)
    assert sol.bits_by_group["model.layers.0.mlp.gate_proj"] in (2.0, 2.5)
    assert (
        sol.bits_by_group["model.layers.0.mlp.gate_proj"]
        == sol.bits_by_group["model.layers.0.mlp.up_proj"]
    )
    assert sol.bits_by_group["model.layers.1.mlp.gate_proj"] in (4.0, 5.0)
    assert (
        sol.bits_by_group["model.layers.1.mlp.gate_proj"]
        == sol.bits_by_group["model.layers.1.mlp.up_proj"]
    )


def test_shaped_ldlq_no_ldlq_amp_inflation_and_yaqa_col_scale_replace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify shaped_ldlq never inflates probe rfn or anchor_rfn by ldlq_amp and replaces col_scale with yaqa_sv."""
    import sys
    import types

    import torch
    from safetensors.torch import save_file

    from pack_llama.allocate.shaped_ldlq import measure_shaped_noise_sensitivities

    # Write a YAQA hout_diag file where column 0 has 16x higher H_out than column 1.
    hess_dir = tmp_path / "hess"
    hess_dir.mkdir()
    hout = torch.ones(16, dtype=torch.float32)
    hout[0] = 16.0
    save_file({"hout_diag": hout}, str(hess_dir / "model.layers.0.mlp.down_proj.safetensors"))

    class _FakeInner:
        def __init__(self, w: torch.Tensor) -> None:
            self.weight = w
            self.bias = None

    class _FakeLinear:
        def __init__(self, key: str, w: torch.Tensor, qbits_key: str = "bits") -> None:
            self.key = key
            self.qmap = key
            self.qbits_key = qbits_key
            self.inner = _FakeInner(w)
            self.modules: list[object] = []
            self.caps: dict[str, object] = {}

        def load(self, _dev: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, _p: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, p: dict[str, object]) -> torch.Tensor:
            if "capture" in p:
                p["capture"][self.qmap] = {"dummy": True}  # type: ignore[index]
            return x.float() @ self.inner.weight

    torch.manual_seed(7)
    # Give column 0 a 4x larger weight norm so col_scale * yaqa_sv vs yaqa_sv is distinguishable.
    w0 = torch.randn((128, 16), dtype=torch.float32) * 0.1
    w0[:, 0] *= 4.0
    lin0 = _FakeLinear("model.layers.0.mlp.down_proj", w0)
    head = _FakeLinear("lm_head", torch.randn((16, 32), dtype=torch.float32) * 0.1, "head_bits")
    head.qmap = None  # type: ignore[assignment]

    # Strongly ill-conditioned unit-lower L so ldlq_amp > 2.0.
    L_ill = torch.eye(128, dtype=torch.float32)
    for i in range(1, 128):
        L_ill[i, i - 1] = 0.85
    su_ones = torch.ones(128, dtype=torch.float32)

    class _FakeConfig:
        stc = None

        @classmethod
        def from_directory(cls, _d: str) -> _FakeConfig:
            return cls()

    class _FakeModel:
        logit_layer_idx = 1

        def __init__(self) -> None:
            self.fwd_modules = [(lin0, 0), (head, 1)]

        @classmethod
        def from_config(cls, _c: object) -> _FakeModel:
            return cls()

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    fake_mods = types.ModuleType("exllamav3.modules")
    fake_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    fake_q = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    fake_q.finalize_capture_H = lambda h_data, qargs, _f: (  # type: ignore[attr-defined]
        False,
        None,
        L_ill.clone(),
        su_ones.clone(),
        None,
    )
    fake_q.get_hadamard_dt = lambda k, dev, dt, sc: torch.eye(k, device=dev, dtype=dt)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(
        sys.modules, "exllamav3.modules.quant", types.ModuleType("exllamav3.modules.quant")
    )
    monkeypatch.setitem(
        sys.modules,
        "exllamav3.modules.quant.exl3_lib",
        types.ModuleType("exllamav3.modules.quant.exl3_lib"),
    )
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", fake_q)

    eval_rows = [torch.randn((1, 4, 128), dtype=torch.float32)]
    payload = measure_shaped_noise_sensitivities(
        tmp_path, eval_rows, devices="0", hessians_dir=hess_dir
    )
    entry = payload["results"][0]
    assert payload["rfn_hi"] == 0.29
    # ldlq_amp is large (> 1.5), yet anchor_rfn stays constant 0.15 and probed rfn stays 0.29.
    assert entry["ldlq_amp"] > 1.5
    assert entry["anchor_rfn"] == 0.15
    assert entry["levels"][0]["rfn"] == pytest.approx(0.29, rel=1e-4)
    assert entry["levels"][0]["rfn_actual"] == pytest.approx(0.29, rel=1e-2)
    assert entry["levels"][1]["rfn"] == pytest.approx(0.145, rel=1e-4)


def test_compile_recipe_dense_unlocks_2bpw_and_out_scales_yaqa(tmp_path: Path) -> None:
    """Verify dense 3.0 bpw unlocks 2.0 bpw for low-sensitivity layers and build_convert_argv uses yaqa."""
    import json

    from pack_llama.core.specs import ModelTopology, QuantJobConfig
    from pack_llama.runner.convert_args import build_convert_argv, compile_recipe_from_sc_measure

    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=12,
        hidden_size=512,
        intermediate_size=1024,
        vocab_size=2048,
        head_dim=64,
        num_q_heads=8,
        num_kv_heads=2,
    )
    results = []
    for li in range(12):
        # Monotonically increasing sensitivity across depth (100x span L0 -> L11).
        scale = 10.0 ** (2.0 * li / 11.0)
        results.append(
            {
                "key": f"model.layers.{li}.mlp.down_proj",
                "numel": 512 * 1024,
                "qbits_key": "bits",
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.29, "kld": 1e-4 * scale, "draw": 0},
                    {"rfn_actual": 0.145, "kld": 2.5e-5 * scale, "draw": 0},
                ],
            }
        )
    sc_path = tmp_path / "dense_sc.json"
    sc_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    _yml, bits = compile_recipe_from_sc_measure(sc_path, 3.0, topo, default_head_bits=6)
    assert bits["model.layers.0.mlp.down_proj"] == 2.0
    assert bits["model.layers.11.mlp.down_proj"] >= 3.5

    # build_convert_argv promotes auto -> yaqa when hessians_dir is present, respects explicit never.
    cfg_auto = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=tmp_path / "w",
        out_dir=tmp_path / "o",
        target_bpw=3.0,
        hessians_dir=tmp_path / "hess",
        out_scales="auto",
    )
    argv_auto = build_convert_argv(cfg_auto, topo)
    assert argv_auto[argv_auto.index("--out_scales") + 1] == "yaqa"

    cfg_never = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=tmp_path / "w",
        out_dir=tmp_path / "o",
        target_bpw=3.0,
        hessians_dir=tmp_path / "hess",
        out_scales="never",
    )
    argv_never = build_convert_argv(cfg_never, topo)
    assert argv_never[argv_never.index("--out_scales") + 1] == "never"


def test_measure_shaped_noise_robust_kl_trims_chaotic_spike(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """robust_kl=True drops a chaotic outlier row and top-1% tokens while preserving alpha=2.0."""
    import math
    import sys
    import types

    import torch

    from pack_llama.allocate.shaped_ldlq import measure_shaped_noise_sensitivities

    torch.manual_seed(42)
    d = 16
    vocab = 32
    w_lin = torch.eye(d, dtype=torch.float32) * 0.5
    w_head = torch.randn((d, vocab), dtype=torch.float32) * 0.3

    class _FakeLinear:
        def __init__(self, key: str, weight: torch.Tensor) -> None:
            self.key = key
            self.qmap = f"qmap.{key}" if key != "lm_head" else None
            self.qbits_key = "bits" if key != "lm_head" else "head_bits"
            self.inner = types.SimpleNamespace(weight=weight.clone(), bias=None)
            self.modules: list[object] = []
            self.caps: dict[str, object] = {}
            self.post_scale = 1.0
            self.pre_scale = 1.0
            self.softcap = 0.0

        def load(self, dev: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict[str, object]) -> torch.Tensor:
            return x.float() @ self.inner.weight.float()

    l0 = _FakeLinear("model.layers.0.mlp.down_proj", w_lin)
    head = _FakeLinear("lm_head", w_head)

    class _FakeModel:
        def __init__(self) -> None:
            self.fwd_modules = [(l0, 0), (head, 1)]
            self.logit_layer_idx = 1

        @classmethod
        def from_config(cls, cfg: object) -> _FakeModel:
            return cls()

    class _FakeConfig:
        stc = None

        @classmethod
        def from_directory(cls, path: str) -> _FakeConfig:
            return cls()

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    fake_mods = types.ModuleType("exllamav3.modules")
    fake_mods.Linear = _FakeLinear  # type: ignore[attr-defined]
    fake_mods.Attention = ()  # type: ignore[attr-defined]
    fake_mods.SlidingAttention = ()  # type: ignore[attr-defined]
    fake_mods.GatedDeltaNet = ()  # type: ignore[attr-defined]
    fake_mods.GatedMLP = ()  # type: ignore[attr-defined]
    fake_mods.BlockSparseMLP = ()  # type: ignore[attr-defined]
    fake_q = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    fake_q.finalize_capture_H = lambda h_data, qargs, _f: (True, None, None, None, None)  # type: ignore[attr-defined]
    fake_q.get_hadamard_dt = lambda k, dev, dt, sc: torch.eye(k, device=dev, dtype=dt)  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(
        sys.modules, "exllamav3.modules.quant", types.ModuleType("exllamav3.modules.quant")
    )
    monkeypatch.setitem(
        sys.modules,
        "exllamav3.modules.quant.exl3_lib",
        types.ModuleType("exllamav3.modules.quant.exl3_lib"),
    )
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3_lib.quantize", fake_q)

    # 10 rows x 128 tokens: 9 clean rows, 1 row with massive outlier activation along a direction
    # where the noise flips the argmax logit (true chaotic bifurcation spike).
    eval_rows = [torch.randn((1, 128, d), dtype=torch.float32) * 0.5 for _ in range(9)]
    spike_row = torch.randn((1, 128, d), dtype=torch.float32) * 0.5
    spike_row[:, 0, :] = 0.0
    spike_row[:, 0, 0] = 50.0
    eval_rows.append(spike_row)
    # Give w_head a contrasting logit pair so perturbing dim 0 flips softmax from class 0 to class 1.
    w_head_sp = w_head.clone()
    w_head_sp[0, :] = 0.0
    w_head_sp[0, 0] = 1.0
    w_head_sp[0, 1] = 1.0
    head.inner.weight.copy_(w_head_sp)
    # Make spike_row token 0 trigger ~10-nat KL under weight perturbation via slight rotation.
    w_lin_sp = torch.eye(d, dtype=torch.float32) * 0.5
    w_lin_sp[0, 0] = 2.0
    l0.inner.weight.copy_(w_lin_sp)
    # Also spike a second row slightly differently so top-1% trim + 20% row trim are both exercised.
    eval_rows[8][:, :3, :] *= 0.0
    eval_rows[8][:, :3, 0] = 50.0

    p_raw = measure_shaped_noise_sensitivities(
        tmp_path, eval_rows, devices="0", rfn_hi=0.1, rfn_lo=0.05, robust_kl=False
    )
    p_rob = measure_shaped_noise_sensitivities(
        tmp_path, eval_rows, devices="0", rfn_hi=0.1, rfn_lo=0.05, robust_kl=True
    )
    raw_k0 = p_raw["results"][0]["levels"][0]["kld"]
    rob_k0 = p_rob["results"][0]["levels"][0]["kld"]
    rob_k1 = p_rob["results"][0]["levels"][1]["kld"]
    assert rob_k0 < raw_k0 * 0.25, f"expected outlier trimming: rob={rob_k0}, raw={raw_k0}"
    alpha_rob = math.log2(rob_k0 / rob_k1)
    assert 1.85 <= alpha_rob <= 2.15, f"expected quadratic alpha ~ 2.0, got {alpha_rob:.3f}"


