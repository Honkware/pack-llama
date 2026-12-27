"""Unit tests for the 5 pack-llama ceiling fixes (hooks, CRN/anchor_rfn, MILP, SC/P mix, polish)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.allocate import ModelTopology
from pack_llama.cli import build_parser
from pack_llama.encode import (
    _ACTIVE_HOOKS,
    _TLS,
    Exl3HookConfig,
    _record_su_meta,
    install_exl3_hooks,
    remove_exl3_hooks,
)
from pack_llama.runner import (
    _build_mixed_sc_cal_pack,
    _clamp_slab_scales,
    _sc_allowed_bits,
    compile_recipe_from_sc_measure,
)


def test_clamp_slab_scales_preserves_inter_head_ratios_and_bounds_outliers() -> None:
    # Two 128-channel slabs (heads) with a 2x inter-head scale ratio: must be preserved exactly.
    s = torch.cat([torch.full((128,), 2.0), torch.full((128,), 1.0)])
    out = _clamp_slab_scales(s, slab_size=128)
    ratio = float(out[:128].mean().item() / out[128:].mean().item())
    assert abs(ratio - 2.0) < 1e-4
    assert float(out.min().item()) >= 0.25 - 1e-6
    assert float(out.max().item()) <= 4.0 + 1e-6

    # Intra-slab outlier gets clamped without erasing the inter-slab ratio.
    s2 = torch.cat([torch.full((128,), 2.0), torch.full((128,), 1.0)])
    s2[0] = 100.0
    out2 = _clamp_slab_scales(s2, slab_size=128)
    assert float(out2[0].item()) <= 4.0 + 1e-6
    assert float(out2[:128].median().item() / out2[128:].median().item()) > 1.5


def test_wrapped_refit_scales_pops_su_meta_despite_mismatched_tls_hout() -> None:
    # Simulate stale v_proj out_hessian_diag (dim=16) left on _TLS while refit_scales runs on q_proj (dim=32).
    kron_calls: list[tuple[int, int]] = []

    def _orig_refit(w, wq, h, su, sv, *args, **kwargs):
        return wq, su, sv, None, None

    fake_q = SimpleNamespace(refit_scales=_orig_refit)
    prev_hout = getattr(_TLS, "out_hessian_diag", None)
    cfg = Exl3HookConfig(
        enable_kron_refit=True,
        enable_sign_search=False,
        enable_eh14=False,
    )
    install_exl3_hooks(cfg, target_module=fake_q)
    try:
        w = torch.randn((64, 32), dtype=torch.float32)
        su = torch.ones((64,), dtype=torch.float32)
        sv = torch.ones((32,), dtype=torch.float32)
        # Record per-tensor metadata for q_proj (64x32), then pollute _TLS with stale v_proj (dim=16).
        _record_su_meta(
            su,
            {"out_hessian_diag": torch.ones((32,), dtype=torch.float32)},
            k_dim=64,
            n_dim=32,
        )
        _TLS.out_hessian_diag = torch.ones((16,), dtype=torch.float32)
        h = torch.eye(64, dtype=torch.float32)
        wq = w * 0.95
        res = fake_q.refit_scales(w, wq, h, su, sv)
        su_out, sv_out = res[1], res[2]
        kron_calls.append((int(su_out.numel()), int(sv_out.numel())))
        stats = _ACTIVE_HOOKS[id(fake_q)]["calls"]
        assert int(stats.get("kron_refit_pos", 0)) >= 1
    finally:
        remove_exl3_hooks(target_module=fake_q)
        _TLS.out_hessian_diag = prev_hout
    assert kron_calls == [(64, 32)]


def test_install_block_vo_hooks_rescales_v_proj_hout_by_d_kv_sq() -> None:
    from pack_llama.encode.block_vo import install_block_vo_hooks, remove_block_vo_hooks

    gen = torch.Generator().manual_seed(17)
    d_model, n_kv_heads, g_ratio, head_dim = 64, 2, 2, 16
    n_kv = n_kv_heads * head_dim
    n_q = n_kv * g_ratio

    w_v_orig = torch.randn((d_model, n_kv), generator=gen, dtype=torch.float64) * 0.1
    w_o_orig = torch.randn((n_q, d_model), generator=gen, dtype=torch.float64) * 0.4
    h_diag = torch.cat(
        [
            torch.full((n_q // 2,), 9.0, dtype=torch.float64),
            torch.full((n_q // 2,), 0.25, dtype=torch.float64),
        ]
    )
    h_o_orig = torch.diag(h_diag)

    v_lin = SimpleNamespace(
        key="model.layers.0.self_attn.v_proj",
        inner=SimpleNamespace(weight=w_v_orig.clone(), bias=None),
    )
    o_lin = SimpleNamespace(
        key="model.layers.0.self_attn.o_proj",
        qmap="o",
        inner=SimpleNamespace(weight=w_o_orig.clone(), bias=None),
    )
    capture_h = {"o": {"H": h_o_orig.clone()}}

    a = torch.randn((n_kv, n_kv), generator=gen, dtype=torch.float32) * 0.1
    h_out_dense = a @ a.T + torch.eye(n_kv, dtype=torch.float32)
    h_out_1d = torch.diagonal(h_out_dense).clone()
    div_seen: list[torch.Tensor] = []

    class _FakeHandle:
        shape = (n_kv, n_kv)

        def with_diag_div(self, div_sq: torch.Tensor) -> _FakeHandle:
            div_seen.append(div_sq.clone())
            return self

    observed: dict[str, object] = {}

    def _orig_get_h_data(in_args, linear, cap_h, state):
        return {}, {
            "hout_diag": h_out_1d.clone(),
            "H_out": h_out_dense.clone(),
            "hout": _FakeHandle(),
        }

    def _orig_get_out_diags(*_a, **_kw):
        return {v_lin.key: h_out_1d.clone()}

    def _orig_quant_single(in_args, linears, cfg, strat, idx, devs, ratios, cap_h):
        _, hout = convert_mod.get_H_data(in_args, v_lin, cap_h, None)
        observed["hout"] = hout
        observed["diags"] = convert_mod.get_out_hessian_diags()

    convert_mod = SimpleNamespace(
        get_H_data=_orig_get_h_data,
        get_out_hessian_diags=_orig_get_out_diags,
        quantize_linears_single=_orig_quant_single,
    )
    handle = install_block_vo_hooks(convert_mod)
    try:
        convert_mod.quantize_linears_single(
            {},
            [v_lin, o_lin],
            SimpleNamespace(head_dim=head_dim),
            {},
            0,
            ["cpu"],
            None,
            capture_h,
        )
    finally:
        remove_block_vo_hooks(convert_mod, handle)

    assert handle["stats"]["vo_applied"] == 1
    assert len(div_seen) == 1
    d_kv_sq = div_seen[0]
    d_kv = d_kv_sq.sqrt().to(torch.float64)
    assert float((d_kv_sq - 1.0).abs().max().item()) > 0.1

    # Exact functional equivalence: W_V @ W_O unchanged per GQA group.
    w_v_new = v_lin.inner.weight
    w_o_new = o_lin.inner.weight
    for kv_h in range(n_kv_heads):
        v_slice = slice(kv_h * head_dim, (kv_h + 1) * head_dim)
        for g in range(g_ratio):
            q_slice = slice((kv_h * g_ratio + g) * head_dim, (kv_h * g_ratio + g + 1) * head_dim)
            prod_orig = w_v_orig[:, v_slice] @ w_o_orig[q_slice, :]
            prod_new = w_v_new[:, v_slice] @ w_o_new[q_slice, :]
            torch.testing.assert_close(prod_new, prod_orig, atol=1e-10, rtol=1e-10)

    # Dense 1D, dense 2D, and get_out_hessian_diags all rescaled by d_kv^2.
    inv_d = 1.0 / d_kv.to(torch.float32)
    hout = observed["hout"]
    assert isinstance(hout, dict)
    torch.testing.assert_close(hout["hout_diag"], h_out_1d / d_kv_sq, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        hout["H_out"],
        h_out_dense * inv_d.unsqueeze(1) * inv_d.unsqueeze(0),
        atol=1e-5,
        rtol=1e-5,
    )
    diags = observed["diags"]
    assert isinstance(diags, dict)
    torch.testing.assert_close(diags[v_lin.key], h_out_1d / d_kv_sq, atol=1e-5, rtol=1e-5)
    # Hook teardown restored originals cleanly.
    assert convert_mod.get_H_data is _orig_get_h_data
    assert convert_mod.get_out_hessian_diags is _orig_get_out_diags
    assert convert_mod.quantize_linears_single is _orig_quant_single


def test_compile_recipe_rfn_probe_crn_widened_grid_and_joint_head_bits(tmp_path: Path) -> None:
    topo = ModelTopology(
        arch="qwen3",
        num_layers=2,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        hidden_size=2048,
        intermediate_size=4096,
        vocab_size=32000,
    )
    sc_path = tmp_path / "shaped_sens.json"
    sc_payload = {
        "results": [
            {
                "key": "model.layers.0.self_attn.q_proj",
                "numel": 2048 * 2048,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.12,
                "levels": [
                    {"rfn_actual": 0.08, "kld": 0.0020, "draw": 0},
                    {"rfn_actual": 0.16, "kld": 0.0090, "draw": 0},
                ],
            },
            {
                "key": "model.layers.0.mlp.down_proj",
                "numel": 4096 * 2048,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.08, "kld": 0.0005, "draw": 0},
                    {"rfn_actual": 0.16, "kld": 0.0022, "draw": 0},
                ],
            },
            {
                "key": "lm_head",
                "qbits_key": "head_bits",
                "numel": 32000 * 2048,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.14,
                "levels": [
                    {"rfn_actual": 0.08, "kld": 0.0040, "draw": 0},
                    {"rfn_actual": 0.16, "kld": 0.0180, "draw": 0},
                ],
            },
        ]
    }
    sc_path.write_text(json.dumps(sc_payload), encoding="utf-8")

    probe_path = tmp_path / "rfn_probe.json"
    probe_path.write_text(
        json.dumps(
            {
                "anchor_k": 4.0,
                "tensors": {
                    "model.layers.0.self_attn.q_proj": {"rfn": 0.07, "numel": 2048 * 2048},
                    "model.layers.0.mlp.down_proj": {"rfn": 0.09, "numel": 4096 * 2048},
                },
            }
        ),
        encoding="utf-8",
    )

    assert 8.0 in _sc_allowed_bits(4.0)
    assert 2.5 in _sc_allowed_bits(4.0)

    yaml_text, bits = compile_recipe_from_sc_measure(
        sc_path,
        4.0,
        topo,
        rfn_probe=probe_path,
        optimize_head_bits=True,
    )
    assert "shrink=0.50" in yaml_text
    assert "head_bits:" in yaml_text
    assert bits["model.layers.0.self_attn.q_proj"] >= bits["model.layers.0.mlp.down_proj"]


def test_cli_sc_general_mix_and_pure_sc_flags() -> None:
    parser = build_parser()
    ns_default = parser.parse_args(["sc", "-i", "/tmp/in", "-o", "/tmp/out", "-b", "4.0"])
    assert abs(float(ns_default.sc_general_mix) - 0.15) < 1e-6
    assert not bool(ns_default.pure_sc)

    ns_pure = parser.parse_args(["sc", "-i", "/tmp/in", "-o", "/tmp/out", "-b", "4.0", "--pure-sc"])
    assert bool(ns_pure.pure_sc)

    ns_custom = parser.parse_args(
        ["sc", "-i", "/tmp/in", "-o", "/tmp/out", "-b", "4.0", "--sc-general-mix", "0.25"]
    )
    assert abs(float(ns_custom.sc_general_mix) - 0.25) < 1e-6


def test_build_mixed_sc_cal_pack_blends_general_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc_path = tmp_path / "sc_traces.safetensors"
    ids = torch.full((20, 64), 7, dtype=torch.int32)
    lens = torch.full((20,), 64, dtype=torch.int64)
    save_file({"input_ids": ids, "lengths": lens}, str(sc_path))

    fake_gen = [torch.full((64,), 99, dtype=torch.int32) for _ in range(5)]
    monkeypatch.setattr(
        "pack_llama.runner._load_auto_cal_rows",
        lambda in_dir, cal_data, max_rows, max_cols: fake_gen[:max_rows],
    )
    out_path = tmp_path / "mixed.safetensors"
    res = _build_mixed_sc_cal_pack(tmp_path, sc_path, out_path, general_fraction=0.15)
    assert res == out_path
    loaded = load_file(str(out_path))
    assert loaded["input_ids"].shape == (20, 64)
    # 15% of 20 = 3 general rows at tail, 17 SC rows at head.
    assert int(loaded["input_ids"][0, 0].item()) == 7
    assert int(loaded["input_ids"][16, 0].item()) == 7
    assert int(loaded["input_ids"][17, 0].item()) == 99
    assert int(loaded["input_ids"][19, 0].item()) == 99
    assert loaded["lengths"].shape == (20,)
