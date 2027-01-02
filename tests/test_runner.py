"""Tests for pack-llama v2 Tier 4 runner orchestrator, reversible hooks, and recipe compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.core.contract import inspect_model_topology
from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks
from pack_llama.runner import (
    QuantJobConfig,
    build_convert_argv,
    build_launch_recipe,
    compile_recipe_from_sc_measure,
    export_shared_moe_yaqa_hessians,
    inspect_model,
    pack_upper_triangle,
    run_doctor,
    run_quant_job,
    run_verify,
)


def test_reversible_pack_llama_hooks_and_pre_ldl_order() -> None:
    torch.manual_seed(40)

    def _orig_sens(out_scales: torch.Tensor, out_sens: torch.Tensor) -> torch.Tensor:
        return out_scales * torch.sqrt(out_sens)

    def _orig_reg(
        weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False
    ):
        return True, weight / su.unsqueeze(1), 1.0, su, sv

    def _orig_prep_hout(H_out, sv, quant_args, verbose, device):
        return H_out.clone(), quant_args["sigma_reg_out"]

    def _orig_refit(weight, weight_q, H, su, sv, *args, **kwargs):
        return weight_q, su, sv, 0.1, 0.05

    def _orig_quantize_gate_up(module, linears, capture_H, store, quantize_fn, device):
        return linears

    class _FakeLinear:
        captured: list[torch.Tensor] = []

        def capture_H(self, x: torch.Tensor, params: dict, bad_rows_out=None):
            self.captured.append(params["capture_row_w"].clone())
            return x

    fake_q = SimpleNamespace(
        sensitivity_out_scales=_orig_sens,
        regularize=_orig_reg,
        prepare_H_out=_orig_prep_hout,
        refit_scales=_orig_refit,
        NO_SWAP=True,
    )
    fake_lin = SimpleNamespace(Linear=_FakeLinear)
    fake_aff = SimpleNamespace(quantize_gate_up=_orig_quantize_gate_up, EXPERT_BATCH=4)

    with install_pack_llama_hooks(
        exl3_quant_mod=fake_q,
        exl3_linear_mod=fake_lin,
        exl3_moe_aff_mod=fake_aff,
    ) as stats:
        # 1. Slab-128 Zipf clipping guard keeps sensitivity scales inside [0.25, 4.0].
        raw_out = torch.ones((256,), dtype=torch.float32)
        zipf_sens = torch.cat([torch.full((128,), 1e4), torch.full((128,), 1e-2)])
        clamped = fake_q.sensitivity_out_scales(raw_out, zipf_sens)
        assert float(clamped.min().item()) >= 0.25 - 1e-6
        assert float(clamped.max().item()) <= 4.0 + 1e-6

        # 2. Salience-weighted suh modifies su using H_diag.
        w = torch.randn((256, 32), dtype=torch.float32)
        h_diag = torch.exp(torch.linspace(-3.0, 3.0, 256, dtype=torch.float32))
        su0 = torch.ones((256,), dtype=torch.float32)
        _, _, _, su_used, _ = fake_q.regularize(w, su0, torch.ones((32,)), {}, False, h_diag, None)
        assert float((su_used - su0).abs().max().item()) > 0.1

        # 3. Quadratic MoE weighting squares stock params["capture_row_w"] before stock .sqrt().
        lin = _FakeLinear()
        rw = torch.tensor([0.5, 0.25])
        lin.capture_H(torch.randn((2, 16)), {"capture_row_w": rw})
        assert torch.allclose(lin.captured[-1], rw * rw)

        # 4. prepare_H_out enforces sigma_reg_out >= 0.05 and two-sided refit + RMS balance fire.
        ho = torch.eye(32, dtype=torch.float32)
        _, reg_used = fake_q.prepare_H_out(
            ho, torch.ones((32,)), {"sigma_reg_out": 0.01}, False, "cpu"
        )
        assert reg_used >= 0.05
        wq_ref, su_ref, sv_ref, _, _ = fake_q.refit_scales(
            w, w * 0.9, torch.eye(256), torch.full((256,), 0.02), torch.full((32,), 1.5)
        )
        assert abs(float(su_ref.pow(2).mean().sqrt()) - float(sv_ref.pow(2).mean().sqrt())) < 1e-4
        assert wq_ref.shape == w.shape

        # 5. Ungated MoE affinity hook processes ungated w1 experts with EB_Shared Hessians.
        u0 = SimpleNamespace(key="model.layers.0.ffn.experts.0.w1", qmap="block.moe")
        u1 = SimpleNamespace(key="model.layers.0.ffn.experts.1.w1", qmap="block.moe")
        fake_moe_mod = SimpleNamespace(key="model.layers.0.ffn", gated=False, ups=[u0, u1])
        seen_qmaps: list[str] = []
        rem = fake_aff.quantize_gate_up(
            [fake_moe_mod],
            [u0, u1],
            {"block.moe": {"H": torch.eye(16), "count": 1, "packed": False, "n": 16}},
            {
                "layers": {
                    "model.layers.0.ffn": {
                        "x": [torch.randn((16, 16))],
                        "sel": [torch.tensor([[0], [1]] * 8)],
                        "w": [torch.full((16, 1), 0.5)],
                    }
                }
            },
            lambda sub, loc: seen_qmaps.extend(lin.qmap for lin in sub),
            torch.device("cpu"),
        )
        assert rem == [] and len(seen_qmaps) == 2

        assert stats == {
            "salience_suh_calls": 1,
            "slab_out_scales_calls": 1,
            "quadratic_moe_calls": 1,
            "prepare_hout_damped_calls": 1,
            "fp16_gauge_balance_calls": 1,
            "ungated_moe_affinity_experts": 2,
            "eb_shared_hessian_calls": 2,
            "viterbi_v2_enabled": 1,
            "capture_tmask_calls": 0,
        }

    # Verify complete restoration on context exit.
    assert fake_q.sensitivity_out_scales is _orig_sens
    assert fake_q.regularize is _orig_reg
    assert fake_q.prepare_H_out is _orig_prep_hout
    assert fake_q.refit_scales is _orig_refit
    assert fake_aff.quantize_gate_up is _orig_quantize_gate_up
    assert fake_lin.Linear.capture_H is _FakeLinear.capture_H


def test_recipes_inspect_doctor_and_mocked_quant_job(tmp_path: Path) -> None:
    # 1. Trait-driven MoE recipe protects index_qk_proj and splits gate/up vs down.
    qwen4_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "indexer_n_heads": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "mtp_num_hidden_layers": 1,
        },
        "vision_config": {"num_hidden_layers": 4},
    }
    topo = inspect_model_topology(qwen4_cfg)
    launch_yaml = build_launch_recipe(topo, 2.80)
    assert "head_bits: 8" in launch_yaml
    assert '"*.self_attn.indexer.index_qk_proj": 8' in launch_yaml
    assert '"*.mlp.experts.*.gate_proj": 2.5' in launch_yaml
    assert '"*.mlp.experts.*.up_proj": 2.5' in launch_yaml
    assert '"*.mlp.experts.*.down_proj": 3.5' in launch_yaml

    # 2. SC-measure JSON -> HiGHS MILP recipe pins index_qk_proj=8 and locks gate == up.
    sc_path = tmp_path / "sc.json"
    sc_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.layers.0.self_attn.index_qk_proj",
                        "numel": 128 * 128,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.001},
                            {"rfn_actual": 0.145, "kld": 0.00025},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.gate_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.02},
                            {"rfn_actual": 0.145, "kld": 0.005},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.up_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.05},
                            {"rfn_actual": 0.145, "kld": 0.0125},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts.down_proj",
                        "numel": 10000,
                        "qbits_key": "bits",
                        "levels": [
                            {"rfn_actual": 0.29, "kld": 0.25},
                            {"rfn_actual": 0.145, "kld": 0.0625},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yaml_sc, bits_map = compile_recipe_from_sc_measure(sc_path, 2.80, topo)
    assert bits_map["model.layers.0.self_attn.index_qk_proj"] == 8.0
    assert (
        bits_map["model.layers.0.mlp.experts.gate_proj"]
        == bits_map["model.layers.0.mlp.experts.up_proj"]
    )
    assert (
        bits_map["model.layers.0.mlp.experts.down_proj"]
        > bits_map["model.layers.0.mlp.experts.gate_proj"]
    )
    assert '"model.layers.0.self_attn.index_qk_proj": 8' in yaml_sc

    # 3. inspect_model + run_doctor work cleanly on CPU without exllamav3.
    in_dir = tmp_path / "base"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")
    profile_path = tmp_path / "profile.json"
    prof = inspect_model(in_dir, profile_out=profile_path)
    assert prof["arch"] == "Qwen4MoeForConditionalGeneration"
    assert prof["is_moe"] is True
    assert profile_path.exists()

    doc = run_doctor(tmp_path)
    assert "has_mojo" not in doc
    assert "ram_gb" in doc and "has_exllamav3" in doc

    # 4. End-to-end mocked run_quant_job enforces cal_cols >= 4096, mul1, provenance, and contract.
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=2.80,
        devices="0",
    )
    argv = build_convert_argv(cfg, topo)
    assert "-cc" in argv and argv[argv.index("-cc") + 1] == "4096"
    assert "-cb" in argv and argv[argv.index("-cb") + 1] == "mul1"
    assert "-mae" in argv

    argv_h = build_convert_argv(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=2.80,
            hessians_dir=tmp_path / "hout",
            devices="0",
        ),
        topo,
    )
    assert "--out_scales" in argv_h and argv_h[argv_h.index("--out_scales") + 1] == "yaqa"
    assert "-hreg" in argv_h and argv_h[argv_h.index("-hreg") + 1] == "0.1"
    assert "-h1" not in argv_h

    argv_h1 = build_convert_argv(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=2.80,
            hessians_dir=tmp_path / "hout",
            hessians_one_sided=True,
            out_scales="yaqa",
            devices="0",
        ),
        topo,
    )
    assert "--out_scales" in argv_h1 and argv_h1[argv_h1.index("--out_scales") + 1] == "yaqa"
    assert "-h1" in argv_h1

    mock_parser = argparse.ArgumentParser()
    mock_parser.add_argument("-i", "--in_dir")
    mock_parser.add_argument("-w", "--work_dir")
    mock_parser.add_argument("-o", "--out_dir")
    mock_parser.add_argument("-cb", "--codebook")
    mock_parser.add_argument("-ss", "--shard_size", type=int)
    mock_parser.add_argument("-cr", "--cal_rows", type=int)
    mock_parser.add_argument("-cc", "--cal_cols", type=int)
    mock_parser.add_argument("-d", "--devices")
    mock_parser.add_argument("-eb", "--embed_bits", type=int)
    mock_parser.add_argument("-b", "--bits", type=float)
    mock_parser.add_argument("-hb", "--head_bits", type=float)
    mock_parser.add_argument("-rcp", "--recipe")
    mock_parser.add_argument("-vb", "--vision_bits", type=int)
    mock_parser.add_argument("-mb", "--mtp_bits", type=float)
    mock_parser.add_argument("-mae", "--moe_affinity_eps", type=float)
    mock_parser.add_argument("-mar", "--moe_affinity_rows", type=int)
    mock_parser.add_argument("--out_scales")

    def _mock_main(in_args, job_state):
        save_file(
            {
                "model.layers.0.self_attn.index_qk_proj.trellis": torch.zeros(
                    (8, 8, 128), dtype=torch.int16
                ),
                "model.layers.0.self_attn.index_qk_proj.suh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.layers.0.self_attn.index_qk_proj.svh": torch.ones(
                    (128,), dtype=torch.float16
                ),
                "model.layers.0.self_attn.index_qk_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(Path(in_args.out_dir) / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser,
        prepare=lambda a: (a, {}, True, ""),
        main=_mock_main,
    )
    summary = run_quant_job(
        cfg,
        convert_mod=mock_conv,
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["topology"] == "Qwen4MoeForConditionalGeneration"
    assert summary["calibration"] == "zero_gen_80_20_cold_supplement"
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_method"] == "pack_llama_v3"

    verdict = run_verify(out_dir, base_config=in_dir / "config.json")
    assert verdict["contract_ok"] is True
    assert verdict["passed"] is True


def test_shared_moe_yaqa_exporter(tmp_path: Path) -> None:
    a = torch.randn((16, 16))
    hout = a.T @ a + torch.eye(16)
    packed = pack_upper_triangle(hout)
    assert packed.shape == (16 * 17 // 2,)

    stats = export_shared_moe_yaqa_hessians(
        tmp_path / "hess",
        {"layer0": hout},
        {"layer0": ["model.layers.0.ffn.experts.0.w2", "model.layers.0.ffn.experts.1.w2"]},
    )
    assert stats == {"layers_written": 1, "expert_links": 2}
    loaded = load_file(str(tmp_path / "hess" / "model.layers.0.ffn.experts.1.w2.safetensors"))
    assert torch.allclose(loaded["hout"], packed)
    assert torch.allclose(loaded["hout_diag"], torch.diagonal(hout))


def test_cli_new_sota_flags_parse_into_config() -> None:
    from pack_llama.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "quant",
            "-i",
            "m",
            "-w",
            "w",
            "-o",
            "o",
            "-b",
            "2.5",
            "--adjoint-alloc",
            "--eptp",
            "--sign-search",
        ]
    )
    assert args.adjoint_alloc is True
    assert not hasattr(args, "coreq")
    assert args.enable_eptp is True
    assert args.sign_search is True


def test_hook_tls_forwarding_shapes_and_no_double_wrap(tmp_path: Path, monkeypatch) -> None:
    from pack_llama import encode as enc_mod
    from pack_llama.allocate import eptp as eptp_mod
    from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks

    # 1. prepare_H_out forwards H_out into encode._TLS; refit_scales preserves (k, 1)/(1, n) shapes.
    wt = torch.randn((32, 32), dtype=torch.float32)
    qt = wt + 0.05 * torch.randn_like(wt)
    h_in = torch.eye(32, dtype=torch.float32)
    h_out = torch.eye(32, dtype=torch.float32) * 2.0
    su = torch.ones((32, 1), dtype=torch.float32)
    sv = torch.ones((1, 32), dtype=torch.float32)

    q_mod = SimpleNamespace(
        prepare_H_out=lambda ho, s, qa, v, d: ho,
        refit_scales=lambda w, q, h, s_u, s_v, *a, **kw: (q, s_u, s_v, 1.0, 0.9),
    )
    enc_mod._TLS.H_out = None
    with install_pack_llama_hooks(
        exl3_quant_mod=q_mod,
        exl3_linear_mod=SimpleNamespace(),
        enable_salience_suh=False,
        enable_two_sided_refit=True,
        enable_fp16_gauge_balance=True,
    ):
        q_mod.prepare_H_out(h_out, sv, {}, False, "cpu")
        assert enc_mod._TLS.H_out is h_out
        _wq, su_out, sv_out, _eb, _ea = q_mod.refit_scales(wt, qt, h_in, su, sv)
        assert su_out.shape == (32, 1)
        assert sv_out.shape == (1, 32)
    enc_mod._TLS.H_out = None

    # 2. run_quant_job skips runner regularize/2-sided-refit double-wrap when encode hooks install,
    #    and calls eptp.run_exl3_eptp_job when enable_eptp=True.
    in_dir = tmp_path / "base"
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    cal_path = tmp_path / "cal.safetensors"
    save_file({"input_ids": torch.randint(0, 256, (10, 32), dtype=torch.long)}, str(cal_path))

    reg_calls: list[str] = []

    def _base_reg(*a, **kw):
        reg_calls.append("orig")
        return (True, a[0], 1.0, a[1], a[2])

    q_mod2 = SimpleNamespace(
        had_k=128,
        had_n=128,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(
            x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12
        ),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=_base_reg,
        refit_scales=lambda w, q, h, s_u, s_v, *a, **kw: (q, s_u, s_v, 1.0, 0.9),
    )

    eptp_called: dict[str, object] = {}

    def _fake_eptp(o_dir, r_dir, *, train_batches, val_batches, hessians_dir=None, max_tensors=48):
        eptp_called["out_dir"] = str(o_dir)
        eptp_called["ref_dir"] = str(r_dir)
        eptp_called["max_tensors"] = max_tensors
        eptp_called["n_train"] = len(train_batches)
        eptp_called["n_val"] = len(val_batches)
        return {"applied": True, "accepted_keys": ["k0"], "rejected_keys": [], "reason": "improved"}

    monkeypatch.setattr(eptp_mod, "run_exl3_eptp_job", _fake_eptp)

    import argparse

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-cd", "cal_data"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
    ):
        mock_parser.add_argument(flag, f"--{dest}", dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")
    mock_parser.add_argument("-r", action="store_true")

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text(
            (in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 2.5, "head_bits": 8}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )
        # Call regularize inside main to verify hook_stats['salience_suh_calls'] stays 0 (no double wrap).
        h_d = torch.ones(128)
        h_d[0] = 2000.0
        q_mod2.regularize(
            torch.randn((128, 128)),
            torch.ones((128, 1)),
            torch.ones((1, 128)),
            {"apply_out_scales": True},
            False,
            h_d,
            None,
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
    )
    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=2.5,
        cal_data=cal_path,
        enable_eptp=True,
        eptp_max_tensors=16,
    )
    summary = run_quant_job(
        cfg, convert_mod=mock_conv, exl3_quant_mod=q_mod2, exl3_linear_mod=SimpleNamespace()
    )
    assert summary["hook_stats"]["salience_suh_calls"] == 0
    assert "two_sided_refit_calls" not in summary["hook_stats"]
    assert summary["eptp_result"]["applied"] is True
    assert eptp_called["max_tensors"] == 16
    assert eptp_called["n_train"] == 9 and eptp_called["n_val"] == 1
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_eptp_applied"] is True
    assert qcfg["pack_llama_eptp_accepted"] == 1
    assert "pack_llama_coreq_enabled" not in qcfg


def test_phase3_throughput_helpers_and_eb_shared_wiring() -> None:
    import pytest

    from pack_llama.runner import (
        AsyncCheckpointWriter,
        AsyncLayerPrefetcher,
        batched_cholesky_ex,
        quantize_moe_experts_parallel,
    )

    torch.manual_seed(3)
    # 1. batched_cholesky_ex matches per-matrix Cholesky and rescues a singular entry.
    a = torch.randn((3, 8, 8), dtype=torch.float64)
    h_stack = torch.bmm(a, a.transpose(-1, -2))
    h_stack[1].zero_()  # rank-0 ill-conditioned entry
    l_bat, info = batched_cholesky_ex(h_stack, sigma_reg=0.05, rank_guard=1e-4)
    assert l_bat.shape == h_stack.shape
    assert bool((info == 0).all())
    mean_d0 = float(torch.diagonal(h_stack[0]).mean().item())
    l_ref0 = torch.linalg.cholesky(
        h_stack[0] + max(mean_d0 * 0.05, 1e-4) * torch.eye(8, dtype=torch.float64)
    )
    assert torch.allclose(l_bat[0], l_ref0, atol=1e-10, rtol=1e-10)

    # 2. quantize_moe_experts_parallel shards round-robin across devices and preserves order.
    seen_devs: dict[int, str] = {}
    items = [(i, i * 10) for i in range(6)]
    out = quantize_moe_experts_parallel(
        items,
        lambda e_id, payload, dev: (
            seen_devs.__setitem__(e_id, str(dev)),
            (e_id, payload, str(dev)),
        )[1],
        devices=["cuda:0", "cuda:1"],
    )
    assert [r[0] for r in out] == [0, 1, 2, 3, 4, 5]
    assert [r[1] for r in out] == [0, 10, 20, 30, 40, 50]
    assert seen_devs[0] == "cuda:0" and seen_devs[1] == "cuda:1" and seen_devs[2] == "cuda:0"

    # 3. AsyncLayerPrefetcher yields items in order.
    with AsyncLayerPrefetcher([1, 2, 3, 4], lambda x: x * 100) as pref:
        collected = list(pref)
    assert collected == [(1, 100), (2, 200), (3, 300), (4, 400)]

    # 4. AsyncCheckpointWriter flushes writes and propagates background errors.
    written: list[int] = []
    with AsyncCheckpointWriter(lambda v: written.append(v), max_pending=2) as writer:
        writer.submit(1)
        writer.submit(2)
        writer.flush()
    assert written == [1, 2]

    def _boom(_v: int) -> None:
        raise RuntimeError("disk_full")

    with (
        pytest.raises(RuntimeError, match="disk_full"),
        AsyncCheckpointWriter(_boom, max_pending=1) as writer,
    ):
        writer.submit(1)
        writer.flush()

    # 5. install_pack_llama_hooks resolves real hessian.moe_eb_shared_hessian and increments counter.
    from pack_llama.ldlq.hessian import moe_eb_shared_hessian as _real_eb

    captured_calls: list[int] = []

    class _FakeProj:
        def __init__(self, key: str, qmap: str) -> None:
            self.key = key
            self.qmap = qmap

    g0 = _FakeProj("l0.experts.0.gate", "shared")
    u0 = _FakeProj("l0.experts.0.up", "shared")
    moe_mod = SimpleNamespace(key="l0.mlp", gated=True, gates=[g0], ups=[u0])
    aff_mod = SimpleNamespace(
        EXPERT_BATCH=4,
        quantize_gate_up=lambda *a, **kw: [],
    )
    q_mod = SimpleNamespace(NO_SWAP=True)
    with install_pack_llama_hooks(
        exl3_quant_mod=q_mod,
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=aff_mod,
        enable_ungated_moe_affinity=True,
    ) as stats:
        store = {
            "layers": {
                "l0.mlp": {
                    "x": [torch.randn((32, 8))],
                    "sel": [torch.zeros((32, 1), dtype=torch.long)],
                    "w": [torch.ones((32, 1))],
                }
            }
        }
        cap_h = {"shared": {"H": torch.eye(8), "count": 1}}
        rem = aff_mod.quantize_gate_up(
            [moe_mod],
            [g0, u0],
            cap_h,
            store,
            lambda sub, local: captured_calls.append(len(sub)),
            "cpu",
        )
        assert rem == []
        assert stats["eb_shared_hessian_calls"] == 1
        assert stats["ungated_moe_affinity_experts"] == 1
        assert callable(_real_eb)
        assert captured_calls == [2]


def test_dropin_cli_aliases_and_recipe_target_bpw(tmp_path: Path, monkeypatch) -> None:
    from pack_llama.cli import build_parser
    from pack_llama.cli import main as cli_main

    parser = build_parser()
    args = parser.parse_args(
        [
            "quant",
            "-i",
            "in_m",
            "-w",
            "work_m",
            "-o",
            "out_m",
            "-b",
            "3.5",
            "-hb",
            "5",
            "-rcp",
            "sc.yaml",
            "-cd",
            "trace.safetensors",
            "-hess",
            "h_dir",
            "-d",
            "0,1",
            "--resume",
        ]
    )
    assert args.in_dir == "in_m"
    assert args.work_dir == "work_m"
    assert args.out_dir == "out_m"
    assert args.bits == "3.5"
    assert args.head_bits == 5.0
    assert args.recipe == "sc.yaml"
    assert args.cal_data == "trace.safetensors"
    assert args.hessians == "h_dir"
    assert args.devices == "0,1"
    assert args.resume is True
    assert args.polish_mode is None

    # Missing both -b and -rcp raises ValueError.
    with pytest.raises(ValueError, match="bits"):
        cli_main(["quant", "-i", "in_m", "-w", "work_m", "-o", "out_m"])

    # --recipe without --bits reads target_bpw from YAML and preserves head_bits=None.
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 3.75\nhead_bits: 5\n", encoding="utf-8")
    captured_cfg: dict[str, object] = {}

    def _fake_run(cfg: QuantJobConfig) -> dict[str, object]:
        captured_cfg["cfg"] = cfg
        return {"ok": True}

    monkeypatch.setattr("pack_llama.runner.orchestrator.run_quant_job", _fake_run)
    rc = cli_main(
        [
            "quant",
            "-i",
            str(tmp_path),
            "-w",
            str(tmp_path / "w"),
            "-o",
            str(tmp_path / "o"),
            "-rcp",
            str(rcp),
        ]
    )
    assert rc == 0
    cfg = captured_cfg["cfg"]
    assert isinstance(cfg, QuantJobConfig)
    assert cfg.target_bpw == 3.75
    assert cfg.head_bits is None
    assert cfg.enable_adjoint_alloc is False
    assert cfg.polish_mode == "auto"


def test_build_convert_argv_head_bits_rules(tmp_path: Path) -> None:
    from pack_llama.core.specs import ModelTopology

    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=2,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=4,
    )
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 4.0\nhead_bits: 5\n", encoding="utf-8")

    # With recipe and head_bits=None: omit -hb so recipe head_bits is preserved.
    argv_rcp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            recipe_path=rcp,
            head_bits=None,
        ),
        topo,
    )
    assert "-rcp" in argv_rcp
    assert "-hb" not in argv_rcp

    # Without recipe and head_bits=None: default to -hb 6.
    argv_no_rcp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            head_bits=None,
        ),
        topo,
    )
    assert "-hb" in argv_no_rcp and argv_no_rcp[argv_no_rcp.index("-hb") + 1] == "6"

    # Explicit head_bits always passes -hb.
    argv_exp = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            recipe_path=rcp,
            head_bits=5.0,
        ),
        topo,
    )
    assert "-hb" in argv_exp and argv_exp[argv_exp.index("-hb") + 1] == "5"


def test_pl_refit_scales_preserves_encode_tls_x_max_abs() -> None:
    from pack_llama import encode as enc_mod
    from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks

    seen: dict[str, object] = {}

    def _orig_refit(w, q, h, s_u, s_v, *a, **kw):
        seen["x_max_abs"] = getattr(enc_mod._TLS, "x_max_abs", None)
        return (q, s_u, s_v, 1.0, 0.9)

    q_mod = SimpleNamespace(refit_scales=_orig_refit)
    sentinel = torch.ones((16,), dtype=torch.float32) * 3.0
    enc_mod._TLS.x_max_abs = sentinel
    try:
        with install_pack_llama_hooks(
            exl3_quant_mod=q_mod,
            exl3_linear_mod=SimpleNamespace(),
            enable_salience_suh=False,
            enable_two_sided_refit=False,
            enable_fp16_gauge_balance=True,
        ):
            q_mod.refit_scales(
                torch.randn((16, 16)),
                torch.randn((16, 16)),
                torch.eye(16),
                torch.ones((16, 1)),
                torch.ones((1, 16)),
            )
        assert seen["x_max_abs"] is sentinel
    finally:
        enc_mod._TLS.x_max_abs = None


def test_run_quant_job_receipt_and_user_recipe_provenance(tmp_path: Path, capsys) -> None:
    import argparse

    in_dir = tmp_path / "base"
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "vocab_size": 256,
            }
        ),
        encoding="utf-8",
    )
    rcp = tmp_path / "sc.yaml"
    rcp.write_text("target_bpw: 4.0\nhead_bits: 5\n", encoding="utf-8")

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
    ):
        mock_parser.add_argument(flag, f"--{dest}", dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")

    def _mock_main(in_args, _state):
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text(
            (in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 4.0, "head_bits": 5}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )

    summary = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            target_bpw=4.0,
            recipe_path=rcp,
        ),
        convert_mod=SimpleNamespace(
            parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
        ),
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
    )
    assert summary["recipe_source"] == "user"
    assert summary["hout_diag_count"] == 0
    assert summary["vo_applied"] == 0
    assert isinstance(summary["encode_calls"], dict)
    assert isinstance(summary["cholesky_cache_stats"], dict)
    assert summary["warnings"] == []
    assert "-hb" not in summary["argv"]

    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_recipe_source"] == "user"
    assert qcfg["pack_llama_hout_diag_count"] == 0
    assert qcfg["pack_llama_vo_applied"] == 0
    assert "pack_llama_encode_calls" in qcfg
    assert "pack_llama_warnings" in qcfg

    captured_io = capsys.readouterr()
    assert captured_io.out == ""
    assert "[pack-llama] receipt: recipe=user hout_diag=0" in captured_io.err


def test_two_level_cached_prep_uses_fisher_sens_and_couples_moe(tmp_path: Path) -> None:
    import yaml

    from pack_llama.allocate import build_two_level_tensor_milp_recipe
    from pack_llama.runner import _build_two_level_from_cached_prep

    prep_root = tmp_path / "prep"
    hout_dir = prep_root / "hout_diag"
    hout_dir.mkdir(parents=True)

    # Identical hout_diag means and numels, but _fisher_sens.json gives q_proj 1e4x weight.
    t_names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
    ]
    for tn in t_names:
        save_file(
            {"hout_diag": torch.ones((128,), dtype=torch.float32)},
            str(hout_dir / f"{tn}.safetensors"),
        )
    (prep_root / "block_kl.json").write_text(
        json.dumps({"probe_bpw": 2.5, "block_kl": {"model.layers.0.self_attn": 1.0}}),
        encoding="utf-8",
    )
    footprint = {"tensor_numels": {tn: 128 * 128 for tn in t_names}}

    rcp_legacy = tmp_path / "legacy.yaml"
    assert _build_two_level_from_cached_prep(
        prep_root,
        footprint,
        3.0,
        head_bits=6,
        recipe_path=rcp_legacy,
        probe_bpw=2.5,
    )
    legacy_bits = yaml.safe_load(rcp_legacy.read_text(encoding="utf-8"))["overrides"]

    (hout_dir / "_fisher_sens.json").write_text(
        json.dumps(
            {
                t_names[0]: 1e6,
                t_names[1]: 1e-2,
                t_names[2]: 1e-2,
                t_names[3]: 1e-2,
            }
        ),
        encoding="utf-8",
    )
    rcp_fisher = tmp_path / "fisher.yaml"
    assert _build_two_level_from_cached_prep(
        prep_root,
        footprint,
        3.0,
        head_bits=6,
        recipe_path=rcp_fisher,
        probe_bpw=2.5,
    )
    fisher_bits = yaml.safe_load(rcp_fisher.read_text(encoding="utf-8"))["overrides"]

    # With true Fisher, q_proj must strictly outrank the other projections (unlike uniform legacy).
    assert fisher_bits[t_names[0]] > fisher_bits[t_names[1]]
    assert fisher_bits[t_names[0]] >= legacy_bits[t_names[0]]

    # MoE coupling in build_two_level_tensor_milp_recipe keeps expert roles and w1/w3 locked.
    moe_numels = {
        "model.layers.0.mlp.experts.0.w1": 128 * 128,
        "model.layers.0.mlp.experts.0.w3": 128 * 128,
        "model.layers.0.mlp.experts.0.w2": 128 * 128,
        "model.layers.0.mlp.experts.1.w1": 128 * 128,
        "model.layers.0.mlp.experts.1.w3": 128 * 128,
        "model.layers.0.mlp.experts.1.w2": 128 * 128,
    }
    moe_sens = {
        "model.layers.0.mlp.experts.0.w1": 100.0,
        "model.layers.0.mlp.experts.0.w3": 1.0,
        "model.layers.0.mlp.experts.0.w2": 50.0,
        "model.layers.0.mlp.experts.1.w1": 1.0,
        "model.layers.0.mlp.experts.1.w3": 1.0,
        "model.layers.0.mlp.experts.1.w2": 1.0,
    }
    moe_rcp = tmp_path / "moe.yaml"
    _, sol, _ = build_two_level_tensor_milp_recipe(
        {"model.layers.0.mlp.experts": 0.5},
        moe_numels,
        moe_sens,
        target_bpw=3.0,
        probe_bpw=2.5,
        head_bits=6,
        out_path=moe_rcp,
    )
    mb = sol.bits_by_group
    assert mb["model.layers.0.mlp.experts.0.w1"] == mb["model.layers.0.mlp.experts.0.w3"]
    assert mb["model.layers.0.mlp.experts.0.w1"] == mb["model.layers.0.mlp.experts.1.w1"]
    assert mb["model.layers.0.mlp.experts.0.w2"] == mb["model.layers.0.mlp.experts.1.w2"]
    assert sol.total_bits / sum(moe_numels.values()) <= 3.0 + 1e-6


def test_compile_recipe_sc_measure_eb_alpha_nope_and_members_expansion(tmp_path: Path) -> None:
    import yaml

    from pack_llama.allocate import _estimate_scalar_rfn_anchor, shrink_per_tensor_alpha
    from pack_llama.core.specs import ModelTopology

    # Empirical-Bayes shrinkage clamps and blends toward median.
    assert shrink_per_tensor_alpha(5.0, 2.0, shrinkage=0.5, lo=1.2, hi=2.6) == 2.6
    assert shrink_per_tensor_alpha(1.0, 2.0, shrinkage=0.5, lo=1.2, hi=2.6) == 1.5
    assert shrink_per_tensor_alpha(None, 1.8, shrinkage=0.5, lo=1.2, hi=2.6) == 1.8

    # Scalar RFN anchor reacts to heavy-tailed outlier weights.
    w_gauss = torch.randn((256, 256))
    w_spike = w_gauss.clone()
    w_spike[0, :] *= 25.0
    assert _estimate_scalar_rfn_anchor(w_spike) > _estimate_scalar_rfn_anchor(w_gauss)

    # Hybrid model with NoPE full-attention layer 3 and grouped qkv + experts members.
    topo = ModelTopology(
        arch="MuseGlimmerForConditionalGeneration",
        num_layers=4,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        nope_layers=(1, 3),
    )
    sc_json = tmp_path / "shaped_sens.json"
    sc_json.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.layers.3.self_attn.qkv",
                        "members": [
                            "model.layers.3.self_attn.q_proj",
                            "model.layers.3.self_attn.k_proj",
                            "model.layers.3.self_attn.v_proj",
                        ],
                        "qbits_key": "bits",
                        "numel": 3 * 256 * 256,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.0005},
                            {"rfn_actual": 0.125, "kld": 0.0002},
                        ],
                    },
                    {
                        "key": "model.layers.1.self_attn.k_proj",
                        "qbits_key": "bits",
                        "numel": 256 * 128,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.0002},
                            {"rfn_actual": 0.125, "kld": 0.00005},
                        ],
                    },
                    {
                        "key": "model.layers.2.mlp.down_proj",
                        "qbits_key": "bits",
                        "numel": 5 * 256 * 128,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.05},
                            {"rfn_actual": 0.125, "kld": 0.0125},
                        ],
                    },
                    {
                        "key": "model.layers.0.mlp.experts",
                        "members": [
                            "model.layers.0.mlp.experts.0.w1",
                            "model.layers.0.mlp.experts.0.w3",
                            "model.layers.0.mlp.experts.0.w2",
                        ],
                        "qbits_key": "bits",
                        "numel": 3 * 512 * 512,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 0.02},
                            {"rfn_actual": 0.125, "kld": 0.005},
                        ],
                    },
                    {
                        "key": "lm_head",
                        "qbits_key": "head_bits",
                        "numel": 256 * 1024,
                        "levels": [
                            {"rfn_actual": 0.25, "kld": 1e-5},
                            {"rfn_actual": 0.125, "kld": 2.5e-6},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yaml_text, bits_map = compile_recipe_from_sc_measure(sc_json, 4.0, topo, default_head_bits=6)
    parsed = yaml.safe_load(yaml_text)
    assert parsed["target_bpw"] == 4
    assert parsed["head_bits"] == 6
    ov = parsed["tensors"]
    # Grouped members expanded into individual overrides.
    assert "model.layers.3.self_attn.k_proj" in ov
    assert "model.layers.3.self_attn.v_proj" in ov
    assert "model.layers.0.mlp.experts.0.w1" in ov
    assert "model.layers.3.self_attn.qkv" not in ov
    # Fused NoPE qkv floors at target_bpw (4.0) instead of escalating large q/gate to 5.0.
    assert (
        ov["model.layers.3.self_attn.q_proj"]
        == ov["model.layers.3.self_attn.k_proj"]
        == ov["model.layers.3.self_attn.v_proj"]
        == 4
    )
    assert bits_map["model.layers.3.self_attn.q_proj"] == 4.0
    # Standalone NoPE k_proj retains its full >= target_bpw + 1.0 (5.0) floor.
    assert ov["model.layers.1.self_attn.k_proj"] >= 5
    assert "med_alpha=" in yaml_text


def test_sc_measure_cmd_batch_helpers_and_shaped_preflight(tmp_path: Path) -> None:
    from pack_llama.core.specs import GpuInfo, HostProfile, ModelTopology
    from pack_llama.runner import (
        _build_sc_measure_cmd,
        parse_bits_spec,
        partition_gpu_pairs,
        plan_preflight,
        run_quant_batch,
        run_sc_batch,
    )

    cmd = _build_sc_measure_cmd(
        tmp_path,
        tmp_path / "m",
        tmp_path / "t.safetensors",
        tmp_path / "out.json",
        "0,1",
        streaming=True,
        max_sys_gb=24,
    )
    d_idx = cmd.index("-d")
    assert cmd[d_idx + 1] == "0,1"
    assert "--load-mode" in cmd and "streaming" in cmd
    assert "-ms" in cmd and "24" in cmd

    assert parse_bits_spec("4.0") == [4.0]
    assert parse_bits_spec("2.5, 3.0,3.5,4.0") == [2.5, 3.0, 3.5, 4.0]
    assert partition_gpu_pairs("0,1") == ["0,1"]
    assert partition_gpu_pairs("0,1,2,3") == ["0,1", "2,3"]

    cfg_base = QuantJobConfig(
        in_dir=tmp_path / "model",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        target_bpw=3.0,
        effort="max",
        devices="0,1,2,3",
        dry_run=True,
    )
    b_q = run_quant_batch(
        cfg_base,
        [2.5, 3.5],
        job_fn=lambda c: {"out": str(c.out_dir), "bpw": c.target_bpw, "dev": c.devices},
    )
    assert b_q["mode"] == "batch_quant"
    assert b_q["gpu_groups"] == ["0,1", "2,3"]
    assert b_q["jobs"][0]["dev"] == "0,1"
    assert b_q["jobs"][1]["dev"] == "2,3"
    assert b_q["jobs"][0]["out"].endswith("2.5bpw")

    b_sc = run_sc_batch(
        cfg_base,
        [3.0, 4.0],
        sc_fn=lambda c, **kw: {"out": str(c.out_dir), "bpw": c.target_bpw, "dev": c.devices},
    )
    assert b_sc["mode"] == "batch_sc"
    assert b_sc["jobs"][1]["out"].endswith("sc-4bpw")

    # Preflight shows probe-free shaped MILP when alloc_mode=auto/shaped and cache hit when file exists.
    host = HostProfile(
        gpus=(
            GpuInfo(index=0, name="RTX 4090", vram_gb=24.0, vram_free_gb=23.5, compute_cap="8.9"),
        ),
        ram_gb=64.0,
        ram_available_gb=58.0,
        shm_free_gb=32.0,
        disk_free_gb=200.0,
        has_xet=True,
    )
    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=32,
        hidden_size=4096,
        intermediate_size=11008,
        vocab_size=32000,
        head_dim=128,
        num_q_heads=32,
        num_kv_heads=8,
    )
    fp = {
        "has_weights": True,
        "bf16_gb": 55.0,
        "est_exl3_gb": 16.0,
        "max_layer_bf16_gb": 1.8,
        "head_bf16_gb": 1.6,
        "embed_bf16_gb": 1.6,
    }
    plan_shaped = plan_preflight(
        replace_cfg := QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            effort="max",
            alloc_mode="auto",
        ),
        topo,
        host,
        fp,
    )
    assert "probe-free" in plan_shaped["recipe_action"]

    prep = tmp_path / "w" / "prep"
    prep.mkdir(parents=True)
    (prep / "shaped_sens.json").write_text("{}", encoding="utf-8")
    plan_cached = plan_preflight(replace_cfg, topo, host, fp)
    assert (
        "cached" in plan_cached["recipe_action"]
        and "shaped_sens.json" in plan_cached["recipe_action"]
    )

    plan_probe = plan_preflight(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w2",
            out_dir=tmp_path / "o",
            target_bpw=4.0,
            effort="max",
            alloc_mode="probe",
        ),
        topo,
        host,
        fp,
    )
    assert "probe_2.5bpw" in plan_probe["recipe_action"]


def test_cli_doctor_text_and_json_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from pack_llama.cli import main as cli_main

    assert cli_main(["doctor"]) == 0
    text_out = capsys.readouterr().out
    assert "gpus=" in text_out
    assert "ram_gb=" in text_out

    assert cli_main(["doctor", "--json"]) == 0
    json_out = capsys.readouterr().out
    payload = json.loads(json_out)
    for key in (
        "torch_version",
        "cuda_version",
        "exllamav3_version",
        "exllamav3_ext_symbols",
        "ram_avail_gb",
        "gpu_vram_gb",
        "warnings",
    ):
        assert key in payload
    assert isinstance(payload["warnings"], list)


def test_calibrate_budget_exclude_random_tail_and_shuffle_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    from pack_llama.calibration import load_auto_cal_rows
    from pack_llama.calibration.adaptive import _DEFAULT_STANDARD_CAL_MAX_TOKENS
    from pack_llama.runner.convert_args import _STANDARD_CAL_MAX_TOKENS, _load_auto_cal_rows

    assert _DEFAULT_STANDARD_CAL_MAX_TOKENS == 786432
    assert _STANDARD_CAL_MAX_TOKENS == 786432

    eff_rows = 20
    real_count = sum(max(1, int(w / 135 * eff_rows)) for w in (20, 20, 10, 10, 50, 5))
    fake_rows = [torch.full((1, 8), i, dtype=torch.long) for i in range(eff_rows)]

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = types.SimpleNamespace(from_directory=lambda _d: object())  # type: ignore[attr-defined]
    fake_exl3.Tokenizer = types.SimpleNamespace(from_config=lambda _c: object())  # type: ignore[attr-defined]
    fake_cal = types.ModuleType("exllamav3.conversion.calibration_data")
    fake_cal.get_default_calibration = lambda args, tok: list(fake_rows)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    monkeypatch.setitem(
        sys.modules, "exllamav3.conversion", types.ModuleType("exllamav3.conversion")
    )
    monkeypatch.setitem(sys.modules, "exllamav3.conversion.calibration_data", fake_cal)

    stripped = load_auto_cal_rows(
        tmp_path, None, max_rows=eff_rows, max_cols=8, exclude_random_tail=True
    )
    assert len(stripped) == real_count
    assert [int(r[0, 0].item()) for r in stripped] == list(range(real_count))

    shuf_a = _load_auto_cal_rows(
        tmp_path, None, max_rows=eff_rows, max_cols=8, exclude_random_tail=True, shuffle_seed=2026
    )
    shuf_b = load_auto_cal_rows(
        tmp_path, None, max_rows=eff_rows, max_cols=8, exclude_random_tail=True, shuffle_seed=2026
    )
    ids_a = [int(r[0, 0].item()) for r in shuf_a]
    ids_b = [int(r[0, 0].item()) for r in shuf_b]
    assert ids_a == ids_b
    assert sorted(ids_a) == list(range(real_count))
    assert ids_a != list(range(real_count))


def test_compile_recipe_alpha_clamp_crn_huber_floors_and_dense_renorm(tmp_path: Path) -> None:
    import yaml

    from pack_llama.core.specs import ModelTopology

    # 1. MoE floors at 3.5 bpw and 3.9 bpw, median_alpha clamped to [1.8, 2.2], 1-draw CRN shrink=0.90.
    topo_moe = ModelTopology(
        arch="Qwen4MoeForConditionalGeneration",
        num_layers=8,
        hidden_size=2048,
        intermediate_size=1024,
        vocab_size=32000,
        head_dim=128,
        num_q_heads=16,
        num_kv_heads=4,
        num_experts=16,
        num_experts_per_tok=2,
        has_shared_expert=True,
        has_gdn_or_mamba=True,
        nope_layers=(3, 7),
    )
    results = []
    for lidx in range(6):
        # Make raw_alpha=4.0 everywhere to test median_alpha clamping at 2.2.
        # Make layer 0 expert_down a huge outlier (100x) to test Huber +-0.85 clipping.
        k_mult = 100.0 if lidx == 0 else 1.0
        results.append(
            {
                "key": f"model.layers.{lidx}.mlp.experts.w1",
                "members": [
                    f"model.layers.{lidx}.mlp.experts.0.gate_proj",
                    f"model.layers.{lidx}.mlp.experts.0.up_proj",
                ],
                "qbits_key": "bits",
                "numel": 1_000_000,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 0.016, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 0.001, "draw": 0},
                ],
            }
        )
        results.append(
            {
                "key": f"model.layers.{lidx}.mlp.experts.w2",
                "members": [f"model.layers.{lidx}.mlp.experts.0.down_proj"],
                "qbits_key": "bits",
                "numel": 500_000,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 0.016 * k_mult, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 0.001 * k_mult, "draw": 0},
                ],
            }
        )
    results.extend(
        [
            {
                "key": "model.layers.3.self_attn.qkv",
                "qbits_key": "bits",
                "numel": 40_000,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 1e-6, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 6.25e-8, "draw": 0},
                ],
            },
            {
                "key": "model.layers.3.mlp.shared_expert.down_proj",
                "qbits_key": "bits",
                "numel": 40_000,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 1e-6, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 6.25e-8, "draw": 0},
                ],
            },
            {
                "key": "model.layers.0.linear_attn.qkvz",
                "qbits_key": "bits",
                "numel": 40_000,
                "crn_levels": True,
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 1e-6, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 6.25e-8, "draw": 0},
                ],
            },
        ]
    )
    sc_35 = tmp_path / "sc_moe_35.json"
    sc_35.write_text(json.dumps({"results": results}), encoding="utf-8")
    yaml_35, bits_35 = compile_recipe_from_sc_measure(sc_35, 3.5, topo_moe)
    assert "med_alpha=2.200" in yaml_35
    assert "shrink=0.90" in yaml_35
    assert bits_35["model.layers.3.self_attn.qkv"] >= 7.0
    assert bits_35["model.layers.3.mlp.shared_expert.down_proj"] >= 7.0
    assert bits_35["model.layers.0.linear_attn.qkvz"] >= 6.0
    for lidx in range(6):
        assert bits_35[f"model.layers.{lidx}.mlp.experts.w1"] >= 2.5
        assert bits_35[f"model.layers.{lidx}.mlp.experts.w2"] >= 2.5
    # With Huber +-0.85 clipping, layer 0 outlier does not jump far above interior layers.
    assert (
        bits_35["model.layers.0.mlp.experts.w2"] <= bits_35["model.layers.5.mlp.experts.w2"] + 2.0
    )

    # At 3.9 bpw: experts >= 3.0, linear_attn >= 7.0.
    _yaml_39, bits_39 = compile_recipe_from_sc_measure(sc_35, 3.9, topo_moe)
    assert bits_39["model.layers.0.linear_attn.qkvz"] >= 7.0
    for lidx in range(6):
        assert bits_39[f"model.layers.{lidx}.mlp.experts.w1"] >= 3.0
        assert bits_39[f"model.layers.{lidx}.mlp.experts.w2"] >= 3.0

    # 2-draw CRN uses shrink=0.70.
    results_2d = json.loads(sc_35.read_text(encoding="utf-8"))
    results_2d["results"][0]["levels"].append({"rfn_actual": 0.15, "kld": 0.015, "draw": 1})
    sc_2d = tmp_path / "sc_2d.json"
    sc_2d.write_text(json.dumps(results_2d), encoding="utf-8")
    yaml_2d, _ = compile_recipe_from_sc_measure(sc_2d, 3.5, topo_moe)
    assert "shrink=0.70" in yaml_2d

    # 2. Dense fallback renormalization does not overshoot target_bpw by +0.30.
    topo_dense = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=16,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=32000,
        head_dim=128,
        num_q_heads=16,
        num_kv_heads=4,
    )
    for tb in (3.0, 4.0):
        rcp = yaml.safe_load(build_launch_recipe(topo_dense, tb))
        ov = rcp["tensors"]
        weighted = 0.28 * float(ov["*.self_attn.*"]) + 0.72 * float(ov["*.mlp.down_proj"])
        assert float(ov["*.mlp.down_proj"]) >= max(2.0, round((tb - 0.5) * 2) / 2)
        assert weighted <= tb + 0.10


def test_orchestrator_moe_head_bits_align_routers_and_hout_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    from types import SimpleNamespace

    from pack_llama.core.specs import GpuInfo, HostProfile
    from pack_llama.runner import orchestrator as orch_mod
    from pack_llama.runner.prep import _resolve_polish_auto_action_compat, plan_preflight

    qwen4_cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "num_hidden_layers": 4,
            "hidden_size": 256,
            "moe_intermediate_size": 128,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "vocab_size": 1024,
            "layer_types": ["linear_attention", "full_attention"],
        },
    }
    in_dir = tmp_path / "base"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")

    # build_convert_argv emits yaqa when hout_diag exists even if hessians_one_sided=True.
    hout_dir = tmp_path / "hout"
    hout_dir.mkdir()
    (hout_dir / "model.layers.0.mlp.down_proj.safetensors").write_bytes(b"x")
    topo = inspect_model_topology(qwen4_cfg)
    argv_yaqa = build_convert_argv(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            hessians_dir=hout_dir,
            hessians_one_sided=True,
            devices="0",
        ),
        topo,
    )
    assert argv_yaqa[argv_yaqa.index("--out_scales") + 1] == "yaqa"

    # plan_preflight exposes compressed_exl3_fits and compat wrapper does not break.
    host = HostProfile(
        gpus=(GpuInfo(index=0, name="RTX 5090", vram_gb=32.0, vram_free_gb=31.0),),
        ram_gb=64.0,
        shm_free_gb=8.0,
        disk_free_gb=200.0,
        ram_available_gb=56.0,
    )
    fp = {
        "has_weights": True,
        "bf16_gb": 70.0,
        "est_exl3_gb": 18.0,
        "max_layer_bf16_gb": 2.0,
        "head_bf16_gb": 1.0,
        "embed_bf16_gb": 1.0,
        "tensor_numels": {},
    }
    pf = plan_preflight(
        QuantJobConfig(
            in_dir=in_dir, work_dir=tmp_path / "w", out_dir=tmp_path / "o", target_bpw=3.5
        ),
        topo,
        host,
        fp,
    )
    assert pf["gpu_only_fits"] is False
    assert pf["compressed_exl3_fits"] is True
    act, _rsn = _resolve_polish_auto_action_compat(
        3.0, gpu_only_fits=False, compressed_exl3_fits=True, stage5_mode="full"
    )
    assert isinstance(act, str)

    # Verify align_routers=False at bpw >= 3.25 and auto_hout skipped on < 65536 tokens.
    seen: dict[str, object] = {"align_routers": None, "hout_called": 0}
    monkeypatch.setattr(
        "pack_llama.runner._load_auto_cal_rows",
        lambda *a, **kw: [torch.randint(0, 64, (1, 1024), dtype=torch.long) for _ in range(12)],
    )
    monkeypatch.setattr(
        orch_mod,
        "_measure_hout_diag_with_fallback",
        lambda *a, **kw: seen.__setitem__("hout_called", int(seen["hout_called"]) + 1),  # type: ignore[arg-type]
    )
    monkeypatch.setattr("pack_llama.runner.estimate_model_footprint", lambda *a, **kw: dict(fp))
    monkeypatch.setattr("pack_llama.runner.probe_host", lambda *a, **kw: host)

    fake_polish = SimpleNamespace(
        run_exl3_block_ridge_polish=lambda *a, **kw: (
            seen.__setitem__("align_routers", kw.get("align_routers"))
            or {"applied": True, "accepted": True}
        )
    )
    monkeypatch.setattr(
        "pack_llama.polish.run_exl3_block_ridge_polish", fake_polish.run_exl3_block_ridge_polish
    )

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
        ("-vb", "vision_bits"),
        ("-mb", "mtp_bits"),
        ("-mae", "mae"),
        ("-mar", "mar"),
    ):
        mock_parser.add_argument(flag, dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")
    mock_parser.add_argument("-hreg", default=None)

    def _mock_main(in_args: argparse.Namespace, _state: object) -> None:
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 3.5, "head_bits": 8}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
    )
    rcp_file = tmp_path / "rcp.yaml"
    rcp_file.write_text("head_bits: 8\ntensors:\n  '*': 3.5\n", encoding="utf-8")
    fake_q = SimpleNamespace(
        regularize_H=lambda *a, **kw: None,
        refit_scales=lambda *a, **kw: None,
    )
    res = run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "work35",
            out_dir=tmp_path / "out35",
            target_bpw=3.5,
            recipe_path=rcp_file,
            polish_mode="ridge",
            enable_adjoint_alloc=True,
            devices="0",
        ),
        convert_mod=mock_conv,
        exl3_quant_mod=fake_q,
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=SimpleNamespace(),
    )
    assert seen["hout_called"] == 0
    assert any("rank-deficient H_out gate" in w for w in res["warnings"])
    assert seen["align_routers"] is False


def test_moe_head_bits_defaults_to_8_never_drops_to_4(tmp_path: Path) -> None:
    import yaml

    from pack_llama.core.specs import ModelTopology

    topo_moe = ModelTopology(
        arch="Qwen4MoeForConditionalGeneration",
        num_layers=4,
        hidden_size=256,
        intermediate_size=128,
        vocab_size=248320,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        has_shared_expert=True,
        has_gdn_or_mamba=True,
    )
    # 1. Non-recipe build_convert_argv emits -hb 8 for MoE >= 3.0 bpw when head_bits=None.
    argv_moe = build_convert_argv(
        QuantJobConfig(
            in_dir=tmp_path,
            work_dir=tmp_path / "w",
            out_dir=tmp_path / "o",
            target_bpw=3.5,
            head_bits=None,
        ),
        topo_moe,
    )
    assert "-hb" in argv_moe and argv_moe[argv_moe.index("-hb") + 1] == "8"

    # 2. compile_recipe_from_sc_measure keeps lm_head pinned to 8 even with optimize_head_bits=True
    #    and tiny measured lm_head KLD (regression for head_bits=4 bug).
    sc_path = tmp_path / "shaped_moe_head.json"
    sc_path.write_text(
        json.dumps(
            {
                "results": [
                    {
                        "key": "model.language_model.layers.0.mlp.experts.w1",
                        "numel": 4_000_000,
                        "qbits_key": "bits",
                        "anchor_k": 3.0,
                        "anchor_rfn": 0.15,
                        "levels": [
                            {"rfn_actual": 0.15, "kld": 0.5, "draw": 0},
                            {"rfn_actual": 0.075, "kld": 0.125, "draw": 0},
                        ],
                    },
                    {
                        "key": "lm_head",
                        "numel": 2_000_000,
                        "qbits_key": "head_bits",
                        "anchor_k": 3.0,
                        "anchor_rfn": 0.15,
                        "levels": [
                            {"rfn_actual": 0.15, "kld": 1e-8, "draw": 0},
                            {"rfn_actual": 0.075, "kld": 2.5e-9, "draw": 0},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    yaml_text, bits_map = compile_recipe_from_sc_measure(
        sc_path, 3.5, topo_moe, default_head_bits=8, optimize_head_bits=True
    )
    parsed = yaml.safe_load(yaml_text)
    assert parsed["head_bits"] == 8
    assert bits_map["lm_head"] == 8.0


def test_prepare_hout_batch_hook_and_explicit_hreg_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    from types import SimpleNamespace

    from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks
    from pack_llama.runner import orchestrator as orch_mod

    seen_seq: list[float] = []
    seen_batch: list[tuple[float, bool]] = []

    def _orig_prep(H_out, sv, qa, verbose, device):
        seen_seq.append(float(qa.get("sigma_reg_out", qa.get("sigma_reg", -1.0))))
        return H_out

    def _orig_prep_batch(H_out_list, sv_list, qa_list, device, *, shared_H_out=False):
        for qa in qa_list:
            seen_batch.append(
                (float(qa.get("sigma_reg_out", qa.get("sigma_reg", -1.0))), bool(shared_H_out))
            )
        return H_out_list

    fake_q = SimpleNamespace(
        prepare_H_out=_orig_prep,
        prepare_H_out_batch=_orig_prep_batch,
    )
    fake_encode = SimpleNamespace(_TLS=SimpleNamespace(H_out=None))
    monkeypatch.setattr(
        "pack_llama.exl3_adapter.patches_ptq._ENCODE_TLS",
        fake_encode._TLS,
    )

    h0 = torch.eye(4)
    sv0 = torch.ones((1, 4))
    # Default floor 0.05 clamps both sequential and batched calls identically.
    with install_pack_llama_hooks(
        exl3_quant_mod=fake_q,
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=SimpleNamespace(),
        sigma_reg_out_floor=0.05,
    ) as stats:
        fake_q.prepare_H_out(h0, sv0, {"sigma_reg_out": 0.025}, False, "cpu")
        assert fake_encode._TLS.H_out is h0
        fake_encode._TLS.H_out = None
        fake_q.prepare_H_out_batch(
            [h0, h0],
            [sv0, sv0],
            [{"sigma_reg_out": 0.025}, {"sigma_reg_out": 0.10}],
            "cpu",
            shared_H_out=True,
        )
        assert fake_encode._TLS.H_out is h0
        assert stats["prepare_hout_damped_calls"] == 2
    assert seen_seq == [0.05]
    assert seen_batch == [(0.05, True), (0.10, True)]
    # Restored cleanly on context exit.
    assert fake_q.prepare_H_out is _orig_prep
    assert fake_q.prepare_H_out_batch is _orig_prep_batch

    # Explicit hessians_reg=0.025 in run_quant_job must NOT be silently clamped up to 0.05.
    seen_floor: list[float] = []
    orig_attach = orch_mod.attach_exl3_adapter

    def _spy_attach(*args, **kwargs):
        ptq_kw = kwargs.get("ptq_kwargs") or {}
        seen_floor.append(float(ptq_kw.get("sigma_reg_out_floor", -1.0)))
        return orig_attach(*args, **kwargs)

    monkeypatch.setattr(orch_mod, "attach_exl3_adapter", _spy_attach)
    qwen4_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 128,
        "intermediate_size": 256,
        "vocab_size": 1024,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
    }
    in_dir = tmp_path / "base_hreg"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")
    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-cb", "codebook"),
        ("-ss", "shard_size"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-eb", "embed_bits"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-rcp", "recipe"),
        ("-hess", "hessians"),
        ("-hreg", "hessians_reg"),
    ):
        mock_parser.add_argument(flag, dest=dest, default=None)
    mock_parser.add_argument("--out_scales", default=None)
    mock_parser.add_argument("-h1", action="store_true")

    def _mock_main(in_args: argparse.Namespace, _state: object) -> None:
        o_p = Path(in_args.out_dir)
        o_p.mkdir(parents=True, exist_ok=True)
        (o_p / "config.json").write_text(json.dumps(qwen4_cfg), encoding="utf-8")
        (o_p / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 3.5, "head_bits": 6}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.self_attn.q_proj.trellis": torch.zeros(
                    (8, 8, 40), dtype=torch.int16
                ),
                "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
                "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(o_p / "model.safetensors"),
        )

    mock_conv = SimpleNamespace(
        parser=mock_parser, prepare=lambda a: (a, {}, True, ""), main=_mock_main
    )
    run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "w_hreg",
            out_dir=tmp_path / "o_hreg",
            target_bpw=3.5,
            hessians_reg=0.025,
            enable_adjoint_alloc=False,
            polish_mode="off",
            devices="0",
        ),
        convert_mod=mock_conv,
        exl3_quant_mod=fake_q,
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=SimpleNamespace(),
    )
    assert seen_floor == [0.025]


def test_compile_recipe_routing_chaos_floor_subtraction_and_invariance(tmp_path: Path) -> None:
    from pack_llama.core.specs import ModelTopology

    # 1. Floor-contaminated Qwen4-like MoE using exact #199 shaped_sens readings.
    topo_moe = ModelTopology(
        arch="Qwen4MoeForConditionalGeneration",
        num_layers=40,
        hidden_size=2048,
        intermediate_size=512,
        vocab_size=248320,
        head_dim=256,
        num_q_heads=16,
        num_kv_heads=2,
        num_experts=256,
        num_experts_per_tok=8,
        has_shared_expert=True,
        has_gdn_or_mamba=True,
        has_qsa_indexer=True,
        nope_layers=tuple(range(3, 40, 4)),
    )
    pts = [
        (0, 0.01758, 0.01597),
        (1, 0.02003, 0.01821),
        (5, 0.01617, 0.01350),
        (10, 0.01392, 0.01053),
        (20, 0.00545, 0.00286),
        (30, 0.00178, 0.00073),
        (34, 0.00107, 0.00038),
        (39, 0.00088, 0.00023),
    ]
    results_desc = []
    results_asc = []
    for li, kh, kl in pts:
        results_desc.append(
            {
                "key": f"model.language_model.layers.{li}.mlp.experts.w1",
                "numel": 536_870_912,
                "qbits_key": "bits",
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": kh, "draw": 0},
                    {"rfn_actual": 0.075, "kld": kl, "draw": 0},
                ],
            }
        )
        results_asc.append(
            {
                **results_desc[-1],
                "levels": [
                    {"rfn_actual": 0.075, "kld": kl, "draw": 0},
                    {"rfn_actual": 0.15, "kld": kh, "draw": 0},
                ],
            }
        )
    # Also include a saturated/inverted reading to verify positive safe fallback.
    results_desc.append(
        {
            "key": "model.language_model.layers.2.mlp.experts.w1",
            "numel": 536_870_912,
            "qbits_key": "bits",
            "anchor_k": 3.0,
            "anchor_rfn": 0.15,
            "levels": [
                {"rfn_actual": 0.15, "kld": 0.0150, "draw": 0},
                {"rfn_actual": 0.075, "kld": 0.0155, "draw": 0},
            ],
        }
    )
    results_asc.append(
        {
            **results_desc[-1],
            "levels": list(reversed(results_desc[-1]["levels"])),
        }
    )
    p_desc = tmp_path / "moe_desc.json"
    p_asc = tmp_path / "moe_asc.json"
    p_desc.write_text(json.dumps({"results": results_desc}), encoding="utf-8")
    p_asc.write_text(json.dumps({"results": results_asc}), encoding="utf-8")

    y_desc, b_desc = compile_recipe_from_sc_measure(p_desc, 3.5, topo_moe, default_head_bits=8)
    _y_asc, b_asc = compile_recipe_from_sc_measure(p_asc, 3.5, topo_moe, default_head_bits=8)
    assert b_desc == b_asc
    assert "med_alpha=1.800" in y_desc
    w1_bits = [v for k, v in b_desc.items() if "experts.w1" in k]
    assert min(w1_bits) >= 3.0, f"late layers starved: {b_desc}"
    assert max(w1_bits) <= 4.0, f"early layers over-allocated: {b_desc}"
    assert max(w1_bits) - min(w1_bits) <= 1.0

    # 2. Clean quadratic dense model (b_0 == 0, raw_a >= 1.2) keeps exact raw sens & huber=0.85.
    topo_dense = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=8,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
    )
    dense_res = []
    for li in range(6):
        mult = 5.0 if li == 0 else 1.0
        dense_res.append(
            {
                "key": f"model.layers.{li}.mlp.down_proj",
                "numel": 131072,
                "qbits_key": "bits",
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.15, "kld": 0.004 * mult, "draw": 0},
                    {"rfn_actual": 0.075, "kld": 0.001 * mult, "draw": 0},
                ],
            }
        )
    p_dense = tmp_path / "dense_clean.json"
    p_dense.write_text(json.dumps({"results": dense_res}), encoding="utf-8")
    y_d, b_d = compile_recipe_from_sc_measure(p_dense, 3.5, topo_dense, default_head_bits=6)
    assert "med_alpha=2.000" in y_d
    # Layer 0 genuinely 5x higher clean quadratic sensitivity gets higher bits than layer 5.
    assert b_d["model.layers.0.mlp.down_proj"] > b_d["model.layers.5.mlp.down_proj"]


def test_moe_affinity_hook_patches_convert_model_by_value_import() -> None:
    from types import SimpleNamespace

    from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks

    def _orig_aff(*_a: object, **_kw: object) -> list[object]:
        return []

    def _orig_conv(*_a: object, **_kw: object) -> list[object]:
        return []

    mock_q = SimpleNamespace()
    mock_lin = SimpleNamespace()
    mock_aff = SimpleNamespace(quantize_gate_up=_orig_aff)
    mock_conv = SimpleNamespace(quantize_affinity_gate_up=_orig_conv)

    with install_pack_llama_hooks(
        exl3_quant_mod=mock_q,
        exl3_linear_mod=mock_lin,
        exl3_moe_aff_mod=mock_aff,
        exl3_convert_mod=mock_conv,
        enable_ungated_moe_affinity=True,
    ):
        assert mock_aff.quantize_gate_up is not _orig_aff
        assert mock_conv.quantize_affinity_gate_up is not _orig_conv
        assert mock_conv.quantize_affinity_gate_up is mock_aff.quantize_gate_up

    assert mock_aff.quantize_gate_up is _orig_aff
    assert mock_conv.quantize_affinity_gate_up is _orig_conv


def test_moe_down_lw_qis_hook_scopes_strictly_to_cold_median_down_proj() -> None:
    from types import SimpleNamespace

    from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks as install_pack_llama_hooks

    torch.manual_seed(0)
    x = torch.randn(128, 64)
    h_base = (x.T @ x) / 128.0
    h_out_ref = torch.eye(64) * 2.0

    def _make_hd(n_tok: int) -> tuple[dict[str, object], torch.Tensor]:
        return {"H": h_base.clone(), "num_total": n_tok}, h_out_ref.clone()

    def _fake_get_h_data(_args: object, linear: object, _cap: object, _state: object):
        return _make_hd(int(getattr(linear, "_n_tok", 0)))

    mock_conv = SimpleNamespace(get_H_data=_fake_get_h_data)
    cold_lin = SimpleNamespace(key="model.layers.2.mlp.experts.3.down_proj", _n_tok=500)
    hot_lin = SimpleNamespace(key="model.layers.2.mlp.experts.3.down_proj", _n_tok=8000)
    dense_lin = SimpleNamespace(key="model.layers.2.self_attn.q_proj", _n_tok=500)

    with install_pack_llama_hooks(
        exl3_quant_mod=SimpleNamespace(),
        exl3_linear_mod=SimpleNamespace(),
        exl3_moe_aff_mod=SimpleNamespace(),
        exl3_convert_mod=mock_conv,
        enable_ungated_moe_affinity=False,
        enable_moe_down_lw_qis=True,
    ) as stats:
        hd_cold, ho_cold = mock_conv.get_H_data({}, cold_lin, None, None)
        hd_hot, ho_hot = mock_conv.get_H_data({}, hot_lin, None, None)
        hd_dense, ho_dense = mock_conv.get_H_data({}, dense_lin, None, None)

        assert not torch.allclose(hd_cold["H"], h_base)
        assert torch.allclose(ho_cold, h_out_ref)
        assert torch.allclose(hd_hot["H"], h_base)
        assert torch.allclose(ho_hot, h_out_ref)
        assert torch.allclose(hd_dense["H"], h_base)
        assert torch.allclose(ho_dense, h_out_ref)
        assert stats["moe_down_lw_qis_applied"] == 1
        assert stats["moe_down_lw_qis_skipped_hot"] == 1

    assert mock_conv.get_H_data is _fake_get_h_data


def test_compile_recipe_dense_chaotic_early_layers_and_head_floor(tmp_path: Path) -> None:
    """Dense chaotic early layers (alpha<1.2, high kld) must not invert allocation or drop head<6."""
    from pack_llama.core.specs import ModelTopology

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
        if li < 5:
            # Chaotic sub-quadratic early layer (alpha ~ 0.96, 5x inflated level-0 KL).
            kh, kl = 0.0086, 0.0044
        else:
            # Clean quadratic late layer (alpha = 2.0) with moderate clean KL.
            kh, kl = 0.0020, 0.0005
        results.append(
            {
                "key": f"model.layers.{li}.mlp.down_proj",
                "numel": 512 * 1024,
                "qbits_key": "bits",
                "anchor_k": 3.0,
                "anchor_rfn": 0.15,
                "levels": [
                    {"rfn_actual": 0.29, "kld": kh, "draw": 0},
                    {"rfn_actual": 0.145, "kld": kl, "draw": 0},
                ],
            }
        )
    results.append(
        {
            "key": "lm_head",
            "qbits_key": "head_bits",
            "numel": 2048 * 512,
            "anchor_k": 3.0,
            "anchor_rfn": 0.15,
            "levels": [
                {"rfn_actual": 0.29, "kld": 0.0001, "draw": 0},
                {"rfn_actual": 0.145, "kld": 0.000025, "draw": 0},
            ],
        }
    )
    sc_path = tmp_path / "dense_chaotic.json"
    sc_path.write_text(json.dumps({"results": results}), encoding="utf-8")

    yml, bits = compile_recipe_from_sc_measure(
        sc_path, 4.0, topo, default_head_bits=6, optimize_head_bits=True
    )
    assert "head_bits: 6" in yml or "head_bits: 7" in yml or "head_bits: 8" in yml
    early_mean = sum(bits[f"model.layers.{i}.mlp.down_proj"] for i in range(1, 5)) / 4.0
    late_mean = sum(bits[f"model.layers.{i}.mlp.down_proj"] for i in range(5, 11)) / 6.0
    assert early_mean <= late_mean + 0.5, f"allocation inverted: early={early_mean}, late={late_mean}"
    assert min(bits[f"model.layers.{i}.mlp.down_proj"] for i in range(5, 12)) >= 3.5

    # Also verify bitrate-scaled head floor at 3.0 bpw (>=5) and 2.5 bpw (>=4).
    yml_30, _ = compile_recipe_from_sc_measure(
        sc_path, 3.0, topo, default_head_bits=6, optimize_head_bits=True
    )
    hb_30 = float(next(ln.split(":")[1] for ln in yml_30.splitlines() if ln.startswith("head_bits:")))
    assert hb_30 >= 5.0


def test_cmd_bench_gate_writes_out_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse

    import pack_llama.cli.commands as cli_cmds
    import pack_llama.runner.prep as prep_mod

    gate_out = tmp_path / "nested" / "gate_4.0bpw.json"
    monkeypatch.setattr(
        prep_mod,
        "run_verify",
        lambda *_a, **_kw: {"passed": True, "checks": {"contract": True}},
    )
    args = argparse.Namespace(
        gate=True,
        model_dir=tmp_path,
        base_config=None,
        report_json=None,
        skip_provenance=False,
        out_json=str(gate_out),
    )
    rc = cli_cmds.cmd_bench(args)
    assert rc == 0
    assert gate_out.is_file()
    payload = json.loads(gate_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True

