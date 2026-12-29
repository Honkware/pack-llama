"""Unit tests for Milestone B: GDN 2-sided guard, H_out=I KronRefit, MoE H_out, QEP, and EPTP fixes."""

from __future__ import annotations

import os
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.allocate.eptp import (
    _load_hin_for_key,
    _resolve_hin_for_repack,
    cache_teacher_pre_head_streamed,
    load_teacher_pre_head_cache,
    save_teacher_pre_head_cache,
    should_stream_hf_model,
)
from pack_llama.core.sym_ops import pack_upper_tri, unpack_sym_fast
from pack_llama.encode import _ACTIVE_HOOKS, _TLS, Exl3HookConfig, _try_kron_refit_single
from pack_llama.exl3_adapter.patches_encode import install_exl3_hooks, remove_exl3_hooks
from pack_llama.ldlq.hessian import compute_kronecker_coreq
from pack_llama.yaqa import (
    collect_routed_moe_hout,
    is_gdn_recurrent_in_key,
    pack_sym_gpu,
    run_fast_yaqa_hessians,
)
from pack_llama.yaqa.collector import _collect_yaqa_exl3_fallback


def _make_mock_exl3_module() -> tuple[types.SimpleNamespace, dict[str, int]]:
    calls = {"orig_reg": 0, "orig_refit": 0}

    def _orig_reg(w, su, sv, qa, verbose, h_diag, pb, *a, **kw):
        calls["orig_reg"] += 1
        return True, w, 1.0, su, sv

    def _orig_refit(w, q, h, su, sv, *a, **kw):
        calls["orig_refit"] += 1
        return q, su, sv, 9.9, 9.9

    mod = types.SimpleNamespace(
        had_k=32,
        had_n=32,
        codebook_scale=1.24371088,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(
            x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12
        ),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=_orig_reg,
        refit_scales=_orig_refit,
        refit_scales_batch=lambda w_l, q_l, h_l, su_l, sv_l, *a, **kw: (
            su_l,
            sv_l,
            [9.9] * len(w_l),
        ),
    )
    return mod, calls


def test_is_gdn_recurrent_in_key_classification() -> None:
    assert is_gdn_recurrent_in_key("model.language_model.layers.3.linear_attn.in_proj_qkv")
    assert is_gdn_recurrent_in_key("model.language_model.layers.3.linear_attn.in_proj_z")
    assert is_gdn_recurrent_in_key("layers.0.linear_attn.in_proj_qkv.weight")
    assert is_gdn_recurrent_in_key("layers.0.linear_attn.in_proj_z.safetensors")
    assert is_gdn_recurrent_in_key("gdn_in")

    assert not is_gdn_recurrent_in_key("model.language_model.layers.3.linear_attn.out_proj")
    assert not is_gdn_recurrent_in_key("gdn_out")
    assert not is_gdn_recurrent_in_key("model.layers.0.self_attn.q_proj")
    assert not is_gdn_recurrent_in_key("model.layers.0.mlp.down_proj")


def test_gdn_in_guard_skips_hout_and_runs_identity_kron_refit() -> None:
    torch.manual_seed(11)
    mod, calls = _make_mock_exl3_module()
    cfg = Exl3HookConfig(
        enable_eh14=True,
        enable_kron_refit=True,
        enable_gdn_in_guard=True,
        enable_sign_search=False,
    )
    install_exl3_hooks(cfg, target_module=mod)
    try:
        k_dim, n_dim = 32, 32
        w = torch.randn((k_dim, n_dim), dtype=torch.float32)
        q = w + 0.08 * torch.randn_like(w)
        h = torch.eye(k_dim, dtype=torch.float32)
        h_d = torch.ones((k_dim,), dtype=torch.float32)
        h_d[0] = 2500.0
        su = torch.ones((k_dim, 1), dtype=torch.float32)
        sv = torch.ones((1, n_dim), dtype=torch.float32)
        # Adversarial full 2D off-diagonal H_out that would over-shrink if applied.
        ho_2d = torch.full((n_dim, n_dim), 0.9, dtype=torch.float32)
        ho_2d.fill_diagonal_(100.0)

        qa = {
            "name": "model.layers.2.linear_attn.in_proj_qkv",
            "scaled_hessian": True,
            "H_out": ho_2d,
            "out_hessian_diag": torch.diagonal(ho_2d),
        }
        _app, _w_out, _gs, su_out, sv_out = mod.regularize(w.clone(), su, sv, qa, False, h_d, None)
        assert qa["scaled_hessian"] is True
        assert _TLS.H_out is None
        assert _TLS.out_hessian_diag is None

        # Pollute TLS to confirm gdn_in meta prevents inheriting stale H_out.
        _TLS.H_out = ho_2d
        res = mod.refit_scales(w, q, h, su_out, sv_out)
        assert calls["orig_refit"] == 0
        assert isinstance(res, tuple) and len(res) == 5
        assert res[4] <= res[3] + 1e-6  # monotonic e_after <= e_before under H_out = I
        stats = _ACTIVE_HOOKS[id(mod)]["calls"]
        assert stats["gdn_in_guarded"] == 1
        assert stats["kron_refit_identity"] == 1

        # Verify refit_scales_batch also routes gdn_in to H_out=I Kronecker refit.
        qa_z = {
            "name": "model.layers.2.linear_attn.in_proj_z",
            "scaled_hessian": True,
            "H_out": ho_2d,
        }
        _, _, _, su_z, sv_z = mod.regularize(
            w.clone(), su.clone(), sv.clone(), qa_z, False, h_d, None
        )
        su_b, sv_b, err_b = mod.refit_scales_batch(
            [w], [q], [h], [su_z], [sv_z], shared_H=True, rounds=2
        )
        assert err_b[0] < 9.0
        assert su_b[0].shape == su_z.shape and sv_b[0].shape == sv_z.shape
        assert stats["gdn_in_guarded"] == 2
        assert stats["kron_refit_batch"] == 1
    finally:
        remove_exl3_hooks(target_module=mod)


def test_refit_scales_uses_identity_kron_refit_when_hout_is_none() -> None:
    torch.manual_seed(23)
    mod, calls = _make_mock_exl3_module()
    cfg = Exl3HookConfig(
        enable_eh14=False,
        enable_kron_refit=True,
        enable_sign_search=False,
    )
    install_exl3_hooks(cfg, target_module=mod)
    try:
        k_dim, n_dim = 32, 24
        w = torch.randn((k_dim, n_dim), dtype=torch.float32)
        q = w * 0.85 + 0.05 * torch.randn_like(w)
        h = torch.eye(k_dim, dtype=torch.float32)
        su = torch.ones((k_dim,), dtype=torch.float32)
        sv = torch.ones((n_dim,), dtype=torch.float32)

        # Ensure TLS is completely empty -> ho_eff is None.
        _TLS.H_out = None
        _TLS.out_hessian_diag = None
        _TLS.x_max_abs = None

        res = mod.refit_scales(w, q, h, su, sv)
        assert calls["orig_refit"] == 0
        assert isinstance(res, tuple) and len(res) == 5
        _q_new, su_new, sv_new, e_bef, e_aft = res
        assert e_aft <= e_bef + 1e-6
        # Verify returned scales are exact FP16 representable values.
        assert torch.equal(su_new, su_new.to(torch.float16).to(su_new.dtype))
        assert torch.equal(sv_new, sv_new.to(torch.float16).to(sv_new.dtype))
        assert _ACTIVE_HOOKS[id(mod)]["calls"]["kron_refit_identity"] == 1

        # Stale mismatched TLS H_out should also fall back cleanly to H_out = I instead of stock refit.
        _TLS.out_hessian_diag = torch.ones((99,), dtype=torch.float32)
        res2 = mod.refit_scales(w, q, h, su, sv)
        assert calls["orig_refit"] == 0
        assert res2[4] <= res2[3] + 1e-6
        assert _ACTIVE_HOOKS[id(mod)]["calls"]["kron_refit_identity"] == 2

        # Direct call to _try_kron_refit_single with ho=None succeeds under H_out = I.
        direct = _try_kron_refit_single(w, q, h, su, sv, None, None, rounds=2, active_cfg=cfg)
        assert direct is not None
        assert direct[4] <= direct[3] + 1e-6
    finally:
        remove_exl3_hooks(target_module=mod)


def test_collect_routed_moe_hout_shared_symlinks_swiglu_and_shrinkage(tmp_path: Path) -> None:
    torch.manual_seed(31)
    n_exp, hidden_d, inter_m = 4, 16, 12
    n_tok = 20
    key_prefix = "model.language_model"
    layer_idx = 5

    x_all = torch.randn((n_tok, hidden_d), dtype=torch.float32)
    g_all = torch.randn((n_tok, hidden_d), dtype=torch.float32)
    # Expert 3 gets 0 tokens (cold), expert 2 gets 1 token (low-count), experts 0/1 share the rest.
    topk_idx = torch.zeros((n_tok, 1), dtype=torch.long)
    topk_idx[:10, 0] = 0
    topk_idx[10:19, 0] = 1
    topk_idx[19:, 0] = 2
    topk_w = torch.full((n_tok, 1), 0.7, dtype=torch.float32)

    down_w = [torch.randn((hidden_d, inter_m), dtype=torch.float32) * 0.2 for _ in range(n_exp)]
    gate_w = [torch.randn((inter_m, hidden_d), dtype=torch.float32) * 0.2 for _ in range(n_exp)]
    up_w = [torch.randn((inter_m, hidden_d), dtype=torch.float32) * 0.2 for _ in range(n_exp)]

    # Incremental 2-chunk accumulation with full gate/up H_out enabled (M=12 <= 512).
    st = collect_routed_moe_hout(
        tmp_path,
        layer_idx,
        key_prefix=key_prefix,
        g_mlp=g_all[:8],
        num_experts=n_exp,
        intermediate_size=inter_m,
        x_mlp=x_all[:8],
        topk_idx=topk_idx[:8],
        topk_weights=topk_w[:8],
        down_weights=down_w,
        gate_weights=gate_w,
        up_weights=up_w,
        expert_gateup_full_hout=True,
        shrink_tau=32.0,
        finalize=False,
    )["state"]
    res = collect_routed_moe_hout(
        tmp_path,
        layer_idx,
        key_prefix=key_prefix,
        g_mlp=g_all[8:],
        num_experts=n_exp,
        intermediate_size=inter_m,
        x_mlp=x_all[8:],
        topk_idx=topk_idx[8:],
        topk_weights=topk_w[8:],
        down_weights=down_w,
        gate_weights=gate_w,
        up_weights=up_w,
        expert_gateup_full_hout=True,
        shrink_tau=32.0,
        accum_state=st,
        finalize=True,
    )

    shared_name = f"_shared_layer_{layer_idx}_experts_down.safetensors"
    shared_path = tmp_path / shared_name
    assert shared_path.is_file()
    shared_t = load_file(str(shared_path), device="cpu")
    expected_down = (g_all.T @ g_all) / float(n_tok)
    unpacked_down = unpack_sym_fast(shared_t["hout"], hidden_d, torch.device("cpu"))
    assert torch.allclose(unpacked_down, expected_down, atol=1e-5)
    assert torch.allclose(shared_t["hout_diag"], expected_down.diagonal(), atol=1e-5)

    for e in range(n_exp):
        link = tmp_path / f"{key_prefix}.layers.{layer_idx}.mlp.experts.{e}.down_proj.safetensors"
        assert link.is_symlink()
        assert os.readlink(link) == shared_name
        assert link.resolve() == shared_path.resolve()

    # Exact PyTorch autograd check for SwiGLU pullback on expert 0.
    t0 = torch.nonzero(topk_idx[:, 0] == 0, as_tuple=False).squeeze(-1)
    x0 = x_all[t0]
    g0 = g_all[t0]
    r0 = topk_w[t0, 0:1]
    u0 = (x0 @ gate_w[0].T).detach().requires_grad_(True)
    v0 = (x0 @ up_w[0].T).detach().requires_grad_(True)
    y0 = r0 * ((torch.nn.functional.silu(u0) * v0) @ down_w[0].T)
    y0.backward(g0)
    raw_g0_diag = u0.grad.square().mean(dim=0)
    raw_u0_diag = v0.grad.square().mean(dim=0)

    # Compare against unshrunk raw state stored inside `res["state"]`.
    assert torch.allclose(res["state"]["gate_diag"][0] / 10.0, raw_g0_diag, atol=1e-5)
    assert torch.allclose(res["state"]["up_diag"][0] / 10.0, raw_u0_diag, atol=1e-5)

    # Cold expert 3 (count=0) must equal exact layer-mean diagonal (no zeros/rank deficiency).
    layer_mean_g = res["state"]["gate_diag"].sum(dim=0) / float(n_tok)
    layer_mean_u = res["state"]["up_diag"].sum(dim=0) / float(n_tok)
    e3_g = load_file(
        str(tmp_path / f"{key_prefix}.layers.{layer_idx}.mlp.experts.3.gate_proj.safetensors")
    )
    e3_u = load_file(
        str(tmp_path / f"{key_prefix}.layers.{layer_idx}.mlp.experts.3.up_proj.safetensors")
    )
    assert torch.allclose(e3_g["hout_diag"], layer_mean_g, atol=1e-6)
    assert torch.allclose(e3_u["hout_diag"], layer_mean_u, atol=1e-6)
    assert bool((e3_g["hout_diag"] > 0).all())
    assert "hout" in e3_g and e3_g["hout"].shape == (inter_m * (inter_m + 1) // 2,)

    # Low-count expert 2 (count=1, tau=32) shrinks cleanly toward layer mean.
    lam2 = 1.0 / 33.0
    exp_g2 = lam2 * (res["state"]["gate_diag"][2] / 1.0) + (1.0 - lam2) * layer_mean_g
    e2_g = load_file(
        str(tmp_path / f"{key_prefix}.layers.{layer_idx}.mlp.experts.2.gate_proj.safetensors")
    )
    assert torch.allclose(e2_g["hout_diag"], exp_g2, atol=1e-6)

    # When intermediate_size > 512, full gate/up hout MUST NOT be allocated even if requested.
    big_dir = tmp_path / "big_m"
    big_res = collect_routed_moe_hout(
        big_dir,
        0,
        key_prefix=key_prefix,
        g_mlp=torch.randn((2, 8)),
        num_experts=2,
        intermediate_size=640,
        down_weights=torch.randn((2, 8, 640)),
        expert_gateup_full_hout=True,
        finalize=True,
    )
    assert big_res["full_gateup"] is False
    big_g0 = load_file(str(big_dir / f"{key_prefix}.layers.0.mlp.experts.0.gate_proj.safetensors"))
    assert "hout" not in big_g0 and big_g0["hout_diag"].shape == (640,)


def test_run_fast_yaqa_hessians_hf_moe_and_exl3_fallback(tmp_path: Path) -> None:
    torch.manual_seed(41)

    class _DummyExpert(torch.nn.Module):
        def __init__(self, d: int, m: int) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, m, bias=False)
            self.up_proj = torch.nn.Linear(d, m, bias=False)
            self.down_proj = torch.nn.Linear(m, d, bias=False)

    class _DummyMoEMLP(torch.nn.Module):
        def __init__(self, d: int, m: int, e: int) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = torch.nn.Linear(d, e, bias=False)
            self.experts = torch.nn.ModuleList([_DummyExpert(d, m) for _ in range(e)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.gate(x)
            tw, ti = torch.topk(torch.softmax(logits, dim=-1), k=self.top_k, dim=-1)
            out = torch.zeros_like(x)
            for b in range(x.shape[0]):
                for s in range(x.shape[1]):
                    for k in range(self.top_k):
                        ei = int(ti[b, s, k].item())
                        ex = self.experts[ei]
                        h = torch.nn.functional.silu(ex.gate_proj(x[b, s])) * ex.up_proj(x[b, s])
                        out[b, s] = out[b, s] + tw[b, s, k] * ex.down_proj(h)
            return out

    class _DummyLayer(torch.nn.Module):
        def __init__(self, d: int, m: int, e: int) -> None:
            super().__init__()
            self.linear_attn = types.SimpleNamespace()
            self.in_proj_qkv = torch.nn.Linear(d, d, bias=False)
            self.out_proj = torch.nn.Linear(d, d, bias=False)
            self.mlp = _DummyMoEMLP(d, m, e)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.out_proj(self.in_proj_qkv(x)) + self.mlp(x)

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(32, 8)
            self.model = types.SimpleNamespace()
            self.layers = torch.nn.ModuleList([_DummyLayer(8, 6, 3)])
            self.lm_head = torch.nn.Linear(8, 32, bias=False)

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.embed(input_ids)
            h = self.layers[0](h)
            return types.SimpleNamespace(logits=self.lm_head(h))

    hf_model = _DummyModel()
    fake_yh = types.SimpleNamespace(
        load_rows=lambda ns: [torch.tensor([[1, 2, 3, 4]], dtype=torch.long)],
        load_model=lambda ns, devs: hf_model,
        find_targets=lambda ns, m: (
            {
                "model.layers.0.linear_attn.in_proj_qkv": (
                    "model.layers.0.linear_attn.in_proj_qkv",
                    hf_model.layers[0].in_proj_qkv,
                ),
                "model.layers.0.linear_attn.out_proj": (
                    "model.layers.0.linear_attn.out_proj",
                    hf_model.layers[0].out_proj,
                ),
                "model.layers.0.mlp.experts.0.down_proj": (
                    "model.layers.0.mlp.experts.0.down_proj",
                    hf_model.layers[0].mlp.experts[0].down_proj,
                ),
            },
            hf_model.layers[0],
            hf_model.layers[0],
            hf_model.lm_head,
        ),
    )

    out_hf = tmp_path / "hf_out"
    with (
        patch("pack_llama.yaqa.collector._import_yaqa_hessians", return_value=fake_yh),
        patch(
            "pack_llama.yaqa.collector._discover_hf_moe_blocks",
            return_value=[("model", 0, hf_model.layers[0].mlp)],
        ),
        patch("pack_llama.yaqa.collector.torch.cuda.Stream", side_effect=lambda **kw: None),
    ):
        n_saved = run_fast_yaqa_hessians(
            tmp_path,
            tmp_path / "cal.safetensors",
            out_hf,
            devices=[],
            skip_gdn_in_hout=True,
            collect_moe_experts=True,
            grad_ckpt=False,
        )

    assert n_saved > 0
    # GDN recurrent in_proj_qkv MUST be skipped; out_proj MUST be saved.
    assert not (out_hf / "model.layers.0.linear_attn.in_proj_qkv.safetensors").exists()
    assert (out_hf / "model.layers.0.linear_attn.out_proj.safetensors").is_file()
    # Shared MoE down_proj + relative symlinks + per-expert gate/up MUST exist.
    assert (out_hf / "_shared_layer_0_experts_down.safetensors").is_file()
    for e in range(3):
        dl = out_hf / f"model.layers.0.mlp.experts.{e}.down_proj.safetensors"
        assert dl.is_symlink() and os.readlink(dl) == "_shared_layer_0_experts_down.safetensors"
        assert (out_hf / f"model.layers.0.mlp.experts.{e}.gate_proj.safetensors").is_file()
        assert (out_hf / f"model.layers.0.mlp.experts.{e}.up_proj.safetensors").is_file()

    # ExLlamaV3 fallback path when transformers lacks the model class (in_out layout).
    class _ExlLin:
        def __init__(self, key: str, d_in: int, d_out: int) -> None:
            self.key = key
            self.inner = types.SimpleNamespace(
                weight=torch.randn((d_in, d_out), dtype=torch.float32) * 0.2
            )

    class _ExlBlock:
        def __init__(self, idx: int) -> None:
            self.key = f"model.language_model.layers.{idx}"
            self.mlp = types.SimpleNamespace(
                top_k=2,
                routing_gate=_ExlLin(f"{self.key}.mlp.gate", 8, 3),
                gates=[_ExlLin(f"{self.key}.mlp.experts.{e}.gate_proj", 8, 6) for e in range(3)],
                ups=[_ExlLin(f"{self.key}.mlp.experts.{e}.up_proj", 8, 6) for e in range(3)],
                downs=[_ExlLin(f"{self.key}.mlp.experts.{e}.down_proj", 6, 8) for e in range(3)],
            )
            self.attn = types.SimpleNamespace(o_proj=_ExlLin(f"{self.key}.self_attn.o_proj", 8, 8))

    exl_block = _ExlBlock(0)
    exl_head = _ExlLin("lm_head", 8, 16)
    exl_model = types.SimpleNamespace(
        modules=[exl_block, exl_head],
        logit_layer_idx=1,
        forward_modules=lambda ids, layer_inputs: (
            layer_inputs.__setitem__(0, torch.randn((1, ids.shape[-1], 8))),
            torch.randn((1, ids.shape[-1], 8)),
        )[1],
    )
    out_exl = tmp_path / "exl_out"
    saved_exl = _collect_yaqa_exl3_fallback(
        tmp_path,
        [torch.tensor([[0, 1, 2]], dtype=torch.long)],
        out_exl,
        devices=[],
        collect_moe_experts=True,
        exl3_model=exl_model,
    )
    assert saved_exl >= 7
    assert (out_exl / "_shared_layer_0_experts_down.safetensors").is_file()
    assert (out_exl / "model.language_model.layers.0.self_attn.o_proj.safetensors").is_file()
    for e in range(3):
        dl = out_exl / f"model.language_model.layers.0.mlp.experts.{e}.down_proj.safetensors"
        assert dl.is_symlink() and os.readlink(dl) == "_shared_layer_0_experts_down.safetensors"


def test_qep_coreq_wiring_in_encode_hooks() -> None:
    torch.manual_seed(55)
    d_in, d_out, n_tok = 32, 32, 64
    w = torch.randn((d_in, d_out), dtype=torch.float32)
    x_bf16 = torch.randn((n_tok, d_in), dtype=torch.float32)
    x_q = x_bf16 + 0.25 * torch.randn_like(x_bf16)
    ho = torch.linspace(0.5, 2.5, d_out, dtype=torch.float32)
    h_d = torch.ones((d_in,), dtype=torch.float32)
    su = torch.ones((d_in, 1), dtype=torch.float32)
    sv = torch.ones((1, d_out), dtype=torch.float32)

    w_corr, _alpha_kl, _h_qq = compute_kronecker_coreq(x_q, x_bf16, w, ho, sigma_reg=0.025)
    expected_attn = w + 0.5 * (w_corr - w)
    expected_mlp = w + 0.15 * (w_corr - w)

    # Disabled by default -> weight untouched.
    mod_off, _ = _make_mock_exl3_module()
    install_exl3_hooks(
        Exl3HookConfig(enable_eh14=False, enable_sign_search=False, enable_qep=False),
        target_module=mod_off,
    )
    try:
        _, w_off, _, _, _ = mod_off.regularize(
            w.clone(),
            su,
            sv,
            {"role": "attn_q", "X_q": x_q, "X_bf16": x_bf16, "H_out": ho},
            False,
            h_d,
            None,
        )
        assert torch.allclose(w_off, w, atol=1e-7)
    finally:
        remove_exl3_hooks(target_module=mod_off)

    # Opt-in enabled -> exact role-scaled CoreQ for attention (0.5) and MLP (0.15).
    mod_on, _ = _make_mock_exl3_module()
    install_exl3_hooks(
        Exl3HookConfig(
            enable_eh14=False,
            enable_sign_search=False,
            enable_qep=True,
            qep_alpha_attn=0.5,
            qep_alpha_mlp=0.15,
        ),
        target_module=mod_on,
    )
    try:
        _, w_attn, _, _, _ = mod_on.regularize(
            w.clone(),
            su,
            sv,
            {"role": "attn_q", "X_q": x_q, "X_bf16": x_bf16, "H_out": ho},
            False,
            h_d,
            None,
        )
        _, w_mlp, _, _, _ = mod_on.regularize(
            w.clone(),
            su,
            sv,
            {"role": "mlp_down", "X_q": x_q, "X_bf16": x_bf16, "H_out": ho},
            False,
            h_d,
            None,
        )
        assert torch.allclose(w_attn, expected_attn, atol=1e-5)
        assert torch.allclose(w_mlp, expected_mlp, atol=1e-5)
        assert _ACTIVE_HOOKS[id(mod_on)]["calls"]["qep_coreq"] == 2

        # Missing dual calibration buffers -> safe no-op.
        _, w_noop, _, _, _ = mod_on.regularize(
            w.clone(), su, sv, {"role": "attn_q"}, False, h_d, None
        )
        assert torch.allclose(w_noop, w, atol=1e-7)
    finally:
        remove_exl3_hooks(target_module=mod_on)
        _TLS.H_out = None
        _TLS.out_hessian_diag = None
        _TLS.x_max_abs = None


def test_eptp_full_2d_hin_and_streamed_teacher_cache(tmp_path: Path) -> None:
    torch.manual_seed(61)
    d = 16
    a = torch.randn((d, d), dtype=torch.float32)
    h_full = a.T @ a + 0.1 * torch.eye(d)

    # Priority 1: packed upper-tri `hin` from hessians_dir.
    hdir = tmp_path / "hess"
    hdir.mkdir()
    packed = pack_upper_tri(h_full)
    save_file({"hin": packed}, str(hdir / "layers.0.mlp.down_proj.safetensors"))
    loaded_h = _load_hin_for_key(hdir, "layers.0.mlp.down_proj", expected_dim=d)
    assert loaded_h is not None
    assert torch.allclose(loaded_h, h_full, atol=1e-5)
    resolved_disk = _resolve_hin_for_repack(
        "layers.0.mlp.down_proj",
        d,
        x_sq_acc={"layers.0.mlp.down_proj": torch.ones(d)},
        x_obs={"layers.0.mlp.down_proj": 1},
        hessians_dir=hdir,
    )
    assert torch.allclose(resolved_disk, h_full, atol=1e-5)

    # Priority 2: online accumulated full 2D H_in (must NOT discard off-diagonals).
    off_diag = h_full * 4.0
    resolved_online = _resolve_hin_for_repack(
        "layers.1.mlp.down_proj",
        d,
        h_in_acc={"layers.1.mlp.down_proj": off_diag},
        h_in_obs={"layers.1.mlp.down_proj": 4},
        x_sq_acc={"layers.1.mlp.down_proj": torch.ones(d)},
        x_obs={"layers.1.mlp.down_proj": 1},
        hessians_dir=hdir,
    )
    assert torch.allclose(resolved_online, h_full, atol=1e-5)
    assert not torch.allclose(resolved_online, torch.diag(torch.diagonal(resolved_online)))

    # Priority 3: diagonal fallback only when neither full 2D source exists.
    resolved_diag = _resolve_hin_for_repack(
        "layers.2.mlp.down_proj",
        d,
        x_sq_acc={"layers.2.mlp.down_proj": torch.arange(1, d + 1, dtype=torch.float32) * 2.0},
        x_obs={"layers.2.mlp.down_proj": 2},
    )
    assert torch.allclose(
        resolved_diag, torch.diag(torch.arange(1, d + 1, dtype=torch.float32)), atol=1e-6
    )

    # Teacher pre-head cache round-trip + streamed block offloader exact match.
    class _ToyBlock(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
            return x + torch.nn.functional.gelu(self.lin(x))

    class _ToyLM(torch.nn.Module):
        def __init__(self, vocab: int, dim: int, n_layers: int) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(vocab, dim)
            self.model.layers = torch.nn.ModuleList([_ToyBlock(dim) for _ in range(n_layers)])
            self.model.norm = torch.nn.LayerNorm(dim)

        def forward_ref(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.model.embed_tokens(ids)
            for lyr in self.model.layers:
                h = lyr(h)
            return self.model.norm(h)

    toy = _ToyLM(24, 16, 3).eval()
    batches = [torch.tensor([[1, 2, 3, 4]]), torch.tensor([[5, 6, 7, 8]])]
    with torch.no_grad():
        ref_h = [toy.forward_ref(b).to(torch.float16).cpu() for b in batches]

    from pack_llama.polish import StreamedBlockOffloader

    off = StreamedBlockOffloader(list(toy.model.layers), torch.device("cpu"), min_offload_bytes=0)
    streamed_h = cache_teacher_pre_head_streamed(
        toy, batches, device=torch.device("cpu"), offloader=off
    )
    assert off.max_resident_blocks <= 1
    assert len(streamed_h) == len(ref_h)
    for sh, rh in zip(streamed_h, ref_h, strict=True):
        assert torch.allclose(sh, rh, atol=1e-3)

    cache_file = tmp_path / "teacher_pre_head.pt"
    save_teacher_pre_head_cache(cache_file, streamed_h[:1], streamed_h[1:])
    loaded = load_teacher_pre_head_cache(cache_file)
    assert loaded is not None
    assert torch.equal(loaded[0][0], streamed_h[0])
    assert torch.equal(loaded[1][0], streamed_h[1])

    # should_stream_hf_model returns False on CPU and compares bytes vs VRAM on CUDA.
    assert should_stream_hf_model(tmp_path, torch.device("cpu")) is False
    model_dir = tmp_path / "ref_ckpt"
    model_dir.mkdir()
    save_file(
        {"w": torch.zeros((2048, 1024), dtype=torch.float32)}, str(model_dir / "model.safetensors")
    )
    with (
        patch("pack_llama.allocate.eptp.torch.cuda.is_available", return_value=True),
        patch(
            "pack_llama.allocate.eptp.torch.cuda.mem_get_info",
            return_value=(4 * 1024**2, 16 * 1024**2),
        ),
    ):
        assert should_stream_hf_model(model_dir, torch.device("cuda:0"), headroom_gb=0.0) is True
    with (
        patch("pack_llama.allocate.eptp.torch.cuda.is_available", return_value=True),
        patch(
            "pack_llama.allocate.eptp.torch.cuda.mem_get_info",
            return_value=(64 * 1024**2, 128 * 1024**2),
        ),
    ):
        assert should_stream_hf_model(model_dir, torch.device("cuda:0"), headroom_gb=0.0) is False


def test_pack_sym_gpu_and_gdn_guard_no_em_dashes() -> None:
    # Verify pack_sym_gpu works on small CPU tensor and owned source files contain zero em dashes.
    mat = torch.eye(8, dtype=torch.float32)
    assert pack_sym_gpu(mat).shape == (36,)
    repo = Path(__file__).resolve().parents[1]
    mdash_entity = "&" + "mdash;"
    for rel in (
        "src/pack_llama/yaqa/collector.py",
        "src/pack_llama/exl3_adapter/patches_encode.py",
        "src/pack_llama/allocate/eptp.py",
        "tests/test_yaqa_qep.py",
    ):
        text = (repo / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found em dash in {rel}"
        assert mdash_entity not in text, f"Found {mdash_entity} in {rel}"


def test_pack_sym_gpu_sets_cuda_device_and_autodetects_moe_prefix(tmp_path: Path) -> None:
    import contextlib

    import pack_llama.yaqa as yf
    import pack_llama.yaqa.collector as yf_col
    import pack_llama.yaqa.syrk as yf_syrk

    # 1. Confirm Triton launch in pack_sym_gpu enters torch.cuda.device(mat.device).
    entered: list[object] = []

    @contextlib.contextmanager
    def _fake_cuda_dev(dev: object):
        entered.append(dev)
        yield

    class _FakeKernel:
        def __getitem__(self, _grid):
            def _launch(*_args, **_kwargs):
                assert len(entered) == 1, "kernel must launch inside torch.cuda.device(mat.device)"

            return _launch

    class _FakeCudaMat:
        shape = (4, 4)
        is_cuda = True
        device = torch.device("cuda:1")

        def contiguous(self):
            return self

    fake_triton = types.SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b)
    with (
        patch.object(yf_syrk, "_HAS_TRITON", True),
        patch.object(yf_syrk, "triton", fake_triton),
        patch.object(yf_syrk, "_pack_sym_kernel", _FakeKernel(), create=True),
        patch.object(yf_syrk.torch.cuda, "device", _fake_cuda_dev),
        patch.object(yf_syrk.torch, "empty", return_value=torch.zeros((10,), dtype=torch.float32)),
    ):
        yf.pack_sym_gpu(_FakeCudaMat())  # type: ignore[arg-type]
    assert entered == [torch.device("cuda:1")]

    # 2. Confirm collect_yaqa_1pass auto-detects `model.language_model` from dense checkpoint keys.
    class _ToyExpert(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(4, 4, bias=False)
            self.up_proj = torch.nn.Linear(4, 4, bias=False)
            self.down_proj = torch.nn.Linear(4, 4, bias=False)

    class _ToyMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 1
            self.gate = torch.nn.Linear(4, 2, bias=False)
            self.experts = torch.nn.ModuleList([_ToyExpert(), _ToyExpert()])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.out_proj = torch.nn.Linear(4, 4, bias=False)
            self.mlp = _ToyMoE()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_proj(x) + self.mlp(x)

    class _ToyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.layers = torch.nn.ModuleList([_ToyLayer()])
            self.lm_head = torch.nn.Linear(4, 8, bias=False)

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            return types.SimpleNamespace(logits=self.lm_head(self.layers[0](self.embed(input_ids))))

    toy = _ToyLM()
    fake_yh = types.SimpleNamespace(
        load_rows=lambda _ns: [torch.tensor([[0, 1]], dtype=torch.long)],
        load_model=lambda _ns, _devs: toy,
        find_targets=lambda _ns, _m: (
            {
                "model.layers.0.linear_attn.out_proj": (
                    "model.language_model.layers.0.linear_attn.out_proj",
                    toy.layers[0].out_proj,
                ),
            },
            toy.layers[0],
            toy.layers[0],
            toy.lm_head,
        ),
    )
    out_dir = tmp_path / "prefix_out"
    seen_prefixes: list[str | None] = []
    orig_discover = yf_col._discover_hf_moe_blocks

    def _spy_discover(m, *, key_prefix=None):
        seen_prefixes.append(key_prefix)
        return [(key_prefix or "model", 0, toy.layers[0].mlp)]

    with (
        patch.object(yf_col, "_import_yaqa_hessians", return_value=fake_yh),
        patch.object(yf_col, "_discover_hf_moe_blocks", side_effect=_spy_discover),
    ):
        assert orig_discover is not None
        yf.collect_yaqa_1pass(
            tmp_path,
            tmp_path / "cal.safetensors",
            out_dir,
            devices=[],
            collect_moe_experts=True,
            model_key_prefix=None,
            grad_ckpt=False,
        )
    assert seen_prefixes == ["model.language_model"]
    assert (out_dir / "model.language_model.layers.0.linear_attn.out_proj.safetensors").is_file()
    assert (
        out_dir / "model.language_model.layers.0.mlp.experts.0.down_proj.safetensors"
    ).is_symlink()
    assert (out_dir / "model.language_model.layers.0.mlp.experts.0.gate_proj.safetensors").is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
