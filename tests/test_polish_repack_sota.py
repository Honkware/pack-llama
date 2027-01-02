"""Unit tests for 8K tiled Skewed-FKL, lm_head polish, Fisher/CD ULP snap, and Stage-5.5 EPTP fixes."""

from __future__ import annotations

import inspect
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.allocate import eptp as eptp_mod
from pack_llama.polish.autograd import evaluate_polish_rollback
from pack_llama.polish.loss_stream import run_unified_chunked_skewed_fkl
from pack_llama.polish.surgery_hf import _ScaledFrozenLinear
from pack_llama.polish.tiled_fkl import (
    compute_token_tile_size,
    eval_student_head_kl_per_token,
    run_token_tiled_skewed_fkl,
    student_head_tiled_skewed_fkl_backward,
    token_tiled_skewed_fkl,
)
from pack_llama.polish.trunk_runtime import (
    build_polish_diagnostics,
    build_polish_optimizer_and_scheduler,
)
from pack_llama.polish.trunk_surgery import apply_exl3_decoder_surgery
from pack_llama.polish.ulp_snap import (
    apply_post_polish_ulp_snap,
    coupled_su_ulp_cd,
    fisher_ulp_snap,
)


def test_token_tiled_skewed_fkl_parity_with_chunked() -> None:
    torch.manual_seed(7)
    n_tok, d_model, vocab = 24, 16, 64
    hs = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.5
    ht = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.5
    lm_w = torch.randn((vocab, d_model), dtype=torch.float32) * 0.3
    tw = torch.rand((n_tok,), dtype=torch.float32) + 0.1
    onq_w = torch.rand((n_tok,), dtype=torch.float32) * 0.05

    loss_ref, grad_ref = run_unified_chunked_skewed_fkl(
        hs,
        ht,
        lm_w,
        token_weights=tw,
        alpha=0.1,
        chunk_size=16,
        output_multiplier=1.2,
        final_logit_softcapping=15.0,
        huber_delta=0.5,
        conf_gamma=0.25,
        off_scale=0.8,
        onq_weights=onq_w,
        need_grad=True,
    )
    loss_tiled, grad_tiled = run_token_tiled_skewed_fkl(
        hs,
        ht,
        lm_w,
        token_weights=tw,
        alpha=0.1,
        token_tile=7,
        output_multiplier=1.2,
        final_logit_softcapping=15.0,
        huber_delta=0.5,
        conf_gamma=0.25,
        off_scale=0.8,
        onq_weights=onq_w,
        need_grad=True,
        use_cuda_kernel=False,
    )
    assert grad_ref is not None and grad_tiled is not None
    assert torch.allclose(loss_tiled, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grad_tiled, grad_ref, atol=1e-5, rtol=1e-5)

    # Autograd wrapper parity
    hs_ag = hs.clone().requires_grad_(True)
    loss_ag = token_tiled_skewed_fkl(
        hs_ag,
        ht,
        lm_w,
        token_weights=tw,
        alpha=0.1,
        token_tile=7,
        output_multiplier=1.2,
        final_logit_softcapping=15.0,
        huber_delta=0.5,
        conf_gamma=0.25,
        onq_frac=0.2,
        onq_weights=onq_w,
        use_cuda_kernel=False,
    )
    loss_ag.backward()
    assert hs_ag.grad is not None
    assert torch.allclose(loss_ag.detach(), loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(hs_ag.grad, grad_ref, atol=1e-5, rtol=1e-5)

    # Per-token eval parity
    kl_ref, _ = run_unified_chunked_skewed_fkl(
        hs, ht, lm_w, alpha=0.0, chunk_size=16, need_grad=False, return_per_token=True
    )
    kl_tiled, _ = run_token_tiled_skewed_fkl(
        hs,
        ht,
        lm_w,
        alpha=0.0,
        token_tile=7,
        need_grad=False,
        return_per_token=True,
        use_cuda_kernel=False,
    )
    assert torch.allclose(kl_tiled, kl_ref, atol=1e-5, rtol=1e-5)


def test_compute_token_tile_size_respects_vram_budget() -> None:
    t_152k = compute_token_tile_size(152064, token_tile=512, max_vram_gib=0.85)
    assert 16 <= t_152k <= 512
    assert (12 * t_152k * 152064) <= int(0.9 * (1024**3))

    t_262k = compute_token_tile_size(262144, token_tile=512, max_vram_gib=0.85)
    assert 16 <= t_262k <= 512
    assert (12 * t_262k * 262144) <= int(0.9 * (1024**3))


def test_student_head_tiled_skewed_fkl_backward_and_eval_parity() -> None:
    torch.manual_seed(11)
    n_tok, d_model, vocab = 20, 12, 48
    hs = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.4
    ht = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.4
    w_t = torch.randn((vocab, d_model), dtype=torch.float32) * 0.3

    w_unit = w_t.clone()
    svh = torch.ones((vocab,), dtype=torch.float32) * 1.05
    suh = torch.ones((d_model,), dtype=torch.float32) * 0.95
    head_tiled = _ScaledFrozenLinear(w_unit.clone(), svh.clone(), suh.clone(), train_suh=True)
    head_ref = _ScaledFrozenLinear(w_unit.clone(), svh.clone(), suh.clone(), train_suh=True)

    # Tiled path
    hs1 = hs.clone().requires_grad_(True)
    loss_t, grad_h = student_head_tiled_skewed_fkl_backward(
        hs1,
        ht,
        head_tiled,
        w_t,
        loss_scale=0.5,
        alpha=0.1,
        token_tile=16,
        use_cuda_kernel=False,
    )
    hs1.backward(grad_h)

    # Reference full autograd path
    hs2 = hs.clone().requires_grad_(True)
    z_s = head_ref(hs2).float()
    z_t = (ht @ w_t.T).float()
    log_q = torch.log_softmax(z_s, dim=-1)
    log_p = torch.log_softmax(z_t, dim=-1)
    p = torch.exp(log_p)
    q = torch.exp(log_q)
    mix = (0.1 * p + 0.9 * q).clamp(min=1e-12)
    loss_r = (p * (log_p - torch.log(mix))).sum(dim=-1).mean()
    (loss_r * 0.5).backward()

    assert torch.allclose(loss_t, loss_r.detach(), atol=1e-5, rtol=1e-5)
    assert hs1.grad is not None and hs2.grad is not None
    assert torch.allclose(hs1.grad, hs2.grad, atol=1e-5, rtol=1e-5)
    assert head_tiled.svh_delta.grad is not None and head_ref.svh_delta.grad is not None
    assert torch.allclose(head_tiled.svh_delta.grad, head_ref.svh_delta.grad, atol=1e-5, rtol=1e-5)
    assert head_tiled.suh_delta is not None and head_ref.suh_delta is not None
    assert head_tiled.suh_delta.grad is not None and head_ref.suh_delta.grad is not None
    assert torch.allclose(head_tiled.suh_delta.grad, head_ref.suh_delta.grad, atol=2e-4, rtol=2e-3)

    # Eval per-token KL parity
    kl_eval = eval_student_head_kl_per_token(
        hs, ht, head_tiled, w_t, token_tile=16, use_cuda_kernel=False
    )
    kl_ref = (p * (log_p - log_q)).sum(dim=-1).detach()
    assert torch.allclose(kl_eval, kl_ref, atol=1e-5, rtol=1e-5)


def test_student_head_padded_vocab_matches_unpadded_ref() -> None:
    torch.manual_seed(23)
    n_tok, d_model, vocab, padded_vocab = 16, 12, 44, 64
    hs = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.4
    ht = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.4
    w_t = torch.randn((vocab, d_model), dtype=torch.float32) * 0.3

    w_pad = torch.cat(
        [w_t, torch.randn((padded_vocab - vocab, d_model), dtype=torch.float32) * 5.0], dim=0
    )
    svh_unpad = torch.ones((vocab,), dtype=torch.float32) * 1.03
    svh_pad = torch.cat(
        [svh_unpad, torch.ones((padded_vocab - vocab,), dtype=torch.float32) * 1.7], dim=0
    )
    suh = torch.ones((d_model,), dtype=torch.float32) * 0.97

    head_unpad = _ScaledFrozenLinear(w_t.clone(), svh_unpad.clone(), suh.clone(), train_suh=True)
    head_pad = _ScaledFrozenLinear(w_pad.clone(), svh_pad.clone(), suh.clone(), train_suh=True)

    loss_u, grad_hu = student_head_tiled_skewed_fkl_backward(
        hs.clone().requires_grad_(True), ht, head_unpad, w_t, token_tile=8, use_cuda_kernel=False
    )
    loss_p, grad_hp = student_head_tiled_skewed_fkl_backward(
        hs.clone().requires_grad_(True), ht, head_pad, w_t, token_tile=8, use_cuda_kernel=False
    )
    assert torch.allclose(loss_p, loss_u, atol=1e-5, rtol=1e-5)
    assert torch.allclose(grad_hp, grad_hu, atol=1e-5, rtol=1e-5)
    assert head_unpad.svh_delta.grad is not None and head_pad.svh_delta.grad is not None
    assert torch.allclose(
        head_pad.svh_delta.grad[:vocab], head_unpad.svh_delta.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.all(head_pad.svh_delta.grad[vocab:] == 0.0)

    kl_u = eval_student_head_kl_per_token(
        hs, ht, head_unpad, w_t, token_tile=8, use_cuda_kernel=False
    )
    kl_p = eval_student_head_kl_per_token(
        hs, ht, head_pad, w_t, token_tile=8, use_cuda_kernel=False
    )
    assert torch.allclose(kl_p, kl_u, atol=1e-5, rtol=1e-5)


def test_fisher_ulp_snap_and_coupled_su_ulp_cd() -> None:
    # 1. 2nd-order Fisher protects high-curvature coordinate vs flat-curvature descent flip.
    # FP16 midpoint between 1.0 and 1.0009765625 is 1.00048828125; 1.00040 is closer to 1.0.
    x = torch.tensor([1.00040, 1.00040], dtype=torch.float32)
    g = torch.tensor([-0.01, -0.01], dtype=torch.float32)
    h = torch.tensor([1e-6, 1e6], dtype=torch.float32)  # coord 0 flat, coord 1 huge curvature
    snapped_f16 = fisher_ulp_snap(x, g, h, target_dtype=torch.float16, midpoint_band=0.5)
    assert snapped_f16.dtype == torch.float16
    assert float(snapped_f16[0].item()) > float(snapped_f16[1].item())

    # BF16 support
    snapped_bf16 = fisher_ulp_snap(x, g, h, target_dtype=torch.bfloat16, midpoint_band=0.5)
    assert snapped_bf16.dtype == torch.bfloat16

    # 2. Coupled suh/svh ULP CD cancels relative scale drift across the bilinear pair.
    torch.manual_seed(23)
    su = torch.full((64,), 1.0004, dtype=torch.float32)  # rounds down in FP16 (-0.04% drift)
    sv = torch.full((64,), 1.0004, dtype=torch.float32)
    su_naive = su.to(torch.float16).float()
    sv_naive = sv.to(torch.float16).float()
    err_naive = abs(float((su_naive.mean() * sv_naive.mean() - su.mean() * sv.mean()).item()))

    su_cd, sv_cd = coupled_su_ulp_cd(
        su,
        sv,
        fisher_suh=torch.ones_like(su),
        fisher_svh=torch.ones_like(sv),
        suh_dtype=torch.float16,
        svh_dtype=torch.float16,
        cd_rounds=2,
        coupling_weight=2.0,
    )
    err_cd = abs(float((su_cd.float().mean() * sv_cd.float().mean() - su.mean() * sv.mean()).item()))
    assert err_cd < err_naive

    # 3. Ablatable ulp_snap_mode="off" is a no-op.
    kept, exported, kld_out, _ = apply_post_polish_ulp_snap(
        trainable=[],
        best_state={},
        snap_grads={},
        snap_fisher={},
        after_kld={"mean": 0.1, "med": 0.05, "p99": 0.5},
        general_before_kld=None,
        general_after_kld=None,
        eval_val_fn=lambda: {"mean": 0.1, "med": 0.05, "p99": 0.5},
        eval_general_fn=None,
        ulp_snap_mode="off",
    )
    assert kept is False
    assert exported == {}
    assert kld_out["mean"] == pytest.approx(0.1)


def test_trunk_surgery_lm_head_ablatable_and_qk_norm_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _ToyNorm(torch.nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(16, 16, bias=False)
            self.lm_head = torch.nn.Linear(16, 16, bias=False)
            self.norm = _ToyNorm(16)
            self.qk_norm = _ToyNorm(16)

    shard = tmp_path / "model.safetensors"
    tensors = {
        "proj.trellis": torch.zeros((1, 1, 64), dtype=torch.int16),
        "proj.suh": torch.ones(16, dtype=torch.float16),
        "proj.svh": torch.ones(16, dtype=torch.float16),
        "lm_head.trellis": torch.zeros((1, 1, 64), dtype=torch.int16),
        "lm_head.suh": torch.ones(16, dtype=torch.float16),
        "lm_head.svh": torch.ones(16, dtype=torch.float16),
        "norm.weight": torch.ones(16, dtype=torch.float16),
        "qk_norm.weight": torch.ones(16, dtype=torch.float16),
    }
    save_file(tensors, str(shard))
    shard_map = {k: "model.safetensors" for k in tensors}

    monkeypatch.setattr(
        "pack_llama.polish.trunk_surgery._reconstruct_exl3_unit_weight",
        lambda trellis, suh, **kw: torch.eye(16, dtype=torch.float16),
    )

    m_with = _ToyModel()
    tr_with, _ = apply_exl3_decoder_surgery(
        teacher=m_with,
        root=tmp_path,
        shard_map=shard_map,
        dev=torch.device("cpu"),
        bits=3.0,
        use_compressed_exl3=False,
        use_stream=False,
        slice_cols=None,
        eff_slice_cols=16,
        polish_suh=True,
        polish_norms=True,
        polish_bias=False,
        polish_lm_head=True,
    )
    keys_with = {k for k, *_ in tr_with}
    assert "lm_head.suh" in keys_with
    assert "lm_head.svh" in keys_with
    assert "norm.weight" in keys_with
    assert "qk_norm.weight" not in keys_with

    m_without = _ToyModel()
    tr_without, _ = apply_exl3_decoder_surgery(
        teacher=m_without,
        root=tmp_path,
        shard_map=shard_map,
        dev=torch.device("cpu"),
        bits=3.0,
        use_compressed_exl3=False,
        use_stream=False,
        slice_cols=None,
        eff_slice_cols=16,
        polish_suh=True,
        polish_norms=True,
        polish_bias=False,
        polish_lm_head=False,
    )
    keys_without = {k for k, *_ in tr_without}
    assert "lm_head.suh" not in keys_without
    assert "lm_head.svh" not in keys_without
    assert "proj.suh" in keys_without


def test_high_bpw_lr_scaling_rollback_and_diagnostics() -> None:
    p4 = torch.nn.Parameter(torch.zeros(4))
    p6 = torch.nn.Parameter(torch.zeros(4))
    trainable = [
        ("layer.0.svh", p4, lambda: p4, torch.float16, True, 4.0, torch.ones(4)),
        ("layer.1.svh", p6, lambda: p6, torch.float16, True, 6.0, torch.ones(4)),
    ]
    # Schedule-derived eff_lr at 4.0 bpw must NOT be double-attenuated by 2^(-(4.0 - 2.5)).
    opt, _sched, lr_min, lr_max = build_polish_optimizer_and_scheduler(
        trainable,
        bits=4.0,
        eff_lr=3.5e-4,
        lr_explicit=False,
        bitrate_lr_scale=True,
        eff_norm_lr_mult=0.25,
        damp_eps=1e-4,
        total_steps=48,
        eff_warmup=6,
        dev=torch.device("cpu"),
    )
    assert lr_max == pytest.approx(3.5e-4)
    assert lr_min == pytest.approx(3.5e-4 * 0.25)
    assert len(opt.param_groups) == 2

    # Rollback gate with max_med_regress=0.01 prevents false rejection from tiny median noise.
    before = {"mean": 0.0300, "med": 0.0100, "p99": 0.2500}
    after_noisy_med = {"mean": 0.0288, "med": 0.01005, "p99": 0.2450}
    ok_strict, _ = evaluate_polish_rollback(before, after_noisy_med, max_med_regress=0.0)
    ok_high_bpw, _ = evaluate_polish_rollback(before, after_noisy_med, max_med_regress=0.01)
    assert ok_strict is False
    assert ok_high_bpw is True

    diag = build_polish_diagnostics(
        bits=4.0,
        eff_lr=3.5e-4,
        lr_min=lr_min,
        lr_max=lr_max,
        eff_steps=48,
        eff_eval_every=12,
        eff_anchor_wd=0.05,
        eff_max_med_regress=0.01,
        eff_max_gen_regress=0.0,
        best_step=24,
        val_history=[{"step": 0, **before}, {"step": 24, **after_noisy_med, "ok": True}],
        before_kld=before,
        after_kld=after_noisy_med,
        rejection_stage="none",
        accepted=True,
        reason="accepted",
        trainable=trainable,
        best_state={"layer.0.svh": torch.full((4,), 0.02), "layer.1.svh": torch.zeros(4)},
        originals={"layer.0.svh": torch.zeros(4), "layer.1.svh": torch.zeros(4)},
        lm_head_polished=True,
        ulp_snap_mode="fisher_cd",
        used_token_tiled_fkl=True,
    )
    assert diag["best_step"] == 24
    assert diag["n_feasible_snapshots"] == 1
    assert diag["max_param_abs_delta"] == pytest.approx(0.02)
    assert diag["val_mean_delta_pct"] < 0.0


def test_eptp_load_hout_prefers_2d_over_1d_and_vlm_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. _load_hout_for_key prefers 2D hout over 1D hout_diag.
    h2d = torch.tensor([[2.0, 0.5], [0.5, 3.0]], dtype=torch.float32)
    packed = torch.tensor([2.0, 0.5, 3.0], dtype=torch.float32)
    h1d = torch.tensor([9.0, 9.0], dtype=torch.float32)
    save_file({"hout": packed, "hout_diag": h1d}, str(tmp_path / "layer.0.safetensors"))
    loaded = eptp_mod._load_hout_for_key(tmp_path, "layer.0")
    assert loaded is not None and loaded.ndim == 2
    assert torch.allclose(loaded, h2d)

    # Falls back to 1D hout_diag when 2D hout is absent.
    save_file({"hout_diag": h1d}, str(tmp_path / "layer.1.safetensors"))
    loaded_diag = eptp_mod._load_hout_for_key(tmp_path, "layer.1")
    assert loaded_diag is not None and loaded_diag.ndim == 1
    assert torch.allclose(loaded_diag, h1d)

    # 2. VLM fallback when AutoModelForCausalLM raises ValueError.
    sentinel = object()

    class _FakeCausalLM:
        @staticmethod
        def from_pretrained(*_args: Any, **_kwargs: Any) -> Any:
            raise ValueError("Unrecognized configuration class for AutoModelForCausalLM")

    class _FakeVLM:
        @staticmethod
        def from_pretrained(*_args: Any, **_kwargs: Any) -> Any:
            return sentinel

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _FakeCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeVLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    assert eptp_mod._load_hf_model_for_eptp(tmp_path, {"": "cpu"}) is sentinel


def test_orchestrator_stage5_8k_cap_and_post_polish_eptp_order() -> None:
    from pack_llama.runner import orchestrator as orch_mod

    src = inspect.getsource(orch_mod.run_quant_job)
    assert "min(max(2048, cfg.cal_cols), 8192)" in src
    assert "base_bias_keys=base_bias_keys" in src
    idx_polish = src.index('if cfg.polish_mode != "off":')
    idx_eptp = src.index("if cfg.enable_eptp:")
    assert idx_eptp > idx_polish, "EPTP (Stage-5.5) must execute post-polish, not pre-polish"

    eptp_src = inspect.getsource(eptp_mod.run_exl3_eptp_job)
    assert '"apply_out_scales": None' in eptp_src
    assert '"scaled_hessian": True' in eptp_src
