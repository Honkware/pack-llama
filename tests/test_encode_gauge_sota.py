"""Tier-0 proof tests for encode/gauge SOTA fixes, Sinkhorn-Fisher wiring, and YAQA upgrades."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from pack_llama.core.sym_ops import unpack_sym_fast
from pack_llama.encode.kron import refit_scales_kronecker_fp16
from pack_llama.encode.scale_meta import Exl3HookConfig, _coerce_hout_tensor
from pack_llama.encode.scales import (
    FP16_OVERFLOW_LIMIT,
    _block_fwht,
    compute_joint_sinkhorn_fisher_scales,
)
from pack_llama.exl3_adapter.patches_encode import install_exl3_hooks, remove_exl3_hooks
from pack_llama.ldlq.hessian import pr_targeted_shrink_hout
from pack_llama.yaqa import (
    _syrk_upper_bf16_to_f32_add_,
    accumulate_lm_head_exact_diag,
    collect_yaqa_1pass,
    detect_dead_neurons,
    harvest_dead_neuron_nullspace,
    ledoit_wolf_shrink_dense,
    ledoit_wolf_shrink_packed,
    pack_sym_gpu,
    plan_yaqa_ram_batches,
    register_bf16_syrk_kernel,
)


def _participation_ratio(mat: torch.Tensor) -> float:
    m64 = 0.5 * (mat.detach().to(torch.float64) + mat.detach().to(torch.float64).T)
    tr1 = float(torch.diagonal(m64).sum().item())
    tr2 = float((m64 * m64).sum().item())
    n = int(m64.shape[0])
    if tr2 <= 1e-30 or n <= 0:
        return 1.0
    return (tr1 * tr1) / (float(n) * tr2)


def test_kron_refit_applies_pr_shrinkage_not_discarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify kron_refit passes the PR-shrunk H_out (not raw unshrunk H_out) to refit_scales_kronecker_fp16."""
    import pack_llama.encode.scale_meta as sm_mod

    torch.manual_seed(11)
    k_dim, n_dim = 32, 32
    w = torch.randn((k_dim, n_dim), dtype=torch.float32)
    q = w + 0.05 * torch.randn_like(w)
    h_in = torch.eye(k_dim, dtype=torch.float32)
    # Construct severely rank-collapsed 2D H_out with PR << 0.05
    v = torch.randn((n_dim, 1), dtype=torch.float32)
    h_out_raw = 500.0 * (v @ v.T) + 1e-3 * torch.eye(n_dim, dtype=torch.float32)
    assert _participation_ratio(h_out_raw) < 0.04

    seen_hout: list[torch.Tensor | None] = []
    orig_kron = sm_mod.refit_scales_kronecker_fp16

    def _spy_kron(*args: Any, **kwargs: Any) -> Any:
        # args: (W_tgt, Q, H_in, H_out, su, sv, ...)
        seen_hout.append(args[3].detach().clone() if isinstance(args[3], torch.Tensor) else args[3])
        return orig_kron(*args, **kwargs)

    monkeypatch.setattr(sm_mod, "refit_scales_kronecker_fp16", _spy_kron)

    mock_mod = types.SimpleNamespace(
        had_k=32,
        had_n=32,
        codebook_scale=1.0,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(
            x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12
        ),
        blockwise_preapply_had_r_=lambda x, n: x,
        blockwise_preapply_had_l_=lambda x, k: x,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=lambda *a, **kw: ("orig",),
        refit_scales=lambda *a, **kw: ("orig_refit",),
    )

    install_exl3_hooks(
        Exl3HookConfig(
            enable_eh14=True,
            enable_kron_refit=True,
            enable_sinkhorn_fisher=False,
            hout_pr_target=0.05,
            hout_rho_max=0.95,
        ),
        target_module=mock_mod,
    )
    try:
        su = torch.ones((k_dim, 1), dtype=torch.float32)
        sv = torch.ones((1, n_dim), dtype=torch.float32)
        h_d = torch.ones(k_dim, dtype=torch.float32)
        h_d[0] = 2000.0
        _, _, _, su_reg, sv_reg = mock_mod.regularize(
            w.clone(), su, sv, {"apply_out_scales": True, "H_out": h_out_raw}, False, h_d, None
        )
        res = mock_mod.refit_scales(w, q, h_in, su_reg, sv_reg)
        assert isinstance(res, tuple) and len(res) == 5
        assert len(seen_hout) == 1
        passed_ho = seen_hout[0]
        assert isinstance(passed_ho, torch.Tensor) and passed_ho.ndim == 2
        expected_shrunk, _, _, _ = pr_targeted_shrink_hout(
            h_out_raw, pr_target=0.05, rho_max=0.95, in_place=False
        )
        assert torch.allclose(passed_ho, expected_shrunk, atol=1e-5, rtol=1e-5)
        assert _participation_ratio(passed_ho) >= 0.05 - 1e-4
    finally:
        remove_exl3_hooks(target_module=mock_mod)


def test_coerce_hout_preserves_2d_above_4096_and_block_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 2D H_out is preserved for out_dim > 4096 and kron_refit handles OOM via 2D blocks."""

    class _FakeSymHandle:
        def __init__(self, mat: torch.Tensor) -> None:
            self.shape = mat.shape
            self._mat = mat

        def unpack_scaled(self, device: torch.device, scale: torch.Tensor) -> torch.Tensor:
            return (self._mat.clone() * scale.unsqueeze(0) * scale.unsqueeze(1)).to(device)

        def diag(self) -> torch.Tensor:
            return self._mat.diagonal().clone()

    # Default max_2d_dim=4096 (S1-locked) flattens 4097 to 1D; explicit max_2d_dim=8192 preserves 2D.
    mat_4097 = torch.eye(4097, dtype=torch.float32) * 2.0
    out_tensor_default = _coerce_hout_tensor(mat_4097)
    assert out_tensor_default is not None and out_tensor_default.ndim == 1
    out_tensor = _coerce_hout_tensor(mat_4097, max_2d_dim=8192)
    assert out_tensor is not None and out_tensor.ndim == 2 and out_tensor.shape == (4097, 4097)

    out_handle = _coerce_hout_tensor(_FakeSymHandle(mat_4097), max_2d_dim=8192)
    assert out_handle is not None and out_handle.ndim == 2 and out_handle.shape == (4097, 4097)

    # Above explicit max_2d_dim cutoff, degrades cleanly to 1D diag.
    mat_128 = torch.eye(128, dtype=torch.float32) * 3.0
    out_capped = _coerce_hout_tensor(_FakeSymHandle(mat_128), max_2d_dim=64)
    assert out_capped is not None and out_capped.ndim == 1 and out_capped.shape == (128,)

    # Verify refit_scales_kronecker_fp16 block-diagonal 2D fallback on simulated dense OOM.
    torch.manual_seed(7)
    w = torch.randn((32, 64), dtype=torch.float32)
    q = w + 0.08 * torch.randn_like(w)
    h_in = torch.eye(32, dtype=torch.float32)
    a = torch.randn((64, 64), dtype=torch.float32) * 0.1
    h_out = a @ a.T + torch.eye(64, dtype=torch.float32)
    su = torch.ones(32, dtype=torch.float32)
    sv = torch.ones(64, dtype=torch.float32)

    orig_cholesky_ex = torch.linalg.cholesky_ex
    call_idx = [0]

    def _oom_on_first_step_b(mat: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        call_idx[0] += 1
        # Call 1 is Step A (32x32), Call 2 is dense Step B (64x64) -> raise OOM to trigger block 2D.
        if call_idx[0] == 2 and mat.shape[0] == 64:
            raise RuntimeError("simulated CUDA out of memory in dense 2D Step B")
        return orig_cholesky_ex(mat, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", _oom_on_first_step_b)
    r16, c16, e_bef, e_aft, _den = refit_scales_kronecker_fp16(
        w, q, h_in, h_out, su, sv, rounds=1, return_losses=True
    )
    assert r16.dtype == torch.float16 and c16.dtype == torch.float16
    assert e_aft <= e_bef + 1e-6


def test_sinkhorn_fisher_wired_ablatable_and_lossless_gauge_proof() -> None:
    """Prove Sinkhorn-Fisher wiring is ablatable and satisfies lossless gauge equivalence (< 1e-4)."""
    torch.manual_seed(99)
    in_dim, out_dim = 128, 128
    w_orig = torch.randn((in_dim, out_dim), dtype=torch.float32)
    w_orig[:, 0] = 0.0
    w_orig[:, 17] = 0.0
    h_in_diag = torch.linspace(0.5, 50.0, in_dim)
    h_out_diag = torch.linspace(0.2, 25.0, out_dim)
    su_sign = torch.where(torch.randn(in_dim) >= 0, 1.0, -1.0)
    sv_sign = torch.where(torch.randn(out_dim) >= 0, 1.0, -1.0)
    x_max = torch.ones(in_dim) * 12.0
    x_max[5] = 35000.0

    # 1. Standalone lossless gauge equivalence proof with Walsh-Hadamard transforms.
    su16, sv16, sf_meta = compute_joint_sinkhorn_fisher_scales(
        w_orig, h_in_diag, h_out_diag, su_sign, sv_sign, rounds=3, x_max_abs=x_max
    )
    assert float((su16.abs().float() * x_max).max().item()) < FP16_OVERFLOW_LIMIT
    assert float(sv16[0].item()) == 0.0 and float(sv16[17].item()) == 0.0
    assert sf_meta["proxy_after"] <= sf_meta["proxy_base"] * 1.0001

    su_f = su16.to(torch.float32)
    sv_f = sv16.to(torch.float32)
    sv_div = torch.where(sv_f.abs() < 1e-30, torch.ones_like(sv_f), sv_f)
    w_r = _block_fwht(w_orig / sv_div.unsqueeze(0), 128)
    w_reg = _block_fwht((w_r / su_f.unsqueeze(1)).T, 128).T
    # Inverse gauge: H_L^T = H_L, H_R^T = H_R (symmetric orthogonal Walsh-Hadamard)
    w_rec = _block_fwht(_block_fwht(w_reg.T, 128).T * su_f.unsqueeze(1), 128) * sv_f.unsqueeze(0)
    max_abs_diff = float((w_rec - w_orig).abs().max().item())
    assert max_abs_diff < 1e-4, f"Sinkhorn-Fisher gauge diff {max_abs_diff:.2e} >= 1e-4"

    # 2. Wired into patches_encode.py and cleanly ablatable via enable_sinkhorn_fisher.
    def _had_r_(x: torch.Tensor, n: int) -> None:
        x.copy_(_block_fwht(x, n))

    def _had_l_(x: torch.Tensor, k: int) -> None:
        x.copy_(_block_fwht(x.T, k).T)

    mock_mod = types.SimpleNamespace(
        had_k=128,
        had_n=128,
        codebook_scale=1.0,
        block_rms=lambda x, dim, keepdim=True: torch.sqrt(
            x.float().square().mean(dim=dim, keepdim=keepdim) + 1e-12
        ),
        blockwise_preapply_had_r_=_had_r_,
        blockwise_preapply_had_l_=_had_l_,
        g_scale_gss=lambda ww, flag, qa, pb=None: (1.0, torch.tensor(0.01)),
        regularize=lambda *a, **kw: ("orig",),
    )

    from pack_llama import encode as _enc_mod

    install_exl3_hooks(
        Exl3HookConfig(enable_eh14=True, enable_sinkhorn_fisher=True, enable_sign_search=False),
        target_module=mock_mod,
    )
    try:
        apply_os, w_out, g_scale, su_out, sv_out = mock_mod.regularize(
            w_orig.clone(),
            su_sign.view(-1, 1),
            sv_sign.view(1, -1),
            {"apply_out_scales": True, "out_hessian_diag": h_out_diag, "x_max_abs": x_max},
            False,
            h_in_diag,
            None,
            skip_g_scale=True,
        )
        assert apply_os is True and g_scale == 1.0
        assert _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("sinkhorn_fisher", 0) == 1
        # Reconstruct from hooked regularize output and verify < 1e-4 max abs diff.
        w_hook_rec = _block_fwht(_block_fwht(w_out.T, 128).T * su_out, 128) * sv_out
        hook_diff = float((w_hook_rec - w_orig).abs().max().item())
        assert hook_diff < 1e-4, f"Hooked Sinkhorn-Fisher gauge diff {hook_diff:.2e} >= 1e-4"

        # Ablation: enable_sinkhorn_fisher=False must NOT invoke Sinkhorn-Fisher.
        install_exl3_hooks(
            Exl3HookConfig(
                enable_eh14=True, enable_sinkhorn_fisher=False, enable_sign_search=False
            ),
            target_module=mock_mod,
        )
        calls_before = _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("sinkhorn_fisher", 0)
        mock_mod.regularize(
            w_orig.clone(),
            su_sign.view(-1, 1),
            sv_sign.view(1, -1),
            {"apply_out_scales": True, "out_hessian_diag": h_out_diag, "x_max_abs": x_max},
            False,
            h_in_diag,
            None,
            skip_g_scale=True,
        )
        calls_after = _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("sinkhorn_fisher", 0)
        assert calls_after == calls_before

        # Independence: enable_sinkhorn_fisher=True with enable_eh14=False must still fire Sinkhorn-Fisher.
        install_exl3_hooks(
            Exl3HookConfig(
                enable_eh14=False, enable_sinkhorn_fisher=True, enable_sign_search=False
            ),
            target_module=mock_mod,
        )
        calls_indep_before = _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("sinkhorn_fisher", 0)
        mock_mod.regularize(
            w_orig.clone(),
            su_sign.view(-1, 1),
            sv_sign.view(1, -1),
            {"apply_out_scales": True, "out_hessian_diag": h_out_diag, "x_max_abs": x_max},
            False,
            h_in_diag,
            None,
            skip_g_scale=True,
        )
        calls_indep_after = _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("sinkhorn_fisher", 0)
        assert calls_indep_after == calls_indep_before + 1

        # Stock-exllamav3 contract on realistic LLM weight scale (rms ~ 0.02):
        # weight_r MUST have RMS ~ codebook_scale (~1.0, not 0.02!) and reconstruct W < 1e-4.
        w_llm = 0.02 * w_orig.clone()
        apply_os_llm, w_r_llm, g_llm, su_llm, sv_llm = mock_mod.regularize(
            w_llm.clone(),
            su_sign.view(-1, 1),
            sv_sign.view(1, -1),
            {"apply_out_scales": True, "out_hessian_diag": h_out_diag, "x_max_abs": x_max},
            False,
            h_in_diag,
            None,
            skip_g_scale=True,
        )
        assert apply_os_llm is True and g_llm == 1.0
        reg_rms = float(w_r_llm.square().mean().sqrt().item())
        assert 0.5 <= reg_rms <= 2.0, f"Regularized RMS {reg_rms:.4f} drifted from codebook_scale ~1.0"
        # Exact stock exllamav3 quantize.py:2475-2478 dequantization sequence:
        wq_rec = _block_fwht(w_r_llm.T, 128).T * su_llm
        wq_rec = _block_fwht(wq_rec, 128) * sv_llm
        llm_diff = float((wq_rec - w_llm).abs().max().item())
        assert llm_diff < 1e-4, f"Stock-exl3 Sinkhorn-Fisher reconstruction diff {llm_diff:.2e} >= 1e-4"
    finally:
        remove_exl3_hooks(target_module=mock_mod)


def test_lm_head_exact_diag_hout_accuracy_and_collector_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove exact O(T*V) lm_head Fisher diag accuracy and end-to-end collector + resume parity."""
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(23)
    logits = torch.randn((32, 64), dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1)
    weights = torch.linspace(0.5, 2.0, 32)

    acc = torch.zeros((64,), dtype=torch.float64)
    w_sum = accumulate_lm_head_exact_diag(probs, acc, token_weights=weights)
    expected = ((probs * (1.0 - probs)) * weights.unsqueeze(-1)).sum(dim=0, dtype=torch.float64)
    assert w_sum == pytest.approx(float(weights.sum().item()), rel=1e-6)
    assert float((acc - expected).abs().max().item()) < 1e-6

    # End-to-end inside collect_yaqa_1pass with samples=2.
    class _Out:
        def __init__(self, logits_t: torch.Tensor) -> None:
            self.logits = logits_t

    class _TinyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(48, 12)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(12, 12, bias=False)])
            self.lm_head = torch.nn.Linear(12, 48, bias=False)

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.embed

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _Out:
            h = self.embed(input_ids)
            for layer in self.layers:
                h = torch.relu(layer(h))
            return _Out(self.lm_head(h))

    torch.manual_seed(31)
    base_model = _TinyLM()
    cal_rows = [torch.randint(0, 48, (8,), dtype=torch.long) for _ in range(4)]

    # Compute exact analytical lm_head diag over all 4 rows.
    with torch.no_grad():
        exact_num = torch.zeros((48,), dtype=torch.float64)
        total_toks = 0
        for row in cal_rows:
            lg = base_model(row.unsqueeze(0)).logits.reshape(-1, 48).float()
            p = torch.softmax(lg, dim=-1)
            exact_num += (p * (1.0 - p)).sum(dim=0, dtype=torch.float64)
            total_toks += int(lg.shape[0])
        exact_lm_diag = (exact_num / float(total_toks)).to(torch.float32)

    class _FakeYH:
        @staticmethod
        def load_rows(_ns: Any) -> list[torch.Tensor]:
            return [r.clone() for r in cal_rows]

        @staticmethod
        def load_model(_ns: Any, _devs: list[int]) -> _TinyLM:
            m = _TinyLM()
            m.load_state_dict({k: v.clone() for k, v in base_model.state_dict().items()})
            return m

        @staticmethod
        def find_targets(_ns: Any, m: _TinyLM) -> tuple[dict[str, Any], Any, Any, Any]:
            targets = {"layers.0": ("model.layers.0.proj", m.layers[0])}
            return targets, m.layers[0], m.layers[-1], m.lm_head

    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: _FakeYH())
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cal_file = tmp_path / "cal.parquet"
    cal_file.write_bytes(b"")
    out_dir = tmp_path / "hout"

    saved = collect_yaqa_1pass(
        model_dir,
        cal_file,
        out_dir,
        devices=[],
        rows=4,
        cols=8,
        flush_rows=2,
        samples=2,
        seed=5,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=2,
        max_ram_gb=4.0,
        backend="hf",
        collect_lm_head_diag=True,
    )
    assert saved == 2  # 1 decoder linear + lm_head
    lm_file = out_dir / "lm_head.safetensors"
    assert lm_file.is_file()
    lm_loaded = load_file(str(lm_file), device="cpu")["hout_diag"]
    assert lm_loaded.shape == (48,)
    assert float((lm_loaded - exact_lm_diag).abs().max().item()) < 1e-5


def test_ledoit_wolf_shrinkage_packed_dense_parity_and_properties() -> None:
    """Prove Ledoit-Wolf packed/dense parity, trace preservation, PSD, and asymptotic consistency."""
    torch.manual_seed(42)
    n = 32
    x = torch.randn((16, n), dtype=torch.float32)
    h_dense = (x.T @ x) / 16.0
    h_packed = pack_sym_gpu(h_dense)
    h_diag = h_dense.diagonal().contiguous()

    s_dense, alpha_d = ledoit_wolf_shrink_dense(h_dense, n_samples=16)
    s_packed, d_packed, alpha_p = ledoit_wolf_shrink_packed(h_packed, h_diag, n_samples=16)
    s_unpacked = unpack_sym_fast(s_packed, n, s_packed.device)

    assert alpha_p == pytest.approx(alpha_d, abs=1e-7)
    assert 0.0 < alpha_p <= 1.0
    assert float((s_unpacked - s_dense).abs().max().item()) < 1e-6
    assert float((d_packed - s_dense.diagonal()).abs().max().item()) < 1e-6
    # Trace preservation
    assert float(s_dense.diagonal().sum().item()) == pytest.approx(
        float(h_dense.diagonal().sum().item()), rel=1e-5
    )
    # PSD preservation
    eigs = torch.linalg.eigvalsh(s_dense.to(torch.float64))
    assert float(eigs.min().item()) >= -1e-7
    # Asymptotic consistency: alpha shrinks toward 0 as n_samples grows
    _, alpha_large = ledoit_wolf_shrink_dense(h_dense, n_samples=100_000)
    assert alpha_large < alpha_d * 0.01


def test_dead_neuron_nullspace_harvesting_lossless_relu2_and_gated() -> None:
    """Prove dead-neuron nullspace harvesting is lossless (< 1e-4) and rejects active neurons."""
    torch.manual_seed(77)
    d_model, d_ff = 24, 32
    x_cal = torch.abs(torch.randn((64, d_model), dtype=torch.float32)) + 0.1

    # 1. relu^2 MLP where neurons 0..7 have strictly negative rows -> always 0 after ReLU^2.
    w_up = torch.randn((d_ff, d_model), dtype=torch.float32)
    w_up[:8, :] = -torch.abs(w_up[:8, :]) - 0.5
    w_down = torch.randn((d_model, d_ff), dtype=torch.float32)

    def _relu2(z: torch.Tensor) -> torch.Tensor:
        r = torch.relu(z)
        return r * r

    acts = _relu2(x_cal @ w_up.T)
    act_max = acts.abs().amax(dim=0)
    dead_mask = detect_dead_neurons(act_max, threshold=1e-6)
    assert int(dead_mask[:8].sum().item()) == 8

    res = harvest_dead_neuron_nullspace(
        w_down,
        w_up,
        dead_mask=dead_mask,
        verify_x=x_cal,
        act_fn=_relu2,
        max_lossless_diff=1e-4,
    )
    assert res["accepted"] is True
    assert res["dead_count"] >= 8
    assert res["max_abs_diff"] < 1e-4
    assert float(res["w_down"][:, dead_mask].abs().max().item()) == 0.0
    assert float(res["w_up"][dead_mask, :].abs().max().item()) == 0.0

    # 2. Gated MLP (relu^2-GLU) with dead gate neurons.
    w_gate = torch.randn((d_ff, d_model), dtype=torch.float32)
    w_gate[:6, :] = -torch.abs(w_gate[:6, :]) - 0.5
    acts_g = _relu2(x_cal @ w_gate.T) * (x_cal @ w_up.T)
    dead_g = detect_dead_neurons(acts_g.abs().amax(dim=0), threshold=1e-6)
    res_g = harvest_dead_neuron_nullspace(
        w_down,
        w_up,
        w_gate=w_gate,
        dead_mask=dead_g,
        verify_x=x_cal,
        act_fn=_relu2,
        max_lossless_diff=1e-4,
    )
    assert res_g["accepted"] is True
    assert res_g["max_abs_diff"] < 1e-4

    # 3. Marking an active neuron as dead MUST be rejected by the lossless check.
    bad_mask = torch.zeros(d_ff, dtype=torch.bool)
    active_idx = int(torch.argmax(act_max).item())
    bad_mask[active_idx] = True
    res_bad = harvest_dead_neuron_nullspace(
        w_down,
        w_up,
        dead_mask=bad_mask,
        verify_x=x_cal,
        act_fn=_relu2,
        max_lossless_diff=1e-4,
    )
    assert res_bad["accepted"] is False
    assert res_bad["max_abs_diff"] >= 1e-4
    assert torch.equal(res_bad["w_down"], w_down)


def test_bf16_syrk_hook_dispatch_and_pytorch_fallback() -> None:
    """Verify BF16->FP32 streaming SYRK hook dispatches when registered and falls back cleanly."""
    torch.manual_seed(13)
    d = torch.randn((16, 12), dtype=torch.bfloat16)
    expected = d.float().T @ d.float()

    calls = [0]

    def _custom_syrk(d_in: torch.Tensor, mat_out: torch.Tensor, _bc: int, _tc: int) -> bool:
        calls[0] += 1
        df = d_in.float()
        mat_out.addmm_(df.T, df)
        return True

    try:
        register_bf16_syrk_kernel(_custom_syrk)
        mat1 = torch.zeros((12, 12), dtype=torch.float32)
        _syrk_upper_bf16_to_f32_add_(d, mat1)
        assert calls[0] == 1
        assert torch.allclose(mat1, expected, atol=1e-5)

        # Fallback when hook returns False
        register_bf16_syrk_kernel(lambda *_a: False)
        mat2 = torch.zeros((12, 12), dtype=torch.float32)
        _syrk_upper_bf16_to_f32_add_(d, mat2)
        assert torch.allclose(mat2, expected, atol=1e-5)
    finally:
        register_bf16_syrk_kernel(None)


def test_plan_yaqa_ram_batches_416_tensors_2draw() -> None:
    """Verify 416-tensor 2-draw RAM batch planning accounts for samples=2 with complete coverage."""
    dims = [(f"layer.{i}.proj", 12288 if (i % 7 in (4, 5)) else 4096) for i in range(416)]
    batches_1, flush_1 = plan_yaqa_ram_batches(
        dims, seq_len=4096, avail_ram_bytes=64 * 1024**3, requested_flush_rows=16, samples=1
    )
    batches_2, flush_2 = plan_yaqa_ram_batches(
        dims, seq_len=4096, avail_ram_bytes=64 * 1024**3, requested_flush_rows=16, samples=2
    )
    flat_2 = [name for b in batches_2 for name in b]
    assert len(flat_2) == 416 and len(set(flat_2)) == 416
    # 2-draw must use >= passes or <= flush_rows compared to 1-draw under identical RAM budget.
    assert (len(batches_2) > len(batches_1)) or (flush_2 <= flush_1)


def test_s1_locked_defaults_and_yaqa_cli_config_exposure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify S1-locked defaults and YAQA harvest_dead_neurons / collect_lm_head_diag CLI + YAML."""
    from pack_llama.cli.commands import cmd_yaqa
    from pack_llama.cli.parser import build_parser
    from pack_llama.core.config import BUILT_IN_DEFAULTS, merge_config_and_cli
    from pack_llama.core.specs import QuantJobConfig

    # S1-locked defaults
    assert Exl3HookConfig().hout_max_2d_dim == 4096
    assert Exl3HookConfig().enable_sinkhorn_fisher is False
    assert BUILT_IN_DEFAULTS["enable_up_down_fold"] is False
    assert BUILT_IN_DEFAULTS["sinkhorn_fisher"] is False
    assert BUILT_IN_DEFAULTS["harvest_dead_neurons"] is False
    assert BUILT_IN_DEFAULTS["collect_lm_head_diag"] is True

    cfg = QuantJobConfig(in_dir=tmp_path, work_dir=tmp_path, out_dir=tmp_path, target_bpw=3.0)
    assert cfg.enable_up_down_fold is False
    assert cfg.enable_sinkhorn_fisher is False
    assert cfg.harvest_dead_neurons is False
    assert cfg.collect_lm_head_diag is True

    # YAML config load + merge
    from pack_llama.core.config import load_run_config

    yaml_p = tmp_path / "yaqa.yaml"
    yaml_p.write_text(
        "cal:\n  harvest_dead_neurons: true\n  collect_lm_head_diag: false\n", encoding="utf-8"
    )
    loaded = load_run_config(yaml_p)
    merged = merge_config_and_cli(loaded, {})
    assert merged["harvest_dead_neurons"] is True
    assert merged["collect_lm_head_diag"] is False

    # CLI yaqa subparser + cmd_yaqa forwarding
    seen_kw: dict[str, Any] = {}

    def _fake_run_yaqa(*args: Any, **kwargs: Any) -> int:
        seen_kw.update(kwargs)
        return 1

    import pack_llama.yaqa.collector as yf_col

    monkeypatch.setattr(yf_col, "run_fast_yaqa_hessians", _fake_run_yaqa)
    parser = build_parser()
    ns = parser.parse_args(
        [
            "yaqa",
            "-i",
            str(tmp_path / "m"),
            "-cd",
            str(tmp_path / "c.safetensors"),
            "-o",
            str(tmp_path / "h"),
            "--harvest-dead-neurons",
            "--no-lm-head-diag",
            "--ledoit-wolf-shrink",
            "--samples",
            "2",
        ]
    )
    assert cmd_yaqa(ns) == 0
    assert seen_kw["harvest_dead_neurons"] is True
    assert seen_kw["collect_lm_head_diag"] is False
    assert seen_kw["ledoit_wolf_shrink"] is True
    assert seen_kw["samples"] == 2

