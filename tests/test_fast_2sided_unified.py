"""Unified acceptance tests for Subsystem A (A1+A2+A3+A4+A5)."""

from __future__ import annotations

import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

import pack_llama.core.sym_ops as f2s_sym
import pack_llama.encode as encode_mod
import pack_llama.exl3_adapter.patches_2sided as f2s_hooks
import pack_llama.exl3_adapter.patches_moe as moe_batch
import pack_llama.ldlq.state_pool as f2s_pool
from pack_llama.core.sym_ops import unpack_sym_fast
from pack_llama.encode.kron import (
    _kronecker_loss,
    refit_scales_kronecker_batch_fp16,
    refit_scales_kronecker_fp16,
)
from pack_llama.exl3_adapter.patches_2sided import (
    install_fast_2sided_hooks,
    remove_fast_2sided_hooks,
)
from pack_llama.exl3_adapter.patches_encode import Exl3HookConfig, _try_kron_refit_single
from pack_llama.ldlq.push_2d import _ldlq_2hess_2d_push, ldlq_2hess_jagged
from pack_llama.ldlq.ribbon_2s import ribbon_ldlq_2hess
from pack_llama.ldlq.state_pool import _PinnedStateSlabPool, _should_keep_state_on_gpu


def _make_block_ldl(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    mat = torch.tril(torch.randn((n, n), generator=g, dtype=torch.float32) * 0.05)
    m = n // 16
    mb = mat.view(m, 16, m, 16).permute(0, 2, 1, 3)
    dr = torch.arange(m)
    mb[dr, dr] = 0.0
    return mat.contiguous()


def _make_mock_quant_mod(call_log: list[int] | None = None) -> SimpleNamespace:
    g = torch.Generator().manual_seed(42)
    perm_cpu = torch.randperm(256, generator=g)
    perm_i_cpu = torch.argsort(perm_cpu)

    def quantize_tiles_multigpu(
        tiles: torch.Tensor, quant_args: dict[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = quant_args
        if call_log is not None:
            call_log.append(int(tiles.shape[0]))
        q_idx = torch.round(tiles * 4.0).clamp(-8, 7)
        return q_idx / 4.0, q_idx.to(torch.short)

    return SimpleNamespace(
        tensor_core_perm=lambda d: perm_cpu.to(d),
        tensor_core_perm_i=lambda d: perm_i_cpu.to(d),
        quantize_tiles_multigpu=quantize_tiles_multigpu,
    )


def _reference_stock_ldlq_2hess(
    weight: torch.Tensor, L_in: torch.Tensor, L_out: torch.Tensor, quant_mod: SimpleNamespace
) -> tuple[torch.Tensor, torch.Tensor]:
    device = L_in.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    Lk = L_in.clone()
    Lk.diagonal().fill_(1.0)
    Ln = L_out.clone()
    Ln.diagonal().fill_(1.0)
    F = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    F4 = F.view(tiles_k, 16, tiles_n, 16)
    perm = quant_mod.tensor_core_perm(device)
    perm_i = quant_mod.tensor_core_perm_i(device)
    ar16 = torch.arange(16, device=device)

    steps = tiles_k + tiles_n - 1
    for s in range(steps - 1, -1, -1):
        a = torch.arange(max(0, s - (tiles_n - 1)), min(tiles_k - 1, s) + 1, device=device)
        c = s - a
        tiles = (W4[a, :, c, :] + F4[a, :, c, :]).reshape(-1, 256)
        quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), {})
        quant_w = quant_w[:, perm_i].view(-1, 16, 16)
        Q4[a, :, c, :] = quant_w
        encoded[a, c] = quant_i
        if s > 0:
            dE = W4[a, :, c, :] - quant_w
            rows = (a.unsqueeze(1) * 16 + ar16).flatten()
            cols = c.unsqueeze(1) * 16 + ar16
            k_hi = int(a.max().item()) * 16 + 16
            n_hi = int(c.max().item()) * 16 + 16
            right = torch.bmm(dE, Ln[cols][:, :, :n_hi])
            F[:k_hi, :n_hi].addmm_(Lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return weight_q, encoded


def _brute_force_refit_fp16_loss(
    w: torch.Tensor,
    q: torch.Tensor,
    h_in: torch.Tensor,
    h_out: torch.Tensor | None,
    su_init: torch.Tensor,
    sv_init: torch.Tensor,
    rounds: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Reference FP32 brute-force Kronecker loss check without the 1D quadratic shortcut."""
    w32 = w.to(torch.float32)
    q32 = q.to(torch.float32)
    hin32 = 0.5 * (h_in.to(torch.float32) + h_in.to(torch.float32).T)
    ho32 = None if h_out is None else h_out.to(torch.float32)
    if ho32 is not None and ho32.ndim == 2:
        ho32 = 0.5 * (ho32 + ho32.T)

    best_su = su_init.to(torch.float16)
    best_sv = sv_init.to(torch.float16)
    init_loss = _kronecker_loss(w32, q32, hin32, ho32, best_su.float(), best_sv.float())
    best_loss = init_loss
    hw = hin32 @ w32
    cur_su = best_su.float()
    cur_sv = best_sv.float()
    for _ in range(rounds):
        if ho32 is None:
            b_ho = q32 * cur_sv.unsqueeze(0)
            g_b = b_ho @ b_ho.T
        elif ho32.ndim == 1:
            hs = ho32.clamp(min=0.0).sqrt()
            b_s = q32 * (cur_sv * hs).unsqueeze(0)
            g_b = b_s @ b_s.T
            b_ho = b_s * hs.unsqueeze(0)
        else:
            b_mat = q32 * cur_sv.unsqueeze(0)
            b_ho = b_mat @ ho32
            g_b = b_ho @ b_mat.T
        a_u = 0.5 * (hin32 * g_b + (hin32 * g_b).T)
        rhs_u = (b_ho * hw).sum(dim=1)
        a_u.diagonal().add_(max(1e-6 * float(a_u.diagonal().abs().mean().item()), 1e-12))
        su_next = torch.linalg.solve(a_u, rhs_u)
        cand_su = su_next.to(torch.float16)
        cur_su = cand_su.float()

        c_mat = cur_su.unsqueeze(1) * q32
        hc = hin32 @ c_mat
        if ho32 is not None and ho32.ndim == 2:
            a_v = ho32 * (c_mat.T @ hc)
            a_v = 0.5 * (a_v + a_v.T)
            rhs_v = (ho32 * (hc.T @ w32)).sum(dim=1)
            a_v.diagonal().add_(max(1e-6 * float(a_v.diagonal().abs().mean().item()), 1e-12))
            sv_next = torch.linalg.solve(a_v, rhs_v)
        else:
            num_v = (c_mat * hw).sum(dim=0)
            den_v = (c_mat * hc).sum(dim=0)
            sv_next = torch.where(den_v > 1e-12, num_v / den_v.clamp(min=1e-12), cur_sv)
        cand_sv = sv_next.to(torch.float16)
        cand_loss = _kronecker_loss(w32, q32, hin32, ho32, cand_su.float(), cand_sv.float())
        if cand_loss <= best_loss:
            best_loss = cand_loss
            best_su = cand_su
            best_sv = cand_sv
            cur_su = best_su.float()
            cur_sv = best_sv.float()
    return best_su, best_sv, init_loss, best_loss


def test_a1_encode_reexports_resolver() -> None:
    assert hasattr(encode_mod, "_resolve_exl3_convert_module")
    assert "_resolve_exl3_convert_module" in encode_mod.__all__
    sentinel = object()
    assert encode_mod._resolve_exl3_convert_module(sentinel) is sentinel


def test_a1_orchestrator_disable_guard_and_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from pack_llama.runner import QuantJobConfig, orchestrator

    in_dir = tmp_path / "model"
    out_dir = tmp_path / "out"
    work_dir = tmp_path / "work"
    in_dir.mkdir()
    out_dir.mkdir()
    work_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 1024,
            }
        ),
        encoding="utf-8",
    )

    installed: list[str] = []

    class _FakeParser:
        def parse_args(self, argv: list[str]) -> SimpleNamespace:
            return SimpleNamespace(argv=argv)

    fake_convert = SimpleNamespace(
        __name__="exllamav3.conversion.convert_model",
        parser=_FakeParser(),
        prepare=lambda parsed: ({}, {}, True, ""),
        main=lambda args, state: None,
        group_quant_linears=lambda *a, **k: None,
    )
    fake_quant = SimpleNamespace(
        ldlq_2hess=lambda *a, **k: None,
        prepare_H_out=lambda *a, **k: None,
        regularize=lambda *a, **k: None,
        refit_scales=lambda *a, **k: None,
        get_temp_buffers_frac=lambda *a, **k: 1.0,
    )

    fake_f2s = SimpleNamespace(
        install_fast_2sided_hooks=lambda *a, **k: (installed.append("fast_2sided"), {})[1],
        remove_fast_2sided_hooks=lambda h: None,
    )

    cfg = QuantJobConfig(
        in_dir=in_dir,
        out_dir=out_dir,
        work_dir=work_dir,
        target_bpw=3.5,
        cal_data=None,
    )

    def _opt_imp(name: str):
        if name == "encode":
            return SimpleNamespace(_resolve_exl3_convert_module=lambda target: fake_quant)
        if name == "fast_2sided":
            return fake_f2s
        return None

    with (
        patch.object(orchestrator, "resolve_exl3_convert_module", return_value=fake_quant),
        patch(
            "pack_llama.exl3_adapter.install_fast_2sided_hooks",
            side_effect=fake_f2s.install_fast_2sided_hooks,
        ),
        patch(
            "pack_llama.exl3_adapter.remove_fast_2sided_hooks",
            side_effect=fake_f2s.remove_fast_2sided_hooks,
        ),
        patch("pack_llama.exl3_adapter.install_exl3_hooks", return_value={}),
        patch("pack_llama.exl3_adapter.remove_exl3_hooks"),
        patch("pack_llama.exl3_adapter.install_block_vo_hooks", return_value={"stats": {}}),
        patch("pack_llama.exl3_adapter.remove_block_vo_hooks"),
        patch("pack_llama.exl3_adapter.install_moe_batch_hooks", return_value=nullcontext({})),
        patch("pack_llama.exl3_adapter.install_ptq_hooks", return_value=nullcontext({})),
        patch.object(orchestrator, "build_convert_argv", return_value=[]),
        patch.object(orchestrator, "assert_export_contract"),
    ):
        monkeypatch.setenv("PACK_LLAMA_DISABLE_FAST_2SIDED", "1")
        orchestrator.run_quant_job(
            cfg,
            convert_mod=fake_convert,
            exl3_quant_mod=None,
        )
        assert "fast_2sided" not in installed

        monkeypatch.delenv("PACK_LLAMA_DISABLE_FAST_2SIDED", raising=False)
        orchestrator.run_quant_job(
            cfg,
            convert_mod=fake_convert,
            exl3_quant_mod=None,
        )
        assert "fast_2sided" in installed

    # Fail loudly with Exl3AdapterDriftError when quantize module cannot be resolved.
    from pack_llama.exl3_adapter import Exl3AdapterDriftError

    with (
        patch.object(
            orchestrator,
            "resolve_exl3_convert_module",
            side_effect=Exl3AdapterDriftError("exllamav3 conversion module not found"),
        ),
        patch("pack_llama.exl3_adapter.install_ptq_hooks", return_value=nullcontext({})),
        patch.object(orchestrator, "build_convert_argv", return_value=[]),
        patch.object(orchestrator, "assert_export_contract"),
        pytest.raises(Exl3AdapterDriftError, match="not found"),
    ):
        orchestrator.run_quant_job(
            cfg,
            convert_mod=fake_convert,
            exl3_quant_mod=None,
        )


@pytest.mark.parametrize("hout_mode", ["none", "diag", "full"])
def test_a2_kron_refit_1d_quadratic_identity_matches_bruteforce(hout_mode: str) -> None:
    torch.manual_seed(2027)
    k, n = 48, 64
    a = torch.randn((k, k), dtype=torch.float32) * 0.2
    h_in = a.T @ a + 0.5 * torch.eye(k, dtype=torch.float32)
    if hout_mode == "none":
        h_out = None
    elif hout_mode == "diag":
        h_out = torch.rand((n,), dtype=torch.float32) * 2.0 + 0.2
    else:
        b = torch.randn((n, n), dtype=torch.float32) * 0.1
        h_out = b.T @ b + 0.5 * torch.eye(n, dtype=torch.float32)

    w = torch.randn((k, n), dtype=torch.float32)
    q = torch.round(w * 4.0) / 4.0 + 0.05 * torch.randn((k, n), dtype=torch.float32)
    su0 = torch.full((k,), 1.0, dtype=torch.float32)
    sv0 = torch.full((n,), 1.0, dtype=torch.float32)

    su_ref, sv_ref, orig_loss_ref, bf_loss = _brute_force_refit_fp16_loss(
        w, q, h_in, h_out, su0, sv0, rounds=2
    )
    su_opt, sv_opt, init_loss, best_loss, _den = refit_scales_kronecker_fp16(
        w, q, h_in, h_out, su0, sv0, rounds=2, enable_ulp_quadratic_refit=False, return_losses=True
    )

    true_init = _kronecker_loss(
        w, q, h_in, h_out, su0.to(torch.float16).float(), sv0.to(torch.float16).float()
    )
    true_opt = _kronecker_loss(w, q, h_in, h_out, su_opt.float(), sv_opt.float())
    assert torch.allclose(
        torch.tensor(init_loss, dtype=torch.float64),
        torch.tensor(true_init, dtype=torch.float64),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.allclose(
        torch.tensor(best_loss, dtype=torch.float64),
        torch.tensor(true_opt, dtype=torch.float64),
        rtol=1e-5,
        atol=1e-6,
    )
    assert best_loss <= init_loss + 1e-12
    assert true_opt <= orig_loss_ref + 1e-6
    assert torch.allclose(
        torch.tensor(best_loss, dtype=torch.float64),
        torch.tensor(bf_loss, dtype=torch.float64),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.equal(su_opt, su_ref)
    assert torch.equal(sv_opt, sv_ref)

    # Batch parity for 1D hout.
    if hout_mode == "diag":
        b_su, b_sv, b_init, b_best, _b_den = refit_scales_kronecker_batch_fp16(
            w.unsqueeze(0).repeat(3, 1, 1),
            q.unsqueeze(0).repeat(3, 1, 1),
            h_in.unsqueeze(0),
            h_out.unsqueeze(0).repeat(3, 1),
            su0.unsqueeze(0).repeat(3, 1),
            sv0.unsqueeze(0).repeat(3, 1),
            rounds=2,
            enable_ulp_quadratic_refit=False,
        )
        for bi in range(3):
            assert torch.equal(b_su[bi], su_opt)
            assert torch.equal(b_sv[bi], sv_opt)
            assert abs(b_init[bi] - init_loss) <= 1e-5 * max(1.0, abs(init_loss))
            assert abs(b_best[bi] - best_loss) <= 1e-5 * max(1.0, abs(best_loss))


def test_a2_try_kron_refit_single_skips_q_new_when_disabled() -> None:
    torch.manual_seed(11)
    k, n = 32, 48
    a = torch.randn((k, k), dtype=torch.float32) * 0.2
    h = a.T @ a + 0.5 * torch.eye(k)
    w = torch.randn((k, n), dtype=torch.float32)
    q = torch.round(w * 2.0) / 2.0
    su = torch.ones((k,), dtype=torch.float16)
    sv = torch.ones((n,), dtype=torch.float16)
    cfg = Exl3HookConfig(enable_kron_refit=True, enable_overflow_guard=False)

    res_no_q = _try_kron_refit_single(
        w, q, h, su, sv, None, None, rounds=2, active_cfg=cfg, return_weight_q=False
    )
    res_with_q = _try_kron_refit_single(
        w, q, h, su, sv, None, None, rounds=2, active_cfg=cfg, return_weight_q=True
    )
    assert res_no_q is not None and res_with_q is not None
    assert res_no_q[0] is None
    assert isinstance(res_with_q[0], torch.Tensor)
    assert torch.equal(res_no_q[1], res_with_q[1])
    assert torch.equal(res_no_q[2], res_with_q[2])


@pytest.mark.parametrize(
    "k,n,b",
    [
        (128, 128, 4),
        (128, 256, 4),
        (256, 128, 4),
        (320, 160, 8),
        (160, 224, 5),
    ],
)
def test_a3_2d_push_and_transpose_bit_exact(
    k: int, n: int, b: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(555)
    w = torch.randn((k, n), dtype=torch.float32) * 0.5
    l_in = _make_block_ldl(k, seed=101)
    l_out = _make_block_ldl(n, seed=202)
    l_in_orig = l_in.clone()
    l_out_orig = l_out.clone()
    qmod = _make_mock_quant_mod()

    wq_stock, enc_stock = _reference_stock_ldlq_2hess(w, l_in, l_out, qmod)

    # 2D push path (opt-in via PACK_LLAMA_ENABLE_2D_PUSH=1; auto-transposes when K > N).
    monkeypatch.delenv("PACK_LLAMA_NO_2D_PUSH", raising=False)
    monkeypatch.setenv("PACK_LLAMA_ENABLE_2D_PUSH", "1")
    wq_2d, enc_2d = ribbon_ldlq_2hess(
        w, l_in, l_out, {"devices": [0]}, quant_mod=qmod, ribbon_width=b
    )
    assert torch.equal(enc_2d, enc_stock)
    assert torch.equal(wq_2d, wq_stock)
    assert torch.equal(l_in, l_in_orig)
    assert torch.equal(l_out, l_out_orig)

    # Compare transposed vs non-transposed directly when K > N.
    if k > n:
        lk_1 = l_in.clone()
        ln_1 = l_out.clone()
        lk_1.diagonal().fill_(1.0)
        ln_1.diagonal().fill_(1.0)
        wq_t, enc_t = _ldlq_2hess_2d_push(
            w,
            lk_1,
            ln_1,
            {"devices": [0]},
            None,
            quant_mod=qmod,
            super_tile_b=b,
            allow_transpose=True,
        )
        wq_nt, enc_nt = _ldlq_2hess_2d_push(
            w,
            lk_1,
            ln_1,
            {"devices": [0]},
            None,
            quant_mod=qmod,
            super_tile_b=b,
            allow_transpose=False,
        )
        assert torch.equal(enc_t, enc_nt)
        assert torch.equal(wq_t, wq_nt)

    # Default path (without PACK_LLAMA_ENABLE_2D_PUSH=1) uses zero-sync staircase identically.
    monkeypatch.delenv("PACK_LLAMA_ENABLE_2D_PUSH", raising=False)
    wq_def, enc_def = ribbon_ldlq_2hess(
        w, l_in, l_out, {"devices": [0]}, quant_mod=qmod, ribbon_width=b
    )
    assert torch.equal(enc_def, enc_stock)
    assert torch.equal(wq_def, wq_stock)
    # Rollback guard PACK_LLAMA_NO_2D_PUSH=1 overrides opt-in identically.
    monkeypatch.setenv("PACK_LLAMA_ENABLE_2D_PUSH", "1")
    monkeypatch.setenv("PACK_LLAMA_NO_2D_PUSH", "1")
    wq_stair, enc_stair = ribbon_ldlq_2hess(
        w, l_in, l_out, {"devices": [0]}, quant_mod=qmod, ribbon_width=b
    )
    assert torch.equal(enc_stair, enc_stock)
    assert torch.equal(wq_stair, wq_stock)
    assert torch.equal(l_in, l_in_orig)
    assert torch.equal(l_out, l_out_orig)


def test_a3_ldlq_2hess_jagged_and_filler_bit_exact() -> None:
    torch.manual_seed(777)
    # o(128x256, K=3) + k(256x128, K=3) + q(256x192, K=2) + down(192x128, K=2)
    specs = [
        (128, 256, 3.0, True),
        (256, 128, 3.0, True),
        (256, 192, 2.0, True),
        (192, 128, 2.0, True),
    ]
    ws = [torch.randn((k, n), dtype=torch.float32) * 0.4 for k, n, _kb, _m in specs]
    l_ins = [_make_block_ldl(k, seed=10 + i) for i, (k, _n, _kb, _m) in enumerate(specs)]
    l_outs = [_make_block_ldl(n, seed=30 + i) for i, (_k, n, _kb, _m) in enumerate(specs)]
    qas = [{"devices": [0], "K": kb, "mul1": m} for _k, _n, kb, m in specs]

    # 1-sided filler projection (up_proj) sharing K=3.0, mul1=True.
    w_fill = torch.randn((128, 128), dtype=torch.float32) * 0.4
    lk_fill = _make_block_ldl(128, seed=99)
    filler_dict = {
        "weight": w_fill,
        "L_in": lk_fill,
        "quant_args": {"devices": [0], "K": 3.0, "mul1": True},
    }

    jagged_calls: list[int] = []
    qmod_jag = _make_mock_quant_mod(jagged_calls)
    wq_jag, enc_jag = ldlq_2hess_jagged(
        ws,
        l_ins,
        l_outs,
        qas,
        quant_mod=qmod_jag,
        ribbon_width=4,
        one_sided_fillers=[filler_dict],
        wave_size=32,
    )

    qmod_seq = _make_mock_quant_mod()
    for i in range(len(specs)):
        wq_ref, enc_ref = ribbon_ldlq_2hess(
            ws[i], l_ins[i], l_outs[i], qas[i], quant_mod=qmod_seq, ribbon_width=4
        )
        assert torch.equal(enc_jag[i], enc_ref)
        assert torch.equal(wq_jag[i], wq_ref)

    # Verify filler output matches exact 1-sided (L_out=0) LDLQ.
    wq_fill_ref, enc_fill_ref = ribbon_ldlq_2hess(
        w_fill,
        lk_fill,
        torch.zeros((128, 128), dtype=torch.float32),
        {"devices": [0], "K": 3.0, "mul1": True},
        quant_mod=qmod_seq,
        ribbon_width=4,
    )
    assert torch.equal(filler_dict["encoded"], enc_fill_ref)
    assert torch.equal(filler_dict["weight_q"], wq_fill_ref)
    assert len(jagged_calls) > 0


def test_a3_unpack_sym_and_sigma_reg_out_floor_alignment() -> None:
    torch.manual_seed(12)
    n = 96
    a = torch.randn((n, n), dtype=torch.float32)
    s = 0.5 * (a + a.T)
    packed = s[torch.ones((n, n), dtype=torch.bool).triu_()].contiguous()
    out_cpu = unpack_sym_fast(packed, n, torch.device("cpu"))
    assert torch.equal(out_cpu, s)
    if torch.cuda.is_available() and f2s_sym._HAS_TRITON:
        out_gpu = unpack_sym_fast(packed, n, torch.device("cuda:0")).cpu()
        assert torch.equal(out_gpu, s)

    seen_sro: list[float] = []

    def _mock_block_ldl(ho, bs, qa, verbose, debug_info=None, keep_H=False):
        seen_sro.append(float(ho.diagonal().mean().item() - 1.0))
        return torch.zeros_like(ho), None

    qmod = SimpleNamespace(
        prepare_H_out=lambda *a, **k: None,
        blockwise_preapply_had_r_=lambda x, d: None,
        blockwise_preapply_had_l_=lambda x, d: None,
        block_ldl=_mock_block_ldl,
    )
    handle = install_fast_2sided_hooks(qmod, None, hout_pr_target=0.0)
    try:
        h_eye = torch.eye(32, dtype=torch.float32)
        sv = torch.ones((32,), dtype=torch.float32)
        # Fixed-hreg parity when PR shrinkage is disabled.
        qmod.prepare_H_out(
            h_eye,
            sv,
            {"K": 4.0, "key": "layers.4.self_attn.v_proj", "sigma_reg_out": 0.05},
            False,
            "cpu",
        )
        assert seen_sro[-1] == pytest.approx(0.05, abs=1e-6)
        qmod.prepare_H_out(
            h_eye,
            sv,
            {"K": 4.0, "key": "layers.4.self_attn.v_proj", "sigma_reg_out": 0.12},
            False,
            "cpu",
        )
        assert seen_sro[-1] == pytest.approx(0.05, abs=1e-6)
    finally:
        remove_fast_2sided_hooks(handle)

    handle_pr = install_fast_2sided_hooks(qmod, None, hout_pr_target=0.05, hout_rho_max=0.95)
    try:
        rng = torch.Generator().manual_seed(7)
        mat = torch.randn((32, 32), generator=rng, dtype=torch.float32)
        h_spiky = mat @ mat.T + 1e-4 * torch.eye(32)
        h_spiky[0, 0] += 50.0
        sv = torch.ones((32,), dtype=torch.float32)
        qmod.prepare_H_out(
            h_spiky,
            sv,
            {"K": 4.0, "key": "layers.4.self_attn.o_proj", "sigma_reg_out": 0.05},
            False,
            "cpu",
        )
        assert seen_sro[-1] == pytest.approx(0.0, abs=1e-4)
    finally:
        remove_fast_2sided_hooks(handle_pr)


def test_a4_gpu_state_low_vram_fallback_and_pinned_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_13g = 13 * (1 << 30)
    monkeypatch.delenv("PACK_LLAMA_NO_GPU_STATE", raising=False)
    monkeypatch.delenv("PACK_LLAMA_ENABLE_GPU_STATE", raising=False)
    # Safe default: GPU-resident state is OFF unless explicitly opted in.
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(f2s_pool, "_cuda_free_bytes", return_value=80 * (1 << 30)),
    ):
        assert _should_keep_state_on_gpu(state_13g, "cuda:0") is False

    monkeypatch.setenv("PACK_LLAMA_ENABLE_GPU_STATE", "1")
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(f2s_pool, "_cuda_free_bytes", return_value=60 * (1 << 30)),
    ):
        assert _should_keep_state_on_gpu(state_13g, "cuda:0") is True

    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(f2s_pool, "_cuda_free_bytes", return_value=30 * (1 << 30)),
    ):
        assert _should_keep_state_on_gpu(state_13g, "cuda:0") is False

    monkeypatch.setenv("PACK_LLAMA_NO_GPU_STATE", "1")
    with (
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(f2s_pool, "_cuda_free_bytes", return_value=80 * (1 << 30)),
    ):
        assert _should_keep_state_on_gpu(state_13g, "cuda:0") is False

    # Contiguous pinned slab pool hands out distinct non-overlapping views and reuses slots.
    pool = _PinnedStateSlabPool(pin_memory=False)
    pool.reserve_for_state(16 * 1024)
    r0 = torch.arange(16, dtype=torch.float32).reshape(1, 16)
    r1 = (torch.arange(16, dtype=torch.float32) + 100.0).reshape(1, 16)
    s0 = pool.copy_to_cpu(r0, slot_key=0)
    s1 = pool.copy_to_cpu(r1, slot_key=1)
    assert s0.data_ptr() != s1.data_ptr()
    assert torch.equal(s0, r0)
    assert torch.equal(s1, r1)
    s0_again = pool.copy_to_cpu(r0 + 5.0, slot_key=0)
    assert s0_again.data_ptr() == s0.data_ptr()
    assert torch.equal(s0_again, r0 + 5.0)
    assert pool.reused_hits == 1
    assert pool.pinned_allocs == 1

    # Hook clear_temp_buffers skip & fallback.
    cleared = {"n": 0}
    cmod = SimpleNamespace(
        store_state=lambda rs, dst=None: rs.cpu(),
        clear_temp_buffers=lambda: cleared.__setitem__("n", cleared["n"] + 1),
    )
    qmod = SimpleNamespace()
    handle = install_fast_2sided_hooks(qmod, cmod)
    try:
        # Mark active + sufficient free VRAM -> clear skipped.
        handle["gpu_state_stats"]["active"] = True
        monkeypatch.setenv("PACK_LLAMA_ENABLE_GPU_STATE", "1")
        monkeypatch.delenv("PACK_LLAMA_NO_GPU_STATE", raising=False)
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(f2s_pool, "_cuda_free_bytes", return_value=40 * (1 << 30)),
        ):
            cmod.clear_temp_buffers()
        assert cleared["n"] == 0
        assert handle["gpu_state_stats"]["skipped_clears"] == 1

        # Low VRAM -> clear executes.
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(f2s_pool, "_cuda_free_bytes", return_value=10 * (1 << 30)),
        ):
            cmod.clear_temp_buffers()
        assert cleared["n"] == 1
        assert handle["gpu_state_stats"]["ran_clears"] == 1
    finally:
        remove_fast_2sided_hooks(handle)


def test_a4_preapply_had_hooks_and_restore() -> None:
    calls = {"l": 0, "r": 0, "bw_l": 0, "bw_r": 0}

    def _orig_pre_l(x, d):
        calls["l"] += 1
        return x

    def _orig_pre_r(x, d):
        calls["r"] += 1
        return x

    def _orig_bw_l(x, d):
        calls["bw_l"] += 1

    def _orig_bw_r(x, d):
        calls["bw_r"] += 1

    fake_ext = types.SimpleNamespace(
        had_l_128=lambda x, y, s: None,
        had_r_128=lambda x, y, a, b, s: None,
    )
    qmod = SimpleNamespace(
        ext=fake_ext,
        preapply_had_l_=_orig_pre_l,
        preapply_had_r_=_orig_pre_r,
        blockwise_preapply_had_l_=_orig_bw_l,
        blockwise_preapply_had_r_=_orig_bw_r,
    )
    handle = install_fast_2sided_hooks(qmod, None)
    try:
        assert qmod.preapply_had_l_ is not _orig_pre_l
        assert qmod.preapply_had_r_ is not _orig_pre_r
        assert qmod.blockwise_preapply_had_l_ is not _orig_bw_l
        assert qmod.blockwise_preapply_had_r_ is not _orig_bw_r
        # CPU tensor falls back cleanly to original preapply_had_*_.
        t = torch.randn((128, 128), dtype=torch.float32)
        assert qmod.preapply_had_l_(t, 128) is t
        assert qmod.preapply_had_r_(t, 128) is t
        assert calls["l"] == 1 and calls["r"] == 1
    finally:
        remove_fast_2sided_hooks(handle)
    assert qmod.preapply_had_l_ is _orig_pre_l
    assert qmod.preapply_had_r_ is _orig_pre_r
    assert qmod.blockwise_preapply_had_l_ is _orig_bw_l
    assert qmod.blockwise_preapply_had_r_ is _orig_bw_r


def test_a5_adaptive_frac_wave_a100_and_h100() -> None:
    # A100-80GB (108 SMs)
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=80 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=108),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 216
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=2) == 128

    # H100-80GB (132 SMs)
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=80 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=132),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 264
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=2) == 132

    # Hooked get_temp_buffers_frac zeros temp_costs and exposes cache_clear.
    qmod = SimpleNamespace(
        get_temp_buffers_frac=lambda dev, ka: (
            torch.zeros((128, 2, 65536 >> ka), dtype=torch.half, device=dev),
            torch.empty((128, 256, 2048), dtype=torch.short, device=dev),
        ),
        clear_temp_buffers=lambda: None,
    )
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=80 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=108),
        moe_batch.install_moe_batch_hooks(qmod, None) as stats,
    ):
        assert stats["frac_wave_hooked"] is True
        tc, te = qmod.get_temp_buffers_frac("cpu", 3)
        assert tc.shape == (216, 2, 8192)
        assert te.shape == (216, 256, 2048)
        assert torch.count_nonzero(tc).item() == 0
        assert callable(qmod.get_temp_buffers_frac.cache_clear)


def test_reg_high1_fp16_weight_with_float32_quant_w_buf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HIGH #1: FP16 weight works cleanly with float32 quant_w_buf in 2d_push and ribbon."""
    torch.manual_seed(99)
    k, n = 128, 128
    w_f16 = (torch.randn((k, n), dtype=torch.float32) * 0.25).to(torch.float16)
    l_in = _make_block_ldl(k, seed=11)
    l_out = _make_block_ldl(n, seed=22)
    qmod = _make_mock_quant_mod()

    # Force float32 quant_w return mirroring ext.quantize_tiles behavior.
    def _qt_f32(tiles: torch.Tensor, qa: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        _ = qa
        qw = (torch.round(tiles.float() * 4.0) / 4.0).to(torch.float32)
        qi = torch.zeros_like(tiles, dtype=torch.short)
        return qw, qi

    qmod.quantize_tiles_multigpu = _qt_f32
    monkeypatch.delenv("PACK_LLAMA_NO_2D_PUSH", raising=False)
    wq_2d, enc_2d = ribbon_ldlq_2hess(
        w_f16, l_in, l_out, {"devices": [0]}, quant_mod=qmod, ribbon_width=4
    )
    assert wq_2d.dtype == torch.float16 and enc_2d.dtype == torch.short
    assert torch.isfinite(wq_2d).all()

    wq_st, enc_st = ribbon_ldlq_2hess(
        w_f16, l_in, l_out, {"devices": [0]}, quant_mod=qmod, ribbon_width=4, use_2d_push=False
    )
    assert wq_st.dtype == torch.float16 and enc_st.dtype == torch.short
    assert torch.equal(wq_2d, wq_st)
    assert torch.equal(enc_2d, enc_st)


def test_reg_high2_store_state_cumulative_bytes_and_oom_fallback() -> None:
    """HIGH #2 & LOW #9: store_state tracks cumulative GPU bytes and falls back cleanly on OOM."""

    qmod = SimpleNamespace()
    cmod = SimpleNamespace(
        store_state=lambda rs, dst=None: rs.cpu(),
        clear_temp_buffers=lambda: None,
    )
    handle = install_fast_2sided_hooks(qmod, cmod)
    try:
        # Simulate CUDA tensor with cumulative tracking & OOM fallback.
        class _FakeCudaTensor:
            def __init__(self, data: torch.Tensor) -> None:
                self._data = data
                self.is_cuda = True
                self.device = torch.device("cpu")
                self.dtype = data.dtype
                self.shape = data.shape

            def is_floating_point(self) -> bool:
                return self._data.is_floating_point()

            def dim(self) -> int:
                return self._data.dim()

            def numel(self) -> int:
                return self._data.numel()

            def element_size(self) -> int:
                return self._data.element_size()

            def is_contiguous(self) -> bool:
                return True

            def detach(self) -> Any:
                return self

            def clone(self) -> Any:
                raise torch.cuda.OutOfMemoryError("simulated OOM")

            def cpu(self) -> torch.Tensor:
                return self._data.clone()

            def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
                return self._data.to(*args, **kwargs)

            def copy_(self, src: Any) -> None:
                self._data.copy_(src._data if isinstance(src, _FakeCudaTensor) else src)

        orig_copy_to_cpu = f2s_pool._PinnedStateSlabPool.copy_to_cpu

        def _fake_copy_to_cpu(self: Any, rs_in: Any, slot_key: int | None = None) -> torch.Tensor:
            raw = rs_in._data if isinstance(rs_in, _FakeCudaTensor) else rs_in
            return orig_copy_to_cpu(self, raw, slot_key=slot_key)

        seen_needs: list[int] = []

        def _fake_should_keep(need_bytes: int, dev: Any = None, **kw: Any) -> bool:
            _ = dev, kw
            seen_needs.append(int(need_bytes))
            return True

        class _OkCudaTensor(_FakeCudaTensor):
            def clone(self) -> Any:
                return _OkCudaTensor(self._data.clone())

        with (
            patch.object(f2s_hooks, "_should_keep_state_on_gpu", side_effect=_fake_should_keep),
            patch.object(f2s_pool._PinnedStateSlabPool, "copy_to_cpu", _fake_copy_to_cpu),
        ):
            ok1 = _OkCudaTensor(torch.arange(16, dtype=torch.float32))
            ok2 = _OkCudaTensor(torch.arange(16, dtype=torch.float32))
            held1 = cmod.store_state(ok1, None)
            held2 = cmod.store_state(ok2, None)
            assert seen_needs == [64, 128]
            assert handle["gpu_state_stats"]["gpu_state_bytes"] == 128
            assert held1 is not None and held2 is not None

            src = _FakeCudaTensor(torch.arange(16, dtype=torch.float32))
            out = cmod.store_state(src, None)
            assert seen_needs == [64, 128, 192]
            assert out.device.type == "cpu"
            assert torch.equal(out, torch.arange(16, dtype=torch.float32))
            assert handle["gpu_state_stats"]["cpu_fallbacks"] == 1
    finally:
        remove_fast_2sided_hooks(handle)


def test_reg_inference_mode_hooks_and_ldlq() -> None:
    """Ensure hooks, LDLQ, jagged, and kron refit work cleanly inside torch.inference_mode()."""
    calls = {"unrot": 0}

    def _orig_unrotate(h: torch.Tensor, su: torch.Tensor) -> torch.Tensor:
        calls["unrot"] += 1
        return h * su.unsqueeze(0)

    qmod = _make_mock_quant_mod()
    qmod.unrotate_H = _orig_unrotate
    handle = install_fast_2sided_hooks(qmod, None)
    try:
        k, n = 128, 128
        w_ext = torch.randn((k, n), dtype=torch.float32) * 0.3
        l_in_ext = _make_block_ldl(k, seed=71)
        l_out_ext = _make_block_ldl(n, seed=72)
        h_ext = torch.eye(k, dtype=torch.float32)
        su_ext = torch.ones((k,), dtype=torch.float32)
        sv_ext = torch.ones((n,), dtype=torch.float32)
        h_out_ext = torch.ones((n,), dtype=torch.float32)

        with torch.inference_mode():
            # Inference tensors created inside inference_mode
            h_inf = torch.randn((64, 64), dtype=torch.float32)
            su_inf = torch.ones((64,), dtype=torch.float32)
            out1 = qmod.unrotate_H(h_inf, su_inf)
            out2 = qmod.unrotate_H(h_inf, su_inf)
            assert out1.shape == (64, 64) and out2.shape == (64, 64)
            assert calls["unrot"] == 2  # bypassed _version cache safely

            # Normal tensors inside inference_mode (cached cleanly)
            out3 = qmod.unrotate_H(h_ext, su_ext)
            out4 = qmod.unrotate_H(h_ext, su_ext)
            assert torch.equal(out3, out4)
            assert calls["unrot"] == 3

            # ribbon_ldlq_2hess (2D push & staircase) + jagged on inference tensors
            w_inf = torch.randn((k, n), dtype=torch.float32) * 0.3
            li_inf = _make_block_ldl(k, seed=81)
            lo_inf = _make_block_ldl(n, seed=82)
            wq_2d, enc_2d = ribbon_ldlq_2hess(
                w_inf, li_inf, lo_inf, {"devices": [0]}, quant_mod=qmod, ribbon_width=4
            )
            wq_st, enc_st = ribbon_ldlq_2hess(
                w_inf,
                li_inf,
                lo_inf,
                {"devices": [0]},
                quant_mod=qmod,
                ribbon_width=4,
                use_2d_push=False,
            )
            assert torch.equal(wq_2d, wq_st) and torch.equal(enc_2d, enc_st)
            wq_j, enc_j = ldlq_2hess_jagged(
                [w_inf], [li_inf], [lo_inf], [{"devices": [0]}], quant_mod=qmod, ribbon_width=4
            )
            assert torch.equal(wq_j[0], wq_st) and torch.equal(enc_j[0], enc_st)

            # Normal tensors created outside inference_mode passed into LDLQ
            wq_e, enc_e = ribbon_ldlq_2hess(
                w_ext, l_in_ext, l_out_ext, {"devices": [0]}, quant_mod=qmod, ribbon_width=4
            )
            assert torch.isfinite(wq_e).all() and enc_e.dtype == torch.short

            # refit_scales_kronecker_fp16 inside inference_mode
            su_r, sv_r = refit_scales_kronecker_fp16(
                w_ext,
                wq_e,
                h_ext,
                h_out_ext,
                su_ext,
                sv_ext,
                rounds=1,
                enable_ulp_quadratic_refit=False,
            )
            assert torch.isfinite(su_r).all() and torch.isfinite(sv_r).all()
    finally:
        remove_fast_2sided_hooks(handle)
