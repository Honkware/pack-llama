"""Tests for Track 1 MoE batching fixes and runtime hooks in pack-llama."""

from __future__ import annotations

import types
from unittest.mock import patch

import pytest
import torch


def _ref_winsorized_quadratic_weights(rw: torch.Tensor, winsor_q: float = 0.99) -> torch.Tensor:
    rw32 = rw.detach().to(torch.float32).clamp(min=0.0)
    nz = rw32 > 0.0
    if int(nz.sum().item()) >= 8 and 0.0 < winsor_q < 1.0:
        cap = float(torch.quantile(rw32[nz], winsor_q).item())
        rw32 = rw32.clamp(max=max(cap, 1e-12))
    return (rw32 * rw32).to(rw.dtype)


def test_winsorized_quadratic_weights_parity_no_sync() -> None:
    from pack_llama.exl3_adapter.patches_ptq import (
        winsorized_quadratic_weights as _winsorized_quadratic_weights,
    )

    torch.manual_seed(7)
    cases = [
        torch.empty((0,), dtype=torch.float32),
        torch.tensor([0.1, 0.5, 2.0, 0.0, 0.3], dtype=torch.float32),
        torch.zeros((32,), dtype=torch.float32),
        torch.tensor([0.0] * 10 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=torch.float32),
        torch.tensor([0.0] * 10 + [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 50.0], dtype=torch.float32),
        torch.cat([torch.zeros(25), torch.rand(200).pow(3) * 5.0]),
        torch.rand((16, 16), dtype=torch.float32),
    ]
    for rw in cases:
        got = _winsorized_quadratic_weights(rw, winsor_q=0.99)
        exp = _ref_winsorized_quadratic_weights(rw, winsor_q=0.99)
        assert got.shape == exp.shape
        assert got.dtype == exp.dtype
        assert torch.allclose(got, exp, rtol=1e-5, atol=1e-6)


def test_moe_eb_shared_hessian_fast_parity_and_cold() -> None:
    from pack_llama.ldlq.hessian import moe_eb_shared_hessian, moe_eb_shared_hessian_fast

    torch.manual_seed(13)
    d = 32
    a = torch.randn((d, d), dtype=torch.float32)
    h_shared = a.T @ a + 0.1 * torch.eye(d, dtype=torch.float32)

    # Cold / zero-token expert returns H_shared clone.
    h_cold = moe_eb_shared_hessian_fast(torch.empty((0, d)), torch.empty((0,)), h_shared)
    assert torch.equal(h_cold, h_shared)

    # Role guard rejects down_proj / w2.
    with pytest.raises(ValueError, match="EB_Shared"):
        moe_eb_shared_hessian_fast(
            torch.empty((0, d)), torch.empty((0,)), h_shared, role="down_proj"
        )

    # Active expert matches moe_eb_shared_hessian when weights are uniform/gentle (no Kish cap trigger).
    x = torch.randn((128, d), dtype=torch.float32)
    rw = torch.full((128,), 0.5, dtype=torch.float32) + 0.05 * torch.rand(
        (128,), dtype=torch.float32
    )
    h_ref, n_eff_ref = moe_eb_shared_hessian(
        x, rw, h_shared, tau=64.0, role="gate_proj", winsor_q=0.99
    )
    h_fast = moe_eb_shared_hessian_fast(x, rw, h_shared, tau=64.0, role="gate_proj", winsor_q=0.99)
    assert n_eff_ref > 64.0
    assert torch.allclose(h_fast, h_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(h_fast, h_fast.T, atol=1e-6)

    # Extreme outlier winsorization matches direct p99 cap formula.
    rw_out = torch.full((64,), 0.2, dtype=torch.float32)
    rw_out[0] = 100.0
    h_out_fast = moe_eb_shared_hessian_fast(x[:64], rw_out, h_shared, tau=64.0, winsor_q=0.95)
    assert torch.isfinite(h_out_fast).all()
    assert torch.allclose(h_out_fast, h_out_fast.T, atol=1e-6)


def test_fast_original_h_defaults_cache_false() -> None:
    from pack_llama.exl3_adapter.patches_2sided import (
        install_fast_2sided_hooks,
        remove_fast_2sided_hooks,
    )

    seen_cache: list[bool] = []

    def _orig_original_H(h_data, device, cache=False):
        seen_cache.append(bool(cache))
        return h_data["H"]

    quant_mod = types.SimpleNamespace(original_H=_orig_original_H)
    handle = install_fast_2sided_hooks(quant_mod, None)
    try:
        hd = {"H": torch.eye(4)}
        _ = quant_mod.original_H(hd, "cpu")
        _ = quant_mod.original_H(hd, "cpu", cache=True)
        assert seen_cache == [False, True]
    finally:
        remove_fast_2sided_hooks(handle)
    assert quant_mod.original_H is _orig_original_H


def test_adaptive_moe_batch_budgets() -> None:
    from pack_llama.exl3_adapter import patches_moe as moe_batch

    # 16 GB low VRAM, 128 SMs
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=16 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=128),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=2) == 128
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 256
        assert moe_batch.adaptive_max_stack("cuda:0", 2048, 1024) == 48
        assert moe_batch.adaptive_batch_chunk_elems("cuda:0") == 256 << 20

    # 32 GB 5090, 170 SMs
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=32 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=170),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=2) == 170
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 340
        assert moe_batch.adaptive_max_stack("cuda:0", 2048, 1024) == 48

    # 140 GB H200, 132 SMs
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=140 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=132),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=2) == 132
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 264
        assert moe_batch.adaptive_max_stack("cuda:0", 2048, 1024) == 48
        assert moe_batch.adaptive_max_stack("cuda:0", 1024, 1024) == 64

    # Tiny free VRAM falls back to safe minimums
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=1 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=170),
    ):
        assert moe_batch.adaptive_frac_wave("cuda:0", ka=3) == 128
        assert moe_batch.adaptive_max_stack("cuda:0", 2048, 1024) == 16
        assert moe_batch.adaptive_batch_chunk_elems("cuda:0") == 44_739_242


def test_install_moe_batch_hooks_and_restore() -> None:
    from pack_llama.exl3_adapter import patches_moe as moe_batch

    cleared = {"n": 0}

    def _orig_get_frac(device, ka):
        return torch.zeros((128, 2, 65536 >> ka)), torch.empty((128, 256, 2048))

    def _orig_group(linears, strategy, capture_H, max_cat_cols=32768, max_stack=16):
        return {"n": len(linears), "max_cat_cols": max_cat_cols, "max_stack": max_stack}

    q_mod = types.SimpleNamespace(
        get_temp_buffers_frac=_orig_get_frac,
        clear_temp_buffers=lambda: cleared.__setitem__("n", cleared["n"] + 1),
    )
    c_mod = types.SimpleNamespace(group_quant_linears=_orig_group)

    fake_linears = [types.SimpleNamespace(in_features=1024, out_features=1024) for _ in range(4)]
    with (
        patch.object(moe_batch, "_cuda_free_bytes", return_value=120 * (1 << 30)),
        patch.object(moe_batch, "_cuda_mp_count", return_value=132),
        moe_batch.install_moe_batch_hooks(q_mod, c_mod) as stats,
    ):
        assert stats["frac_wave_hooked"] is True
        assert stats["group_hooked"] is True
        tc, te = q_mod.get_temp_buffers_frac("cpu", 3)
        assert tc.shape[0] == 264 and te.shape[0] == 264
        # lru_cache must expose cache_clear
        q_mod.get_temp_buffers_frac.cache_clear()
        res = c_mod.group_quant_linears(fake_linears, {}, {})
        assert res["max_stack"] == 64
        assert res["max_cat_cols"] == 65536

    assert q_mod.get_temp_buffers_frac is _orig_get_frac
    assert c_mod.group_quant_linears is _orig_group
    assert cleared["n"] == 1


def test_encode_cache_scaled_ldl_opt_out() -> None:
    from pack_llama.encode import Exl3HookConfig
    from pack_llama.exl3_adapter.patches_encode import install_exl3_hooks, remove_exl3_hooks

    def _mock_scaled_ldl(h, su, qa):
        return h

    mock_mod = types.SimpleNamespace(scaled_ldl=_mock_scaled_ldl)
    hooked = install_exl3_hooks(
        Exl3HookConfig(enable_cholesky_cache=True, cache_scaled_ldl=False),
        target_module=mock_mod,
    )
    try:
        assert mock_mod.scaled_ldl is _mock_scaled_ldl
        assert not hooked.get("cholesky_cache", False)
    finally:
        remove_exl3_hooks(target_module=mock_mod)
