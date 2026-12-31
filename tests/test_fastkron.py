"""Theorem 2.1 equivalence, cubic scaling, and zero-fork dispatch tests for FastKron."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pack_llama.exl3_adapter.patches_kernels import (
    ENV_FASTKRON,
    attach_kernel_hooks,
)
from pack_llama.exl3_adapter.stack import Exl3HookStack
from pack_llama.ldlq.fastkron import (
    FastKronStats,
    fastkron_env_enabled,
    fastkron_ldlq_2hess_blocked,
    fastkron_ldlq_2sided,
    naive_kron_ldlq_2sided,
)


def _rand_unit_lower(n: int, *, dtype: torch.dtype, scale: float = 0.03) -> torch.Tensor:
    mat = torch.tril(torch.randn((n, n), dtype=dtype) * scale, diagonal=-1)
    mat.diagonal().fill_(1.0)
    return mat


def _smooth_quant(x: torch.Tensor) -> torch.Tensor:
    # Deterministic nonlinear quantizer avoiding discontinuous 0.5-tie flips across associativity.
    return x - 0.15 * torch.sin(3.0 * x)


@pytest.mark.parametrize("shape", [(64, 96), (128, 256), (256, 128)])
def test_fastkron_theorem21_fp64_and_fp32_exact_equivalence(shape: tuple[int, int]) -> None:
    """Prove Theorem 2.1 exact fixed-point equivalence (< 1e-11 FP64, < 1e-5 FP32)."""
    m, n = shape
    torch.manual_seed(1000 + m * 7 + n)

    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
        W = torch.randn((m, n), dtype=dtype) * 0.5
        L_in = _rand_unit_lower(m, dtype=dtype, scale=0.02)
        L_out = _rand_unit_lower(n, dtype=dtype, scale=0.02)

        W_hat, E = fastkron_ldlq_2sided(W, L_in, L_out, _smooth_quant, leaf_size=16)
        assert W_hat.shape == (m, n) and E.shape == (m, n)
        torch.testing.assert_close(E, W - W_hat, atol=tol, rtol=0.0)

        # Unique strictly-upper-triangular fixed-point characterization:
        # W_hat == Q(W + L_in^T @ E @ L_out - E)
        exact_target = W + (L_in.T @ E @ L_out - E)
        expected_hat = _smooth_quant(exact_target)
        max_err = float((W_hat - expected_hat).abs().max().item())
        assert max_err < tol, f"shape={shape} dtype={dtype}: max_err={max_err:.3e} >= {tol:.1e}"


def test_fastkron_matches_naive_kron_ldlq_directly() -> None:
    """Direct element-by-element parity vs explicit O(m^2 n^2) naive Kronecker LDLQ."""
    torch.manual_seed(42)
    m, n = 24, 36
    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-5)):
        W = torch.randn((m, n), dtype=dtype) * 0.4
        L_in = _rand_unit_lower(m, dtype=dtype, scale=0.03)
        L_out = _rand_unit_lower(n, dtype=dtype, scale=0.03)

        wh_naive, e_naive, naive_flops = naive_kron_ldlq_2sided(W, L_in, L_out, _smooth_quant)
        wh_fast, e_fast, stats = fastkron_ldlq_2sided(
            W, L_in, L_out, _smooth_quant, leaf_size=6, return_stats=True
        )
        assert isinstance(stats, FastKronStats)
        assert float((wh_fast - wh_naive).abs().max().item()) < tol
        assert float((e_fast - e_naive).abs().max().item()) < tol
        assert stats.gemm_flops < naive_flops

    # Also verify discrete torch.round parity on a clean matrix.
    W_d = torch.randn((16, 24), dtype=torch.float64) * 2.0
    L1_d = _rand_unit_lower(16, dtype=torch.float64, scale=0.01)
    L2_d = _rand_unit_lower(24, dtype=torch.float64, scale=0.01)
    wh_n, _, _ = naive_kron_ldlq_2sided(W_d, L1_d, L2_d, torch.round)
    wh_f, _ = fastkron_ldlq_2sided(W_d, L1_d, L2_d, torch.round, leaf_size=4)
    torch.testing.assert_close(wh_f, wh_n, atol=1e-12, rtol=0.0)


def test_fastkron_cubic_flop_scaling_vs_quartic_naive() -> None:
    """Verify O(mn(m+n)) cubic scaling (~8x per 2x dim) vs O(m^2 n^2) quartic (~16x)."""
    torch.manual_seed(7)
    flops_by_n: dict[int, int] = {}
    for size in (32, 64, 128, 256):
        W = torch.randn((size, size), dtype=torch.float32) * 0.2
        L1 = _rand_unit_lower(size, dtype=torch.float32, scale=0.01)
        L2 = _rand_unit_lower(size, dtype=torch.float32, scale=0.01)
        _, _, stats = fastkron_ldlq_2sided(W, L1, L2, _smooth_quant, leaf_size=8, return_stats=True)
        assert isinstance(stats, FastKronStats)
        flops_by_n[size] = stats.gemm_flops

    ratio_64_128 = flops_by_n[128] / flops_by_n[64]
    ratio_128_256 = flops_by_n[256] / flops_by_n[128]
    # Cubic scaling gives ~8.0x per doubling (vs 16.0x for quartic).
    assert 6.5 <= ratio_64_128 <= 9.5, f"Non-cubic ratio 64->128: {ratio_64_128:.2f}"
    assert 7.0 <= ratio_128_256 <= 9.0, f"Non-cubic ratio 128->256: {ratio_128_256:.2f}"

    # Naive quartic work at 256x256 is ~2 * (256^2 / 2)^2 ~ 2.15e9 flops; FastKron is O(256^3).
    naive_approx_256 = (256 * 256 * 256 * 256) // 2
    assert flops_by_n[256] * 10 < naive_approx_256


def test_fastkron_blocked_exl3_interface_and_zero_fork_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 16x16 blocked EXL3 interface + PACK_LLAMA_FASTKRON default-OFF zero-fork proxy."""
    assert fastkron_env_enabled(False) is False

    perm = torch.randperm(256, dtype=torch.long)
    perm_i = torch.argsort(perm)
    orig_ldlq_calls = 0

    def _orig_ldlq_2hess(*_args: object, **_kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal orig_ldlq_calls
        orig_ldlq_calls += 1
        return torch.zeros((32, 32)), torch.zeros((2, 2, 256), dtype=torch.short)

    class DummyQMod:
        ext = SimpleNamespace()
        ldlq_2hess = staticmethod(_orig_ldlq_2hess)

        @staticmethod
        def tensor_core_perm(dev: torch.device) -> torch.Tensor:
            return perm.to(dev)

        @staticmethod
        def tensor_core_perm_i(dev: torch.device) -> torch.Tensor:
            return perm_i.to(dev)

        @staticmethod
        def quantize_tiles_multigpu(
            tiles: torch.Tensor, _qa: dict[str, object]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q = torch.round(tiles * 4.0) / 4.0
            idx = torch.zeros_like(tiles, dtype=torch.short)
            return q, idx

    qmod = DummyQMod()
    torch.manual_seed(99)
    W = torch.randn((32, 48), dtype=torch.float32) * 0.5
    L_in = _rand_unit_lower(32, dtype=torch.float32, scale=0.02)
    L_out = _rand_unit_lower(48, dtype=torch.float32, scale=0.02)

    # Default OFF: qmod.ldlq_2hess is NOT replaced.
    with Exl3HookStack() as stack:
        h_off = attach_kernel_hooks(stack, qmod, force_fallback=True)
        assert h_off.fastkron_active is False
        assert qmod.ldlq_2hess is _orig_ldlq_2hess

    # Opt-in via PACK_LLAMA_FASTKRON=1: routes qmod.ldlq_2hess to fastkron_ldlq_2hess_blocked.
    monkeypatch.setenv(ENV_FASTKRON, "1")
    with Exl3HookStack() as stack:
        h_on = attach_kernel_hooks(stack, qmod, force_fallback=True)
        assert h_on.fastkron_active is True
        wq, enc = qmod.ldlq_2hess(W, L_in, L_out, {"K": 4})
        assert h_on.fastkron_calls == 1
        assert wq.shape == (32, 48)
        assert enc.shape == (2, 3, 256)
        assert orig_ldlq_calls == 0

    # LIFO teardown restores exact original ldlq_2hess.
    assert qmod.ldlq_2hess is _orig_ldlq_2hess

    # Direct blocked call matches.
    wq_dir, enc_dir = fastkron_ldlq_2hess_blocked(W, L_in, L_out, {"K": 4}, quant_mod=qmod)
    torch.testing.assert_close(wq_dir, wq, atol=1e-6, rtol=0.0)
    assert torch.equal(enc_dir, enc)
