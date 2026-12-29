"""Oracle tests for bounded multiplicative log-coordinates and norm offset probing."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from pack_llama.polish.surgery_hf import (
    _LogCoordNormState,
    _probe_norm_weight_offset,
    _ScaledFrozenLinear,
)


def test_scaled_frozen_linear_log_coords_bounded_and_sign_preserving() -> None:
    w_unit = torch.randn((8, 6), dtype=torch.float32)
    suh = torch.tensor([1.0, -2.0, 0.5, 1.5, -0.8, 2.5], dtype=torch.float32)
    svh = torch.tensor([0.5, -1.0, 1.2, 0.7, -0.9, 1.1, 2.0, 0.3], dtype=torch.float32)
    lin = _ScaledFrozenLinear(
        w_unit,
        svh,
        suh,
        max_scale_delta=0.10,
    )
    assert lin.suh_delta is not None
    with torch.no_grad():
        lin.suh_delta.fill_(5.0)
        lin.svh_delta.fill_(-5.0)
    eff_u = lin.effective_suh()
    assert eff_u is not None
    eff_u = eff_u.detach()
    eff_v = lin.effective_svh().detach()
    assert torch.allclose(eff_u, suh * math.exp(0.10), rtol=1e-4, atol=1e-4)
    assert torch.allclose(eff_v, svh * math.exp(-0.10), rtol=1e-4, atol=1e-4)
    assert torch.all(torch.sign(eff_u) == torch.sign(suh))
    assert torch.all(torch.sign(eff_v) == torch.sign(svh))


def test_log_coord_norm_state_registers_buffers_and_restores_weight() -> None:
    class _DummyNorm(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * (1.0 + self.weight)

    w_init = torch.tensor([0.0, 0.05, -0.02, 0.10], dtype=torch.bfloat16)
    norm = _DummyNorm(w_init.clone())
    orig_param = norm.weight
    state = _LogCoordNormState(norm, w_init.clone(), offset_c=1.0, max_norm_delta=0.05)

    assert "weight" not in norm._parameters
    assert "_pl_norm_g_base" in norm._buffers
    assert "_pl_norm_active_mask" in norm._buffers
    assert "_pl_norm_delta" in norm._parameters

    x = torch.ones((2, 4), dtype=torch.float32)
    y0 = norm(x)
    assert torch.allclose(y0, x * (1.0 + w_init.float()), atol=1e-2)

    state.detach_hook()
    assert "weight" in norm._parameters
    assert norm._parameters["weight"] is orig_param


def test_probe_norm_weight_offset_distinguishes_zero_and_one_plus_w() -> None:
    class _NormOne(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            return (x.float() * rms * (1.0 + self.weight.float())).to(x.dtype)

    class _NormZero(nn.Module):
        def __init__(self, w: torch.Tensor) -> None:
            super().__init__()
            self.weight = nn.Parameter(w)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            return (x.float() * rms * self.weight.float()).to(x.dtype)

    n1 = _NormOne(torch.zeros((8,), dtype=torch.float32))
    n0 = _NormZero(torch.ones((8,), dtype=torch.float32))
    c1, _m1 = _probe_norm_weight_offset(n1, n1.weight.detach())
    c0, _m0 = _probe_norm_weight_offset(n0, n0.weight.detach())
    assert c1 == pytest.approx(1.0)
    assert c0 == pytest.approx(0.0)
