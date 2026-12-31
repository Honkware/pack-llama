"""Oracle tests for PR-targeted H_out shrinkage, symmetric attn floors, and allocator fixes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pack_llama.core.specs import ModelTopology, QuantJobConfig
from pack_llama.encode.scale_meta import _coerce_hout_tensor
from pack_llama.ldlq.hessian import cap_hout_diag, pr_targeted_shrink_hout
from pack_llama.runner.convert_args import build_convert_argv, build_launch_recipe


def test_pr_targeted_shrink_hout_2d_and_3d_trace_preserving() -> None:
    g = torch.Generator().manual_seed(42)
    a = torch.randn((16, 16), generator=g, dtype=torch.float32)
    h2 = a @ a.T + 1e-3 * torch.eye(16)
    h2[0, 0] += 40.0
    out2, rho2, pr_b, pr_a = pr_targeted_shrink_hout(h2, pr_target=0.05, rho_max=0.95)
    assert 0.0 <= float(rho2) <= 0.95
    assert float(pr_a) >= float(pr_b) - 1e-6
    assert out2.diagonal().mean().item() == pytest.approx(1.0, abs=1e-4)

    h3 = torch.stack([h2, torch.eye(16)])
    out3, rho3, pr_b3, pr_a3 = pr_targeted_shrink_hout(h3, pr_target=0.05, rho_max=0.95)
    assert out3.shape == (2, 16, 16)
    assert isinstance(rho3, torch.Tensor) and rho3.shape == (2,)
    assert float(rho3[1].item()) == pytest.approx(0.95, abs=1e-4)
    assert torch.all(pr_a3 >= pr_b3 - 1e-6)


def test_cap_hout_diag_and_coerce_hout_full_2d_cutoff() -> None:
    d = torch.tensor([0.001, 1.0, 1.0, 1.0, 1000.0], dtype=torch.float32)
    c = cap_hout_diag(d, max_ratio=16.0)
    assert c.max().item() <= 16.01
    assert c[0].item() == pytest.approx(0.001, abs=1e-6)

    small_full = torch.eye(64, dtype=torch.float32) * 2.0
    big_full = torch.eye(4097, dtype=torch.float32) * 2.0

    class _FakeSymHandle:
        def __init__(self, mat: torch.Tensor) -> None:
            self.shape = mat.shape
            self._mat = mat

        def unpack_scaled(self, device: torch.device, scale: torch.Tensor) -> torch.Tensor:
            return (self._mat.clone() * scale.unsqueeze(0) * scale.unsqueeze(1)).to(device)

        def diag(self) -> torch.Tensor:
            return self._mat.diagonal().clone()

    t_small = _coerce_hout_tensor(_FakeSymHandle(small_full))
    t_big = _coerce_hout_tensor(_FakeSymHandle(big_full))
    t_big_optin = _coerce_hout_tensor(_FakeSymHandle(big_full), max_2d_dim=8192)
    t_capped = _coerce_hout_tensor(_FakeSymHandle(small_full), max_2d_dim=32)
    assert t_small is not None and t_small.ndim == 2
    assert t_big is not None and t_big.ndim == 1
    assert t_big_optin is not None and t_big_optin.ndim == 2
    assert t_capped is not None and t_capped.ndim == 1


def test_launch_recipe_symmetric_attn_floor_and_out_scales_auto(tmp_path: Path) -> None:
    topo = ModelTopology(
        arch="LlamaForCausalLM",
        num_layers=8,
        hidden_size=256,
        intermediate_size=512,
        vocab_size=1024,
        head_dim=64,
        num_q_heads=4,
        num_kv_heads=2,
    )
    rcp = build_launch_recipe(topo, 4.0, head_bits=6.0)
    assert "*.self_attn.*" in rcp
    cfg = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=tmp_path / "w",
        out_dir=tmp_path / "o",
        target_bpw=4.0,
        hessians_dir=tmp_path / "hess",
        out_scales="auto",
    )
    argv = build_convert_argv(cfg, topo)
    assert argv[argv.index("--out_scales") + 1] == "yaqa"
