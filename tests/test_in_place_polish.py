"""Tests for in-place MoE router ridge alignment and compressed/streamed Stage 5 polish."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file


def _install_fake_exl3_model(
    monkeypatch: pytest.MonkeyPatch,
    *,
    router_w_ed: torch.Tensor,
    shift_vec: torch.Tensor,
    num_experts_per_tok: int = 2,
    transposed_live: bool = True,
    corrupt_q_in: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build a minimal fake exllamav3 module pair with one MoE layer containing routing_gate."""
    e_dim, d_dim = router_w_ed.shape
    live_w_q = (router_w_ed.T.contiguous() if transposed_live else router_w_ed.contiguous()).clone()
    live_w_r = (router_w_ed.T.contiguous() if transposed_live else router_w_ed.contiguous()).clone()
    downstream_inputs: list[torch.Tensor] = []

    class _FakeLinear:
        def __init__(self, key: str, weight: torch.Tensor, *, is_ref: bool) -> None:
            self.key = key
            self.inner = SimpleNamespace(weight=weight)
            self._is_ref = is_ref

        def forward(self, x: torch.Tensor, params: dict, out_dtype=None) -> torch.Tensor:
            w = self.inner.weight
            if transposed_live:
                return x.float() @ w.float()
            return x.float() @ w.float().T

    class _FakeMoEBlock:
        def __init__(self, *, is_ref: bool) -> None:
            self._is_ref = is_ref
            self.caps: dict = {}
            self.routing_gate = _FakeLinear(
                "model.layers.0.mlp.gate",
                live_w_r if is_ref else live_w_q,
                is_ref=is_ref,
            )
            self.num_experts_per_tok = num_experts_per_tok
            self.modules: list = []

        def load(self, _dev) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, state: torch.Tensor, params: dict) -> torch.Tensor:
            return state

        def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
            x_in = x.float()
            if not self._is_ref:
                x_in = (
                    corrupt_q_in.to(x_in.dtype) if corrupt_q_in is not None else (x_in + shift_vec)
                )
            logits = self.routing_gate.forward(x_in, params)
            if not self._is_ref:
                downstream_inputs.append(logits.detach().clone())
            return logits

    class _FakeHead:
        def __init__(self) -> None:
            self.caps: dict = {}
            self.modules: list = []

    class _FakeModel:
        def __init__(self, is_ref: bool) -> None:
            self.fwd_modules = [(_FakeMoEBlock(is_ref=is_ref), 0, 0), (_FakeHead(), 0, 1)]

        def prepare_inputs(self, r: torch.Tensor, _p: dict) -> torch.Tensor:
            # Map token IDs deterministically to input activations [1, T, D]
            g = torch.Generator(device="cpu")
            g.manual_seed(int(r.sum().item()) + 17)
            return torch.randn((r.shape[0], r.shape[1], d_dim), generator=g, dtype=torch.float32)

        def unload(self) -> None:
            pass

    fake_exl3_pkg = ModuleType("exllamav3")
    fake_mods = ModuleType("exllamav3.modules")
    fake_quant = ModuleType("exllamav3.modules.quant")
    fake_exl3_q = ModuleType("exllamav3.modules.quant.exl3")
    fake_exl3_q.int8_prefill_mode = 0

    def _make_cfg(d: str):
        is_ref = "ref" in str(d)
        return SimpleNamespace(
            _is_ref=is_ref,
            stc=SimpleNamespace(
                begin_deferred_load=lambda: None, end_deferred_load=lambda: None, close=lambda: None
            ),
        )

    fake_exl3_pkg.Config = SimpleNamespace(from_directory=_make_cfg)
    fake_exl3_pkg.Model = SimpleNamespace(from_config=lambda c: _FakeModel(c._is_ref))
    fake_mods.Linear = _FakeLinear
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3_pkg)
    monkeypatch.setitem(sys.modules, "exllamav3.modules", fake_mods)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant", fake_quant)
    monkeypatch.setitem(sys.modules, "exllamav3.modules.quant.exl3", fake_exl3_q)
    return downstream_inputs, live_w_q


def test_block_ridge_polish_aligns_and_patches_moe_router(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pack_llama.polish import run_exl3_block_ridge_polish

    torch.manual_seed(42)
    e_dim, d_dim = 6, 8
    w_ed = torch.randn((e_dim, d_dim), dtype=torch.float16)
    # Linear scale drift on quantized inputs causes logit MSE error that ridge fixes cleanly.
    shift = torch.linspace(-0.08, 0.08, d_dim, dtype=torch.float32)

    out_dir = tmp_path / "out"
    ref_dir = tmp_path / "ref"
    out_dir.mkdir()
    ref_dir.mkdir()
    rkey = "model.layers.0.mlp.gate.weight"
    save_file({rkey: w_ed.clone()}, str(out_dir / "model.safetensors"))

    batches = [torch.full((1, 32), i + 1, dtype=torch.long) for i in range(6)]
    downstream, live_w_q = _install_fake_exl3_model(
        monkeypatch, router_w_ed=w_ed, shift_vec=shift, transposed_live=True
    )

    res = run_exl3_block_ridge_polish(
        out_dir,
        ref_dir,
        batches=batches,
        num_train=4,
        align_routers=True,
        router_ridge_lambda=1e-2,
        router_max_rel_frob=0.1,
        device="cpu",
    )

    assert res["accepted_routers"] == 1
    assert res["rejected_routers"] == 0
    assert res["accepted"] is True
    assert res["applied"] is True
    assert len(res["per_router"]) == 1
    r_meta = res["per_router"][0]
    assert r_meta["logit_mse_after"] < r_meta["logit_mse_before"]
    assert r_meta["topk_agreement_after"] >= r_meta["topk_agreement_before"]

    # Verify safetensors shard patched in-place with [E, D] shape and FP16 dtype.
    patched = load_file(str(out_dir / "model.safetensors"))[rkey]
    assert patched.shape == (e_dim, d_dim)
    assert patched.dtype == torch.float16
    assert not torch.equal(patched, w_ed)

    # Verify live inner.weight updated in-place (transposed [D, E]) for downstream propagation.
    assert torch.allclose(live_w_q.float(), patched.T.float(), atol=1e-4)
    assert len(downstream) == 2 * len(batches)


def test_block_ridge_polish_router_rejects_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pack_llama.polish import run_exl3_block_ridge_polish

    torch.manual_seed(9)
    e_dim, d_dim = 6, 8
    w_ed = torch.randn((e_dim, d_dim), dtype=torch.float16)

    out_dir = tmp_path / "out"
    ref_dir = tmp_path / "ref"
    out_dir.mkdir()
    ref_dir.mkdir()
    rkey = "model.layers.0.mlp.gate.weight"
    save_file({rkey: w_ed.clone()}, str(out_dir / "model.safetensors"))

    batches = [torch.full((1, 24), i + 1, dtype=torch.long) for i in range(6)]
    # Zero shift -> router already matches reference exactly, so ridge must reject.
    _install_fake_exl3_model(
        monkeypatch, router_w_ed=w_ed, shift_vec=torch.zeros(d_dim), transposed_live=True
    )
    res_rej = run_exl3_block_ridge_polish(
        out_dir, ref_dir, batches=batches, num_train=4, align_routers=True, device="cpu"
    )
    assert res_rej["accepted_routers"] == 0
    assert res_rej["rejected_routers"] == 1
    assert res_rej["accepted"] is False
    assert torch.equal(load_file(str(out_dir / "model.safetensors"))[rkey], w_ed)

    # align_routers=False skips router capture and alignment completely.
    res_off = run_exl3_block_ridge_polish(
        out_dir, ref_dir, batches=batches, num_train=4, align_routers=False, device="cpu"
    )
    assert res_off["accepted_routers"] == 0
    assert res_off["rejected_routers"] == 0
    assert res_off["per_router"] == []


def test_compressed_exl3_linear_parity_and_offload() -> None:
    from pack_llama.polish import (
        StreamedBlockOffloader,
        _CompressedEXL3Linear,
        _fwht_128,
        _ScaledFrozenLinear,
    )

    torch.manual_seed(77)
    k_dim, n_dim = 128, 128
    w_rot = torch.randn((k_dim, n_dim), dtype=torch.float32) * 0.2
    suh = torch.rand((k_dim,), dtype=torch.float32) * 0.5 + 0.75
    svh = torch.rand((n_dim,), dtype=torch.float32) * 0.5 + 0.75
    bias = torch.randn((n_dim,), dtype=torch.float32) * 0.05
    x = torch.randn((2, 8, k_dim), dtype=torch.float32)

    # Compute exact unrotated [out, in] matrix matching EXL3BilateralAutograd CPU path:
    # y = H_n(H_k(x * suh) @ w_rot) * svh + b = (x * suh) @ (H_k(H_n(w_rot))) * svh + b.
    w_unrot_kn = _fwht_128(_fwht_128(w_rot, 128).T, 128).T
    ref_lin = _ScaledFrozenLinear(
        w_unrot_kn.T.contiguous().to(torch.float32),
        svh,
        suh,
        bias,
        train_suh=True,
        train_bias=True,
    )
    ref_lin.w_unit = w_unrot_kn.T.contiguous().to(torch.float32)

    comp_lin = _CompressedEXL3Linear(
        w_rot,
        svh,
        suh,
        bias,
        slice_cols=128,
        train_suh=True,
        train_bias=True,
    )

    y_ref = ref_lin(x)
    y_comp = comp_lin(x)
    assert torch.allclose(y_comp, y_ref, atol=1e-3, rtol=1e-3)

    g_out = torch.randn_like(y_ref)
    y_ref.backward(g_out)
    y_comp.backward(g_out)
    assert comp_lin.suh_delta is not None and ref_lin.suh_delta is not None
    assert torch.allclose(comp_lin.suh_delta.grad, ref_lin.suh_delta.grad, atol=1e-3, rtol=1e-2)
    assert torch.allclose(comp_lin.svh_delta.grad, ref_lin.svh_delta.grad, atol=1e-3, rtol=1e-2)
    assert torch.allclose(comp_lin.bias.grad, ref_lin.bias.grad, atol=1e-3, rtol=1e-2)

    # Verify StreamedBlockOffloader captures the frozen trellis buffer while keeping deltas trainable.
    blk = torch.nn.Sequential(comp_lin)
    off = StreamedBlockOffloader([blk], "cpu", min_offload_bytes=1024)
    assert off.offloaded_bytes() >= w_rot.numel() * w_rot.element_size()
    assert comp_lin.suh_delta.requires_grad
    assert comp_lin.svh_delta.requires_grad


def test_find_decoder_layers_layouts() -> None:
    from pack_llama.polish import _find_decoder_layers

    class _Blk(torch.nn.Module):
        pass

    m1 = torch.nn.Module()
    m1.model = torch.nn.Module()
    m1.model.layers = torch.nn.ModuleList([_Blk(), _Blk(), _Blk()])
    assert len(_find_decoder_layers(m1) or []) == 3

    m2 = torch.nn.Module()
    m2.model = torch.nn.Module()
    m2.model.language_model = torch.nn.Module()
    m2.model.language_model.layers = torch.nn.ModuleList([_Blk(), _Blk()])
    assert len(_find_decoder_layers(m2) or []) == 2

    m3 = torch.nn.Module()
    m3.transformer = torch.nn.Module()
    m3.transformer.h = torch.nn.ModuleList([_Blk(), _Blk(), _Blk(), _Blk()])
    assert len(_find_decoder_layers(m3) or []) == 4

    assert _find_decoder_layers(torch.nn.Linear(4, 4)) is None
