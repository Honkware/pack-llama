"""Oracle tests for pre-quant algebraic folding, out_sens rescaling, and packed FP16 guards."""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pack_llama.core.specs import ArchTrait
from pack_llama.encode.algebraic_fold import apply_ssm_norm_out_fold, apply_swiglu_up_down_fold
from pack_llama.encode.block_vo import apply_block_vo_diagonal_transform
from pack_llama.exl3_adapter.patches_fold import (
    install_algebraic_fold_hooks,
    remove_algebraic_fold_hooks,
)


def _make_pair(inter: int = 8, hid: int = 6):
    torch.manual_seed(0)
    w_gate = torch.randn((hid, inter), dtype=torch.float32)
    w_up = torch.randn((hid, inter), dtype=torch.float32)
    w_down = torch.randn((inter, hid), dtype=torch.float32)
    w_down[:4] *= 8.0
    x = torch.randn((16, hid), dtype=torch.float32)
    act_out = F.silu(x @ w_gate) * (x @ w_up)
    h_down = act_out.T @ act_out
    up_lin = SimpleNamespace(
        key="model.layers.0.mlp.up_proj",
        qmap="up",
        inner=SimpleNamespace(weight=w_up.clone(), bias=None),
    )
    down_lin = SimpleNamespace(
        key="model.layers.0.mlp.down_proj",
        qmap="down",
        inner=SimpleNamespace(weight=w_down.clone(), bias=None),
    )
    cap_h = {"down": {"H": h_down.clone()}}
    return x, w_gate, w_up, w_down, h_down, up_lin, down_lin, cap_h


def test_swiglu_up_down_fold_preserves_forward_and_objective() -> None:
    x, w_gate, w_up, w_down, h_down, up_lin, down_lin, cap_h = _make_pair()
    y_ref = (F.silu(x @ w_gate) * (x @ w_up)) @ w_down
    divs: dict[str, torch.Tensor] = {}

    applied = apply_swiglu_up_down_fold(
        [up_lin, down_lin],
        cap_h,
        module_meta={"gated": True, "activation_fn": "silu", "unpadded_inter_dim": 6},
        up_hout_div_out=divs,
    )
    assert applied == 1
    up_key = "model.layers.0.mlp.up_proj"
    assert up_key in divs
    # Padded channels [6:] must stay pinned at 1.0.
    assert torch.allclose(divs[up_key][6:], torch.ones(2))

    y_folded = (F.silu(x @ w_gate) * (x @ up_lin.inner.weight)) @ down_lin.inner.weight
    assert torch.allclose(y_folded, y_ref, atol=1e-4, rtol=1e-4)

    # Objective invariance: W_down^T H_down W_down unchanged.
    lhs = down_lin.inner.weight.T @ cap_h["down"]["H"] @ down_lin.inner.weight
    rhs = w_down.T @ h_down @ w_down
    assert torch.allclose(lhs, rhs, atol=1e-3, rtol=1e-3)


def test_swiglu_fold_guards_and_out_sens_rescaling() -> None:
    _, _, _, _, _, up_lin, down_lin, cap_h = _make_pair()
    # Non-zero act_limit must skip folding.
    assert (
        apply_swiglu_up_down_fold(
            [up_lin, down_lin],
            cap_h,
            module_meta={"gated": True, "activation_fn": "silu", "act_limit": 4.0},
        )
        == 0
    )
    # Packed FP16 linear must skip folding and block_vo.
    packed_up = SimpleNamespace(
        key="model.layers.0.mlp.up_proj",
        qmap="up",
        inner=SimpleNamespace(weight=up_lin.inner.weight.clone(), dequant_weight=lambda: None),
    )
    assert apply_swiglu_up_down_fold([packed_up, down_lin], cap_h) == 0
    assert (
        apply_block_vo_diagonal_transform(
            [
                SimpleNamespace(
                    key="model.layers.0.self_attn.v_proj",
                    qmap="v",
                    inner=SimpleNamespace(dequant_weight=lambda: None),
                ),
                SimpleNamespace(
                    key="model.layers.0.self_attn.o_proj",
                    qmap="o",
                    inner=SimpleNamespace(weight=torch.eye(4)),
                ),
            ],
            {},
        )
        is False
    )

    seen_out_sens: dict[str, torch.Tensor] = {}

    def _orig_q(in_args, linears, cfg, strat, idx, devs, ratios, cap, state, out_sens):
        del in_args, linears, cfg, strat, idx, devs, ratios, cap, state
        seen_out_sens.update(out_sens)

    conv = SimpleNamespace(quantize_linears_single=_orig_q)
    handle = install_algebraic_fold_hooks(conv, enable_up_down_fold=True, traits=ArchTrait.NONE)
    try:
        orig_sens = torch.ones((8,), dtype=torch.float32) * 4.0
        out_sens_in = {"model.layers.0.mlp.up_proj": orig_sens.clone()}
        conv.quantize_linears_single(
            {}, [up_lin, down_lin], None, {}, 0, [0], [1.0], cap_h, None, out_sens_in
        )
        assert "model.layers.0.mlp.up_proj" in seen_out_sens
        assert not torch.allclose(seen_out_sens["model.layers.0.mlp.up_proj"], orig_sens)
        # Caller dict must remain untouched (shallow copy).
        assert torch.allclose(out_sens_in["model.layers.0.mlp.up_proj"], orig_sens)
    finally:
        remove_algebraic_fold_hooks(conv, handle)


def test_ssm_norm_out_fold_preserves_forward_and_dtype() -> None:
    torch.manual_seed(3)
    w_norm = torch.linspace(0.5, 2.0, 8, dtype=torch.bfloat16)
    w_o = torch.randn((8, 6), dtype=torch.float32)
    h_o = torch.diag(torch.linspace(0.5, 3.0, 8, dtype=torch.float32))
    norm_mod = SimpleNamespace(weight=w_norm.clone(), constant_bias=1.0)
    mod = SimpleNamespace(ssm_norm=norm_mod)
    o_lin = SimpleNamespace(
        key="model.layers.0.linear_attn.o_proj",
        qmap="o",
        inner=SimpleNamespace(weight=w_o.clone(), bias=None),
    )
    x = torch.randn((4, 8), dtype=torch.float32)
    y_ref = (x * (w_norm.float() + 1.0)) @ w_o
    cap_h = {"o": {"H": h_o}}
    applied = apply_ssm_norm_out_fold(mod, [o_lin], cap_h)
    assert applied == 1
    assert norm_mod.weight.dtype == torch.bfloat16
    y_new = (x * (norm_mod.weight.float() + 1.0)) @ o_lin.inner.weight
    assert torch.allclose(y_new, y_ref, atol=2e-2, rtol=2e-2)
