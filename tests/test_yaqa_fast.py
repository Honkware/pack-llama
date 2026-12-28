"""Unit tests for pack_llama.yaqa_fast (pack_sym_gpu and mix_hessians)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pack_llama.fast_2sided import unpack_sym_fast
from pack_llama.yaqa_fast import mix_hessians, pack_sym_gpu


def test_pack_sym_gpu_roundtrip() -> None:
    torch.manual_seed(42)
    n = 640
    a = torch.randn((n, n), dtype=torch.float32)
    sym = 0.5 * (a + a.T)
    packed = pack_sym_gpu(sym)
    assert packed.shape == (n * (n + 1) // 2,)
    restored = unpack_sym_fast(packed, n, torch.device("cpu"))
    assert torch.equal(restored, sym)


def test_mix_hessians_exact_linear_combination(tmp_path: Path) -> None:
    da = tmp_path / "a"
    db = tmp_path / "b"
    do = tmp_path / "out"
    da.mkdir()
    db.mkdir()

    torch.manual_seed(7)
    ha = torch.randn((210,), dtype=torch.float32)
    hb = torch.randn((210,), dtype=torch.float32)
    d_a = torch.randn((20,), dtype=torch.float32)
    d_b = torch.randn((20,), dtype=torch.float32)

    save_file({"hout": ha, "hout_diag": d_a}, str(da / "layers.0.mlp.down_proj.safetensors"))
    save_file({"hout": hb, "hout_diag": d_b}, str(db / "layers.0.mlp.down_proj.safetensors"))

    count = mix_hessians(da, 0.85, db, 0.15, do, workers=2)
    assert count == 1
    out = load_file(str(do / "layers.0.mlp.down_proj.safetensors"), device="cpu")
    assert torch.allclose(out["hout"], 0.85 * ha + 0.15 * hb, atol=1e-6)
    assert torch.allclose(out["hout_diag"], 0.85 * d_a + 0.15 * d_b, atol=1e-6)


def test_plan_yaqa_ram_batches_and_cli() -> None:
    import pytest

    from pack_llama.cli import build_parser
    from pack_llama.yaqa_fast import plan_yaqa_ram_batches

    empty_batches, empty_flush = plan_yaqa_ram_batches(
        [], seq_len=2048, avail_ram_bytes=64 * 1024**3
    )
    assert empty_batches == []
    assert empty_flush == 16

    # Typical 30B decoder linear output widths
    dims = [(f"l{i}.down", 4096) for i in range(40)]

    # Ample RAM (512 GiB): 1-pass with requested flush_rows=16
    b_big, f_big = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=512 * 1024**3,
        requested_flush_rows=16,
    )
    assert len(b_big) == 1
    assert len(b_big[0]) == 40
    assert f_big == 16

    # Tight RAM (3 GiB -> 2.0 GiB budget < 2.5 GiB 1-pass cost): splits into multiple passes
    b_tight, f_tight = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=3 * 1024**3,
        requested_flush_rows=16,
        min_flush_rows=2,
    )
    assert len(b_tight) > 1
    assert f_tight == 2
    assert [n for batch in b_tight for n in batch] == [n for n, _ in dims]

    # Medium RAM: fits 1 pass only after lowering flush_rows below 16
    acc_bytes = 40 * (4096 * 4097 // 2 + 4096) * 4
    grad_per_row = 40 * 4096 * 2048 * 2
    budget_for_4 = acc_bytes + 4 * grad_per_row
    avail_med = int(budget_for_4 / 0.65) + 1024
    b_med, f_med = plan_yaqa_ram_batches(
        dims,
        seq_len=2048,
        avail_ram_bytes=avail_med,
        requested_flush_rows=16,
        min_flush_rows=2,
    )
    assert len(b_med) == 1
    assert 2 <= f_med < 16

    # Oversized single tensor still gets its own 1-element batch
    b_huge, _ = plan_yaqa_ram_batches(
        [("huge", 32768), ("small", 2048)],
        seq_len=2048,
        avail_ram_bytes=2 * 1024**3,
        requested_flush_rows=8,
    )
    assert b_huge == [["huge"], ["small"]]

    # Verify CLI wiring for `pack-llama yaqa collect/mix`
    parser = build_parser()
    parsed = parser.parse_args(
        ["yaqa", "collect", "-i", "m", "-cd", "c.safetensors", "-o", "h", "--max-ram-gb", "48"]
    )
    assert parsed.yaqa_cmd == "collect"
    assert parsed.max_ram_gb == 48.0
    parsed_mix = parser.parse_args(["yaqa", "mix", "--a", "ha", "--b", "hb", "-o", "ho"])
    assert parsed_mix.yaqa_cmd == "mix"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["yaqa", "--help"])
    assert exc.value.code == 0


def test_moe_meta_tensor_resolution_modulelist_and_3d() -> None:
    import types

    import pytest

    from pack_llama.yaqa_fast import (
        _compute_moe_routing,
        _extract_hf_moe_expert_tensors,
    )

    torch.manual_seed(123)
    d_in, inter, n_exp = 16, 8, 3
    x = torch.randn((4, d_in), dtype=torch.float32)

    class _Expert(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(d_in, inter, bias=False)
            self.up_proj = torch.nn.Linear(d_in, inter, bias=False)
            self.down_proj = torch.nn.Linear(inter, d_in, bias=False)

    class _ModListMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = torch.nn.Linear(d_in, n_exp, bias=True)
            self.experts = torch.nn.ModuleList([_Expert() for _ in range(n_exp)])

    ref_ml = _ModListMoE()
    ref_n, ref_m, ref_lay, ref_dw, ref_gw, ref_uw = _extract_hf_moe_expert_tensors(ref_ml)
    ref_tk, ref_tw = _compute_moe_routing(ref_ml, x, ref_n)  # type: ignore[misc]

    # Simulate accelerate AlignDevicesHook(offload=True): move params to meta and keep backing CPU map on mlp.
    wmap_ml = {k: v.detach().clone() for k, v in ref_ml.state_dict().items()}
    off_ml = _ModListMoE().to("meta")
    off_ml._hf_hook = types.SimpleNamespace(weights_map=wmap_ml)

    got_n, got_m, got_lay, got_dw, got_gw, got_uw = _extract_hf_moe_expert_tensors(off_ml)
    got_tk, got_tw = _compute_moe_routing(off_ml, x, got_n)  # type: ignore[misc]
    assert (got_n, got_m, got_lay) == (ref_n, ref_m, ref_lay)
    for a, b in zip(got_dw, ref_dw):  # type: ignore[arg-type]
        assert not a.is_meta and torch.equal(a, b)
    for a, b in zip(got_gw, ref_gw):  # type: ignore[arg-type]
        assert not a.is_meta and torch.equal(a, b)
    for a, b in zip(got_uw, ref_uw):  # type: ignore[arg-type]
        assert not a.is_meta and torch.equal(a, b)
    assert torch.equal(got_tk, ref_tk)
    assert torch.allclose(got_tw, ref_tw, atol=1e-6)

    # Also test 3D experts with gate_up_proj + down_proj parameters and per-submodule hook.
    class _Experts3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn((n_exp, 2 * inter, d_in)))
            self.down_proj = torch.nn.Parameter(torch.randn((n_exp, d_in, inter)))

    class _MoE3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = torch.nn.Linear(d_in, n_exp, bias=False)
            self.experts = _Experts3D()

    ref_3d = _MoE3D()
    r3_n, r3_m, r3_lay, r3_dw, r3_gw, r3_uw = _extract_hf_moe_expert_tensors(ref_3d)
    r3_tk, r3_tw = _compute_moe_routing(ref_3d, x, r3_n)  # type: ignore[misc]

    off_3d = _MoE3D().to("meta")
    off_3d.gate._hf_hook = types.SimpleNamespace(
        weights_map={"weight": ref_3d.gate.weight.detach().clone()}
    )
    off_3d.experts._hf_hook = types.SimpleNamespace(
        weights_map={
            "gate_up_proj": ref_3d.experts.gate_up_proj.detach().clone(),
            "down_proj": ref_3d.experts.down_proj.detach().clone(),
        }
    )

    g3_n, g3_m, g3_lay, g3_dw, g3_gw, g3_uw = _extract_hf_moe_expert_tensors(off_3d)
    g3_tk, g3_tw = _compute_moe_routing(off_3d, x, g3_n)  # type: ignore[misc]
    assert (g3_n, g3_m, g3_lay) == (r3_n, r3_m, r3_lay)
    assert not g3_dw.is_meta and torch.equal(g3_dw, r3_dw)  # type: ignore[union-attr,arg-type]
    assert not g3_gw.is_meta and torch.equal(g3_gw, r3_gw)  # type: ignore[union-attr,arg-type]
    assert not g3_uw.is_meta and torch.equal(g3_uw, r3_uw)  # type: ignore[union-attr,arg-type]
    assert torch.equal(g3_tk, r3_tk)
    assert torch.allclose(g3_tw, r3_tw, atol=1e-6)

    # Missing backing weights_map raises a clear RuntimeError instead of returning meta tensors.
    broken = _MoE3D().to("meta")
    with pytest.raises(RuntimeError, match="Cannot materialize meta tensor"):
        _compute_moe_routing(broken, x, n_exp)
    with pytest.raises(RuntimeError, match="Cannot materialize meta tensor"):
        _extract_hf_moe_expert_tensors(broken)


def test_moe_meta_tensor_resolution_with_accelerate_align_devices_hook() -> None:
    import pytest

    accelerate = pytest.importorskip("accelerate")
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    from pack_llama.yaqa_fast import (
        _compute_moe_routing,
        _extract_hf_moe_expert_tensors,
    )

    torch.manual_seed(99)
    d_in, inter, n_exp = 16, 8, 3
    x = torch.randn((4, d_in), dtype=torch.float32)

    class _Experts3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn((n_exp, 2 * inter, d_in)))
            self.down_proj = torch.nn.Parameter(torch.randn((n_exp, d_in, inter)))

    class _MoE3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = torch.nn.Linear(d_in, n_exp, bias=False)
            self.experts = _Experts3D()

    ref = _MoE3D()
    ref_n, _, _, ref_dw, ref_gw, ref_uw = _extract_hf_moe_expert_tensors(ref)
    ref_tk, ref_tw = _compute_moe_routing(ref, x, ref_n)  # type: ignore[misc]

    off = _MoE3D()
    off.load_state_dict(ref.state_dict())
    add_hook_to_module(
        off.gate,
        AlignDevicesHook(
            execution_device=torch.device("cpu"),
            offload=True,
            weights_map={"weight": ref.gate.weight.detach().clone()},
        ),
    )
    add_hook_to_module(
        off.experts,
        AlignDevicesHook(
            execution_device=torch.device("cpu"),
            offload=True,
            weights_map={
                "gate_up_proj": ref.experts.gate_up_proj.detach().clone(),
                "down_proj": ref.experts.down_proj.detach().clone(),
            },
        ),
    )
    assert off.gate.weight.is_meta
    assert off.experts.down_proj.is_meta
    assert accelerate is not None

    got_n, _, _, got_dw, got_gw, got_uw = _extract_hf_moe_expert_tensors(off)
    got_tk, got_tw = _compute_moe_routing(off, x, got_n)  # type: ignore[misc]
    assert torch.equal(got_dw, ref_dw)  # type: ignore[arg-type]
    assert torch.equal(got_gw, ref_gw)  # type: ignore[arg-type]
    assert torch.equal(got_uw, ref_uw)  # type: ignore[arg-type]
    assert torch.equal(got_tk, ref_tk)
    assert torch.allclose(got_tw, ref_tw, atol=1e-6)


def test_moe_meta_tensor_resolution_parent_layer_hook() -> None:
    import types

    from pack_llama.yaqa_fast import (
        _compute_moe_routing,
        _extract_hf_moe_expert_tensors,
    )

    torch.manual_seed(77)
    d_in, inter, n_exp = 16, 8, 3
    x = torch.randn((4, d_in), dtype=torch.float32)

    class _Experts3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.randn((n_exp, 2 * inter, d_in)))
            self.down_proj = torch.nn.Parameter(torch.randn((n_exp, d_in, inter)))

    class _MoE3D(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = torch.nn.Linear(d_in, n_exp, bias=False)
            self.experts = _Experts3D()

    class _DecoderLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _MoE3D()

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([_DecoderLayer()])

    ref_model = _DummyModel()
    ref_mlp = ref_model.layers[0].mlp
    ref_n, ref_m, ref_lay, ref_dw, ref_gw, ref_uw = _extract_hf_moe_expert_tensors(ref_mlp)
    ref_tk, ref_tw = _compute_moe_routing(ref_mlp, x, ref_n)  # type: ignore[misc]

    # Attach block-level weights_map only on layers[0], leaving mlp and submodules with _hf_hook=None.
    layer_wmap = {k: v.detach().clone() for k, v in ref_model.layers[0].state_dict().items()}
    off_model = _DummyModel().to("meta")
    off_model.layers[0]._hf_hook = types.SimpleNamespace(weights_map=layer_wmap)
    assert not hasattr(off_model.layers[0].mlp, "_hf_hook")
    assert not hasattr(off_model.layers[0].mlp.gate, "_hf_hook")

    got_n, got_m, got_lay, got_dw, got_gw, got_uw = _extract_hf_moe_expert_tensors(
        off_model.layers[0].mlp, root_mod=off_model
    )
    got_tk, got_tw = _compute_moe_routing(
        off_model.layers[0].mlp, x, got_n, root_mod=off_model  # type: ignore[misc]
    )
    assert (got_n, got_m, got_lay) == (ref_n, ref_m, ref_lay)
    assert not got_dw.is_meta and torch.equal(got_dw, ref_dw)  # type: ignore[union-attr,arg-type]
    assert not got_gw.is_meta and torch.equal(got_gw, ref_gw)  # type: ignore[union-attr,arg-type]
    assert not got_uw.is_meta and torch.equal(got_uw, ref_uw)  # type: ignore[union-attr,arg-type]
    assert torch.equal(got_tk, ref_tk)
    assert torch.allclose(got_tw, ref_tw, atol=1e-6)


