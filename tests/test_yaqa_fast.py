"""Unit tests for pack_llama.yaqa (pack_sym_gpu and mix_hessians)."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pack_llama.core.sym_ops import unpack_sym_fast
from pack_llama.yaqa import mix_hessians, pack_sym_gpu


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
    from pack_llama.yaqa import plan_yaqa_ram_batches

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

    # Verify CLI wiring for `pack-llama yaqa --mode collect|mix`
    parser = build_parser()
    parsed = parser.parse_args(
        ["yaqa", "--mode", "collect", "-i", "m", "-cd", "c.safetensors", "-o", "h", "--rows", "128"]
    )
    assert parsed.mode == "collect"
    assert parsed.rows == 128
    parsed_mix = parser.parse_args(
        ["yaqa", "--mode", "mix", "-i", "ha", "--blend-dir", "hb", "-o", "ho"]
    )
    assert parsed_mix.mode == "mix"
    assert parsed_mix.blend_dir == "hb"
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["yaqa", "--help"])
    assert exc.value.code == 0


def test_moe_meta_tensor_resolution_modulelist_and_3d() -> None:
    import types

    import pytest

    from pack_llama.yaqa.moe_hout import _compute_moe_routing, _extract_hf_moe_expert_tensors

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
    for a, b in zip(got_dw, ref_dw, strict=True):  # type: ignore[arg-type]
        assert not a.is_meta and torch.equal(a, b)
    for a, b in zip(got_gw, ref_gw, strict=True):  # type: ignore[arg-type]
        assert not a.is_meta and torch.equal(a, b)
    for a, b in zip(got_uw, ref_uw, strict=True):  # type: ignore[arg-type]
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

    from pack_llama.yaqa.moe_hout import _compute_moe_routing, _extract_hf_moe_expert_tensors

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

    from pack_llama.yaqa.moe_hout import _compute_moe_routing, _extract_hf_moe_expert_tensors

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
        off_model.layers[0].mlp,
        x,
        got_n,
        root_mod=off_model,  # type: ignore[misc]
    )
    assert (got_n, got_m, got_lay) == (ref_n, ref_m, ref_lay)
    assert not got_dw.is_meta and torch.equal(got_dw, ref_dw)  # type: ignore[union-attr,arg-type]
    assert not got_gw.is_meta and torch.equal(got_gw, ref_gw)  # type: ignore[union-attr,arg-type]
    assert not got_uw.is_meta and torch.equal(got_uw, ref_uw)  # type: ignore[union-attr,arg-type]
    assert torch.equal(got_tk, ref_tk)
    assert torch.allclose(got_tw, ref_tw, atol=1e-6)


class _DummyCausalOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _DummyMoEBlock(torch.nn.Module):
    def __init__(self, d_model: int, inter: int, n_exp: int) -> None:
        super().__init__()
        self.top_k = 1
        self.gate = torch.nn.Linear(d_model, n_exp, bias=False)
        self.experts = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        "gate_proj": torch.nn.Linear(d_model, inter, bias=False),
                        "up_proj": torch.nn.Linear(d_model, inter, bias=False),
                        "down_proj": torch.nn.Linear(inter, d_model, bias=False),
                    }
                )
                for _ in range(n_exp)
            ]
        )
        # Expose attribute access matching HF module layout for _extract_hf_moe_expert_tensors.
        for e in self.experts:
            e.gate_proj = e["gate_proj"]  # type: ignore[attr-defined]
            e.up_proj = e["up_proj"]  # type: ignore[attr-defined]
            e.down_proj = e["down_proj"]  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.gate(x)
        idx = logits.argmax(dim=-1)
        out = torch.zeros_like(x)
        for e_idx, exp in enumerate(self.experts):
            mask = idx == e_idx
            if bool(mask.any().item()):
                xe = x[mask]
                h = torch.nn.functional.silu(exp.gate_proj(xe)) * exp.up_proj(xe)  # type: ignore[attr-defined]
                out[mask] = exp.down_proj(h)  # type: ignore[attr-defined]
        return out


class _DummyLayer(torch.nn.Module):
    def __init__(self, d_model: int, inter: int, n_exp: int, *, with_moe: bool = False) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.with_moe = with_moe
        if with_moe:
            self.mlp = _DummyMoEBlock(d_model, inter, n_exp)
        else:
            self.down_proj = torch.nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        y = hidden_states + torch.tanh(self.proj(hidden_states))
        y = y + self.mlp(y) if self.with_moe else y + self.down_proj(torch.relu(y))
        return y


class _DummyLM(torch.nn.Module):
    def __init__(
        self,
        vocab: int = 32,
        d_model: int = 12,
        inter: int = 8,
        n_exp: int = 2,
        *,
        with_moe: bool = False,
    ) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d_model)
        self.layers = torch.nn.ModuleList([_DummyLayer(d_model, inter, n_exp, with_moe=with_moe)])
        self.lm_head = torch.nn.Linear(d_model, vocab, bias=False)
        self.forward_calls = 0

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.emb

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _DummyCausalOut:
        _ = use_cache
        self.forward_calls += 1
        h = self.emb(input_ids)
        for layer in self.layers:
            h = layer(h)
        return _DummyCausalOut(self.lm_head(h))


def _make_fake_yh(model_factory, cal_rows: list[torch.Tensor]):
    import types

    def _load_rows(_ns):
        return [r.clone() for r in cal_rows]

    def _load_model(_ns, _devices):
        return model_factory()

    def _find_targets(_ns, model):
        targets = {}
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name != "lm_head":
                key = f"model.{name}" if not name.startswith("model.") else name
                targets[name] = (key, mod)
        return targets, model.layers[0], model.layers[-1], model.lm_head

    return types.SimpleNamespace(
        load_rows=_load_rows,
        load_model=_load_model,
        find_targets=_find_targets,
    )


def test_collect_yaqa_partial_ckpt_resume_exact_equivalence(tmp_path: Path, monkeypatch) -> None:
    import pack_llama.yaqa as yf
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(101)
    base_state = _DummyLM().state_dict()
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(6)]
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"dummy")

    def _mk_model() -> _DummyLM:
        m = _DummyLM()
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        return m

    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: _make_fake_yh(_mk_model, cal_rows))

    # 1. Uninterrupted reference run (flush_rows=2 -> flushes at rows 2, 4, 6; checkpoints at 2, 4).
    ref_dir = tmp_path / "ref"
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        ref_dir,
        devices=[],
        rows=6,
        cols=6,
        flush_rows=2,
        samples=2,
        seed=17,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert not list(ref_dir.glob("_yaqa_partial_*.pt"))
    assert not list(ref_dir.glob("*.tmp"))

    # 2. Interrupted run: crash right after row 4 partial checkpoint is saved.
    res_dir = tmp_path / "resumed"
    orig_save = yf._save_partial_ckpt
    seen_models: list[_DummyLM] = []

    def _mk_tracked_model() -> _DummyLM:
        m = _mk_model()
        seen_models.append(m)
        return m

    monkeypatch.setattr(
        yf_col, "_import_yaqa_hessians", lambda: _make_fake_yh(_mk_tracked_model, cal_rows)
    )

    def _crash_after_row4(ckpt_path: Path, payload: dict) -> bool:
        ok = orig_save(ckpt_path, payload)
        assert ok
        if int(payload["meta"]["completed_rows"]) == 4:
            raise RuntimeError("simulated disconnect after flush 4")
        return ok

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", _crash_after_row4)
    try:
        yf.collect_yaqa_1pass(
            model_dir,
            cal_file,
            res_dir,
            devices=[],
            rows=6,
            cols=6,
            flush_rows=2,
            samples=2,
            seed=17,
            tf32=False,
            grad_ckpt=False,
            resume=True,
            save_workers=2,
            max_ram_gb=8.0,
            backend="hf",
        )
        raise AssertionError("Expected simulated disconnect")
    except RuntimeError as exc:
        assert "simulated disconnect" in str(exc)

    ckpt_file = res_dir / "_yaqa_partial_pass1.pt"
    assert ckpt_file.is_file()
    assert not list(res_dir.glob("*.tmp"))
    assert seen_models[-1].forward_calls == 4

    # 3. Resume from row 4 and verify only rows 4..5 execute + bit-for-bit identical outputs.
    monkeypatch.setattr(yf_col, "_save_partial_ckpt", orig_save)
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        res_dir,
        devices=[],
        rows=6,
        cols=6,
        flush_rows=2,
        samples=2,
        seed=17,
        tf32=False,
        grad_ckpt=False,
        resume=True,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert seen_models[-1].forward_calls == 2
    assert not ckpt_file.exists()
    assert not list(res_dir.glob("_yaqa_partial_*.pt"))

    ref_files = sorted(p.name for p in ref_dir.glob("*.safetensors"))
    res_files = sorted(p.name for p in res_dir.glob("*.safetensors"))
    assert ref_files == res_files and len(ref_files) == 3 and "lm_head.safetensors" in ref_files
    for fname in ref_files:
        ta = load_file(str(ref_dir / fname), device="cpu")
        tb = load_file(str(res_dir / fname), device="cpu")
        assert set(ta.keys()) == set(tb.keys())
        for k in ta:
            assert torch.equal(ta[k], tb[k]), f"Mismatch in {fname}:{k}"


def test_collect_yaqa_partial_ckpt_moe_resume_exact_equivalence(
    tmp_path: Path, monkeypatch
) -> None:
    import pack_llama.yaqa as yf
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(202)
    base_state = _DummyLM(with_moe=True).state_dict()
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]
    model_dir = tmp_path / "model_moe"
    model_dir.mkdir()
    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"dummy")

    def _mk_model() -> _DummyLM:
        m = _DummyLM(with_moe=True)
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        return m

    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: _make_fake_yh(_mk_model, cal_rows))

    ref_dir = tmp_path / "moe_ref"
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        ref_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=5,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        collect_moe_experts=True,
        expert_gateup_full_hout=True,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )

    res_dir = tmp_path / "moe_res"
    orig_save = yf._save_partial_ckpt

    def _crash_after_row2(ckpt_path: Path, payload: dict) -> bool:
        ok = orig_save(ckpt_path, payload)
        assert ok
        raise RuntimeError("simulated moe disconnect")

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", _crash_after_row2)
    try:
        yf.collect_yaqa_1pass(
            model_dir,
            cal_file,
            res_dir,
            devices=[],
            rows=4,
            cols=6,
            flush_rows=2,
            samples=1,
            seed=5,
            tf32=False,
            grad_ckpt=False,
            resume=True,
            collect_moe_experts=True,
            expert_gateup_full_hout=True,
            save_workers=2,
            max_ram_gb=8.0,
            backend="hf",
        )
        raise AssertionError("Expected simulated moe disconnect")
    except RuntimeError as exc:
        assert "simulated moe disconnect" in str(exc)

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", orig_save)
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        res_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=5,
        tf32=False,
        grad_ckpt=False,
        resume=True,
        collect_moe_experts=True,
        expert_gateup_full_hout=True,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )

    assert not list(res_dir.glob("_yaqa_partial_*.pt"))
    ref_files = sorted(p.name for p in ref_dir.glob("*.safetensors"))
    res_files = sorted(p.name for p in res_dir.glob("*.safetensors"))
    assert ref_files == res_files and len(ref_files) > 0
    for fname in ref_files:
        ta = load_file(str(ref_dir / fname), device="cpu")
        tb = load_file(str(res_dir / fname), device="cpu")
        assert set(ta.keys()) == set(tb.keys())
        for k in ta:
            assert torch.equal(ta[k], tb[k]), f"Mismatch in {fname}:{k}"


def test_collect_yaqa_partial_ckpt_mismatch_corrupt_and_no_resume(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import pack_llama.yaqa as yf
    import pack_llama.yaqa.ckpt as yf_ckpt
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(303)
    base_state = _DummyLM().state_dict()
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]
    model_dir = tmp_path / "model_m"
    model_dir.mkdir()
    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"dummy")

    seen_models: list[_DummyLM] = []

    def _mk_model() -> _DummyLM:
        m = _DummyLM()
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        seen_models.append(m)
        return m

    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: _make_fake_yh(_mk_model, cal_rows))

    # Build a valid baseline checkpoint payload for direct mismatch tests.
    dims = {"model.layers.0.proj": 12, "model.layers.0.down_proj": 12}
    base_meta = yf_ckpt._build_partial_ckpt_meta(
        model_dir=model_dir,
        rows=4,
        seqlen=6,
        cal_hash=yf_ckpt._hash_cal_rows(cal_rows),
        samples=1,
        temperature=1.0,
        seed=0,
        tf32=False,
        targets_hash=yf_ckpt._hash_targets(dims),
        moe_layers_hash="",
        expert_gateup_full_hout=False,
        pass_index=1,
        total_passes=1,
    )

    def _write_ckpt(path: Path, meta_overrides: dict, *, drop_moe: bool = False) -> None:
        payload = {
            "meta": {**base_meta, "completed_rows": 2, **meta_overrides},
            "hout_packed": {
                k: torch.zeros((n * (n + 1) // 2,), dtype=torch.float32) for k, n in dims.items()
            },
            "hout_diag": {k: torch.zeros((n,), dtype=torch.float32) for k, n in dims.items()},
            "tok_counts": {k: 12 for k in dims},
        }
        if not drop_moe and meta_overrides.get("moe_layers_hash"):
            payload["moe_accum"] = None
        assert yf._save_partial_ckpt(path, payload)

    # Reject mismatched rows, seqlen, samples, targets_hash, pass_index, cal_hash, seed, tf32.
    for bad in (
        {"rows": 8},
        {"seqlen": 12},
        {"samples": 2},
        {"targets_hash": "deadbeef"},
        {"pass_index": 2},
        {"cal_hash": "badhash"},
        {"seed": 99},
        {"tf32": True},
        {"total_passes": 3},
        {"completed_rows": 0},
        {"completed_rows": 4},
    ):
        ck = tmp_path / "mismatch.pt"
        _write_ckpt(ck, bad)
        loaded = yf._load_partial_ckpt(ck, base_meta, dims)
        assert loaded is None, f"Should reject mismatch {bad}"
        assert not ck.exists()
        err = capsys.readouterr().err
        assert "Warning: ignoring partial checkpoint" in err

    # Reject missing moe_accum when MoE layers are active.
    moe_meta = {**base_meta, "moe_layers_hash": "abc123"}
    ck_moe = tmp_path / "missing_moe.pt"
    _write_ckpt(ck_moe, {"moe_layers_hash": "abc123"}, drop_moe=True)
    assert yf._load_partial_ckpt(ck_moe, moe_meta, dims, expected_moe_layers={0}) is None
    assert not ck_moe.exists()
    assert "missing moe_accum" in capsys.readouterr().err

    # Corrupted bytes file is warned, deleted, and run restarts cleanly from row 0.
    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    corrupt_ckpt = corrupt_dir / "_yaqa_partial_pass1.pt"
    corrupt_ckpt.write_bytes(b"not a valid torch checkpoint")
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        corrupt_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=0,
        tf32=False,
        grad_ckpt=False,
        resume=True,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert seen_models[-1].forward_calls == 4
    assert not corrupt_ckpt.exists()
    assert "Warning: ignoring partial checkpoint" in capsys.readouterr().err

    # resume=False ignores a valid partial checkpoint and runs all 4 rows fresh.
    no_res_dir = tmp_path / "no_resume"
    no_res_dir.mkdir()
    valid_ckpt = no_res_dir / "_yaqa_partial_pass1.pt"
    _write_ckpt(valid_ckpt, {})
    assert valid_ckpt.is_file()
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        no_res_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=0,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=2,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert seen_models[-1].forward_calls == 4
    assert not valid_ckpt.exists()


def test_collect_yaqa_diag_only_suffixes_closure_bug(tmp_path: Path, monkeypatch) -> None:
    """Verify diag_only_suffixes classifies each target independently even when down_proj is last."""
    import types

    from safetensors.torch import load_file

    import pack_llama.yaqa as yf
    import pack_llama.yaqa.collector as yf_col

    class _MLP(torch.nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, inter, bias=False)
            self.up_proj = torch.nn.Linear(d, inter, bias=False)
            # Registered last so the old default-arg bug marked all targets non-diag-only.
            self.down_proj = torch.nn.Linear(inter, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Block(torch.nn.Module):
        def __init__(self, d: int, inter: int) -> None:
            super().__init__()
            self.mlp = _MLP(d, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    class _LM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 8)
            self.layers = torch.nn.ModuleList([_Block(8, 12)])
            self.lm_head = torch.nn.Linear(8, 32, bias=False)

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.embed_tokens

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _DummyCausalOut:
            _ = use_cache
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return _DummyCausalOut(self.lm_head(h))

    torch.manual_seed(29)
    model = _LM()
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]

    def _find_targets(_ns, m):
        targets = {
            "layers.0.mlp.gate_proj": ("model.layers.0.mlp.gate_proj", m.layers[0].mlp.gate_proj),
            "layers.0.mlp.up_proj": ("model.layers.0.mlp.up_proj", m.layers[0].mlp.up_proj),
            "layers.0.mlp.down_proj": ("model.layers.0.mlp.down_proj", m.layers[0].mlp.down_proj),
        }
        return targets, m.layers[0], m.layers[-1], m.lm_head

    fake_yh = types.SimpleNamespace(
        load_rows=lambda _ns: [r.clone() for r in cal_rows],
        load_model=lambda _ns, _d: model,
        find_targets=_find_targets,
    )
    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: fake_yh)

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    cal_file = tmp_path / "c.safetensors"
    cal_file.write_bytes(b"dummy")
    out_dir = tmp_path / "hess"

    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        out_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=0,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=1,
        max_ram_gb=8.0,
        backend="hf",
        diag_only_suffixes=(".mlp.gate_proj", ".mlp.up_proj"),
    )

    for sfx in ("gate_proj", "up_proj"):
        d = load_file(str(out_dir / f"model.layers.0.mlp.{sfx}.safetensors"), device="cpu")
        assert "hout_diag" in d
        assert "hout" not in d
        assert d["hout_diag"].shape == (12,)
        assert float(d["hout_diag"].abs().sum().item()) > 0.0

    dn = load_file(str(out_dir / "model.layers.0.mlp.down_proj.safetensors"), device="cpu")
    assert "hout" in dn and "hout_diag" in dn
    assert dn["hout"].shape == (8 * 9 // 2,)
    assert dn["hout_diag"].shape == (8,)
    assert float(dn["hout_diag"].abs().sum().item()) > 0.0


def test_core_pool_cache_unicode_line_separators(tmp_path: Path) -> None:
    """Verify cached pool JSONL survives U+2028/U+2029 Unicode line separators."""
    from pack_llama.calibration.pools import load_core_cal_pools

    sample_a = "First line\u2028second line\u2029third line. " + ("alpha beta gamma " * 14)
    sample_b = "Plain text record. " + ("delta epsilon zeta " * 14)
    calls = {"n": 0}

    def _loader(*_a, **_kw):
        calls["n"] += 1
        return [{"text": sample_a}, {"text": sample_b}]

    first = load_core_cal_pools(
        pool_names=("web_prose",),
        max_samples_per_pool=2,
        cache_dir=tmp_path,
        use_cache=True,
        dataset_loader=_loader,
    )
    calls_after_first = calls["n"]
    second = load_core_cal_pools(
        pool_names=("web_prose",),
        max_samples_per_pool=2,
        cache_dir=tmp_path,
        use_cache=True,
        dataset_loader=_loader,
    )
    assert calls_after_first >= 1 and calls["n"] == calls_after_first
    assert first["web_prose"] == second["web_prose"]
    assert sample_a in second["web_prose"]
    cpath = tmp_path / "web_prose_n2.jsonl"
    raw_txt = cpath.read_text(encoding="utf-8")
    assert "\u2028" not in raw_txt and "\u2029" not in raw_txt
    # Also verify reloading a legacy cache written with ensure_ascii=False succeeds.
    import json

    cpath.write_text(
        json.dumps({"text": sample_a}, ensure_ascii=False)
        + "\n"
        + json.dumps({"text": sample_b}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    reloaded = load_core_cal_pools(
        pool_names=("web_prose",),
        max_samples_per_pool=2,
        cache_dir=tmp_path,
        use_cache=True,
        dataset_loader=_loader,
    )
    assert reloaded["web_prose"] == [sample_a, sample_b]
