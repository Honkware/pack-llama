"""Memory-planning tests for HZ-weighted input Hessians: RAM passes, GPU fit, loud errors, multi-pass parity."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

import pack_llama.yaqa.collector as collector
import pack_llama.yaqa.dma as dma
from pack_llama.yaqa import (
    can_accumulate_on_gpu,
    collect_yaqa_1pass,
    estimate_hessian_accum_bytes,
    plan_yaqa_ram_batches,
)

GIB = 1024**3


def _tri(n: int) -> int:
    return (n * (n + 1) // 2 + n) * 4


def test_planner_splits_passes_when_hz_bytes_exceed_budget() -> None:
    dims = [(f"l{i}.down", 1024) for i in range(20)]
    hz = {name: 8192 for name, _ in dims}
    avail = 3 * GIB
    off, f_off = plan_yaqa_ram_batches(dims, seq_len=512, avail_ram_bytes=avail)
    assert len(off) == 1 and f_off == 16

    on, f_on = plan_yaqa_ram_batches(dims, seq_len=512, avail_ram_bytes=avail, hz_dims=hz)
    assert len(on) > 1
    assert [n for batch in on for n in batch] == [n for n, _ in dims]
    budget = int(avail * 0.65)
    for batch in on:
        cost = sum(_tri(1024) + _tri(8192) + f_on * 512 * 2 * (1024 + 8192) for _ in batch)
        assert cost <= budget


def test_planner_counts_hz_staging_rows() -> None:
    """Small accumulators but long rows: staging alone must shrink the flush window."""
    dims = [("a", 64), ("b", 64)]
    hz = {"a": 512, "b": 512}
    kw: dict[str, Any] = {"seq_len": 131072, "avail_ram_bytes": 4 * GIB}
    off, f_off = plan_yaqa_ram_batches(dims, **kw)
    bf16, f_bf16 = plan_yaqa_ram_batches(dims, **kw, hz_dims=hz)
    fp32, f_fp32 = plan_yaqa_ram_batches(dims, **kw, hz_dims=hz, hz_elem_bytes=4)
    assert off == bf16 == fp32 == [["a", "b"]]
    assert f_off == 16
    assert f_fp32 < f_bf16 < f_off


@pytest.mark.parametrize("avail_gib", [3, 6, 40, 512])
def test_planner_keeps_output_only_plan_when_hz_off_or_fits(avail_gib: int) -> None:
    dims = [(f"l{i}", 4096) for i in range(40)]
    kw: dict[str, Any] = {"seq_len": 2048, "avail_ram_bytes": avail_gib * GIB}
    base = plan_yaqa_ram_batches(dims, **kw)
    assert plan_yaqa_ram_batches(dims, **kw, hz_dims=None) == base
    assert plan_yaqa_ram_batches(dims, **kw, hz_dims={}) == base
    tiny_hz = {name: 8 for name, _ in dims}
    if avail_gib == 512:
        assert plan_yaqa_ram_batches(dims, **kw, hz_dims=tiny_hz) == base


def test_planner_keeps_plan_when_accumulators_live_on_gpu() -> None:
    dims = [(f"l{i}", 1024) for i in range(20)]
    hz = {name: 8192 for name, _ in dims}
    kw: dict[str, Any] = {"seq_len": 128, "avail_ram_bytes": 4 * GIB}
    base = plan_yaqa_ram_batches(dims, **kw)
    assert len(base[0]) == 1
    assert len(plan_yaqa_ram_batches(dims, **kw, hz_dims=hz)[0]) > 1
    assert plan_yaqa_ram_batches(dims, **kw, hz_dims=hz, hz_accum_on_gpu=True) == base


def test_impossible_hz_tensor_raises_with_name_and_bytes() -> None:
    dims = [("ok", 64), ("layers.3.mlp.down_proj", 64)]
    hz = {"ok": 64, "layers.3.mlp.down_proj": 32768}
    with pytest.raises(RuntimeError, match=r"layers\.3\.mlp\.down_proj") as err:
        plan_yaqa_ram_batches(dims, seq_len=16, avail_ram_bytes=2 * GIB, hz_dims=hz)
    assert str(_tri(32768)) in str(err.value)
    # The same widths without HZ still plan, as before.
    assert plan_yaqa_ram_batches(dims, seq_len=16, avail_ram_bytes=2 * GIB)[0] == [
        [name for name, _ in dims]
    ]


def test_planner_drops_to_one_row_before_declaring_a_tensor_impossible() -> None:
    hz = {"a": 1024}
    avail = 4 * GIB
    seq = int(avail * 0.65) // (1024 * 2) * 3 // 4
    plan, flush = plan_yaqa_ram_batches([("a", 1)], seq_len=seq, avail_ram_bytes=avail, hz_dims=hz)
    assert plan == [["a"]]
    assert flush == 1


def test_gpu_fit_counts_hz_accumulators_scratch_and_snapshots() -> None:
    dims = [("q", 256)]
    hz = [("q", 4096)]
    kw: dict[str, Any] = {"headroom_bytes": 0, "token_chunk": 16}
    out_need = _tri(256) + 256 * 256 * 4 + 16 * 256 * 4
    assert can_accumulate_on_gpu(dims, free_vram_bytes=out_need, **kw)
    assert not can_accumulate_on_gpu(dims, free_vram_bytes=out_need, hz_dims=hz, **kw)

    hz_need = estimate_hessian_accum_bytes(dims + hz) + 4096 * 4096 * 4 + 16 * 4096 * 4
    assert can_accumulate_on_gpu(dims, free_vram_bytes=hz_need, hz_dims=hz, **kw)
    assert not can_accumulate_on_gpu(dims, free_vram_bytes=hz_need - 1, hz_dims=hz, **kw)
    assert not can_accumulate_on_gpu(
        dims, free_vram_bytes=hz_need, hz_dims=hz, hz_snapshot_bytes=1, **kw
    )


def _fake_cuda_linear(d_in: int, d_out: int) -> Any:
    return types.SimpleNamespace(
        in_features=d_in,
        out_features=d_out,
        weight=types.SimpleNamespace(
            device=torch.device("cuda:0"), element_size=lambda: 2, dtype=torch.bfloat16
        ),
    )


def test_device_selection_moves_hz_accumulators_to_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    targets = {"p": ("layers.0.down", _fake_cuda_linear(4096, 64))}
    by_dev = dma.group_targets_by_device(targets, [0])
    assert [key for _n, key, _m in by_dev[0]] == ["layers.0.down"]
    hz_need = _tri(64) + _tri(4096) + 4096 * 4096 * 4 + 2048 * 4096 * 4 + 32 * 4096 * 2 + 4 * GIB

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (hz_need, hz_need))
    assert dma.select_gpu_accum_devs(by_dev, [0], set()) == {0}
    assert dma.select_gpu_accum_devs(by_dev, [0], set(), hz_seq_len=32) == {0}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d=None: (hz_need - 1, hz_need))
    assert dma.select_gpu_accum_devs(by_dev, [0], set()) == {0}
    assert dma.select_gpu_accum_devs(by_dev, [0], set(), hz_seq_len=32) == set()
    assert "VRAM tight on cuda:0" in capsys.readouterr().err


def test_async_ckpt_snapshots_counted_against_ram() -> None:
    packed = [torch.zeros(1000), torch.zeros(500)]
    acc = 1500 * 4
    assert dma.async_ckpt_snapshots_fit(packed, staging_bytes=100, avail_ram_bytes=3 * acc + 100)
    assert not dma.async_ckpt_snapshots_fit(
        packed, staging_bytes=101, avail_ram_bytes=3 * acc + 100
    )


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(32, 24)
        self.a = torch.nn.Linear(24, 40, bias=False)
        self.b = torch.nn.Linear(40, 24, bias=False)
        self.c = torch.nn.Linear(24, 16, bias=False)
        self.lm_head = torch.nn.Linear(16, 32, bias=False)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _Out:
        h = self.embed(input_ids)
        h = h + torch.tanh(self.b(torch.tanh(self.a(h))))
        return _Out(self.lm_head(torch.tanh(self.c(h))))


def _collect(out_dir: Path, **overrides: Any) -> dict[str, dict[str, torch.Tensor]]:
    kw: dict[str, Any] = {
        "devices": [],
        "flush_rows": 2,
        "seed": 5,
        "tf32": False,
        "grad_ckpt": False,
        "resume": False,
        "save_workers": 1,
        "max_ram_gb": 4.0,
        "backend": "hf",
        "hz_weighted_hin": True,
    }
    kw.update(overrides)
    collect_yaqa_1pass(out_dir.parent, out_dir.parent / "cal.safetensors", out_dir, **kw)
    return {p.name: load_file(str(p)) for p in sorted(out_dir.glob("*.safetensors"))}


@pytest.fixture
def tiny_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    state = {k: v.clone() for k, v in _TinyLM().state_dict().items()}
    rows = [torch.randint(0, 32, (12,), dtype=torch.long) for _ in range(6)]

    def _model(_ns: Any, _devs: Any) -> _TinyLM:
        m = _TinyLM()
        m.load_state_dict(state)
        return m

    fake = types.SimpleNamespace(
        load_rows=lambda _ns: [r.clone() for r in rows],
        load_model=_model,
        find_targets=lambda _ns, m: (
            {n: (f"model.layers.0.{n}", getattr(m, n)) for n in ("a", "b", "c")},
            m.a,
            m.c,
            m.lm_head,
        ),
    )
    monkeypatch.setattr(collector, "_import_yaqa_hessians", lambda: fake)
    monkeypatch.setattr(dma, "_MIN_RAM_BUDGET_BYTES", 1)


def _row_bytes(n: int, k: int) -> int:
    return 12 * (2 * n + 4 * k)


def test_multi_pass_hz_collection_is_bit_identical_at_same_flush_window(
    tmp_path: Path, tiny_collection: None, capsys: pytest.CaptureFixture[str]
) -> None:
    single = _collect(tmp_path / "single")
    assert "(1 pass(es)), flush_rows=2" in capsys.readouterr().err
    # Room for the widest tensor at two rows per flush, but not for all three at once.
    worst = _tri(40) + _tri(24) + 2 * _row_bytes(24, 40)
    multi = _collect(tmp_path / "multi", max_ram_gb=(worst + 64) / 0.65 / GIB)
    err = capsys.readouterr().err
    assert "(3 pass(es)), flush_rows=2" in err
    assert "synchronous partial checkpoints" in err

    assert single.keys() == multi.keys()
    for name, tensors in single.items():
        assert tensors.keys() == multi[name].keys()
        for key, ref in tensors.items():
            assert torch.equal(ref, multi[name][key]), f"{name}:{key}"
    assert "hin_hz" in single["model.layers.0.b.safetensors"]


def test_smaller_flush_window_matches_to_rounding(
    tmp_path: Path, tiny_collection: None, capsys: pytest.CaptureFixture[str]
) -> None:
    single = _collect(tmp_path / "single", flush_rows=6)
    worst = _tri(40) + _tri(24) + _row_bytes(24, 40)
    multi = _collect(tmp_path / "multi", flush_rows=6, max_ram_gb=(worst + 64) / 0.65 / GIB)
    assert "flush_rows=1" in capsys.readouterr().err
    for name, tensors in single.items():
        for key, ref in tensors.items():
            scale = float(ref.abs().max())
            assert torch.allclose(ref, multi[name][key], rtol=0, atol=1e-6 * scale), f"{name}:{key}"


def test_hz_collection_names_tensor_that_cannot_fit(tmp_path: Path, tiny_collection: None) -> None:
    with pytest.raises(RuntimeError, match=r"model\.layers\.0\.b|'b'"):
        _collect(tmp_path / "out", max_ram_gb=_tri(40) / GIB)
