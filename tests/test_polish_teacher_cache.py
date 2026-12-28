"""Unit tests for Stage-5 FKL polish disk teacher cache helpers."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.polish import (
    _collect_streamed_teacher_pre_head,
    _load_teacher_cache,
    _save_teacher_cache,
    _teacher_cache_fingerprint,
    run_exl3_torch_polish,
)
from pack_llama.polish import stage5 as stage5_mod


def test_teacher_cache_roundtrip_and_fingerprint(tmp_path: Path) -> None:
    ref_dir = tmp_path / "bf16_model"
    ref_dir.mkdir()
    tr_ids = [
        torch.arange(16, dtype=torch.int64).reshape(1, 16),
        torch.arange(16, 32, dtype=torch.int64).reshape(1, 16),
    ]
    va_ids = [torch.arange(32, 48, dtype=torch.int64).reshape(1, 16)]

    fp1 = _teacher_cache_fingerprint(ref_dir, tr_ids, va_ids)
    fp2 = _teacher_cache_fingerprint(ref_dir, tr_ids, va_ids)
    fp3 = _teacher_cache_fingerprint(ref_dir, [tr_ids[0]], va_ids)
    assert fp1 == fp2
    assert fp1 != fp3

    cache_file = tmp_path / "cache" / f"teacher_fkl.{fp1}.safetensors"
    assert _load_teacher_cache(cache_file, 2, 1) is None

    lm_head = torch.randn(32, 8, dtype=torch.float32)
    h_tr = [torch.randn(1, 16, 8, dtype=torch.float32), torch.randn(1, 16, 8, dtype=torch.float32)]
    h_va = [torch.randn(1, 16, 8, dtype=torch.float32)]

    _save_teacher_cache(cache_file, lm_head, h_tr, h_va)
    assert cache_file.is_file()

    loaded = _load_teacher_cache(cache_file, 2, 1)
    assert loaded is not None
    lm_out, tr_out, va_out = loaded
    assert lm_out.dtype == torch.float16
    assert torch.allclose(lm_out, lm_head.half())
    assert len(tr_out) == 2 and len(va_out) == 1
    assert torch.allclose(tr_out[0], h_tr[0].half())
    assert torch.allclose(tr_out[1], h_tr[1].half())
    assert torch.allclose(va_out[0], h_va[0].half())
    # Mismatched batch count rejects stale cache cleanly
    assert _load_teacher_cache(cache_file, 3, 1) is None


def test_teacher_cache_fingerprint_metadata_and_corrupt_rejection(tmp_path: Path) -> None:
    cache_file = tmp_path / "fp_cache.safetensors"
    lm_head = torch.randn(16, 4, dtype=torch.float32)
    h_tr = [torch.randn(1, 6, 4, dtype=torch.float32)]
    h_va = [torch.randn(1, 6, 4, dtype=torch.float32)]

    _save_teacher_cache(cache_file, lm_head, h_tr, h_va, fingerprint="abc123")
    assert _load_teacher_cache(cache_file, 1, 1, expected_fingerprint="abc123") is not None
    assert _load_teacher_cache(cache_file, 1, 1, expected_fingerprint="deadbeef") is None

    # Legacy cache without metadata still loads cleanly when keys/counts match.
    legacy = tmp_path / "legacy_cache.safetensors"
    _save_teacher_cache(legacy, lm_head, h_tr, h_va)
    assert _load_teacher_cache(legacy, 1, 1, expected_fingerprint="any_fp") is not None

    # Corrupt safetensors bytes return None cleanly instead of crashing.
    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"not-a-valid-safetensors-header")
    assert _load_teacher_cache(corrupt, 1, 1, expected_fingerprint="abc123") is None


def test_teacher_cache_atomic_save_preserves_existing_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_file = tmp_path / "atomic_cache.safetensors"
    lm_head = torch.randn(8, 4, dtype=torch.float32)
    h_tr = [torch.randn(1, 4, 4, dtype=torch.float32)]
    h_va = [torch.randn(1, 4, 4, dtype=torch.float32)]
    _save_teacher_cache(cache_file, lm_head, h_tr, h_va, fingerprint="orig")
    orig_bytes = cache_file.read_bytes()

    import safetensors.torch as st_torch

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(st_torch, "save_file", _boom)
    with pytest.raises(OSError, match="simulated disk full"):
        _save_teacher_cache(cache_file, lm_head * 2.0, h_tr, h_va, fingerprint="new")

    assert cache_file.read_bytes() == orig_bytes
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_stage5_env_teacher_cache_autosave_reuse_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_dir = tmp_path / "ref_bf16"
    out_dir = tmp_path / "out_exl3"
    ref_dir.mkdir()
    out_dir.mkdir()
    cfg_payload = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "output_multiplier": 1.25,
        "final_logit_softcapping": 30.0,
    }
    (ref_dir / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")
    save_file({"dummy.weight": torch.zeros((4, 4), dtype=torch.float16)}, str(out_dir / "model.safetensors"))

    cache_path = tmp_path / "shared" / "family_teacher_pre_head.safetensors"
    monkeypatch.setenv("PACK_LLAMA_TEACHER_CACHE", str(cache_path))

    tr_a = [torch.arange(8, dtype=torch.long).reshape(1, 8)]
    va_a = [torch.arange(8, 16, dtype=torch.long).reshape(1, 8)]
    lm_head_ref = torch.randn(16, 4, dtype=torch.float32)
    h_tr_ref = [torch.randn(1, 8, 4, dtype=torch.float32)]
    h_va_ref = [torch.randn(1, 8, 4, dtype=torch.float32)]

    calls: list[int] = []

    def _fake_collect(
        rdir: Path,
        tr_b: list[torch.Tensor],
        va_b: list[torch.Tensor],
        _dev: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float]:
        assert rdir == ref_dir
        calls.append(len(tr_b) + len(va_b))
        return h_tr_ref, h_va_ref, lm_head_ref, 1.25, 30.0

    monkeypatch.setattr(stage5_mod, "_collect_streamed_teacher_pre_head", _fake_collect)
    monkeypatch.setattr(
        stage5_mod, "_build_skeleton_from_quant_dir", lambda *_a, **_kw: torch.nn.Module()
    )

    # Run 1 (miss): collects once and auto-saves atomically to PACK_LLAMA_TEACHER_CACHE.
    r1 = run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=3.5,
        train_batches=tr_a,
        val_batches=va_a,
        steps=1,
        stream_layers=True,
        device="cpu",
    )
    assert isinstance(r1, dict)
    assert len(calls) == 1
    assert cache_path.is_file()
    loaded = _load_teacher_cache(
        cache_path,
        1,
        1,
        expected_fingerprint=_teacher_cache_fingerprint(ref_dir, tr_a, va_a),
    )
    assert loaded is not None
    assert torch.allclose(loaded[0], lm_head_ref.half())
    assert torch.allclose(loaded[1][0], h_tr_ref[0].half())
    assert torch.allclose(loaded[2][0], h_va_ref[0].half())

    # Run 2 (hit across next rung): zero teacher stream calls.
    r2 = run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=3.0,
        train_batches=tr_a,
        val_batches=va_a,
        steps=1,
        stream_layers=True,
        device="cpu",
    )
    assert isinstance(r2, dict)
    assert len(calls) == 1

    # Run 3 (changed batches): fingerprint mismatch triggers fresh collection and overwrite.
    tr_b = [torch.arange(16, 24, dtype=torch.long).reshape(1, 8)]
    r3 = run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=2.5,
        train_batches=tr_b,
        val_batches=va_a,
        steps=1,
        stream_layers=True,
        device="cpu",
    )
    assert isinstance(r3, dict)
    assert len(calls) == 2
    assert (
        _load_teacher_cache(
            cache_path,
            1,
            1,
            expected_fingerprint=_teacher_cache_fingerprint(ref_dir, tr_b, va_a),
        )
        is not None
    )

    # Run 4 (.pt env path): never overwritten with safetensors bytes.
    pt_path = tmp_path / "shared" / "legacy.pt"
    monkeypatch.setenv("PACK_LLAMA_TEACHER_CACHE", str(pt_path))
    run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=3.5,
        train_batches=tr_a,
        val_batches=va_a,
        steps=1,
        stream_layers=True,
        device="cpu",
    )
    assert len(calls) == 3
    assert not pt_path.exists()


def test_collect_streamed_teacher_row_budget_and_progress_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_dir = tmp_path / "fake_ref"
    ref_dir.mkdir()
    (ref_dir / "config.json").write_text(
        json.dumps({"output_multiplier": 2.0, "final_logit_softcapping": 12.5}),
        encoding="utf-8",
    )
    lm_head_w = torch.randn(10, 4, dtype=torch.float32)
    fwd_calls: list[int] = []

    class _FakeSTC:
        def begin_deferred_load(self) -> None:
            pass

        def end_deferred_load(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeConfig:
        def __init__(self) -> None:
            self.stc = _FakeSTC()

        @classmethod
        def from_directory(cls, _path: str) -> _FakeConfig:
            return cls()

    class _FakeMod:
        def __init__(self, idx: int, is_head: bool = False) -> None:
            self.idx = idx
            self.is_head = is_head
            self.caps = {"prefer_cpu": True}
            self.inner = types.SimpleNamespace(weight=lm_head_w) if is_head else None

        def load(self, _dev: Any) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, _p: dict[str, Any]) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, _p: dict[str, Any]) -> torch.Tensor:
            fwd_calls.append(self.idx)
            if self.idx == 0:
                return x.to(torch.float32).unsqueeze(-1).expand(-1, -1, 4) + 0.5
            return x * 1.1 + float(self.idx)

    class _FakeModel:
        def __init__(self) -> None:
            self.fwd_modules = [
                (_FakeMod(0), 0, 0),
                (_FakeMod(1), 1, 1),
                (_FakeMod(2, is_head=True), 2, 2),
            ]

        @classmethod
        def from_config(cls, _cfg: _FakeConfig) -> _FakeModel:
            return cls()

        def prepare_inputs(self, r: torch.Tensor, _p: dict[str, Any]) -> torch.Tensor:
            return r

        def unload(self) -> None:
            pass

    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)

    tr_all = [
        torch.tensor([[1, 2, 3]], dtype=torch.long),
        torch.tensor([[4, 5, 6]], dtype=torch.long),
        torch.tensor([[7, 8, 9]], dtype=torch.long),
    ]
    va_all = [
        torch.tensor([[2, 3, 4]], dtype=torch.long),
        torch.tensor([[5, 6, 7]], dtype=torch.long),
    ]

    logs_full: list[str] = []
    tr_f, va_f, head_f, mult_f, cap_f = _collect_streamed_teacher_pre_head(
        ref_dir,
        tr_all,
        va_all,
        torch.device("cpu"),
        log_every_layers=1,
        log_every_rows=2,
        log_fn=logs_full.append,
    )
    full_calls = len(fwd_calls)
    assert full_calls == 10  # 5 rows * 2 non-head layers
    assert len(tr_f) == 3 and len(va_f) == 2
    assert torch.equal(head_f, lm_head_w)
    assert mult_f == 2.0 and cap_f == 12.5
    assert any("start: 5 rows (tr=3, va=2)" in m for m in logs_full)
    assert any("row 2/5" in m for m in logs_full)
    assert any("layer 2/3 done" in m for m in logs_full)
    assert any("lm_head done" in m for m in logs_full)

    fwd_calls.clear()
    logs_sliced: list[str] = []
    tr_s, va_s, head_s, mult_s, cap_s = _collect_streamed_teacher_pre_head(
        ref_dir,
        tr_all,
        va_all,
        torch.device("cpu"),
        max_train_rows=2,
        max_val_rows=1,
        log_every_layers=1,
        log_every_rows=1,
        log_fn=logs_sliced.append,
    )
    assert len(fwd_calls) == 6  # 3 rows * 2 non-head layers
    assert len(tr_s) == 2 and len(va_s) == 1
    assert torch.equal(head_s, head_f)
    assert mult_s == mult_f and cap_s == cap_f
    for i in range(2):
        assert torch.equal(tr_s[i], tr_f[i])
    assert torch.equal(va_s[0], va_f[0])
    assert any("start: 3 rows (tr=2, va=1)" in m for m in logs_sliced)

