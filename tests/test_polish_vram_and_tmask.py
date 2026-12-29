"""Oracle tests for large-model VRAM checkpointing defaults and tmask polish bundle loading."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.nn as nn

from pack_llama.calibration.builder import write_multiscale_cal
from pack_llama.core.specs import QuantJobConfig
from pack_llama.polish.surgery_hf import resolve_safe_ckpt_stride, set_decoder_ckpt_stride
from pack_llama.polish.teacher_cache import _resolve_stage5_mbs
from pack_llama.runner.prep import _load_cal_tmask_tensors, _load_polish_bundle


def test_safe_ckpt_stride_and_mbs_for_large_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PACK_LLAMA_STAGE5_CKPT_STRIDE", raising=False)
    monkeypatch.delenv("PACK_LLAMA_STAGE5_MBS", raising=False)

    class _FakeLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gradient_checkpointing = False

    class _FakeModel(nn.Module):
        def __init__(self, n_layers: int, hidden: int) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=n_layers, hidden_size=hidden)
            self.model = SimpleNamespace(
                layers=nn.ModuleList([_FakeLayer() for _ in range(n_layers)])
            )

    big = _FakeModel(52, 4096)
    small = _FakeModel(8, 512)
    assert resolve_safe_ckpt_stride(big, mbs=1, max_seq_len=2048) == 1
    assert resolve_safe_ckpt_stride(small, mbs=1, max_seq_len=512) == 2

    updated = set_decoder_ckpt_stride(big, 1)
    assert updated == 52
    assert all(bool(ly.gradient_checkpointing) for ly in big.model.layers)

    assert _resolve_stage5_mbs(1, hidden_size=4096, n_layers=52, max_seq_len=2048) == 1
    monkeypatch.setenv("PACK_LLAMA_STAGE5_MBS", "3")
    assert _resolve_stage5_mbs(1, hidden_size=4096, n_layers=52, max_seq_len=2048) == 3
    monkeypatch.setenv("PACK_LLAMA_STAGE5_MBS", "notanint")
    assert _resolve_stage5_mbs(1, hidden_size=4096, n_layers=52, max_seq_len=2048) == 1


def test_load_cal_tmask_tensors_and_polish_bundle(tmp_path: Path) -> None:
    cal_p = tmp_path / "train.safetensors"
    val_p = tmp_path / "val.safetensors"
    write_multiscale_cal(
        cal_p,
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        token_weights=[[2.0, 2.0, 4.0, 4.0], [1.0, 1.0, 1.0, 1.0]],
        tmask=[[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        pool_labels=["on_policy", "web_prose"],
    )
    write_multiscale_cal(
        val_p,
        [[11, 12, 13, 14], [15, 16, 17, 18]],
        pool_labels=["on_policy", "web_prose"],
    )
    ids, tw, lens = _load_cal_tmask_tensors(cal_p, prompt_token_weight=0.15)
    assert ids is not None and tw is not None and lens is not None
    assert tw[0].tolist() == pytest.approx([0.30, 0.30, 4.0, 4.0])

    cfg = QuantJobConfig(
        in_dir=tmp_path,
        work_dir=tmp_path,
        out_dir=tmp_path,
        target_bpw=3.5,
        cal_data=cal_p,
        polish_val_data=val_p,
    )
    tr_b, va_b, tr_w, tr_lbl, gva_b = _load_polish_bundle(cfg, max_len=4)
    assert len(tr_b) == 2 and len(va_b) == 2
    assert tr_w is not None and len(tr_w) == 2
    assert tr_lbl == ["on_policy", "web_prose"]
    # Auto-extracts web_prose rows from val when polish_general_val is unset.
    assert gva_b is not None and len(gva_b) == 1
    assert gva_b[0].reshape(-1).tolist() == [15, 16, 17, 18]
