"""Oracle tests for tmask propagation across PTQ H_in capture, YAQA diag-only, and OnQ."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from pack_llama.calibration.builder import write_multiscale_cal
from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks
from pack_llama.polish.loss_stream import (
    build_onq_weights,
    load_cal_aligned_rows,
    load_cal_token_weights,
)


def test_ptq_capture_h_matches_input_ids_and_scales_by_tmask() -> None:
    seen_x: list[torch.Tensor] = []
    seen_counts: list[float] = []

    class _FakeLinear:
        def __init__(self, qmap: str) -> None:
            self.qmap = qmap

        def capture_H(
            self,
            x: torch.Tensor,
            params: dict[str, object],
            bad_rows_out: torch.Tensor | None = None,
        ) -> None:
            del bad_rows_out
            seen_x.append(x.detach().clone())
            cap_map = params.get("capture")
            if isinstance(cap_map, dict) and self.qmap in cap_map:
                entry = cap_map[self.qmap]
                if isinstance(entry, dict):
                    entry["count"] = float(entry.get("count", 0.0)) + float(
                        x.numel() // x.shape[-1]
                    )
                    seen_counts.append(float(entry["count"]))

    lin_mod = SimpleNamespace(Linear=_FakeLinear)
    qmod = SimpleNamespace(regularize=lambda *a, **k: None)
    cal_ids = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32)
    cal_w = torch.tensor([[0.0, 0.0, 4.0, 4.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    cal_lens = torch.tensor([4, 4], dtype=torch.int32)

    with install_ptq_hooks(
        qmod,
        lin_mod,
        None,
        None,
        strict=False,
        enable_salience_suh=False,
        enable_slab_out_scales=False,
        enable_quadratic_moe_h=False,
        enable_hot_first=False,
        enable_two_sided_refit=False,
        enable_fp16_gauge_balance=False,
        enable_viterbi_v2=False,
        enable_ungated_moe_affinity=False,
        cal_input_ids=cal_ids,
        cal_token_weights=cal_w,
        cal_lengths=cal_lens,
    ):
        fake = _FakeLinear("l0.q")
        x_in = torch.ones((1, 4, 8), dtype=torch.float32)
        cap_entry: dict[str, object] = {"count": 0.0}
        fake.capture_H(x_in, {"input_ids": cal_ids[0:1], "capture": {"l0.q": cap_entry}})
        assert len(seen_x) == 1
        # w_div = 4.0 (power-of-2 max), so eff_w / w_div = [0, 0, 1, 1].
        assert torch.allclose(seen_x[0][0, :2, :], torch.zeros((2, 8)))
        assert torch.allclose(seen_x[0][0, 2:, :], torch.ones((2, 8)))
        assert float(cap_entry["count"]) == pytest.approx(2.0, abs=1e-5)

        # Out-of-order 2D batch (row 1 then row 0) resolves via signature index.
        x_2d = torch.ones((2, 4, 8), dtype=torch.float32)
        cap_2d: dict[str, object] = {"count": 0.0}
        fake.capture_H(
            x_2d,
            {"input_ids": torch.stack([cal_ids[1], cal_ids[0]]), "capture": {"l0.q": cap_2d}},
        )
        assert torch.allclose(seen_x[1][0], torch.full((4, 8), 0.5))
        assert torch.allclose(seen_x[1][1, :2, :], torch.zeros((2, 8)))
        assert torch.allclose(seen_x[1][1, 2:, :], torch.ones((2, 8)))


def test_load_cal_aligned_rows_and_onq_mask(tmp_path) -> None:
    p = tmp_path / "cal.safetensors"
    write_multiscale_cal(
        p,
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        token_weights=[[1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]],
        tmask=[[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
        pool_labels=["on_policy", "web_prose"],
    )
    tw_only = load_cal_token_weights(p, 2, prompt_token_weight=0.0)
    assert tw_only is not None
    assert tw_only[0].tolist() == pytest.approx([0.0, 0.0, 3.0, 4.0])

    rows, tw, tm, lbls = load_cal_aligned_rows(p, max_len=4, prompt_token_weight=0.15)
    assert len(rows) == 2
    assert tw is not None and tw[0].tolist() == pytest.approx([0.15, 0.30, 3.0, 4.0])
    assert tm is not None and tm[0].tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0])
    assert lbls == ["on_policy", "web_prose"]

    onq_w = build_onq_weights(
        4, 0.5, torch.device("cpu"), token_weights=torch.tensor([0.0, 0.0, 1.0, 1.0])
    )
    assert onq_w[:2].sum().item() == pytest.approx(0.0)
    assert onq_w[2:].sum().item() > 0.0
