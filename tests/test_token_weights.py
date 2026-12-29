"""Offline unit tests for token_weights, boundary/VLM weights, modality-normalized selection, and solver-weight builder."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from pack_llama.calibration import (
    CandidateRow,
    build_boundary_token_weights,
    build_from_solver_weights,
    build_model_adapted_cal_pack,
    build_vlm_token_weights,
    select_dopt_cover,
    write_multiscale_cal,
)


def _unique_rows(start: int, count: int, width: int) -> list[list[int]]:
    return [[start + r * width + c for c in range(width)] for r in range(count)]


def test_write_multiscale_cal_token_weights_and_backward_compat(tmp_path: Path) -> None:
    rows = [[1, 2, 3, 4], [10, 20]]

    # Backward compatible: token_weights=None omits the tensor completely.
    p_plain = tmp_path / "plain.safetensors"
    write_multiscale_cal(p_plain, rows, pad_token_id=99, max_cols=8)
    sd_plain = load_file(str(p_plain))
    assert set(sd_plain.keys()) == {"input_ids", "lengths"}
    assert tuple(sd_plain["input_ids"].shape) == (2, 4)
    assert sd_plain["lengths"].tolist() == [4, 2]
    assert sd_plain["input_ids"][1, 2:].tolist() == [99, 99]

    # With token_weights: saves float32 tensor with 0.0 on pad slots.
    weights = [[1.0, 4.0, 4.0, 0.1], [2.5, 1.0]]
    p_wt = tmp_path / "weighted.safetensors"
    write_multiscale_cal(p_wt, rows, pad_token_id=99, max_cols=8, token_weights=weights)
    sd_wt = load_file(str(p_wt))
    assert set(sd_wt.keys()) == {"input_ids", "lengths", "token_weights"}
    assert sd_wt["token_weights"].dtype == torch.float32
    assert tuple(sd_wt["token_weights"].shape) == (2, 4)
    assert sd_wt["token_weights"][0].tolist() == pytest.approx([1.0, 4.0, 4.0, 0.1])
    assert sd_wt["token_weights"][1].tolist() == pytest.approx([2.5, 1.0, 0.0, 0.0])

    # Length mismatch fails loudly.
    with pytest.raises(ValueError, match="token_weights length"):
        write_multiscale_cal(
            tmp_path / "bad1.safetensors", rows, token_weights=[[1.0, 1.0, 1.0, 1.0]]
        )
    with pytest.raises(ValueError, match="trimmed row length"):
        write_multiscale_cal(tmp_path / "bad2.safetensors", rows, token_weights=[[1.0], [1.0, 1.0]])


def test_build_boundary_token_weights_response_and_post_think() -> None:
    rows = [list(range(120)), list(range(50))]
    w = build_boundary_token_weights(
        rows,
        response_starts=[10, 5],
        post_think_starts=[60, 20],
        weight=4.0,
        window=32,
    )
    assert len(w) == 2
    # Row 0: [10, 42) and [60, 92) are 4.0x; everything else is 1.0x.
    assert all(x == 1.0 for x in w[0][:10])
    assert all(x == 4.0 for x in w[0][10:42])
    assert all(x == 1.0 for x in w[0][42:60])
    assert all(x == 4.0 for x in w[0][60:92])
    assert all(x == 1.0 for x in w[0][92:])

    # Row 1: overlapping windows [5, 37) and [20, 50) stay at 4.0x (never 16.0x).
    assert all(x == 1.0 for x in w[1][:5])
    assert all(x == 4.0 for x in w[1][5:50])

    # Supports 3x-5x values and None starts.
    w3 = build_boundary_token_weights(
        [list(range(40))], response_starts=[None], post_think_starts=[4], weight=3.0, window=8
    )
    assert sum(1 for x in w3[0] if x == 3.0) == 8
    w5 = build_boundary_token_weights([list(range(40))], response_starts=[2], weight=5.0, window=10)
    assert sum(1 for x in w5[0] if x == 5.0) == 10

    with pytest.raises(ValueError, match="response_starts length"):
        build_boundary_token_weights(rows, response_starts=[1])


def test_build_vlm_token_weights_alpha_vis() -> None:
    img_id = 999
    rows = [
        [1, img_id, img_id, 2, 3],
        [4, 5, 6, 7],
    ]
    w_tok = build_vlm_token_weights(rows, image_token_id=img_id, alpha_vis=0.10)
    assert w_tok[0] == pytest.approx([1.0, 0.10, 0.10, 1.0, 1.0])
    assert w_tok[1] == pytest.approx([1.0, 1.0, 1.0, 1.0])

    masks = [
        [False, False, False, True, False],
        [True, True, False, False],
    ]
    w_both = build_vlm_token_weights(
        rows, image_token_id=img_id, visual_masks=masks, alpha_vis=0.10
    )
    assert w_both[0] == pytest.approx([1.0, 0.10, 0.10, 0.10, 1.0])
    assert w_both[1] == pytest.approx([0.10, 0.10, 1.0, 1.0])

    with pytest.raises(ValueError, match="visual_masks"):
        build_vlm_token_weights(rows, visual_masks=[[True, False]])


def test_select_dopt_cover_modality_normalized_expert_counts() -> None:
    eye = np.eye(2, dtype=np.float64)
    zeros_peak = np.zeros(2, dtype=np.float64)

    # Candidate 0 is a hot text expert only; Candidate 1 covers cold expert 1 ONLY via visual tokens.
    # Candidate 2 covers cold expert 2 via text tokens (stronger than downweighted visual hits).
    cands = [
        CandidateRow(0, (1,), eye, zeros_peak, np.array([10.0, 0.0, 0.0])),
        CandidateRow(1, (2,), eye, zeros_peak, np.array([0.0, 0.0, 0.0])),
        CandidateRow(2, (3,), eye, zeros_peak, np.array([0.0, 0.0, 10.0])),
    ]
    # Without vis_expert_counts, candidate 1 has zero expert hits so [0, 2] are chosen.
    sel_text_only = select_dopt_cover(cands, k=2, beta=0.0, gamma=5.0)
    assert set(sel_text_only) == {0, 2}

    # With vis_expert_counts and text_vis_token_ratio=1.0, alpha_vis=0.10 -> N_norm = 0 + 20 = 20 on expert 1.
    vis_counts_strong = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 200.0, 0.0]),
        np.array([0.0, 0.0, 0.0]),
    ]
    sel_mm = select_dopt_cover(
        cands,
        k=2,
        beta=0.0,
        gamma=5.0,
        vis_expert_counts=vis_counts_strong,
        text_vis_token_ratio=1.0,
        alpha_vis=0.10,
    )
    assert 1 in sel_mm

    # With alpha_vis=0.0, visual hits vanish and candidate 1 is skipped again.
    sel_zero_vis = select_dopt_cover(
        cands,
        k=2,
        beta=0.0,
        gamma=5.0,
        vis_expert_counts=vis_counts_strong,
        text_vis_token_ratio=1.0,
        alpha_vis=0.0,
    )
    assert 1 not in sel_zero_vis

    with pytest.raises(ValueError, match="vis_expert_counts length"):
        select_dopt_cover(cands, k=2, vis_expert_counts=[np.zeros(3)])


def test_build_model_adapted_cal_pack_multiscale_and_token_weights(tmp_path: Path) -> None:
    anc = _unique_rows(10_000, 20, 64)
    onp = _unique_rows(20_000, 20, 64)
    spec_a = _unique_rows(30_000, 12, 64)
    spec_b = _unique_rows(40_000, 12, 64)
    eval_r = _unique_rows(50_000, 6, 64)

    tw_map = {
        "on_policy": [[4.0] * 8 + [1.0] * 56 for _ in onp],
        "rp": [[0.10] * 4 + [1.0] * 60 for _ in spec_b],
    }
    meta = build_model_adapted_cal_pack(
        tmp_path / "tr.safetensors",
        tmp_path / "va.safetensors",
        anchor_buckets=[("c4", anc)],
        on_policy_rows=onp,
        specialized_buckets=[("noir", spec_a), ("rp", spec_b)],
        length_distribution=((16, 0.50), (32, 0.30), (64, 0.20)),
        token_weights_map=tw_map,
        n_train=20,
        n_val=10,
        max_cols=64,
        anchor_ratio=0.40,
        specialized_ratio=0.30,
        eval_rows=eval_r,
        seed=99,
    )
    assert meta["has_token_weights"] is True
    assert meta["disjoint_audit"]["passed"] is True
    assert meta["train_length_counts"] == {16: 10, 32: 6, 64: 4}

    tr_sd = load_file(str(tmp_path / "tr.safetensors"))
    assert "token_weights" in tr_sd
    assert tr_sd["token_weights"].dtype == torch.float32
    assert tuple(tr_sd["token_weights"].shape) == (20, 64)
    # Verify non-default weights survived interleaving and length slicing.
    w_vals = tr_sd["token_weights"].numpy()
    assert np.any(np.isclose(w_vals, 4.0))
    assert np.any(np.isclose(w_vals, 0.10))


def test_build_from_solver_weights_stage1_and_stage5_polish(tmp_path: Path) -> None:
    pool_rows = {
        "web_prose": _unique_rows(100_000, 40, 64),
        "code": _unique_rows(200_000, 40, 64),
        "math_think": _unique_rows(300_000, 40, 64),
        "long_ctx": _unique_rows(400_000, 40, 64),
    }
    eval_rows = _unique_rows(900_000, 8, 64)
    token_weights_by_pool = {
        "web_prose": [[1.0] * 64 for _ in range(40)],
        "code": [[1.0] * 64 for _ in range(40)],
        "math_think": [[4.0] * 16 + [1.0] * 48 for _ in range(40)],
        "long_ctx": [[0.10] * 8 + [1.0] * 56 for _ in range(40)],
    }
    out_tr = tmp_path / "s1_train.safetensors"
    out_va = tmp_path / "s1_val.safetensors"
    out_pol = tmp_path / "s5_polish.safetensors"

    res = build_from_solver_weights(
        out_tr,
        out_va,
        pool_rows=pool_rows,
        weights={"web_prose": 0.20, "code": 0.30, "math_think": 0.30, "long_ctx": 0.20},
        out_polish_train_path=out_pol,
        polish_weights={"web_prose": 0.25, "code": 0.25, "math_think": 0.40, "long_ctx": 0.10},
        n_train=40,
        n_val=20,
        n_polish_train=20,
        stage1_lengths=((16, 0.40), (32, 0.40), (64, 0.20)),
        stage5_lengths=((16, 0.50), (32, 0.40), (64, 0.10)),
        token_weights_by_pool=token_weights_by_pool,
        eval_rows=eval_rows,
        seed=2026,
        ngram_n=16,
    )
    assert res["n_train"] == 40
    assert res["n_val"] == 20
    assert res["n_polish_train"] == 20
    assert res["disjoint_audit"]["passed"] is True
    assert res["polish_disjoint_audit"]["passed"] is True
    assert res["has_token_weights"] is True

    assert res["train_length_counts"] == {16: 16, 32: 16, 64: 8}
    assert res["polish_length_counts"] == {16: 10, 32: 8, 64: 2}
    assert res["train_pool_counts"] == {"web_prose": 8, "code": 12, "math_think": 12, "long_ctx": 8}
    assert res["polish_pool_counts"] == {"web_prose": 5, "code": 5, "math_think": 8, "long_ctx": 2}

    tr_sd = load_file(str(out_tr))
    va_sd = load_file(str(out_va))
    pol_sd = load_file(str(out_pol))
    for sd in (tr_sd, va_sd, pol_sd):
        assert {"input_ids", "lengths", "token_weights"}.issubset(sd.keys())
        assert sd["token_weights"].dtype == torch.float32
    assert Counter(tr_sd["lengths"].tolist()) == {16: 16, 32: 16, 64: 8}
    assert Counter(pol_sd["lengths"].tolist()) == {16: 10, 32: 8, 64: 2}
    # Verify math_think 4.0x weights and long_ctx 0.10x weights were preserved.
    assert np.any(np.isclose(tr_sd["token_weights"].numpy(), 4.0))
    assert np.any(np.isclose(tr_sd["token_weights"].numpy(), 0.10))
    # Verify padded tokens strictly have weight 0.0.
    for row_idx, row_len in enumerate(tr_sd["lengths"].tolist()):
        if row_len < tr_sd["token_weights"].shape[1]:
            assert torch.all(tr_sd["token_weights"][row_idx, row_len:] == 0.0)
