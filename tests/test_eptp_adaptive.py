"""Unit tests for S2 adaptive Stage-5.5 EPTP backtracking, dual-domain guard, patience, and tile_cd."""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch

from pack_llama.allocate import eptp as eptp_mod
from pack_llama.allocate.eptp_step import (
    compute_eptp_target_weight,
    run_selective_eptp_repack,
    run_tile_cd_post_repack,
)


def _make_key_state(
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
    w_orig = torch.zeros((8, 8), dtype=torch.float32)
    w_hat = torch.ones((8, 8), dtype=torch.float32) * 0.2
    grad_e2e = torch.ones((8, 8), dtype=torch.float32) * scale
    h_in = torch.eye(8, dtype=torch.float32)
    return w_orig, w_hat, grad_e2e, h_in, None


def test_adaptive_clip_ratio_and_backtracking_scales() -> None:
    w_orig, w_hat, grad_e2e, h_in, h_out = _make_key_state(scale=0.32)
    # At legacy 0.35 clip, this step is clipped; at S2 default 0.75 clip, it is unclipped.
    _, meta_35 = compute_eptp_target_weight(w_orig, w_hat, grad_e2e, h_in, h_out, clip_ratio=0.35)
    w_75, meta_75 = compute_eptp_target_weight(
        w_orig, w_hat, grad_e2e, h_in, h_out, clip_ratio=0.75
    )
    w_half, meta_half = compute_eptp_target_weight(
        w_orig, w_hat, grad_e2e, h_in, h_out, clip_ratio=0.75, step_scale=0.5
    )
    assert meta_35["clipped"] is True
    assert meta_75["clipped"] is False
    assert meta_half["step_norm_h"] == pytest.approx(0.5 * meta_75["step_norm_h"], rel=1e-5)
    assert torch.allclose(w_half - w_orig, 0.5 * (w_75 - w_orig), atol=1e-6)

    # Backtracking: scale=1.0 overshoots (0.12), scale=0.5 overshoots (0.11), scale=0.25 improves (0.085).
    state = {"k1": _make_key_state(scale=1.0)}
    cur_kld = [0.10]
    seen_norms: list[float] = []
    applied_w: dict[str, torch.Tensor] = {}

    def _repack(key: str, w_star: torch.Tensor) -> Any:
        prev_kld = cur_kld[0]
        prev_w = applied_w.get(key)
        applied_w[key] = w_star.clone()
        norm_val = float(torch.linalg.norm(w_star).item())
        seen_norms.append(norm_val)
        # Smaller step (3rd attempt, scale=0.25) succeeds; larger steps overshoot.
        if len(seen_norms) == 1:
            cur_kld[0] = 0.12
        elif len(seen_norms) == 2:
            cur_kld[0] = 0.11
        else:
            cur_kld[0] = 0.085

        def _restore() -> None:
            cur_kld[0] = prev_kld
            if prev_w is None:
                applied_w.pop(key, None)
            else:
                applied_w[key] = prev_w

        return _restore

    res = run_selective_eptp_repack(
        ["k1"],
        get_state_fn=lambda k: state[k],
        repack_fn=_repack,
        eval_val_kld_fn=lambda: cur_kld[0],
        clip_ratio=0.75,
        backtrack_scales=(1.0, 0.5, 0.25),
    )
    assert res["accepted_keys"] == ["k1"]
    assert res["final_kld"] == pytest.approx(0.085)
    assert res["meta_by_key"]["k1"]["selected_scale"] == pytest.approx(0.25)
    assert len(res["meta_by_key"]["k1"]["attempts"]) == 3
    assert seen_norms[0] > seen_norms[1] > seen_norms[2]


@pytest.mark.parametrize(
    ("scales", "val", "general", "best"),
    [
        ((1.0, 0.5, 0.25), (0.09, 0.08, 0.085), (0.2, 0.2, 0.2), 0.5),
        ((1.0, 0.5, 0.25), (0.08, 0.09, 0.095), (0.2, 0.2, 0.2), 1.0),
        ((1.0, 0.5, 0.25), (0.08, 0.08, 0.09), (0.2, 0.2, 0.2), 0.5),
        ((0.25, 0.5, 1.0), (0.08, 0.08, 0.08), (0.2, 0.2, 0.2), 0.25),
        ((1.0, 0.5, 0.25), (0.07, 0.09, 0.08), (0.3, 0.2, 0.2), 0.25),
        ((1.0, 0.5, 0.25), (0.11, 0.12, 0.10), (0.2, 0.2, 0.2), None),
    ],
    ids=["middle", "first", "tie", "tie_ascending", "guard_blocks_lowest", "none_pass"],
)
def test_lowest_kld_passing_scale_is_kept(
    scales: tuple[float, ...],
    val: tuple[float, ...],
    general: tuple[float, ...],
    best: float | None,
) -> None:
    start = (0.10, 0.20, None)
    applied: list[tuple[float, float, float | None]] = [start]
    outcomes = iter(zip(val, general, scales, strict=True))

    def _repack(_key: str, _w_star: torch.Tensor) -> Any:
        prev = applied[0]
        applied[0] = next(outcomes)

        def _restore() -> None:
            applied[0] = prev

        return _restore

    res = run_selective_eptp_repack(
        ["k"],
        get_state_fn=lambda _k: _make_key_state(scale=1.0),
        repack_fn=_repack,
        eval_val_kld_fn=lambda: applied[0][0],
        eval_general_kld_fn=lambda: applied[0][1],
        backtrack_scales=scales,
    )
    meta = res["meta_by_key"]["k"]
    assert meta["selected_scale"] == best
    assert applied[0][2] == best
    assert [a["scale"] for a in meta["attempts"]] == list(scales)
    assert res["final_kld"] == applied[0][0]
    assert res["final_general_kld"] == applied[0][1]
    if best is not None:
        chosen = meta["attempts"][scales.index(best)]
        assert meta["step_scale"] == best and meta["step_norm_h"] == chosen["step_norm_h"]


def test_dual_domain_general_val_guard_blocks_ood_regression() -> None:
    state = {"k_ood": _make_key_state(scale=1.0), "k_safe": _make_key_state(scale=1.0)}
    val_kld = [0.10]
    gen_kld = [0.20]
    attempt_idx: dict[str, int] = {"k_ood": 0, "k_safe": 0}
    applied: dict[str, torch.Tensor] = {}

    def _repack(key: str, w_star: torch.Tensor) -> Any:
        prev_v, prev_g = val_kld[0], gen_kld[0]
        prev_w = applied.get(key)
        applied[key] = w_star.clone()
        attempt_idx[key] += 1
        if key == "k_ood":
            # Improves primary val KLD at all scales, but always regresses general_val OOD!
            val_kld[0] = 0.08
            gen_kld[0] = 0.22
        else:
            # Scale 1.0 regresses general_val, scale 0.5 satisfies both domains.
            if attempt_idx[key] == 1:
                val_kld[0] = 0.075
                gen_kld[0] = 0.21
            elif attempt_idx[key] == 2:
                val_kld[0] = 0.09
                gen_kld[0] = 0.2001
            else:
                val_kld[0] = 0.095
                gen_kld[0] = 0.2001

        def _restore() -> None:
            val_kld[0], gen_kld[0] = prev_v, prev_g
            if prev_w is None:
                applied.pop(key, None)
            else:
                applied[key] = prev_w

        return _restore

    res = run_selective_eptp_repack(
        ["k_ood", "k_safe"],
        get_state_fn=lambda k: state[k],
        repack_fn=_repack,
        eval_val_kld_fn=lambda: val_kld[0],
        eval_general_kld_fn=lambda: gen_kld[0],
        general_val_guard=True,
        max_general_regress=0.002,
    )
    assert res["accepted_keys"] == ["k_safe"]
    assert res["rejected_keys"] == ["k_ood"]
    assert res["meta_by_key"]["k_ood"]["general_guard_blocked"] is True
    assert res["meta_by_key"]["k_safe"]["selected_scale"] == pytest.approx(0.5)
    assert "k_ood" not in applied and "k_safe" in applied
    assert res["final_general_kld"] == pytest.approx(0.2001)


def test_patience_early_stop_and_reset_on_accept() -> None:
    keys = ["k0", "k1", "k2", "k3", "k4", "k5"]
    state = {k: _make_key_state(scale=1.0) for k in keys}
    cur_kld = [0.10]
    visited: list[str] = []

    def _repack(key: str, _w_star: torch.Tensor) -> Any:
        prev = cur_kld[0]
        if not visited or visited[-1] != key:
            visited.append(key)
        # k0 rejects (consec=1), k1 accepts (consec resets to 0), k2 & k3 reject (consec=2 -> stop!)
        cur_kld[0] = 0.09 if key == "k1" else prev + 0.01

        def _restore() -> None:
            cur_kld[0] = prev

        return _restore

    res = run_selective_eptp_repack(
        keys,
        get_state_fn=lambda k: state[k],
        repack_fn=_repack,
        eval_val_kld_fn=lambda: cur_kld[0],
        backtrack_scales=(1.0,),
        patience=2,
    )
    assert res["early_stopped"] is True
    assert res["early_stop_reason"] == "patience(2)"
    assert res["accepted_keys"] == ["k1"]
    assert res["rejected_keys"] == ["k0", "k2", "k3"]
    assert res["skipped_keys"] == ["k4", "k5"]
    assert visited == ["k0", "k1", "k2", "k3"]


def test_tile_cd_post_repack_monotone_accept_and_rollback() -> None:
    # 1. Direct run_tile_cd_post_repack monotone quadratic guard.
    torch.manual_seed(42)
    w = torch.randn((16, 16), dtype=torch.float32) * 0.5
    wq = torch.zeros_like(w)
    enc = torch.zeros((1, 1, 256), dtype=torch.int16)
    wq_new, _enc_new, stats = run_tile_cd_post_repack(
        w, wq, enc, 4, h_in=torch.eye(16), h_out=torch.eye(16), force_fallback=True
    )
    assert stats["obj_after"] <= stats["obj_before"] + 1e-6
    assert wq_new.shape == w.shape

    # 2. Monotone KLD accept vs rollback inside run_selective_eptp_repack.
    state = {"k_acc": _make_key_state(scale=1.0), "k_rb": _make_key_state(scale=1.0)}
    val_kld = [0.10]
    cd_state = {"k_acc": False, "k_rb": False}

    def _repack(key: str, _w_star: torch.Tensor) -> Any:
        prev = val_kld[0]
        val_kld[0] = prev - 0.01

        def _restore() -> None:
            val_kld[0] = prev

        return _restore

    def _tile_cd(key: str, _w_star: torch.Tensor) -> tuple[Any, dict[str, Any]]:
        prev = val_kld[0]
        cd_state[key] = True
        # k_acc improves further via tile_cd; k_rb regresses and must roll back tile_cd only.
        val_kld[0] = (prev - 0.003) if key == "k_acc" else (prev + 0.005)

        def _restore_cd() -> None:
            val_kld[0] = prev
            cd_state[key] = False

        return _restore_cd, {"accepted_tiles": 2, "obj_before": 1.0, "obj_after": 0.9}

    res = run_selective_eptp_repack(
        ["k_acc", "k_rb"],
        get_state_fn=lambda k: state[k],
        repack_fn=_repack,
        eval_val_kld_fn=lambda: val_kld[0],
        backtrack_scales=(1.0,),
        tile_cd_fn=_tile_cd,
    )
    assert res["accepted_keys"] == ["k_acc", "k_rb"]
    assert res["tile_cd_accepted_keys"] == ["k_acc"]
    assert cd_state["k_acc"] is True
    assert cd_state["k_rb"] is False
    assert res["meta_by_key"]["k_acc"]["tile_cd"]["kld_accepted"] is True
    assert res["meta_by_key"]["k_rb"]["tile_cd"]["kld_accepted"] is False
    assert res["final_kld"] == pytest.approx(0.077)


def test_orchestrator_and_eptp_job_s2_contract_wiring() -> None:
    from pack_llama.runner import orchestrator as orch_mod

    sig = inspect.signature(eptp_mod.run_exl3_eptp_job)
    assert sig.parameters["clip_ratio"].default == pytest.approx(0.75)
    assert sig.parameters["patience"].default == 8
    assert sig.parameters["use_tile_cd"].default is False
    assert sig.parameters["general_val_guard"].default is True
    assert "general_val_batches" in sig.parameters

    src = inspect.getsource(orch_mod.run_quant_job)
    for token in (
        '"general_val_batches": eptp_gva',
        "eptp_clip_ratio",
        "eptp_patience",
        "eptp_use_tile_cd",
        "eptp_general_val_guard",
    ):
        assert token in src
