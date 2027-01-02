"""Oracle tests for bitrate-calibrated polish schedules and Pareto dual-domain alpha blending."""

from __future__ import annotations

import pytest
import torch

from pack_llama.polish.alpha_blend import (
    apply_decoupled_anchor_and_clamp,
    is_dual_domain_feasible,
    resolve_bitrate_polish_hparams,
    select_pareto_alpha_blend,
)


def test_resolve_bitrate_polish_hparams_monotone() -> None:
    h25 = resolve_bitrate_polish_hparams(2.5)
    h30 = resolve_bitrate_polish_hparams(3.0)
    h35 = resolve_bitrate_polish_hparams(3.5)
    h40 = resolve_bitrate_polish_hparams(4.0)
    assert h25["lr"] > h30["lr"] > h35["lr"] > h40["lr"]
    assert h25["steps"] > h30["steps"] > h35["steps"] > h40["steps"]
    assert h25["l2_anchor"] < h30["l2_anchor"] < h35["l2_anchor"] < h40["l2_anchor"]
    assert h40["lr"] <= 1.5e-4
    assert h40["eval_every"] <= 6
    assert h40["max_general_regress"] == pytest.approx(0.0)
    assert h30["max_general_regress"] > 0.0


def test_select_pareto_alpha_blend_picks_largest_feasible_alpha() -> None:
    p = torch.nn.Parameter(torch.tensor([1.0]))
    originals = {"p": torch.tensor([0.0])}
    best_state = {"p": torch.tensor([1.0])}

    def _eval_val() -> dict[str, float]:
        a = float(p.item())
        return {"mean": 1.0 - 0.2 * a, "p99": 2.0}

    def _eval_gen() -> dict[str, float]:
        a = float(p.item())
        # General domain improves for a <= 0.5 and regresses for a > 0.5.
        return {"mean": 1.0 + (0.05 if a > 0.5 else -0.01 * a), "p99": 2.0}

    assert is_dual_domain_feasible(
        {"mean": 0.9, "p99": 2.0},
        {"mean": 1.0, "p99": 2.0},
        {"mean": 0.99, "p99": 2.0},
        {"mean": 1.0, "p99": 2.0},
        max_p99_regress=0.03,
        max_general_regress=0.0,
    )
    res = select_pareto_alpha_blend(
        [("p", p)],
        originals,
        best_state,
        before_kld={"mean": 1.0, "p99": 2.0},
        best_val_kld={"mean": 0.8, "p99": 2.0},
        eval_val_fn=_eval_val,
        eval_general_fn=_eval_gen,
        general_before_kld={"mean": 1.0, "p99": 2.0},
        alpha_grid=(1.0, 0.75, 0.5, 0.25, 0.0),
        max_p99_regress=0.03,
        max_general_regress=0.0,
    )
    assert res["accepted"] is True
    assert res["selected_alpha"] == pytest.approx(0.5)
    assert float(p.item()) == pytest.approx(0.5)


def test_apply_decoupled_anchor_and_clamp() -> None:
    p = torch.nn.Parameter(torch.tensor([0.20, -0.20]))
    orig = torch.zeros(2)
    opt = torch.optim.SGD([p], lr=0.1)
    apply_decoupled_anchor_and_clamp(
        opt,
        [("k", p, None, None, True, None, None)],
        {"k": orig},
        anchor_wd=0.5,
        max_scale_delta=0.05,
        max_norm_delta=0.05,
    )
    assert torch.all(p.abs() <= 0.05 + 1e-6)
