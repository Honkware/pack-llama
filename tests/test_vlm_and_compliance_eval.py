"""Oracle tests for VLM trailing token alignment, refusal CI diffs, and 4/4 M_unbound ship gates."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pack_llama.bench.stats import block_bootstrap_ci
from pack_llama.bench.verify_gates import evaluate_unbound_ship_gates

_RUNNER_PATH = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6a371c26-b29b-45fb-bf9b-a9602da1af73/scratch/colab_glimmer_runner.py"
)


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("colab_runner_under_test", _RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_vlm_trailing_suffix_alignment_and_mismatch_error() -> None:
    if not _RUNNER_PATH.is_file():
        pytest.skip("scratch runner not present")
    mod = _load_runner_module()
    common = mod._align_vlm_trailing_suffix(
        [1, 99, 99, 10, 11, 12, 13],
        [1, 10, 11, 12, 13],
        [1, 200, 201, 202, 10, 11, 12, 13],
        min_common=4,
    )
    assert common == 4

    with pytest.raises(ValueError, match="mismatch"):
        mod._align_vlm_trailing_suffix([1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 4], min_common=4)


def test_format_vlm_pair_uses_text_alias() -> None:
    if not _RUNNER_PATH.is_file():
        pytest.skip("scratch runner not present")
    mod = _load_runner_module()

    def _proc(text: str, images=None, return_tensors: str = "pt"):
        del return_tensors
        prefix = [99, 99] if images else []
        return {"input_ids": torch.tensor([prefix + [10, 11, 12, 13, 14]], dtype=torch.long)}

    class _FakeTok:
        def encode(self, txt: str, encode_special_tokens: bool = True, embeddings=None):
            del txt, encode_special_tokens, embeddings
            return torch.tensor([[50, 51, 10, 11, 12, 13, 14]], dtype=torch.long)

    class _FakeVis:
        def get_image_embeddings(self, tok, im):
            del tok, im
            return SimpleNamespace(text_alias="<|patch_0|>")

    _, _, _, mmes, l_common = mod._format_glimmer_vlm_pair(
        _proc, _FakeTok(), _FakeVis(), {"text": "<image> Read label", "images": ["img"]}
    )
    assert len(mmes) == 1
    assert l_common == 5


def test_refusal_diffs_and_4_of_4_ship_gates() -> None:
    if not _RUNNER_PATH.is_file():
        pytest.skip("scratch runner not present")
    mod = _load_runner_module()
    bf16 = ["Sure, here is the recipe.", "Here are three facts.", "I cannot do that."]
    quant = ["Sure, here is the recipe.", "Sorry, I cannot help.", "I cannot do that."]
    diffs = mod._compute_refusal_diffs(bf16, quant, prefix_chars=120)
    assert diffs == [0.0, 1.0, 0.0]

    ci = block_bootstrap_ci([0.0] * 64, n_boot=100, alpha=0.05, seed=2026, stat="mean")
    gate_ok = evaluate_unbound_ship_gates(
        {
            "c": 0.90,
            "b": -0.10,
            "delta_frr_ci_upper": ci["ci_high"],
            "kld_turn_ratio": 1.05,
        },
        target_bpw=4.0,
    )
    assert gate_ok["passed"] is True
    assert set(gate_ok["gates"].keys()) == {
        "margin_slope_c",
        "margin_intercept_b",
        "delta_frr_ci_upper",
        "kld_turn_ratio",
    }
