"""CPU unit tests for pruned PTQ hooks, block V<->O teardown, and upgraded eval harness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from pack_llama import bench, exl3_adapter, runner
from pack_llama.bench import (
    EXTENDED_SUITES,
    LONG_8K_SLICE,
    LONG_8K_SUITE,
    evaluate_suite_from_logits,
    render_standard_bench_markdown,
    run_standard_bench,
    verify_selfgen_trace_sha256,
)
from pack_llama.exl3_adapter import patches_ptq
from pack_llama.exl3_adapter.patches_block_vo import (
    install_block_vo_hooks,
    remove_block_vo_hooks,
)
from pack_llama.exl3_adapter.patches_ptq import install_ptq_hooks

_SCRATCH_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "6a371c26-b29b-45fb-bf9b-a9602da1af73/scratch"
)


def _load_scratch_module(name: str, filename: str) -> Any:
    path = _SCRATCH_DIR / filename
    if not path.is_file():
        pytest.skip(f"scratch runner not present: {path}")
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dead_ptq_hooks_pruned_and_fp16_gauge_balance_fires_over_wrapped_refit() -> None:
    assert not hasattr(patches_ptq, "quantize_with_pre_ldl_order")
    assert not hasattr(exl3_adapter, "quantize_with_pre_ldl_order")
    assert not hasattr(runner, "quantize_with_pre_ldl_order")

    # Simulate patches_encode._wrapped_refit_scales already installed on qmod.
    def _wrapped_refit_scales(
        weight: torch.Tensor,
        weight_q: torch.Tensor,
        h: torch.Tensor,
        su: torch.Tensor,
        sv: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        del weight, h, args, kwargs
        return weight_q, su * 8.0, sv * 0.125, 1.0, 0.5

    qmod = SimpleNamespace(refit_scales=_wrapped_refit_scales)
    w = torch.randn(64, 32, dtype=torch.float32)
    su0 = torch.ones(64, dtype=torch.float32)
    sv0 = torch.ones(32, dtype=torch.float32)

    with install_ptq_hooks(
        qmod,
        SimpleNamespace(),
        enable_salience_suh=False,
        enable_slab_out_scales=False,
        enable_quadratic_moe_h=False,
        enable_hot_first=True,
        enable_two_sided_refit=True,
        enable_fp16_gauge_balance=True,
        enable_ungated_moe_affinity=False,
        enable_moe_down_lw_qis=False,
    ) as stats:
        wq_r, su_r, sv_r, e_b, e_a = qmod.refit_scales(w, w * 0.95, torch.eye(64), su0, sv0)
        assert stats["fp16_gauge_balance_calls"] == 1
        assert "hot_first_calls" not in stats
        assert "two_sided_refit_calls" not in stats
        rms_u = float(su_r.pow(2).mean().sqrt().item())
        rms_v = float(sv_r.pow(2).mean().sqrt().item())
        assert abs(rms_u - rms_v) < 1e-5
        assert torch.allclose(su_r.mean() * sv_r.mean(), torch.tensor(1.0), atol=1e-5)
        assert wq_r.shape == w.shape and e_a < e_b

    assert qmod.refit_scales is _wrapped_refit_scales


def test_block_vo_teardown_clears_v_hout_divs() -> None:
    conv = SimpleNamespace(
        get_H_data=lambda a, b, c, d: ({}, None),
        quantize_linears_single=lambda *a, **kw: None,
    )
    handle = install_block_vo_hooks(conv)
    handle["hin_overrides"]["layers.0.o_proj"] = torch.eye(4)
    handle["v_hout_divs"]["layers.0.v_proj"] = torch.ones(4)
    assert len(handle["v_hout_divs"]) == 1

    remove_block_vo_hooks(conv, handle)
    assert handle["hin_overrides"] == {}
    assert handle["v_hout_divs"] == {}


def test_bench_markdown_p99_hm_flip_long_8k_and_selfgen_sha256_pin(tmp_path: Path) -> None:
    assert LONG_8K_SUITE == "long_8k"
    assert LONG_8K_SLICE == (2048, 8192)
    assert "long_8k" in EXTENDED_SUITES
    assert hasattr(bench, "verify_selfgen_trace_sha256")

    # 1. long_8k automatic [2048:8192] windowing on 3D (B, T, V) logits.
    torch.manual_seed(7)
    t_full = 2112  # > 2048 -> slices [2048:2112] (64 tokens)
    vocab = 16
    logits_fp = torch.randn(1, t_full, vocab)
    logits_q = logits_fp + 0.05 * torch.randn(1, t_full, vocab)
    target_ids = torch.randint(0, vocab, (1, t_full))

    res_8k = evaluate_suite_from_logits(
        "long_8k",
        logits_fp,
        logits_q,
        target_ids=target_ids,
        n_boot=20,
        seed=11,
    )
    assert res_8k["eval_slice"] == [2048, t_full]
    assert res_8k["seq_len_full"] == t_full
    assert int(res_8k["metrics"]["n_tokens"]) == t_full - 2048

    # 2. selfgen SHA-256 pinning and drift detection.
    trace_path = tmp_path / "selfgen_trace.json"
    pin_path = tmp_path / "selfgen_trace.sha256.json"
    trace_path.write_text('{"rows": [{"input_ids": [1, 2, 3], "response_ids": [4, 5]}]}\n', encoding="utf-8")

    sha1 = verify_selfgen_trace_sha256(trace_path, pin_file=pin_path)
    assert len(sha1) == 64
    assert pin_path.is_file()
    # Second verification passes with exact match.
    assert verify_selfgen_trace_sha256(trace_path, expected_sha256=sha1, pin_file=pin_path) == sha1

    # 3. Full run_standard_bench with p99 KLD, High-Margin Flip, long_8k, and SHA-256 pin.
    small_fp = torch.randn(1, 32, vocab)
    small_q = small_fp + 0.02 * torch.randn(1, 32, vocab)
    small_t = torch.randint(0, vocab, (1, 32))
    report = run_standard_bench(
        tmp_path / "q",
        tmp_path / "ref",
        suites=("wiki2", "selfgen", "long_8k"),
        selfgen_trace=trace_path,
        selfgen_trace_sha256=sha1,
        selfgen_pin_path=pin_path,
        suite_batches={
            "wiki2": {"logits_fp": small_fp, "logits_q": small_q, "target_ids": small_t},
            "selfgen": {"logits_fp": small_fp, "logits_q": small_q, "target_ids": small_t},
            "long_8k": {"logits_fp": logits_fp, "logits_q": logits_q, "target_ids": target_ids},
        },
        n_boot=20,
    )
    assert report["selfgen_trace_sha256"] == sha1
    md = render_standard_bench_markdown(report)
    assert "| Suite | Status | Mean KLD | Median KLD | p99 KLD | High-Margin Flip | PPL (FP / Q) | Top-1 Agree |" in md
    assert "Long-8K [2048:8192]" in md
    assert f"selfgen_sha256: `{sha1[:16]}`" in md

    # 4. Mutating the selfgen trace MUST fail loudly with ValueError.
    trace_path.write_text('{"rows": [{"input_ids": [1, 2, 99], "response_ids": [4, 5]}]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 drift"):
        run_standard_bench(
            tmp_path / "q",
            tmp_path / "ref",
            suites=("selfgen",),
            selfgen_trace=trace_path,
            selfgen_pin_path=pin_path,
            n_boot=20,
        )


def test_colab_vlm_pair_alignment_and_modal_torchvision(tmp_path: Path) -> None:
    colab_mod = _load_scratch_module("colab_glimmer_runner_test", "colab_glimmer_runner.py")

    # Mock HF AutoProcessor with chat template suffix ("<|turn>model\n").
    vocab_map = {
        "<|turn>user": 1,
        "<|image_soft_token|>": 200092,
        "<$EMB_0$>": 200092,
        "What": 10,
        "color": 11,
        "is": 12,
        "it": 13,
        "<turn|>": 2,
        "<|turn>model": 3,
    }

    def _tok_str(txt: str) -> list[int]:
        return [vocab_map.get(tok, 99) for tok in txt.split()]

    class _FakeProc:
        def apply_chat_template(
            self, msgs: list[dict[str, Any]], *, tokenize: bool = False, add_generation_prompt: bool = True
        ) -> str:
            del tokenize
            parts = ["<|turn>user"]
            for c in msgs[0]["content"]:
                if c["type"] == "image":
                    parts.append("<|image_soft_token|>")
                else:
                    parts.append(c["text"])
            parts.append("<turn|>")
            if add_generation_prompt:
                parts.append("<|turn>model")
            return " ".join(parts)

        def __call__(self, *, text: str, images: Any = None, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
            del images, return_tensors
            return {"input_ids": torch.tensor([_tok_str(text)], dtype=torch.long)}

    class _FakeVision:
        def get_image_embeddings(self, tok: Any, im: Any) -> Any:
            del tok, im
            return SimpleNamespace(text_alias="<$EMB_0$>")

    # Path A: native ExLlamaV3 hf_chat_template returning a (1, T) torch.Tensor.
    class _FakeTokNative:
        def hf_chat_template(
            self, msgs: list[dict[str, Any]], *, add_generation_prompt: bool = True, embeddings: Any = None
        ) -> torch.Tensor:
            del embeddings
            rendered = _FakeProc().apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=add_generation_prompt
            )
            return torch.tensor([_tok_str(rendered)], dtype=torch.long)

        def encode(self, txt: str, *, encode_special_tokens: bool = True, embeddings: Any = None) -> torch.Tensor:
            del encode_special_tokens, embeddings
            return torch.tensor([_tok_str(txt)], dtype=torch.long)

    # Path B: fallback when hf_chat_template is absent (substitutes alias into HF chat string).
    class _FakeTokFallback:
        def encode(self, txt: str, *, encode_special_tokens: bool = True, embeddings: Any = None) -> torch.Tensor:
            del encode_special_tokens, embeddings
            return torch.tensor([_tok_str(txt)], dtype=torch.long)

    sample = {"text": "<image> What color is it", "images": ["img0"]}
    _, _, exl_a, _, common_a = colab_mod._format_glimmer_vlm_pair(
        _FakeProc(), _FakeTokNative(), _FakeVision(), sample
    )
    assert common_a >= 6
    assert exl_a.ndim == 2

    _, _, exl_b, _, common_b = colab_mod._format_glimmer_vlm_pair(
        _FakeProc(), _FakeTokFallback(), _FakeVision(), sample
    )
    assert common_b >= 6
    assert exl_b.ndim == 2

    # Verify selfgen SHA-256 pinning helper in colab runner.
    tfile = tmp_path / "trace.json"
    pfile = tmp_path / "trace.sha256.json"
    tfile.write_text('{"rows": []}\n', encoding="utf-8")
    digest = colab_mod._pin_or_verify_selfgen_trace_sha256(tfile, pfile)
    assert colab_mod._pin_or_verify_selfgen_trace_sha256(tfile, pfile, expected_sha256=digest) == digest
    tfile.write_text('{"rows": [1]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 drift"):
        colab_mod._pin_or_verify_selfgen_trace_sha256(tfile, pfile)

    # Verify Modal image includes torchvision.
    modal_path = _SCRATCH_DIR / "modal_glimmer_runner.py"
    if modal_path.is_file():
        modal_src = modal_path.read_text(encoding="utf-8")
        assert '"torchvision"' in modal_src
        assert "import pack_llama, transformers, torchvision" in modal_src
        assert 'MODAL_PROFILE = "tuunoid"' in modal_src
        assert '"PACK_LLAMA_DISABLE_KERNEL_HOOKS": "1"' in modal_src
    modal_main_path = _SCRATCH_DIR / "modal_glimmer_main_runner.py"
    if modal_main_path.is_file():
        main_src = modal_main_path.read_text(encoding="utf-8")
        assert 'MODAL_PROFILE = "taainx"' in main_src
        assert '"PACK_LLAMA_DISABLE_KERNEL_HOOKS": "1"' in main_src


def test_reference_precision_context_manager() -> None:
    from pack_llama.core.pool import reference_precision

    matmul = torch.backends.cuda.matmul
    orig_fp16 = getattr(matmul, "allow_fp16_reduced_precision_reduction", None)
    orig_bf16 = getattr(matmul, "allow_bf16_reduced_precision_reduction", None)
    orig_tf32 = getattr(matmul, "allow_tf32", None)

    with reference_precision():
        if orig_fp16 is not None:
            cur_fp16 = matmul.allow_fp16_reduced_precision_reduction
            assert cur_fp16 is False or (isinstance(cur_fp16, tuple) and cur_fp16[0] is False)
        if orig_bf16 is not None:
            cur_bf16 = matmul.allow_bf16_reduced_precision_reduction
            assert cur_bf16 is False or (isinstance(cur_bf16, tuple) and cur_bf16[0] is False)
        assert getattr(matmul, "allow_tf32", None) == orig_tf32

    assert getattr(matmul, "allow_fp16_reduced_precision_reduction", None) == orig_fp16
    assert getattr(matmul, "allow_bf16_reduced_precision_reduction", None) == orig_bf16
    assert getattr(matmul, "allow_tf32", None) == orig_tf32

    with pytest.raises(RuntimeError, match="boom"), reference_precision():
        raise RuntimeError("boom")
    assert getattr(matmul, "allow_fp16_reduced_precision_reduction", None) == orig_fp16
    assert getattr(matmul, "allow_bf16_reduced_precision_reduction", None) == orig_bf16

