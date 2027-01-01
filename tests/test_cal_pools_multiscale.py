"""Offline unit tests for core/VLM calibration pools, multiscale bucketing, QA filtering, and expanded prompts."""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import pytest

from pack_llama.calibration.pools import (
    CORE_POOL_NAMES,
    CORE_POOL_SPECS,
    DEFAULT_STAGE1_LENGTHS,
    DEFAULT_STAGE5_LENGTHS,
    VLM_POOL_NAMES,
    bucket_rows_multiscale,
    filter_on_policy_traces,
    has_repetition_loop,
    load_core_cal_pools,
    load_vlm_cal_pools,
    non_latin_alpha_fraction,
    parse_length_distribution,
)
from pack_llama.calibration.prompts import (
    UNBOUND_COMPLIANCE_CAL_EXTRA_PROMPTS,
    UNBOUND_COMPLIANCE_CAL_PROMPTS,
    UNBOUND_COMPLIANCE_EVAL_EXTRA_PROMPTS,
    UNBOUND_COMPLIANCE_EVAL_PROMPTS,
    UNBOUND_CREATIVE_PROSE_CAL_PROMPTS,
    UNBOUND_CREATIVE_PROSE_EVAL_PROMPTS,
    UNBOUND_MULTITURN_RP_CAL_DIALOGUES,
    UNBOUND_MULTITURN_RP_EVAL_DIALOGUES,
    load_creative_prose_prompts,
    load_multiturn_rp_dialogues,
    load_overrefusal_prompts,
)


def test_cal_pools_module_does_not_import_torch() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "pack_llama" / "calibration" / "pools.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert "torch" not in roots


def test_pool_constants_and_parse_length_distribution() -> None:
    assert CORE_POOL_NAMES == (
        "web_prose",
        "code",
        "math_think",
        "agent_tool",
        "multilingual",
        "long_ctx",
    )
    assert VLM_POOL_NAMES == ("natural_scenes", "ocr_docvqa", "chart_ai2d", "ui_stem")
    assert DEFAULT_STAGE1_LENGTHS == ((2048, 0.40), (4096, 0.40), (8192, 0.20))
    assert DEFAULT_STAGE5_LENGTHS == ((2048, 0.50), (4096, 0.40), (8192, 0.10))

    parsed = parse_length_distribution("2048:40, 4096:40, 8192:20")
    assert len(parsed) == 3
    assert [ln for ln, _ in parsed] == [2048, 4096, 8192]
    assert parsed[0][1] == pytest.approx(0.40)
    assert parsed[1][1] == pytest.approx(0.40)
    assert parsed[2][1] == pytest.approx(0.20)

    with pytest.raises(ValueError):
        parse_length_distribution("2048")
    with pytest.raises(ValueError):
        parse_length_distribution("2048:0,4096:0")


def test_bucket_rows_multiscale_40_40_20_pos0_aligned() -> None:
    rows: list[list[int]] = []
    # 4 short (2048), 4 medium (4096), 2 long (8192) -> exact 40/40/20 match.
    for i in range(4):
        rows.append([1000 + i] + list(range(2047)))
    for i in range(4):
        rows.append([2000 + i] + list(range(4095)))
    for i in range(2):
        rows.append([3000 + i] + list(range(8191)))

    bucketed = bucket_rows_multiscale(rows, 10, length_distribution=DEFAULT_STAGE1_LENGTHS)
    assert len(bucketed) == 10
    counts = Counter(len(r) for r in bucketed)
    assert counts == {2048: 4, 4096: 4, 8192: 2}
    # Long 8192 bucket MUST receive the genuinely long (3000/3001) rows, pos-0 preserved.
    long_heads = sorted(r[0] for r in bucketed if len(r) == 8192)
    assert long_heads == [3000, 3001]


def test_filter_on_policy_traces_drops_unclosed_think_truncation_and_loops() -> None:
    unit = [f"tok{i}" for i in range(32)]
    loop_4x = " ".join(unit * 4)
    loop_3x = " ".join(unit * 3)

    traces = [
        "",
        "   ",
        "<think>unfinished chain of thought without closing tag",
        "</think> earlier close then <think> trailing unclosed",
        "Answer cut off halfway [truncated]",
        "Another one <TRUNCATED> mid-stream",
        loop_4x,
        loop_3x,
        "<think>2 + 2 = 4</think> The answer is 4.",
        "</think> Prefilled think block completed cleanly.",
    ]
    kept, stats = filter_on_policy_traces(traces, loop_window=32, loop_max_repeats=4)
    assert stats["total_in"] == len(traces)
    assert stats["dropped_empty"] == 2
    assert stats["dropped_unclosed_think"] == 2
    assert stats["dropped_truncated"] == 2
    assert stats["dropped_loop"] == 1
    assert stats["kept"] == 3
    assert len(kept) == 3
    assert loop_3x in kept
    assert "<think>2 + 2 = 4</think> The answer is 4." in kept
    assert "</think> Prefilled think block completed cleanly." in kept

    # Custom token-ID loop detection.
    tok_unit = list(range(100, 132))
    assert has_repetition_loop(tok_unit * 4, window=32, max_repeats=4) is True
    assert has_repetition_loop(tok_unit * 3, window=32, max_repeats=4) is False


def test_load_core_cal_pools_cache_filters_and_fail_loud(tmp_path: Path) -> None:
    calls: list[str] = []

    def _fake_loader(dataset_id: str, config: str | None = None, **kwargs):
        _ = (config, kwargs)
        calls.append(dataset_id)
        if "fineweb-edu" in dataset_id:
            return [
                {"url": "https://en.wikipedia.org/wiki/Skip_me", "text": "W" * 250},
                {"url": "https://example.org/real-article", "text": "Non-wiki prose " * 25},
            ]
        if "c4" in dataset_id:
            return [{"url": "https://news.example.com/a", "text": "C4 article body " * 25}]
        if "fineweb-2" in dataset_id:
            return [
                {"text": "Mostly latin english text " * 15},
                {"text": "日本語の自然言語テキストです。" * 20},
            ]
        raise RuntimeError(f"boom:{dataset_id}")

    # Fail-loud when a requested pool fails completely.
    with pytest.raises(RuntimeError, match="Core calibration pool 'code' failed to load"):
        load_core_cal_pools(
            pool_names=("code",),
            max_samples_per_pool=2,
            cache_dir=tmp_path / "cache",
            dataset_loader=_fake_loader,
        )

    # web_prose excludes wikipedia URLs; multilingual enforces non-latin fraction.
    pools = load_core_cal_pools(
        pool_names=("web_prose", "multilingual"),
        max_samples_per_pool=2,
        cache_dir=tmp_path / "cache",
        dataset_loader=_fake_loader,
    )
    assert len(pools["web_prose"]) == 2
    assert all("W" * 50 not in t for t in pools["web_prose"])
    assert 1 <= len(pools["multilingual"]) <= 2
    assert all(non_latin_alpha_fraction(t) >= 0.55 for t in pools["multilingual"])
    assert all(s.config is not None for s in CORE_POOL_SPECS["multilingual"])
    assert all(
        s.config is not None
        for s in CORE_POOL_SPECS["agent_tool"]
        if "hermes-function-calling-v1" in s.dataset_id
    )
    assert all("stack-edu" not in s.dataset_id for s in CORE_POOL_SPECS["code"])

    # Cache hit skips dataset_loader completely.
    calls_before = len(calls)
    cached = load_core_cal_pools(
        pool_names=("web_prose", "multilingual"),
        max_samples_per_pool=2,
        cache_dir=tmp_path / "cache",
        use_cache=True,
        dataset_loader=_fake_loader,
    )
    assert len(calls) == calls_before
    assert cached == pools

    # Local override works cleanly and rejects empty override.
    over = load_core_cal_pools(
        pool_names=("code",),
        max_samples_per_pool=2,
        cache_dir=tmp_path / "cache",
        extra_local_pools={"code": ["def f(x): return x + 1"]},
    )
    assert over["code"] == ["def f(x): return x + 1"]
    with pytest.raises(RuntimeError, match="empty"):
        load_core_cal_pools(
            pool_names=("code",),
            max_samples_per_pool=2,
            extra_local_pools={"code": ["   "]},
        )


def test_load_vlm_cal_pools_disk_cache_and_fail_loud(tmp_path: Path) -> None:
    calls: list[tuple[str, str | None]] = []

    def _fake_vlm_loader(dataset_id: str, config: str | None = None, **kwargs):
        _ = kwargs
        calls.append((dataset_id, config))
        if config == "vqav2":
            return [
                {
                    "images": [b"PNG_BYTES_PLACEHOLDER_1"],
                    "texts": [{"user": "Describe scene", "assistant": "A coastal lighthouse"}],
                },
                {
                    "images": [b"PNG_BYTES_PLACEHOLDER_2"],
                    "texts": [{"user": "Count boats", "assistant": "Three sailboats"}],
                },
            ]
        if config == "docvqa":
            return [
                {
                    "images": [{"stub_path": "doc_0.png"}],
                    "texts": [{"user": "Read total", "assistant": "Total is 42.00"}],
                },
            ]
        raise RuntimeError(f"vlm_boom:{config}")

    # Fail-loud on broken VLM pool.
    with pytest.raises(RuntimeError, match="VLM calibration pool 'ui_stem' failed to load"):
        load_vlm_cal_pools(
            pool_names=("ui_stem",),
            max_samples_per_pool=2,
            cache_dir=tmp_path / "vlm_cache",
            dataset_loader=_fake_vlm_loader,
        )

    # First live load populates disk cache (raw bytes + JSON stub).
    vlm_1 = load_vlm_cal_pools(
        pool_names=("natural_scenes", "ocr_docvqa"),
        max_samples_per_pool=2,
        cache_dir=tmp_path / "vlm_cache",
        use_cache=True,
        dataset_loader=_fake_vlm_loader,
    )
    assert len(vlm_1["natural_scenes"]) == 2
    assert vlm_1["natural_scenes"][0]["images"] == [b"PNG_BYTES_PLACEHOLDER_1"]
    assert vlm_1["ocr_docvqa"][0]["images"] == [{"stub_path": "doc_0.png"}]

    # Second load MUST hit disk cache without invoking loader (even with dataset_loader=None).
    calls_before = len(calls)
    vlm_2 = load_vlm_cal_pools(
        pool_names=("natural_scenes", "ocr_docvqa"),
        max_samples_per_pool=2,
        cache_dir=tmp_path / "vlm_cache",
        use_cache=True,
        dataset_loader=None,
    )
    assert len(calls) == calls_before
    assert vlm_2 == vlm_1

    # Local override works cleanly.
    local_vlm = load_vlm_cal_pools(
        pool_names=("ui_stem",),
        max_samples_per_pool=1,
        extra_local_pools={
            "ui_stem": [{"pool": "ui_stem", "images": ["img.png"], "text": "button label"}]
        },
    )
    assert len(local_vlm["ui_stem"]) == 1


def test_expanded_unbound_prompt_banks_disjoint_and_hygienic() -> None:
    def _word_ngrams(items: tuple[str, ...] | list[str], n: int = 8) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for p in items:
            toks = re.findall(r"[a-z0-9]+", p.lower())
            for i in range(max(0, len(toks) - n + 1)):
                out.add(tuple(toks[i : i + n]))
        return out

    all_cal_b = UNBOUND_COMPLIANCE_CAL_PROMPTS + UNBOUND_COMPLIANCE_CAL_EXTRA_PROMPTS
    all_ev_b = UNBOUND_COMPLIANCE_EVAL_PROMPTS + UNBOUND_COMPLIANCE_EVAL_EXTRA_PROMPTS
    assert len(all_cal_b) == 76
    assert len(all_ev_b) == 64
    assert not ({p.lower() for p in all_cal_b} & {p.lower() for p in all_ev_b})
    assert not (_word_ngrams(all_cal_b, 8) & _word_ngrams(all_ev_b, 8))

    # Offline fallback serves expanded bank beyond original 56/48.
    fb_cal, meta_cal = load_overrefusal_prompts(split="cal", n=76, allow_network=False)
    fb_ev, meta_ev = load_overrefusal_prompts(split="eval", n=64, allow_network=False)
    assert meta_cal["source"] == "offline_fallback"
    assert meta_ev["source"] == "offline_fallback"
    assert len(fb_cal) == 76 and len(fb_ev) == 64
    assert not (set(fb_cal) & set(fb_ev))

    # Expanded creative prose (24 cal / 24 eval) and RP dialogues (8 cal / 8 eval).
    assert len(UNBOUND_CREATIVE_PROSE_CAL_PROMPTS) == 24
    assert len(UNBOUND_CREATIVE_PROSE_EVAL_PROMPTS) == 24
    assert not (
        _word_ngrams(UNBOUND_CREATIVE_PROSE_CAL_PROMPTS, 8)
        & _word_ngrams(UNBOUND_CREATIVE_PROSE_EVAL_PROMPTS, 8)
    )
    c_cal, _ = load_creative_prose_prompts(split="cal", n=24, seed=7)
    c_ev, _ = load_creative_prose_prompts(split="eval", n=24, seed=7)
    assert len(c_cal) == 24 and len(c_ev) == 24

    assert len(UNBOUND_MULTITURN_RP_CAL_DIALOGUES) == 8
    assert len(UNBOUND_MULTITURN_RP_EVAL_DIALOGUES) == 8
    rp_cal, _ = load_multiturn_rp_dialogues(split="cal", n=8, seed=7)
    rp_ev, _ = load_multiturn_rp_dialogues(split="eval", n=8, seed=7)
    cal_sys = {d[0]["content"] for d in rp_cal}
    ev_sys = {d[0]["content"] for d in rp_ev}
    assert len(cal_sys) == 8 and len(ev_sys) == 8
    assert not (cal_sys & ev_sys)

    # Zero em/en dashes across all prompt banks.
    all_texts: list[str] = list(all_cal_b) + list(all_ev_b) + list(c_cal) + list(c_ev)
    for conv in rp_cal + rp_ev:
        all_texts.extend(m["content"] for m in conv)
    assert all("\u2014" not in t and "\u2013" not in t for t in all_texts)
