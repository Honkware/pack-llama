"""Oracle tests for boilerplate-aware decontam, assistant weighting, packing, and pool balance."""

from __future__ import annotations

from pathlib import Path

import pytest
from safetensors import safe_open

from pack_llama.calibration.adaptive import (
    _filter_disjoint_rows,
    build_from_solver_weights,
    verify_cal_disjointness,
)
from pack_llama.calibration.packing import (
    build_assistant_token_weights,
    build_template_boilerplate_ngrams,
    interleave_length_blocked,
    pack_pool_documents,
)


class _DummyTemplateTokenizer:
    chat_template = "stub"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: object,
    ) -> str:
        del tokenize, add_generation_prompt, kwargs
        body = " ".join(m["content"] for m in messages)
        return "HDR " * 20 + body + " END"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        out: list[int] = []
        for tok in text.split():
            if tok == "HDR":
                out.append(901)
            elif tok == "END":
                out.append(902)
            else:
                out.append(1000 + (abs(hash(tok)) % 5000))
        return out


def test_boilerplate_ngrams_preserve_shared_header_rows() -> None:
    tok = _DummyTemplateTokenizer()
    grams = build_template_boilerplate_ngrams(tok, ngram_n=16, sentinel_pairs=3)
    assert (901,) * 16 in grams

    header = [901] * 20
    eval_rows = [header + list(range(200, 240))]
    cal_clean = header + list(range(400, 440))
    cal_leaked = header + list(range(200, 240))

    forbidden_rows = {tuple(r) for r in eval_rows}
    forbidden_grams = {tuple(r[i : i + 16]) for r in eval_rows for i in range(len(r) - 16 + 1)}

    kept_no_ignore = _filter_disjoint_rows(
        [cal_clean, cal_leaked], forbidden_grams, forbidden_rows, ngram_n=16
    )
    assert kept_no_ignore == []

    kept = _filter_disjoint_rows(
        [cal_clean, cal_leaked],
        forbidden_grams,
        forbidden_rows,
        ngram_n=16,
        ignore_ngrams=grams,
    )
    assert kept == [cal_clean]
    audit = verify_cal_disjointness(kept, eval_rows, ngram_n=16, ignore_ngrams=grams)
    assert audit["passed"] is True


def test_assistant_token_weights_and_packing_alignment() -> None:
    rows = [[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]
    weights, tmask = build_assistant_token_weights(
        rows,
        response_starts=[5],
        post_think_starts=[7],
        header_len=2,
        header_weight=0.05,
        prompt_weight=0.25,
        assistant_weight=1.0,
        boundary_weight=4.0,
        boundary_window=2,
    )
    assert weights[0][:2] == pytest.approx([0.05, 0.05])
    assert weights[0][2:5] == pytest.approx([0.25, 0.25, 0.25])
    assert weights[0][5:7] == pytest.approx([4.0, 4.0])
    assert weights[0][7:9] == pytest.approx([4.0, 4.0])
    assert weights[0][9] == pytest.approx(1.0)
    assert tmask[0][:5] == pytest.approx([0.0] * 5)
    assert tmask[0][5:] == pytest.approx([1.0] * 5)

    docs = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    dw = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]
    dm = [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]
    p_rows, p_w, p_m = pack_pool_documents(
        docs,
        target_lengths=[7],
        eos_token_id=2,
        doc_weights=dw,
        doc_tmasks=dm,
    )
    assert len(p_rows) == 1
    assert len(p_rows[0]) == 7
    assert p_rows[0][3] == 2
    by_doc = {tuple(d): (w, m) for d, w, m in zip(docs, dw, dm, strict=True)}
    d0, d1 = tuple(p_rows[0][:3]), tuple(p_rows[0][4:])
    assert d0 in by_doc and d1 in by_doc and d0 != d1
    assert p_w is not None and p_w[0] == pytest.approx(by_doc[d0][0] + [0.0] + by_doc[d1][0])
    assert p_m is not None and p_m[0] == pytest.approx(by_doc[d0][1] + [0.0] + by_doc[d1][1])


def test_length_blocked_interleave_and_build_persists_tmask_and_pools(tmp_path: Path) -> None:
    named_buckets = [
        ("web_prose", [[10 + i] * 256 for i in range(4)] + [[20 + i] * 512 for i in range(4)]),
        ("on_policy", [[30 + i] * 256 for i in range(4)] + [[40 + i] * 512 for i in range(4)]),
    ]
    ordered, _w, _m, _lbls = interleave_length_blocked(named_buckets, block_size=4)
    assert len(ordered) == 16
    for start in range(0, len(ordered), 4):
        lengths = {len(r) for r in ordered[start : start + 4]}
        assert len(lengths) == 1

    pool_rows = {
        "web_prose": [[1000 + i * 200 + j for j in range(180)] for i in range(20)],
        "on_policy": [[20000 + i * 200 + j for j in range(180)] for i in range(20)],
    }
    tmasks = {
        "on_policy": [[0.0] * 40 + [1.0] * 140 for _ in range(20)],
    }
    out_tr = tmp_path / "tr.safetensors"
    out_va = tmp_path / "va.safetensors"
    audit = build_from_solver_weights(
        out_tr,
        out_va,
        pool_rows=pool_rows,
        weights={"web_prose": 0.5, "on_policy": 0.5},
        n_train=8,
        n_val=4,
        stage1_lengths=((256, 0.5), (512, 0.5)),
        tmasks_by_pool=tmasks,
        eos_token_id=2,
        pack_documents=True,
        length_block_size=4,
        strict_pool_balance=True,
        seed=123,
    )
    assert audit["n_train"] == 8
    with safe_open(str(out_tr), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        assert "input_ids" in keys
        assert "tmask" in keys
        assert "pool_ids" in keys
        meta = sf.metadata() or {}
        assert "pool_names" in meta
        assert sf.get_tensor("lengths").min().item() >= 256


def test_boilerplate_token_mask_eliminates_15_plus_1_boundary_collisions() -> None:
    header = list(range(9000, 9024))
    # All eval and clean rows share the 24-token header + identical first user word (777).
    eval_rows = [header + [777] + list(range(1000 + i * 50, 1040 + i * 50)) for i in range(4)]
    cal_clean = header + [777] + list(range(5000, 5040))
    cal_leaked = header + [777] + eval_rows[0][25:]

    ignore = {tuple(header[i : i + 16]) for i in range(len(header) - 16 + 1)}
    ev_grams: set[tuple[int, ...]] = set()
    for r in eval_rows:
        for i in range(len(r) - 16 + 1):
            g = tuple(r[i : i + 16])
            if g not in ignore:
                ev_grams.add(g)
    # Without token-level masking, the raw 15+1 boundary gram IS in ev_grams.
    assert tuple(header[-15:] + [777]) in ev_grams

    from pack_llama.calibration.adaptive import _collect_ngram_set

    masked_ev_grams = _collect_ngram_set(eval_rows, 16, ignore_ngrams=ignore)
    assert tuple(header[-15:] + [777]) not in masked_ev_grams

    kept = _filter_disjoint_rows(
        [cal_clean, cal_leaked],
        masked_ev_grams,
        {tuple(r) for r in eval_rows},
        ngram_n=16,
        ignore_ngrams=ignore,
    )
    assert kept == [cal_clean]
    audit = verify_cal_disjointness(kept, eval_rows, ngram_n=16, ignore_ngrams=ignore)
    assert audit["passed"] is True


def test_auto_recurring_boilerplate_handles_dynamic_headers_and_packed_rows(tmp_path: Path) -> None:
    # Dynamic date token differs between eval (23) and on_policy (29), plus identical 1st word (777).
    hdr_eval = list(range(8000, 8008)) + [23] + list(range(8010, 8034))
    hdr_op = list(range(8000, 8008)) + [29] + list(range(8010, 8034))
    eval_rows = [hdr_eval + [777] + list(range(1000 + i * 200, 1180 + i * 200)) for i in range(6)]
    op_clean = [hdr_op + [777] + list(range(5000 + i * 200, 5180 + i * 200)) for i in range(16)]
    op_leaked = [
        hdr_op + [777] + eval_rows[0][len(hdr_eval) + 1 :],
        hdr_op + [777] + eval_rows[1][len(hdr_eval) + 1 :],
    ]
    web_rows = [[20000 + i * 200 + j for j in range(180)] for i in range(16)]

    out_tr = tmp_path / "tr_auto.safetensors"
    out_va = tmp_path / "va_auto.safetensors"
    audit = build_from_solver_weights(
        out_tr,
        out_va,
        pool_rows={"web_prose": web_rows, "on_policy": op_clean + op_leaked},
        weights={"web_prose": 0.5, "on_policy": 0.5},
        n_train=8,
        n_val=4,
        stage1_lengths=((256, 0.5), (512, 0.5)),
        eval_rows=eval_rows,
        eos_token_id=2,
        pack_documents=True,
        length_block_size=4,
        strict_pool_balance=True,
        seed=7,
    )
    assert audit["disjoint_audit"]["passed"] is True
    assert audit["auto_boilerplate_ngrams"] > 0
    assert audit["pool_retention"]["on_policy"]["after_eval_decontam"] == 16


def test_detect_shared_prefix_len() -> None:
    from pack_llama.calibration.packing import detect_shared_prefix_len

    hdr = list(range(7000, 7048))
    chat_rows = [hdr + [100 + i * 5 + j for j in range(20)] for i in range(8)]
    assert detect_shared_prefix_len(chat_rows, min_rows=4) == 48

    diverse_rows = [[1000 + i * 100 + j for j in range(60)] for i in range(8)]
    assert detect_shared_prefix_len(diverse_rows, min_rows=4) == 0
