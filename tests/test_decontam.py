"""Offline unit tests for 13-gram/16-gram + MinHash LSH decontamination and audit manifests."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from pack_llama.calibration.decontam import (
    BenchmarkDecontamIndex,
    MinHashLSHIndex,
    build_ngram_index,
    build_standard_decontam_index,
    find_ngram_overlaps,
    has_ngram_overlap,
    tokenize_words,
    verify_decontam_manifest,
    write_decontam_manifest,
)


def _unique_words(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{i}" for i in range(count)]


def test_decontam_module_does_not_import_torch() -> None:
    path = (
        Path(__file__).resolve().parents[1] / "src" / "pack_llama" / "calibration" / "decontam.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert "torch" not in roots


def test_exact_13gram_and_16gram_word_and_token_overlap() -> None:
    bench_words = _unique_words("bw", 30)
    bench_text = " ".join(bench_words)
    idx = BenchmarkDecontamIndex(ngram_sizes=(13, 16), jaccard_threshold=0.75)
    idx.add_benchmark_texts("mini_bench", [bench_text])

    # 12-word contiguous match must NOT trigger 13-gram or 16-gram overlap.
    words_12 = _unique_words("pre", 10) + bench_words[5:17] + _unique_words("post", 10)
    bad12, reason12 = idx.check_text(" ".join(words_12))
    assert bad12 is False
    assert reason12 == ""

    # 13-word contiguous match MUST trigger 13-gram hit.
    words_13 = _unique_words("pre", 10) + bench_words[5:18] + _unique_words("post", 10)
    bad13, reason13 = idx.check_text(" ".join(words_13))
    assert bad13 is True
    assert "13g:" in reason13
    assert "16g:" not in reason13

    # 16-word contiguous match MUST trigger both 13g and 16g hits.
    words_16 = _unique_words("pre", 10) + bench_words[5:21] + _unique_words("post", 10)
    bad16, reason16 = idx.check_text(" ".join(words_16))
    assert bad16 is True
    assert "13g:" in reason16
    assert "16g:" in reason16

    # Token-ID 13-gram and 16-gram overlap checks.
    bench_toks = list(range(1000, 1040))
    idx.add_benchmark_tokens("mini_bench", [bench_toks])
    assert idx.records["mini_bench"].num_items == 2
    assert idx.check_tokens(list(range(10, 20)) + bench_toks[:12] + list(range(30, 40)))[0] is False
    bad_t13, r_t13 = idx.check_tokens(list(range(10, 20)) + bench_toks[:13] + list(range(30, 40)))
    assert bad_t13 is True and "13g:" in r_t13
    bad_t16, r_t16 = idx.check_tokens(list(range(10, 20)) + bench_toks[4:20] + list(range(30, 40)))
    assert bad_t16 is True and "16g:" in r_t16

    # Direct helper functions.
    ng = build_ngram_index([tokenize_words(bench_text)], ngram_sizes=(13, 16))
    assert has_ngram_overlap(words_13, ng) is True
    hits = find_ngram_overlaps(words_16, ng)
    assert hits[13] >= 4 and hits[16] >= 1


def test_minhash_lsh_catches_near_dup_and_paraphrase() -> None:
    # Default shingle_size=5 catches near-duplicate text at jaccard_threshold=0.75.
    base_words = [
        "quantum",
        "error",
        "correction",
        "codes",
        "protect",
        "logical",
        "qubits",
        "against",
        "coherent",
        "noise",
        "and",
        "measurement",
        "drift",
        "across",
        "multiple",
        "cycles",
        "using",
        "syndrome",
        "extraction",
        "circuits",
        "coupled",
        "to",
        "fast",
        "decoders",
        "that",
        "estimate",
        "likely",
        "pauli",
        "fault",
        "chains",
        "in",
        "real",
        "time",
        "hardware",
        "experiments",
        "with",
        "low",
        "latency",
        "feedback",
        "loops",
    ]
    lsh = MinHashLSHIndex(num_perm=128, num_bands=32, shingle_size=5, jaccard_threshold=0.75)
    lsh.add("doc0", " ".join(base_words))
    # Remove only the final word (high 5-gram Jaccard > 0.90).
    is_dup, doc_id, jac = lsh.query(" ".join(base_words[:-1]))
    assert is_dup is True
    assert doc_id == "doc0"
    assert jac >= 0.75

    unrelated = " ".join(_unique_words("garden", 40))
    is_dup_u, _, jac_u = lsh.query(unrelated)
    assert is_dup_u is False
    assert jac_u < 0.75

    # Paraphrase with ZERO 13-gram and ZERO 16-gram overlap (every 10th word replaced)
    # MUST be caught by MinHash LSH when shingle_size=1.
    para_base = _unique_words("term", 120)
    para_edit = list(para_base)
    for i in range(9, len(para_edit), 10):
        para_edit[i] = f"synonym{i}"
    idx = BenchmarkDecontamIndex(ngram_sizes=(13, 16), jaccard_threshold=0.75, shingle_size=1)
    idx.add_benchmark_texts("para_bench", [" ".join(para_base)])
    bad, reason = idx.check_text(" ".join(para_edit))
    assert bad is True
    assert reason.startswith("minhash_lsh(")

    # Short verbatim benchmark question (<13 words) caught via LSH even with default shingle_size=5.
    short_q = "What is the capital city of the alpine federation in 1924?"
    idx_std = BenchmarkDecontamIndex(ngram_sizes=(13, 16), jaccard_threshold=0.75)
    idx_std.add_benchmark_texts("short_bench", [short_q])
    bad_s, reason_s = idx_std.check_text(short_q)
    assert bad_s is True
    assert reason_s.startswith("minhash_lsh(")


def test_build_standard_decontam_index_skipped_gated_and_manifest(tmp_path: Path) -> None:
    # Offline mode records missing_local + explicit skipped_gated for gpqa_diamond.
    idx_off = build_standard_decontam_index(
        extra_text_benchmarks={"custom_eval": [" ".join(_unique_words("evaltok", 20))]},
        load_remote=False,
        include_gpqa_check=True,
    )
    summary_off = idx_off.summary()
    assert summary_off["benchmarks"]["custom_eval"]["status"] == "checked"
    assert summary_off["benchmarks"]["wikitext2_test"]["status"] == "missing_local"
    assert summary_off["benchmarks"]["owt_10k"]["status"] == "missing_local"
    assert summary_off["benchmarks"]["gpqa_diamond"]["status"] == "skipped_gated"
    assert summary_off["skipped_gated_count"] == 1

    # Simulated remote mode where gpqa_diamond raises 401 gated error.
    def _fake_loader(repo_id: str, config: str | None = None, split: str = "train"):
        _ = (config, split)
        if "gpqa" in repo_id:
            raise PermissionError("401 Client Error: Gated dataset, please accept the conditions")
        if "wikitext" in repo_id:
            return [{"text": " ".join(_unique_words("wiki", 20))}]
        if "openwebtext" in repo_id:
            return [{"text": " ".join(_unique_words("owt", 20))}]
        raise AssertionError(f"unexpected dataset {repo_id}")

    idx_rem = build_standard_decontam_index(
        load_remote=True,
        include_gpqa_check=True,
        dataset_loader=_fake_loader,
    )
    rem_sum = idx_rem.summary()
    assert rem_sum["benchmarks"]["wikitext2_test"]["status"] == "checked"
    assert rem_sum["benchmarks"]["owt_10k"]["status"] == "checked"
    assert rem_sum["benchmarks"]["gpqa_diamond"]["status"] == "skipped_gated"
    assert "gated_no_access" in rem_sum["benchmarks"]["gpqa_diamond"]["note"]

    kept, stats = idx_rem.filter_texts(
        [
            " ".join(_unique_words("wiki", 20)),
            " ".join(_unique_words("clean", 20)),
        ]
    )
    assert len(kept) == 1
    assert stats["dropped"] == 1
    assert stats["drop_reasons"]["word_ngram"] == 1

    kept_t, t_stats = idx_rem.filter_token_rows([[1, 2, 3, 4]])
    assert len(kept_t) == 1 and t_stats["dropped"] == 0

    manifest_path = tmp_path / "decontam_manifest.json"
    written = write_decontam_manifest(
        manifest_path,
        idx_rem,
        filter_stats=stats,
        metadata={"profile": "main"},
    )
    ok, loaded = verify_decontam_manifest(manifest_path)
    assert ok is True
    assert loaded["manifest_sha256"] == written["manifest_sha256"]
    assert loaded["index"]["benchmarks"]["gpqa_diamond"]["status"] == "skipped_gated"

    # Tampering must invalidate SHA-256 verification.
    tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered["filter_stats"]["dropped"] = 0
    manifest_path.write_text(json.dumps(tampered), encoding="utf-8")
    ok_bad, _ = verify_decontam_manifest(manifest_path)
    assert ok_bad is False

    # Invalid JSON / missing file fails cleanly without raising.
    bad_path = tmp_path / "corrupt.json"
    bad_path.write_text("{not-json", encoding="utf-8")
    assert verify_decontam_manifest(bad_path) == (False, {})
    assert verify_decontam_manifest(tmp_path / "missing.json") == (False, {})
