"""Balanced anchor loading, stratified interleaving, disjointness checks, and pack builders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from .builder import _encode_text, write_multiscale_cal
from .packing import detect_recurring_boilerplate_ngrams, iter_clean_ngrams
from .pools import DEFAULT_STAGE1_LENGTHS, DEFAULT_STAGE5_LENGTHS

_DEFAULT_STANDARD_CAL_MAX_TOKENS = 786432


def resolve_effective_cal_rows(
    cal_rows: int,
    cal_cols: int,
    cal_data: Path | str | None,
    *,
    max_tokens: int = _DEFAULT_STANDARD_CAL_MAX_TOKENS,
    log_clamp: bool = True,
) -> int:
    """Clamp bundled standard_cal_data rows so cal_rows * cal_cols stays within corpus token budget."""
    import sys

    rows = max(1, int(cal_rows))
    cols = max(1, int(cal_cols))
    if cal_data is not None:
        return rows
    if rows * cols > max_tokens:
        clamped = max(32, max_tokens // cols)
        if clamped < rows:
            if log_clamp:
                print(
                    f"[pack-llama] clamping standard_cal_data cal_rows {rows} -> {clamped} "
                    f"(cal_cols={cols}, budget={max_tokens} tokens)",
                    file=sys.stderr,
                )
            return clamped
    return rows


def load_auto_cal_rows(
    in_dir: Path | str,
    cal_data: Path | str | None,
    *,
    max_rows: int = 32,
    max_cols: int = 1024,
    tokenizer_dir: Path | str | None = None,
    max_tokens: int = _DEFAULT_STANDARD_CAL_MAX_TOKENS,
    exclude_random_tail: bool = False,
    shuffle_seed: int | None = None,
) -> list[torch.Tensor]:
    """Load calibration rows from -cd safetensors (respecting optional lengths) or bundled exllamav3 corpus.

    When cal_data is None and exclude_random_tail is True, strips the trailing random_data
    bucket from exllamav3's get_default_calibration mix. When shuffle_seed is provided,
    deterministically permutes the returned rows using a CPU torch.Generator.
    """
    rows: list[torch.Tensor]
    if cal_data is not None and Path(cal_data).is_file():
        tensors = load_file(str(cal_data))
        ids = tensors.get("input_ids")
        if ids is None:
            ids = next(iter(tensors.values()))
        lengths = tensors.get("lengths")
        n_rows = min(max_rows, int(ids.shape[0]))
        rows = []
        for i in range(n_rows):
            row_len = min(max_cols, int(ids.shape[1]))
            if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
                row_len = max(1, min(row_len, int(lengths[i].item())))
            rows.append(ids[i : i + 1, :row_len].contiguous())
    else:
        from exllamav3 import Config, Tokenizer
        from exllamav3.conversion.calibration_data import (
            get_default_calibration,
        )

        eff_rows = resolve_effective_cal_rows(
            max_rows, max_cols, cal_data=None, max_tokens=max_tokens
        )
        tok_dir = Path(tokenizer_dir) if tokenizer_dir is not None else Path(in_dir)
        cfg_obj = Config.from_directory(str(tok_dir))
        tok = Tokenizer.from_config(cfg_obj)
        rows = list(get_default_calibration({"cal_rows": eff_rows, "cal_cols": max_cols}, tok))
        if exclude_random_tail and rows:
            real_count = sum(max(1, int(w / 135 * eff_rows)) for w in (20, 20, 10, 10, 50, 5))
            if len(rows) > real_count:
                keep = max(1, min(real_count, len(rows) - 1))
                rows = rows[:keep]

    if shuffle_seed is not None and len(rows) > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(len(rows), generator=gen).tolist()
        rows = [rows[idx] for idx in perm]
    return rows


_DEFAULT_ANCHOR_WEIGHTS: dict[str, float] = {
    "c4": 0.34,
    "code": 0.28,
    "multilingual": 0.16,
    "technical": 0.12,
    "wiki": 0.10,
    "tiny": 0.0,
}


def _resolve_standard_cal_data_dir(cal_data_dir: Path | None = None) -> Path:
    if cal_data_dir is not None:
        return Path(cal_data_dir)
    import exllamav3.conversion.calibration_data as _cd_mod

    return Path(_cd_mod.__file__).resolve().parent / "standard_cal_data"


def _chunk_stream_non_overlapping(stream: Sequence[int], seq_len: int) -> list[list[int]]:
    n = len(stream) // seq_len
    return [list(stream[i * seq_len : (i + 1) * seq_len]) for i in range(n)]


def _dedup_row_lists(rows: Sequence[Sequence[int]]) -> list[list[int]]:
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    for r in rows:
        t = tuple(int(x) for x in r)
        if t and t not in seen:
            seen.add(t)
            out.append(list(t))
    return out


def _normalize_anchor_weights(wiki_cap: float) -> dict[str, float]:
    w_wiki = min(max(float(wiki_cap), 0.0), 0.50)
    base = {
        "c4": _DEFAULT_ANCHOR_WEIGHTS["c4"],
        "code": _DEFAULT_ANCHOR_WEIGHTS["code"],
        "multilingual": _DEFAULT_ANCHOR_WEIGHTS["multilingual"],
        "technical": _DEFAULT_ANCHOR_WEIGHTS["technical"],
    }
    rem = max(0.0, 1.0 - w_wiki)
    base_sum = sum(base.values())
    weights = {k: (v / base_sum) * rem for k, v in base.items()}
    weights["wiki"] = w_wiki
    # Reserve small tiny slice only if non-wiki headroom exists and tiny file is present.
    tiny_share = min(0.04, weights["c4"] * 0.1)
    weights["c4"] -= tiny_share
    weights["tiny"] = tiny_share
    return weights


def load_balanced_anchor_rows(
    tokenizer: Any,
    *,
    n_rows: int,
    seq_len: int,
    wiki_cap: float = 0.10,
    seed: int = 2026,
    cal_data_dir: Path | None = None,
) -> tuple[list[list[int]], dict[str, int]]:
    """Load non-overlapping multi-domain real anchor rows (0% random_data, wiki <= wiki_cap)."""
    import random

    if n_rows <= 0 or seq_len <= 0:
        return [], {}
    data_dir = _resolve_standard_cal_data_dir(cal_data_dir)
    rng = random.Random(int(seed))
    weights = _normalize_anchor_weights(wiki_cap)

    pools: dict[str, list[list[int]]] = {}
    for name in ("c4", "code", "multilingual", "technical", "wiki", "tiny"):
        fp = data_dir / f"{name}.utf8"
        if not fp.is_file():
            pools[name] = []
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        toks = _encode_text(tokenizer, text)
        chunks = _dedup_row_lists(_chunk_stream_non_overlapping(toks, int(seq_len)))
        rng.shuffle(chunks)
        pools[name] = chunks

    # Proportional integer quotas capped by available unique chunks; redistribute any shortfall.
    quotas = {name: int(round(weights[name] * n_rows)) for name in pools}
    # Ensure total target starts at n_rows (adjust largest available pool).
    active = [name for name, ch in pools.items() if ch]
    if not active:
        return [], {}
    for name in list(quotas.keys()):
        quotas[name] = min(quotas[name], len(pools[name]))
    assigned = sum(quotas.values())
    if assigned > n_rows:
        for name in sorted(active, key=lambda k: quotas[k], reverse=True):
            if assigned <= n_rows:
                break
            drop = min(quotas[name], assigned - n_rows)
            quotas[name] -= drop
            assigned -= drop
    while assigned < n_rows:
        spare = [name for name in active if quotas[name] < len(pools[name])]
        if not spare:
            break
        # Prefer pools with largest weight/quota headroom while respecting wiki_cap ceiling.
        wiki_max = int(round(min(max(float(wiki_cap), 0.0), 0.50) * n_rows))
        non_wiki_spare = [name for name in spare if name != "wiki"]
        cand = (
            non_wiki_spare
            if non_wiki_spare
            else [name for name in spare if quotas[name] < wiki_max]
        )
        if not cand:
            break
        best = max(
            cand, key=lambda k: (weights[k] / max(1, quotas[k] + 1), len(pools[k]) - quotas[k])
        )
        quotas[best] += 1
        assigned += 1

    counts: dict[str, int] = {}
    named_selected: list[tuple[str, list[list[int]]]] = []
    for name in ("c4", "code", "multilingual", "technical", "wiki", "tiny"):
        take = quotas.get(name, 0)
        if take > 0:
            named_selected.append((name, pools[name][:take]))
            counts[name] = take
    interleaved, _labels = interleave_stratified_rows(named_selected, seed=seed)
    return interleaved, counts


def interleave_stratified_rows(
    named_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    *,
    seed: int = 2026,
) -> tuple[list[list[int]], list[str]]:
    """Deterministically shuffle each bucket and smooth-interleave so any prefix matches full mix."""
    import random

    rng = random.Random(int(seed))
    items: list[tuple[str, list[list[int]]]] = []
    for name, bucket in named_buckets:
        rows = [list(int(x) for x in r) for r in bucket if len(r) > 0]
        if rows:
            rng.shuffle(rows)
            items.append((str(name), rows))
    if not items:
        return [], []

    totals = [len(rows) for _, rows in items]
    grand_total = sum(totals)
    cursors = [0] * len(items)
    credits = [0.0] * len(items)

    out_rows: list[list[int]] = []
    out_labels: list[str] = []
    for _ in range(grand_total):
        best_i = -1
        best_cred = -1e18
        for i, total in enumerate(totals):
            if cursors[i] >= total:
                continue
            credits[i] += total / grand_total
            if credits[i] > best_cred:
                best_cred = credits[i]
                best_i = i
        if best_i < 0:
            break
        credits[best_i] -= 1.0
        name, rows = items[best_i]
        out_rows.append(rows[cursors[best_i]])
        out_labels.append(name)
        cursors[best_i] += 1
    return out_rows, out_labels


def _collect_ngram_set(
    rows: Sequence[Sequence[int]],
    ngram_n: int,
    *,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
) -> set[tuple[int, ...]]:
    grams: set[tuple[int, ...]] = set()
    if ngram_n <= 0:
        return grams
    for row in rows:
        grams.update(iter_clean_ngrams(row, ngram_n, ignore_ngrams))
    return grams


def _count_ngram_overlap(
    ref_grams: set[tuple[int, ...]],
    rows: Sequence[Sequence[int]],
    ngram_n: int,
    *,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
) -> int:
    if not ref_grams or ngram_n <= 0:
        return 0
    hits = 0
    for row in rows:
        for g in iter_clean_ngrams(row, ngram_n, ignore_ngrams):
            if g in ref_grams:
                hits += 1
    return hits


def _filter_disjoint_rows(
    candidates: Sequence[Sequence[int]],
    forbidden_grams: set[tuple[int, ...]],
    forbidden_rows: set[tuple[int, ...]],
    ngram_n: int,
    *,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
) -> list[list[int]]:
    clean: list[list[int]] = []
    for row in candidates:
        t = tuple(int(x) for x in row)
        if not t or t in forbidden_rows:
            continue
        if (
            forbidden_grams
            and ngram_n > 0
            and len(t) >= ngram_n
            and any(g in forbidden_grams for g in iter_clean_ngrams(t, ngram_n, ignore_ngrams))
        ):
            continue
        clean.append(list(t))
    return clean


def verify_cal_disjointness(
    train_rows: Sequence[Sequence[int]],
    val_rows: Sequence[Sequence[int]],
    eval_rows: Sequence[Sequence[int]] = (),
    *,
    ngram_n: int = 16,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
    raise_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify zero exact duplicates and zero ngram_n-gram token overlap across train/val/eval."""
    tr_t = [tuple(int(x) for x in r) for r in train_rows]
    va_t = [tuple(int(x) for x in r) for r in val_rows]
    ev_t = [tuple(int(x) for x in r) for r in eval_rows]

    tr_set = set(tr_t)
    va_set = set(va_t)
    ev_set = set(ev_t)
    dup_train = len(tr_t) - len(tr_set)
    dup_val = len(va_t) - len(va_set)
    exact_tv = len(tr_set & va_set)
    exact_te = len(tr_set & ev_set)
    exact_ve = len(va_set & ev_set)

    tr_grams = _collect_ngram_set(tr_t, ngram_n, ignore_ngrams=ignore_ngrams)
    tv_hits = _count_ngram_overlap(tr_grams, va_t, ngram_n, ignore_ngrams=ignore_ngrams)
    te_hits = _count_ngram_overlap(tr_grams, ev_t, ngram_n, ignore_ngrams=ignore_ngrams)
    va_grams = _collect_ngram_set(va_t, ngram_n, ignore_ngrams=ignore_ngrams) if ev_t else set()
    ve_hits = (
        _count_ngram_overlap(va_grams, ev_t, ngram_n, ignore_ngrams=ignore_ngrams) if ev_t else 0
    )

    passed = (
        dup_train == 0
        and dup_val == 0
        and exact_tv == 0
        and exact_te == 0
        and exact_ve == 0
        and tv_hits == 0
        and te_hits == 0
        and ve_hits == 0
    )
    audit = {
        "unique_train": len(tr_set),
        "unique_val": len(va_set),
        "dup_train": dup_train,
        "dup_val": dup_val,
        "exact_train_val": exact_tv,
        "exact_train_eval": exact_te,
        "exact_val_eval": exact_ve,
        "train_val_16gram_hits": tv_hits,
        "train_eval_16gram_hits": te_hits,
        "val_eval_16gram_hits": ve_hits,
        "ngram_n": int(ngram_n),
        "ignored_boilerplate_ngrams": len(ignore_ngrams) if ignore_ngrams else 0,
        "passed": passed,
    }
    if raise_on_overlap and not passed:
        raise ValueError(f"Calibration disjointness audit failed: {audit}")
    return audit


def _assign_multiscale_lengths_aligned(
    rows: list[list[int]],
    weights: list[list[float]] | None,
    labels: list[str],
    length_distribution: Sequence[tuple[int, float]],
) -> tuple[list[list[int]], list[list[float]] | None, list[str]]:
    """Slice rows (and aligned token weights) to match length_distribution while preserving order."""
    n = len(rows)
    if n == 0:
        return [], ([] if weights is not None else None), []
    total_w = sum(max(float(w), 0.0) for _, w in length_distribution)
    if total_w <= 0.0:
        raise ValueError("length_distribution weights must sum to > 0")
    norm_dist = [(int(length), max(float(w), 0.0) / total_w) for length, w in length_distribution]

    quotas: list[tuple[int, int]] = []
    assigned = 0
    for idx, (length, frac) in enumerate(norm_dist):
        if idx == len(norm_dist) - 1:
            q = max(0, n - assigned)
        else:
            q = min(max(0, n - assigned), int(round(n * frac)))
            assigned += q
        quotas.append((length, q))

    target_lens: list[int] = [len(r) for r in rows]
    used = [False] * n
    for t_len, q in sorted(quotas, key=lambda x: x[0], reverse=True):
        if q <= 0:
            continue
        picked = 0
        # First pass: rows long enough to fill t_len cleanly from position 0.
        for i in range(n):
            if picked >= q:
                break
            if not used[i] and len(rows[i]) >= t_len:
                target_lens[i] = t_len
                used[i] = True
                picked += 1
        # Second pass: assign longest remaining unused rows, truncated to t_len.
        if picked < q:
            rem = sorted(
                (i for i in range(n) if not used[i]), key=lambda i: len(rows[i]), reverse=True
            )
            for i in rem:
                if picked >= q:
                    break
                target_lens[i] = min(len(rows[i]), t_len)
                used[i] = True
                picked += 1

    out_rows = [rows[i][: target_lens[i]] for i in range(n)]
    out_weights: list[list[float]] | None = None
    if weights is not None:
        out_weights = [weights[i][: len(out_rows[i])] for i in range(n)]
    return out_rows, out_weights, list(labels)


def _interleave_stratified_with_weights(
    named_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    *,
    row_weights: dict[tuple[int, ...], list[float]] | None = None,
    seed: int = 2026,
) -> tuple[list[list[int]], list[list[float]] | None, list[str]]:
    """Stratified interleave preserving aligned per-token weight vectors when provided."""
    rows, labels = interleave_stratified_rows(named_buckets, seed=seed)
    if row_weights is None:
        return rows, None, labels
    w_out: list[list[float]] = []
    for r in rows:
        w = row_weights.get(tuple(r))
        if w is not None and len(w) >= len(r):
            w_out.append(list(w[: len(r)]))
        else:
            w_out.append([1.0] * len(r))
    return rows, w_out, labels


def _alloc_proportional(
    total: int,
    norm_weights: dict[str, float],
    avail: dict[str, int],
) -> dict[str, int]:
    """Allocate integer quotas summing up to ``total`` respecting per-pool availability."""
    keys = sorted(avail.keys())
    if total <= 0 or not keys:
        return {k: 0 for k in keys}
    want = {k: min(int(round(total * norm_weights.get(k, 0.0))), avail[k]) for k in keys}
    assigned = sum(want.values())
    while assigned > total:
        k_big = max(keys, key=lambda k: want[k])
        want[k_big] -= 1
        assigned -= 1
    while assigned < total:
        spare = [k for k in keys if want[k] < avail[k]]
        if not spare:
            break
        k_pick = max(
            spare,
            key=lambda k: (norm_weights.get(k, 0.0) * total - want[k], avail[k] - want[k]),
        )
        want[k_pick] += 1
        assigned += 1
    return want


def build_model_adapted_cal_pack(
    out_train_path: Path | str,
    out_val_path: Path | str,
    *,
    anchor_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    on_policy_rows: Sequence[Sequence[int]],
    specialized_rows: Sequence[Sequence[int]] = (),
    specialized_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]] = (),
    length_distribution: Sequence[tuple[int, float]] | None = None,
    token_weights_map: dict[Any, Any] | None = None,
    n_train: int = 256,
    n_val: int = 32,
    max_cols: int = 4096,
    anchor_ratio: float = 0.50,
    specialized_ratio: float = 0.0,
    pad_token_id: int = 0,
    seed: int = 2026,
    eval_rows: Sequence[Sequence[int]] = (),
    ngram_n: int = 16,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Build stratified-interleaved, strictly disjoint train + Stage-5 val calibration safetensors."""
    import random
    from collections import Counter

    eff_max_cols = int(max_cols)
    if length_distribution:
        eff_max_cols = max(eff_max_cols, max(int(ln) for ln, _ in length_distribution))

    rng = random.Random(int(seed))
    ev_rows_t = [tuple(int(x) for x in r[:eff_max_cols]) for r in eval_rows if len(r) > 0]
    ev_set = set(ev_rows_t)
    ev_grams = _collect_ngram_set(ev_rows_t, ngram_n, ignore_ngrams=ignore_ngrams)

    row_weights: dict[tuple[int, ...], list[float]] | None = (
        {} if token_weights_map is not None else None
    )

    def _register_weights(bucket_name: str, raw_rows: Sequence[Sequence[int]]) -> None:
        if row_weights is None or token_weights_map is None:
            return
        by_name = token_weights_map.get(bucket_name)
        use_seq = (
            isinstance(by_name, Sequence)
            and not isinstance(by_name, (str, bytes))
            and len(by_name) == len(raw_rows)
        )
        for idx, raw in enumerate(raw_rows):
            trimmed = [int(x) for x in raw[:eff_max_cols]]
            if len(trimmed) < 2:
                continue
            t_key = tuple(trimmed)
            if use_seq and isinstance(by_name, Sequence):
                w_src = by_name[idx]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]
            elif t_key in token_weights_map:
                w_src = token_weights_map[t_key]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]
            elif tuple(int(x) for x in raw) in token_weights_map:
                w_src = token_weights_map[tuple(int(x) for x in raw)]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]

    def _prep_pool(bucket_name: str, raw_rows: Sequence[Sequence[int]]) -> list[list[int]]:
        _register_weights(bucket_name, raw_rows)
        trimmed = [list(int(x) for x in r[:eff_max_cols]) for r in raw_rows if len(r) >= 2]
        dedup = _dedup_row_lists(trimmed)
        if ev_set or ev_grams:
            dedup = _filter_disjoint_rows(
                dedup, ev_grams, ev_set, ngram_n, ignore_ngrams=ignore_ngrams
            )
        rng.shuffle(dedup)
        return dedup

    anchor_pool: list[list[int]] = []
    for b_name, bucket in anchor_buckets:
        anchor_pool.extend(_prep_pool(b_name, bucket))
    if token_weights_map is not None and "anchor" in token_weights_map:
        _register_weights("anchor", anchor_pool)
    anchor_pool = _dedup_row_lists(anchor_pool)
    rng.shuffle(anchor_pool)
    on_policy_pool = _prep_pool("on_policy", on_policy_rows)

    specialized_pool: list[list[int]] = []
    if specialized_rows:
        specialized_pool.extend(_prep_pool("specialized", specialized_rows))
    for s_name, s_bucket in specialized_buckets:
        specialized_pool.extend(_prep_pool(s_name, s_bucket))
    specialized_pool = _dedup_row_lists(specialized_pool)
    rng.shuffle(specialized_pool)

    r_anc = min(max(float(anchor_ratio), 0.0), 1.0)
    r_spc = min(max(float(specialized_ratio), 0.0), 1.0 - r_anc)
    r_onp = max(0.0, 1.0 - r_anc - r_spc)
    ratio_map = {"anchor": r_anc, "on_policy": r_onp, "specialized": r_spc}

    # Reserve val slice first so val is strictly disjoint from train even under 16-gram checks.
    val_q = _alloc_proportional(
        int(n_val),
        ratio_map,
        {
            "anchor": len(anchor_pool) // 2 if n_train > 0 else len(anchor_pool),
            "on_policy": len(on_policy_pool) // 2 if n_train > 0 else len(on_policy_pool),
            "specialized": len(specialized_pool) // 2 if n_train > 0 else len(specialized_pool),
        },
    )
    va_anchor = anchor_pool[: val_q["anchor"]]
    va_onp = on_policy_pool[: val_q["on_policy"]]
    va_spc = specialized_pool[: val_q["specialized"]]

    val_rows, val_weights, val_labels = _interleave_stratified_with_weights(
        [("anchor", va_anchor), ("on_policy", va_onp), ("specialized", va_spc)],
        row_weights=row_weights,
        seed=seed + 1,
    )
    val_set = {tuple(r) for r in val_rows}
    val_grams = _collect_ngram_set(val_rows, ngram_n, ignore_ngrams=ignore_ngrams)

    tr_anchor_cand = _filter_disjoint_rows(
        anchor_pool[val_q["anchor"] :], val_grams, val_set, ngram_n, ignore_ngrams=ignore_ngrams
    )
    tr_onp_cand = _filter_disjoint_rows(
        on_policy_pool[val_q["on_policy"] :],
        val_grams,
        val_set,
        ngram_n,
        ignore_ngrams=ignore_ngrams,
    )
    tr_spc_cand = _filter_disjoint_rows(
        specialized_pool[val_q["specialized"] :],
        val_grams,
        val_set,
        ngram_n,
        ignore_ngrams=ignore_ngrams,
    )

    tr_q = _alloc_proportional(
        int(n_train),
        ratio_map,
        {
            "anchor": len(tr_anchor_cand),
            "on_policy": len(tr_onp_cand),
            "specialized": len(tr_spc_cand),
        },
    )
    train_rows, train_weights, train_labels = _interleave_stratified_with_weights(
        [
            ("anchor", tr_anchor_cand[: tr_q["anchor"]]),
            ("on_policy", tr_onp_cand[: tr_q["on_policy"]]),
            ("specialized", tr_spc_cand[: tr_q["specialized"]]),
        ],
        row_weights=row_weights,
        seed=seed,
    )

    # Filter out any rare cross-pool exact overlap before final write.
    seen_tr_rows: set[tuple[int, ...]] = set()
    final_tr_rows: list[list[int]] = []
    final_tr_weights: list[list[float]] | None = [] if train_weights is not None else None
    final_tr_labels: list[str] = []
    for idx, (row, lbl) in enumerate(zip(train_rows, train_labels, strict=True)):
        t = tuple(row)
        if t in seen_tr_rows:
            continue
        seen_tr_rows.add(t)
        final_tr_rows.append(row)
        final_tr_labels.append(lbl)
        if final_tr_weights is not None and train_weights is not None:
            final_tr_weights.append(train_weights[idx])

    if length_distribution:
        final_tr_rows, final_tr_weights, final_tr_labels = _assign_multiscale_lengths_aligned(
            final_tr_rows, final_tr_weights, final_tr_labels, length_distribution
        )
        val_rows, val_weights, val_labels = _assign_multiscale_lengths_aligned(
            val_rows, val_weights, val_labels, length_distribution
        )

    audit = verify_cal_disjointness(
        final_tr_rows,
        val_rows,
        ev_rows_t,
        ngram_n=ngram_n,
        ignore_ngrams=ignore_ngrams,
        raise_on_overlap=True,
    )
    write_multiscale_cal(
        out_train_path,
        final_tr_rows,
        pad_token_id=pad_token_id,
        max_cols=eff_max_cols,
        token_weights=final_tr_weights,
        pool_labels=final_tr_labels,
    )
    write_multiscale_cal(
        out_val_path,
        val_rows,
        pad_token_id=pad_token_id,
        max_cols=eff_max_cols,
        token_weights=val_weights,
        pool_labels=val_labels,
    )
    return {
        "out_train": str(out_train_path),
        "out_val": str(out_val_path),
        "n_train": len(final_tr_rows),
        "n_val": len(val_rows),
        "full_mix": dict(Counter(final_tr_labels)),
        "prefix_128_mix": dict(Counter(final_tr_labels[:128])),
        "val_mix": dict(Counter(val_labels)),
        "train_length_counts": dict(Counter(len(r) for r in final_tr_rows)),
        "has_token_weights": final_tr_weights is not None,
        "disjoint_audit": audit,
    }


def build_from_solver_weights(
    out_train_path: Path | str,
    out_val_path: Path | str,
    *,
    pool_rows: Mapping[str, Sequence[Sequence[int]]],
    weights: dict[str, float],
    out_polish_train_path: Path | str | None = None,
    polish_weights: dict[str, float] | None = None,
    n_train: int = 256,
    n_val: int = 32,
    n_polish_train: int = 128,
    stage1_lengths: Sequence[tuple[int, float]] = DEFAULT_STAGE1_LENGTHS,
    stage5_lengths: Sequence[tuple[int, float]] = DEFAULT_STAGE5_LENGTHS,
    token_weights_by_pool: Mapping[str, Sequence[Sequence[float]]] | None = None,
    tmasks_by_pool: Mapping[str, Sequence[Sequence[float]]] | None = None,
    eval_rows: Sequence[Sequence[int]] = (),
    pad_token_id: int = 0,
    seed: int = 2026,
    ngram_n: int = 16,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
    eos_token_id: int | None = None,
    pack_documents: bool = False,
    length_block_size: int = 1,
    strict_pool_balance: bool = False,
) -> dict[str, Any]:
    """Build Stage-1 train/val (and optional Stage-5 polish) multiscale cal packs from solver weights."""
    import random
    from collections import Counter

    from .packing import (
        _assign_pool_length_slots,
        _validate_pool_balance,
        interleave_length_blocked,
        pack_pool_documents,
    )

    if not pool_rows:
        raise ValueError("pool_rows must be non-empty")
    if not stage1_lengths:
        raise ValueError("stage1_lengths must be non-empty")

    def _norm_w(raw_w: dict[str, float]) -> dict[str, float]:
        pos = {k: float(v) for k, v in raw_w.items() if k in pool_rows and float(v) > 0.0}
        total = sum(pos.values())
        if not pos or total <= 0.0:
            raise ValueError("weights must have positive sum over keys present in pool_rows")
        return {k: v / total for k, v in pos.items()}

    norm_w = _norm_w(weights)
    max_cols_s1 = max(int(ln) for ln, _ in stage1_lengths)
    min_cols_s1 = min(int(ln) for ln, _ in stage1_lengths)
    max_cols_all = max_cols_s1
    norm_pw: dict[str, float] | None = None
    max_cols_s5 = max_cols_s1
    min_cols_s5 = min_cols_s1
    if out_polish_train_path is not None:
        norm_pw = _norm_w(polish_weights if polish_weights is not None else weights)
        if not stage5_lengths:
            raise ValueError("stage5_lengths must be non-empty when out_polish_train_path is set")
        max_cols_s5 = max(int(ln) for ln, _ in stage5_lengths)
        min_cols_s5 = min(int(ln) for ln, _ in stage5_lengths)
        max_cols_all = max(max_cols_s1, max_cols_s5)

    use_pack = bool(pack_documents and eos_token_id is not None)
    eff_eos = int(eos_token_id) if eos_token_id is not None else int(pad_token_id)
    rng = random.Random(int(seed))
    ev_rows_t = [tuple(int(x) for x in r[:max_cols_all]) for r in eval_rows if len(r) > 0]
    ev_set = set(ev_rows_t)

    row_weights: dict[tuple[int, ...], list[float]] | None = (
        {} if token_weights_by_pool is not None else None
    )
    row_tmasks: dict[tuple[int, ...], list[float]] | None = (
        {} if tmasks_by_pool is not None else None
    )
    raw_counts: dict[str, int] = {}
    trimmed_by_pool: dict[str, list[list[int]]] = {}
    for name in sorted(pool_rows.keys()):
        raw_list = pool_rows[name]
        w_list = token_weights_by_pool.get(name) if token_weights_by_pool is not None else None
        m_list = tmasks_by_pool.get(name) if tmasks_by_pool is not None else None
        if w_list is not None and len(w_list) != len(raw_list):
            raise ValueError(
                f"token_weights_by_pool[{name!r}] length ({len(w_list)}) != pool rows ({len(raw_list)})"
            )
        if m_list is not None and len(m_list) != len(raw_list):
            raise ValueError(
                f"tmasks_by_pool[{name!r}] length ({len(m_list)}) != pool rows ({len(raw_list)})"
            )
        trimmed_rows: list[list[int]] = []
        for idx, raw in enumerate(raw_list):
            trimmed = [int(x) for x in raw[:max_cols_all]]
            if len(trimmed) < 2:
                continue
            t_key = tuple(trimmed)
            trimmed_rows.append(trimmed)
            if row_weights is not None and w_list is not None:
                row_weights[t_key] = [float(x) for x in w_list[idx][: len(trimmed)]]
            if row_tmasks is not None and m_list is not None:
                row_tmasks[t_key] = [float(x) for x in m_list[idx][: len(trimmed)]]
        raw_counts[name] = len(raw_list)
        trimmed_by_pool[name] = trimmed_rows

    eff_ignore_ngrams: set[tuple[int, ...]] = set(ignore_ngrams) if ignore_ngrams else set()
    auto_bp = detect_recurring_boilerplate_ngrams(
        [ev_rows_t, *trimmed_by_pool.values()],
        ngram_n=ngram_n,
        min_doc_freq=0.5,
        min_docs=4,
    )
    eff_ignore_ngrams.update(auto_bp)
    ev_grams = _collect_ngram_set(ev_rows_t, ngram_n, ignore_ngrams=eff_ignore_ngrams)

    clean_pools: dict[str, list[list[int]]] = {}
    retention_stats: dict[str, dict[str, int]] = {}
    for name in sorted(trimmed_by_pool.keys()):
        dedup = _dedup_row_lists(trimmed_by_pool[name])
        n_before_ev = len(dedup)
        if ev_set or ev_grams:
            dedup = _filter_disjoint_rows(
                dedup, ev_grams, ev_set, ngram_n, ignore_ngrams=eff_ignore_ngrams
            )
        retention_stats[name] = {
            "raw": raw_counts[name],
            "dedup": n_before_ev,
            "after_eval_decontam": len(dedup),
        }
        if strict_pool_balance and norm_w.get(name, 0.0) >= 0.05 and not dedup:
            raise ValueError(
                f"Pool {name!r} (target={norm_w[name]:.3f}) retained 0/{n_before_ev} rows after eval decontam"
            )
        rng.shuffle(dedup)
        clean_pools[name] = dedup

    def _pack_and_order(
        pool_docs: Mapping[str, Sequence[Sequence[int]]],
        quotas: dict[str, int],
        lengths_dist: Sequence[tuple[int, float]],
        *,
        block_size: int,
        ord_seed: int,
    ) -> tuple[list[list[int]], list[list[float]] | None, list[list[float]] | None, list[str]]:
        if not use_pack:
            named = [(k, pool_docs[k][: quotas[k]]) for k in sorted(quotas.keys()) if quotas[k] > 0]
            rows_o, w_o, labels_o = _interleave_stratified_with_weights(
                named, row_weights=row_weights, seed=ord_seed
            )
            m_o: list[list[float]] | None = None
            if row_tmasks is not None:
                m_o = [list(row_tmasks.get(tuple(r), [1.0] * len(r))[: len(r)]) for r in rows_o]
            rows_o, w_o, labels_o = _assign_multiscale_lengths_aligned(
                rows_o, w_o, labels_o, lengths_dist
            )
            if m_o is not None:
                m_o = [m_o[i][: len(rows_o[i])] for i in range(len(rows_o))]
            return rows_o, w_o, m_o, labels_o

        slot_map = _assign_pool_length_slots(quotas, lengths_dist)
        packed_named: list[tuple[str, list[list[int]]]] = []
        packed_w_map: dict[tuple[int, ...], list[float]] | None = (
            {} if row_weights is not None else None
        )
        packed_m_map: dict[tuple[int, ...], list[float]] | None = (
            {} if row_tmasks is not None else None
        )
        for p_idx, k in enumerate(sorted(slot_map.keys())):
            docs_k = [list(r) for r in pool_docs.get(k, ())]
            dw_k = (
                [list(row_weights.get(tuple(r), [1.0] * len(r))) for r in docs_k]
                if row_weights is not None
                else None
            )
            dm_k = (
                [list(row_tmasks.get(tuple(r), [1.0] * len(r))) for r in docs_k]
                if row_tmasks is not None
                else None
            )
            p_rows, p_ws, p_ms = pack_pool_documents(
                docs_k,
                target_lengths=slot_map[k],
                eos_token_id=eff_eos,
                doc_weights=dw_k,
                doc_tmasks=dm_k,
                sep_token_weight=0.0,
                seed=ord_seed + p_idx * 17,
            )
            if packed_w_map is not None and p_ws is not None:
                for pr, pw in zip(p_rows, p_ws, strict=True):
                    packed_w_map[tuple(pr)] = pw
            if packed_m_map is not None and p_ms is not None:
                for pr, pm in zip(p_rows, p_ms, strict=True):
                    packed_m_map[tuple(pr)] = pm
            packed_named.append((k, p_rows))
        if block_size > 1:
            return interleave_length_blocked(
                packed_named,
                block_size=block_size,
                row_weights=packed_w_map,
                row_tmasks=packed_m_map,
                seed=ord_seed,
            )
        rows_u, w_u, labels_u = _interleave_stratified_with_weights(
            packed_named, row_weights=packed_w_map, seed=ord_seed
        )
        m_u: list[list[float]] | None = None
        if packed_m_map is not None:
            m_u = [list(packed_m_map.get(tuple(r), [1.0] * len(r))[: len(r)]) for r in rows_u]
        return rows_u, w_u, m_u, labels_u

    # Reserve val whole docs first so Stage-1 train and Stage-5 polish stay strictly disjoint from val.
    if use_pack:
        val_doc_quotas: dict[str, int] = {}
        for k in sorted(norm_w.keys()):
            avail_k = len(clean_pools[k])
            if n_val <= 0 or avail_k == 0:
                val_doc_quotas[k] = 0
                continue
            target_k = max(1, int(round(int(n_val) * norm_w[k])))
            # Reserve whole documents proportionally while leaving most docs for train packing.
            cap_k = max(1, avail_k // 4) if n_train > 0 and avail_k >= 2 else avail_k
            val_doc_quotas[k] = min(cap_k, target_k)
        val_source = {k: clean_pools[k][: val_doc_quotas[k]] for k in sorted(norm_w.keys())}
        val_q = _alloc_proportional(
            int(n_val), norm_w, {k: len(val_source[k]) for k in sorted(norm_w.keys())}
        )
        val_q_eff = {k: val_q[k] for k in sorted(val_q.keys()) if val_source[k]}
        va_rows, va_weights, va_tmasks, va_labels = _pack_and_order(
            val_source,
            val_q_eff,
            stage1_lengths,
            block_size=1,
            ord_seed=seed + 1,
        )
        val_set = {tuple(r) for r in va_rows}
        val_grams = _collect_ngram_set(va_rows, ngram_n, ignore_ngrams=eff_ignore_ngrams)
        rem_pools = {
            k: _filter_disjoint_rows(
                clean_pools[k][val_doc_quotas.get(k, 0) :],
                val_grams,
                val_set,
                ngram_n,
                ignore_ngrams=eff_ignore_ngrams,
            )
            for k in sorted(clean_pools.keys())
        }
        tr_q = _alloc_proportional(
            int(n_train),
            norm_w,
            {k: int(n_train) if rem_pools.get(k) else 0 for k in sorted(norm_w.keys())},
        )
    else:
        val_avail = {
            k: (len(clean_pools[k]) // 2 if n_train > 0 else len(clean_pools[k]))
            for k in sorted(norm_w.keys())
        }
        val_q = _alloc_proportional(int(n_val), norm_w, val_avail)
        va_rows, va_weights, va_tmasks, va_labels = _pack_and_order(
            clean_pools,
            val_q,
            stage1_lengths,
            block_size=1,
            ord_seed=seed + 1,
        )
        val_set = {tuple(r) for r in va_rows}
        val_grams = _collect_ngram_set(va_rows, ngram_n, ignore_ngrams=eff_ignore_ngrams)
        rem_pools = {
            k: _filter_disjoint_rows(
                clean_pools[k][val_q.get(k, 0) :],
                val_grams,
                val_set,
                ngram_n,
                ignore_ngrams=eff_ignore_ngrams,
            )
            for k in sorted(clean_pools.keys())
        }
        tr_q = _alloc_proportional(
            int(n_train), norm_w, {k: len(rem_pools.get(k, ())) for k in sorted(norm_w.keys())}
        )

    tr_rows, tr_weights, tr_tmasks, tr_labels = _pack_and_order(
        rem_pools,
        tr_q,
        stage1_lengths,
        block_size=length_block_size,
        ord_seed=seed,
    )
    seen_tr: set[tuple[int, ...]] = set()
    uniq_tr_rows: list[list[int]] = []
    uniq_tr_weights: list[list[float]] | None = [] if tr_weights is not None else None
    uniq_tr_tmasks: list[list[float]] | None = [] if tr_tmasks is not None else None
    uniq_tr_labels: list[str] = []
    for idx, (row, lbl) in enumerate(zip(tr_rows, tr_labels, strict=True)):
        t = tuple(row)
        if t in seen_tr:
            continue
        seen_tr.add(t)
        uniq_tr_rows.append(row)
        uniq_tr_labels.append(lbl)
        if uniq_tr_weights is not None and tr_weights is not None:
            uniq_tr_weights.append(tr_weights[idx])
        if uniq_tr_tmasks is not None and tr_tmasks is not None:
            uniq_tr_tmasks.append(tr_tmasks[idx])

    train_pool_counts = dict(Counter(uniq_tr_labels))
    val_pool_counts = dict(Counter(va_labels))
    _validate_pool_balance(
        "stage1_train",
        train_pool_counts,
        norm_w,
        uniq_tr_rows,
        min_cols_s1,
        strict=strict_pool_balance,
    )
    audit_s1 = verify_cal_disjointness(
        uniq_tr_rows,
        va_rows,
        ev_rows_t,
        ngram_n=ngram_n,
        ignore_ngrams=eff_ignore_ngrams,
        raise_on_overlap=True,
    )
    write_multiscale_cal(
        out_train_path,
        uniq_tr_rows,
        pad_token_id=pad_token_id,
        max_cols=max_cols_s1,
        token_weights=uniq_tr_weights,
        tmask=uniq_tr_tmasks,
        pool_labels=uniq_tr_labels,
    )
    write_multiscale_cal(
        out_val_path,
        va_rows,
        pad_token_id=pad_token_id,
        max_cols=max_cols_s1,
        token_weights=va_weights,
        tmask=va_tmasks,
        pool_labels=va_labels,
    )

    result: dict[str, Any] = {
        "out_train": str(out_train_path),
        "out_val": str(out_val_path),
        "n_train": len(uniq_tr_rows),
        "n_val": len(va_rows),
        "total_train_tokens": sum(len(r) for r in uniq_tr_rows),
        "min_train_len": min((len(r) for r in uniq_tr_rows), default=0),
        "train_pool_counts": train_pool_counts,
        "val_pool_counts": val_pool_counts,
        "train_length_counts": dict(Counter(len(r) for r in uniq_tr_rows)),
        "val_length_counts": dict(Counter(len(r) for r in va_rows)),
        "weights_used": {k: round(v, 6) for k, v in norm_w.items()},
        "has_token_weights": uniq_tr_weights is not None,
        "has_tmask": uniq_tr_tmasks is not None,
        "auto_boilerplate_ngrams": len(auto_bp),
        "effective_ignore_ngrams": len(eff_ignore_ngrams),
        "pool_retention": retention_stats,
        "disjoint_audit": audit_s1,
    }

    if out_polish_train_path is not None and norm_pw is not None:
        pol_cands: dict[str, list[list[int]]] = {}
        for k in sorted(norm_pw.keys()):
            unused = rem_pools[k][tr_q.get(k, 0) :] if not use_pack else rem_pools[k]
            reused = rem_pools[k][: tr_q.get(k, 0)] if not use_pack else []
            pol_cands[k] = unused + reused
        pol_avail = {
            k: (int(n_polish_train) if pol_cands[k] else 0) if use_pack else len(pol_cands[k])
            for k in sorted(norm_pw.keys())
        }
        pol_q = _alloc_proportional(int(n_polish_train), norm_pw, pol_avail)
        pol_rows, pol_weights, pol_tmasks, pol_labels = _pack_and_order(
            pol_cands,
            pol_q,
            stage5_lengths,
            block_size=1,
            ord_seed=seed + 2,
        )
        seen_pol: set[tuple[int, ...]] = set()
        uniq_pol_rows: list[list[int]] = []
        uniq_pol_weights: list[list[float]] | None = [] if pol_weights is not None else None
        uniq_pol_tmasks: list[list[float]] | None = [] if pol_tmasks is not None else None
        uniq_pol_labels: list[str] = []
        for idx, (row, lbl) in enumerate(zip(pol_rows, pol_labels, strict=True)):
            t = tuple(row)
            if t in seen_pol:
                continue
            seen_pol.add(t)
            uniq_pol_rows.append(row)
            uniq_pol_labels.append(lbl)
            if uniq_pol_weights is not None and pol_weights is not None:
                uniq_pol_weights.append(pol_weights[idx])
            if uniq_pol_tmasks is not None and pol_tmasks is not None:
                uniq_pol_tmasks.append(pol_tmasks[idx])

        pol_pool_counts = dict(Counter(uniq_pol_labels))
        _validate_pool_balance(
            "stage5_polish_train",
            pol_pool_counts,
            norm_pw,
            uniq_pol_rows,
            min_cols_s5,
            strict=strict_pool_balance,
        )
        audit_s5 = verify_cal_disjointness(
            uniq_pol_rows,
            va_rows,
            ev_rows_t,
            ngram_n=ngram_n,
            ignore_ngrams=eff_ignore_ngrams,
            raise_on_overlap=True,
        )
        write_multiscale_cal(
            out_polish_train_path,
            uniq_pol_rows,
            pad_token_id=pad_token_id,
            max_cols=max_cols_s5,
            token_weights=uniq_pol_weights,
            tmask=uniq_pol_tmasks,
            pool_labels=uniq_pol_labels,
        )
        result.update(
            {
                "out_polish_train": str(out_polish_train_path),
                "n_polish_train": len(uniq_pol_rows),
                "polish_pool_counts": pol_pool_counts,
                "polish_length_counts": dict(Counter(len(r) for r in uniq_pol_rows)),
                "polish_weights_used": {k: round(v, 6) for k, v in norm_pw.items()},
                "polish_disjoint_audit": audit_s5,
            }
        )

    return result
