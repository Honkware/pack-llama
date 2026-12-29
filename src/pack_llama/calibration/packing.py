"""Template-boilerplate n-gram detection, assistant token weighting, EOS-separated BFD packing, and length-blocked interleaving."""

from __future__ import annotations

import math
import random
import uuid
from collections.abc import Iterator, Mapping, Sequence
from typing import Any


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(t) for t in ids]
    if callable(tokenizer):
        out = tokenizer(text)
        if isinstance(out, dict) and "input_ids" in out:
            return [int(t) for t in out["input_ids"]]
        return [int(t) for t in out]
    raise TypeError("tokenizer must provide encode() or be callable")


def _extract_ngrams(seq: Sequence[int], ngram_n: int) -> set[tuple[int, ...]]:
    if ngram_n <= 0 or len(seq) < ngram_n:
        return set()
    t = tuple(int(x) for x in seq)
    return {t[i : i + ngram_n] for i in range(len(t) - ngram_n + 1)}


def iter_clean_ngrams(
    seq: Sequence[int],
    ngram_n: int,
    ignore_ngrams: set[tuple[int, ...]] | None = None,
) -> Iterator[tuple[int, ...]]:
    """Yield n-grams containing zero tokens covered by any matched boilerplate n-gram."""
    t = seq if isinstance(seq, tuple) else tuple(int(x) for x in seq)
    n_len = len(t)
    if ngram_n <= 0 or n_len < ngram_n:
        return
    if not ignore_ngrams:
        for i in range(n_len - ngram_n + 1):
            yield t[i : i + ngram_n]
        return
    bp_until = [0] * n_len
    for i in range(n_len - ngram_n + 1):
        if t[i : i + ngram_n] in ignore_ngrams:
            end = i + ngram_n
            if end > bp_until[i]:
                bp_until[i] = end
    cur_bp_end = 0
    clean_run = 0
    for pos in range(n_len):
        if bp_until[pos] > cur_bp_end:
            cur_bp_end = bp_until[pos]
        if pos < cur_bp_end:
            clean_run = 0
        else:
            clean_run += 1
            if clean_run >= ngram_n:
                yield t[pos - ngram_n + 1 : pos + 1]


def detect_recurring_boilerplate_ngrams(
    row_groups: Sequence[Sequence[Sequence[int]]],
    *,
    ngram_n: int = 16,
    min_doc_freq: float = 0.5,
    min_docs: int = 4,
    max_sample_docs: int = 64,
    max_scan_tokens: int = 2048,
) -> set[tuple[int, ...]]:
    """Detect template/system-header n-grams recurring across >= min_doc_freq unique rows in any group."""
    if ngram_n <= 0 or min_docs <= 0 or max_sample_docs <= 0 or max_scan_tokens < ngram_n:
        return set()
    req_min = max(2, int(min_docs))
    found: set[tuple[int, ...]] = set()
    for group in row_groups:
        seen: dict[tuple[int, ...], None] = {}
        for row in group:
            if len(row) < ngram_n:
                continue
            t = row if isinstance(row, tuple) else tuple(int(x) for x in row)
            if t not in seen:
                seen[t] = None
                if len(seen) >= max_sample_docs:
                    break
        if len(seen) < req_min:
            continue
        sample = list(seen.keys())
        threshold = max(int(min_docs), int(math.ceil(float(min_doc_freq) * len(sample))))
        df: dict[tuple[int, ...], int] = {}
        for t in sample:
            head = t[:max_scan_tokens]
            uniq = {head[i : i + ngram_n] for i in range(len(head) - ngram_n + 1)}
            for g in uniq:
                df[g] = df.get(g, 0) + 1
        for g, cnt in df.items():
            if cnt >= threshold:
                found.add(g)
    return found


def detect_shared_prefix_len(
    rows: Sequence[Sequence[int]],
    *,
    min_rows: int = 4,
    max_prefix_len: int = 2048,
) -> int:
    """Return the longest common token prefix across the dominant (>=50%) row cluster, or 0."""
    if len(rows) < max(2, int(min_rows)) or max_prefix_len <= 0:
        return 0
    clusters: dict[tuple[int, ...], list[Sequence[int]]] = {}
    for r in rows:
        if len(r) < 4:
            continue
        key = (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        clusters.setdefault(key, []).append(r)
    if not clusters:
        return 0
    dominant = max(clusters.values(), key=len)
    if len(dominant) < max(int(min_rows), (len(rows) + 1) // 2):
        return 0
    limit = min(int(max_prefix_len), min(len(r) for r in dominant))
    first = dominant[0]
    prefix_len = 0
    for pos in range(limit):
        tok0 = int(first[pos])
        if all(int(r[pos]) == tok0 for r in dominant[1:]):
            prefix_len = pos + 1
        else:
            break
    return prefix_len


def build_template_boilerplate_ngrams(
    tokenizer: Any,
    *,
    ngram_n: int = 16,
    sentinel_pairs: int = 4,
    template_vars: Sequence[Mapping[str, Any]] | None = None,
) -> set[tuple[int, ...]]:
    """Return contiguous token n-grams shared across unrelated sentinel chats for a tokenizer's chat template."""
    if ngram_n <= 0 or sentinel_pairs <= 0:
        return set()
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return set()
    if hasattr(tokenizer, "chat_template") and getattr(tokenizer, "chat_template", None) is None:
        return set()

    var_sets: list[dict[str, Any]]
    if template_vars is not None:
        var_sets = [dict(v) for v in template_vars]
    else:
        var_sets = [{}, {"enable_thinking": False}, {"enable_thinking": True}]

    boilerplate: set[tuple[int, ...]] = set()
    for use_system in (False, True):
        for add_gen in (False, True):
            for tv in var_sets:
                pair_common: set[tuple[int, ...]] | None = None
                valid_pairs = 0
                for pair_idx in range(int(sentinel_pairs)):
                    nonce_a = f"sent_{uuid.uuid4().hex}_{pair_idx}a"
                    nonce_b = f"sent_{uuid.uuid4().hex}_{pair_idx}b"
                    nonce_c = f"sent_{uuid.uuid4().hex}_{pair_idx}c"
                    msgs: list[dict[str, str]] = []
                    if use_system:
                        msgs.append({"role": "system", "content": f"sys_{nonce_a}"})
                    msgs.append({"role": "user", "content": f"usr_{nonce_b}"})
                    if not add_gen:
                        msgs.append({"role": "assistant", "content": f"ast_{nonce_c}"})
                    try:
                        rendered = apply_fn(
                            msgs, tokenize=False, add_generation_prompt=add_gen, **tv
                        )
                    except (TypeError, ValueError, KeyError):
                        break
                    if not isinstance(rendered, str) or not rendered:
                        break
                    ids = _encode_ids(tokenizer, rendered)
                    grams = _extract_ngrams(ids, ngram_n)
                    pair_common = grams if pair_common is None else (pair_common & grams)
                    valid_pairs += 1
                if valid_pairs >= 2 and pair_common:
                    boilerplate.update(pair_common)
    return boilerplate


def build_assistant_token_weights(
    rows: Sequence[Sequence[int]],
    response_starts: Sequence[int | None] | None = None,
    post_think_starts: Sequence[int | None] | None = None,
    *,
    header_weight: float = 0.05,
    prompt_weight: float = 0.25,
    assistant_weight: float = 1.0,
    boundary_weight: float = 4.0,
    boundary_window: int = 32,
    header_len: int = 0,
    sep_positions: Sequence[Sequence[int]] | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """Build aligned ``(token_weights, tmask)`` emphasizing assistant tokens and response boundaries."""
    n = len(rows)
    if response_starts is not None and len(response_starts) != n:
        raise ValueError(f"response_starts length ({len(response_starts)}) must match rows ({n})")
    if post_think_starts is not None and len(post_think_starts) != n:
        raise ValueError(
            f"post_think_starts length ({len(post_think_starts)}) must match rows ({n})"
        )
    if sep_positions is not None and len(sep_positions) != n:
        raise ValueError(f"sep_positions length ({len(sep_positions)}) must match rows ({n})")

    h_w = float(header_weight)
    p_w = float(prompt_weight)
    a_w = float(assistant_weight)
    b_w = float(boundary_weight)
    b_win = max(0, int(boundary_window))
    h_len = max(0, int(header_len))

    all_weights: list[list[float]] = []
    all_tmasks: list[list[float]] = []
    for i, row in enumerate(rows):
        row_len = len(row)
        seps = set(int(pos) for pos in sep_positions[i]) if sep_positions is not None else set()
        if response_starts is None:
            weights = [0.0 if j in seps else 1.0 for j in range(row_len)]
            tmask = [0.0 if j in seps else 1.0 for j in range(row_len)]
        else:
            raw_start = response_starts[i]
            resp_start = max(0, min(row_len, int(raw_start))) if raw_start is not None else row_len
            eff_hdr = min(h_len, resp_start)
            weights = [a_w] * row_len
            tmask = [1.0] * row_len
            for j in range(eff_hdr):
                weights[j] = h_w
                tmask[j] = 0.0
            for j in range(eff_hdr, resp_start):
                weights[j] = p_w
                tmask[j] = 0.0
            if b_win > 0 and raw_start is not None:
                for j in range(resp_start, min(row_len, resp_start + b_win)):
                    if b_w > weights[j]:
                        weights[j] = b_w
            if b_win > 0 and post_think_starts is not None:
                raw_pt = post_think_starts[i]
                if raw_pt is not None and raw_pt >= 0:
                    pt_start = min(row_len, int(raw_pt))
                    for j in range(pt_start, min(row_len, pt_start + b_win)):
                        if b_w > weights[j]:
                            weights[j] = b_w
            for j in seps:
                if 0 <= j < row_len:
                    weights[j] = 0.0
                    tmask[j] = 0.0
        all_weights.append(weights)
        all_tmasks.append(tmask)
    return all_weights, all_tmasks


def pack_pool_documents(
    docs: Sequence[Sequence[int]],
    *,
    target_lengths: Sequence[int],
    eos_token_id: int,
    doc_weights: Sequence[Sequence[float]] | None = None,
    doc_tmasks: Sequence[Sequence[float]] | None = None,
    sep_token_weight: float = 0.0,
    seed: int = 2026,
) -> tuple[list[list[int]], list[list[float]] | None, list[list[float]] | None]:
    """Pack whole documents from one pool into exact ``target_lengths`` slots using EOS-separated BFD."""
    targets = [int(t) for t in target_lengths if int(t) > 0]
    if not targets:
        return (
            [],
            ([] if doc_weights is not None else None),
            ([] if doc_tmasks is not None else None),
        )
    if doc_weights is not None and len(doc_weights) != len(docs):
        raise ValueError(f"doc_weights length ({len(doc_weights)}) != docs ({len(docs)})")
    if doc_tmasks is not None and len(doc_tmasks) != len(docs):
        raise ValueError(f"doc_tmasks length ({len(doc_tmasks)}) != docs ({len(docs)})")

    rng = random.Random(int(seed))
    items: list[tuple[list[int], list[float] | None, list[float] | None]] = []
    for idx, doc in enumerate(docs):
        toks = [int(x) for x in doc]
        if not toks:
            continue
        w = [float(x) for x in doc_weights[idx][: len(toks)]] if doc_weights is not None else None
        m = [float(x) for x in doc_tmasks[idx][: len(toks)]] if doc_tmasks is not None else None
        if w is not None and len(w) != len(toks):
            raise ValueError(f"doc_weights[{idx}] length mismatch: {len(w)} != {len(toks)}")
        if m is not None and len(m) != len(toks):
            raise ValueError(f"doc_tmasks[{idx}] length mismatch: {len(m)} != {len(toks)}")
        items.append((toks, w, m))

    if not items:
        return (
            [],
            ([] if doc_weights is not None else None),
            ([] if doc_tmasks is not None else None),
        )

    rng.shuffle(items)
    eos_id = int(eos_token_id)
    sep_w = float(sep_token_weight)
    used = [False] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]), reverse=True)

    packed_rows: list[list[int]] = []
    packed_w: list[list[float]] | None = [] if doc_weights is not None else None
    packed_m: list[list[float]] | None = [] if doc_tmasks is not None else None
    unfilled: list[int] = []

    # Pass 1: assign native long documents cleanly to longest targets first.
    sorted_targets = sorted(targets, reverse=True)
    for t_len in sorted_targets:
        picked_idx = -1
        for i in order:
            if not used[i] and len(items[i][0]) >= t_len:
                picked_idx = i
                break
        if picked_idx >= 0:
            used[picked_idx] = True
            toks, w, m = items[picked_idx]
            packed_rows.append(toks[:t_len])
            if packed_w is not None:
                packed_w.append(w[:t_len] if w is not None else [1.0] * t_len)
            if packed_m is not None:
                packed_m.append(m[:t_len] if m is not None else [1.0] * t_len)
        else:
            unfilled.append(t_len)

    # Pass 2: Best-Fit Decreasing EOS-separated packing on remaining documents.
    unused = [i for i in order if not used[i]]
    for t_len in unfilled:
        if not unused:
            break
        cur_ids: list[int] = []
        cur_w: list[float] = []
        cur_m: list[float] = []
        used_in_bin: set[int] = set()
        while len(cur_ids) < t_len:
            need = t_len - len(cur_ids)
            prefix_sep = 1 if cur_ids else 0
            avail_need = need - prefix_sep
            if avail_need <= 0:
                cur_ids.append(eos_id)
                cur_w.append(sep_w)
                cur_m.append(0.0)
                continue
            fit_candidates = [
                i for i in unused if i not in used_in_bin and len(items[i][0]) <= avail_need
            ]
            if fit_candidates:
                pick = max(fit_candidates, key=lambda i: len(items[i][0]))
                used_in_bin.add(pick)
                take = len(items[pick][0])
            else:
                # No remaining doc fits whole; take the longest unused doc (slice tail to hit exact t_len).
                rem_all = [i for i in unused if i not in used_in_bin]
                if not rem_all:
                    # Only recycle within pool if raw supply fell strictly short of target_lengths.
                    pick = max(range(len(items)), key=lambda i: len(items[i][0]))
                else:
                    pick = max(rem_all, key=lambda i: len(items[i][0]))
                    used_in_bin.add(pick)
                take = min(len(items[pick][0]), avail_need)
            toks, w, m = items[pick]
            if prefix_sep:
                cur_ids.append(eos_id)
                cur_w.append(sep_w)
                cur_m.append(0.0)
            cur_ids.extend(toks[:take])
            if packed_w is not None:
                cur_w.extend(w[:take] if w is not None else [1.0] * take)
            if packed_m is not None:
                cur_m.extend(m[:take] if m is not None else [1.0] * take)
        unused = [i for i in unused if i not in used_in_bin]
        packed_rows.append(cur_ids[:t_len])
        if packed_w is not None:
            packed_w.append(cur_w[:t_len])
        if packed_m is not None:
            packed_m.append(cur_m[:t_len])

    return packed_rows, packed_w, packed_m


def interleave_length_blocked(
    named_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    *,
    block_size: int = 8,
    row_weights: Mapping[tuple[int, ...], Sequence[float]] | None = None,
    row_tmasks: Mapping[tuple[int, ...], Sequence[float]] | None = None,
    seed: int = 2026,
) -> tuple[list[list[int]], list[list[float]] | None, list[list[float]] | None, list[str]]:
    """Group rows by exact length and emit stratified blocks of ``block_size`` for batched calibration."""
    rng = random.Random(int(seed))
    bs = max(1, int(block_size))
    by_len: dict[int, dict[str, list[list[int]]]] = {}
    for name, bucket in named_buckets:
        for raw in bucket:
            if not raw:
                continue
            r = [int(x) for x in raw]
            by_len.setdefault(len(r), {}).setdefault(str(name), []).append(r)

    if not by_len:
        return (
            [],
            ([] if row_weights is not None else None),
            ([] if row_tmasks is not None else None),
            [],
        )

    out_rows: list[list[int]] = []
    out_labels: list[str] = []
    for length in sorted(by_len.keys(), reverse=True):
        pool_map = by_len[length]
        items: list[tuple[str, list[list[int]]]] = []
        for name in sorted(pool_map.keys()):
            rows = pool_map[name]
            rng.shuffle(rows)
            items.append((name, rows))
        totals = [len(rows) for _, rows in items]
        grand_total = sum(totals)
        cursors = [0] * len(items)
        credits = [0.0] * len(items)
        len_rows: list[list[int]] = []
        len_labels: list[str] = []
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
            len_rows.append(rows[cursors[best_i]])
            len_labels.append(name)
            cursors[best_i] += 1
        # Keep blocks of bs contiguous (stratified order inside each exact-length bucket).
        for start in range(0, len(len_rows), bs):
            out_rows.extend(len_rows[start : start + bs])
            out_labels.extend(len_labels[start : start + bs])

    out_w: list[list[float]] | None = None
    if row_weights is not None:
        out_w = []
        for r in out_rows:
            w = row_weights.get(tuple(r))
            if w is not None and len(w) >= len(r):
                out_w.append([float(x) for x in w[: len(r)]])
            else:
                out_w.append([1.0] * len(r))
    out_m: list[list[float]] | None = None
    if row_tmasks is not None:
        out_m = []
        for r in out_rows:
            m = row_tmasks.get(tuple(r))
            if m is not None and len(m) >= len(r):
                out_m.append([float(x) for x in m[: len(r)]])
            else:
                out_m.append([1.0] * len(r))
    return out_rows, out_w, out_m, out_labels


def _length_slot_quotas(total: int, length_distribution: Sequence[tuple[int, float]]) -> list[int]:
    """Expand normalized ``(length, frac)`` distribution into ``total`` exact target lengths."""
    if total <= 0:
        return []
    total_w = sum(max(float(w), 0.0) for _, w in length_distribution)
    if total_w <= 0.0:
        raise ValueError("length_distribution weights must sum to > 0")
    norm_dist = [(int(ln), max(float(w), 0.0) / total_w) for ln, w in length_distribution]
    slots: list[int] = []
    for idx, (ln, frac) in enumerate(norm_dist):
        q = (
            max(0, total - len(slots))
            if idx == len(norm_dist) - 1
            else min(max(0, total - len(slots)), int(round(total * frac)))
        )
        slots.extend([ln] * q)
    return slots


def _assign_pool_length_slots(
    pool_quotas: dict[str, int],
    length_distribution: Sequence[tuple[int, float]],
) -> dict[str, list[int]]:
    """Assign exact length slots across pools preserving overall length histogram."""
    total = sum(pool_quotas.values())
    all_slots = sorted(_length_slot_quotas(total, length_distribution), reverse=True)
    active = [k for k in sorted(pool_quotas.keys()) if pool_quotas[k] > 0]
    assigned: dict[str, list[int]] = {k: [] for k in active}
    for ln in all_slots:
        pick = max(
            (k for k in active if len(assigned[k]) < pool_quotas[k]),
            key=lambda k: (pool_quotas[k] - len(assigned[k])) / max(1, pool_quotas[k]),
        )
        assigned[pick].append(ln)
    return assigned


def _validate_pool_balance(
    tag: str,
    pool_counts: dict[str, int],
    norm_weights: dict[str, float],
    rows: Sequence[Sequence[int]],
    min_required_len: int,
    *,
    strict: bool,
) -> None:
    if not strict:
        return
    total = sum(pool_counts.values())
    if total <= 0:
        raise ValueError(f"{tag}: calibration pack is empty after filtering")
    for name, w in sorted(norm_weights.items()):
        got_n = int(pool_counts.get(name, 0))
        if w >= 0.05 and got_n == 0:
            raise ValueError(
                f"{tag}: pool {name!r} had target weight {w:.3f} but retained 0 rows after filtering"
            )
        drift = abs((got_n / float(total)) - w)
        if drift > 0.12:
            raise ValueError(
                f"{tag}: pool {name!r} weight drifted by {drift:.3f} "
                f"(target={w:.3f}, actual={got_n / float(total):.3f})"
            )
    short_rows = sum(1 for r in rows if len(r) < min_required_len)
    if short_rows > 0:
        raise ValueError(
            f"{tag}: {short_rows} packed row(s) shorter than minimum target length {min_required_len}"
        )


__all__ = [
    "_assign_pool_length_slots",
    "_length_slot_quotas",
    "_validate_pool_balance",
    "build_assistant_token_weights",
    "build_template_boilerplate_ngrams",
    "detect_recurring_boilerplate_ngrams",
    "detect_shared_prefix_len",
    "interleave_length_blocked",
    "iter_clean_ngrams",
    "pack_pool_documents",
]
