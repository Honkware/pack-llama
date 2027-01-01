"""Chunked skewed-FKL loss streaming, fused OnQ, 16-gram loop detection, and token weighting."""

from __future__ import annotations

import math
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

triton_skewed_fkl_chunk_pass2: Any
try:
    from .triton_kernels import triton_skewed_fkl_chunk_pass2 as _triton_pass2

    triton_skewed_fkl_chunk_pass2 = _triton_pass2
except Exception:  # ignore: optional triton kernel unavailable on CPU
    triton_skewed_fkl_chunk_pass2 = None


def _sanitize_weight_row(row: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    t = row.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if max_len is not None and max_len >= 0:
        t = t[: int(max_len)]
    t = torch.nan_to_num(t, nan=1.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    return t.contiguous()


def load_cal_token_weights(
    cal_path: Path | str | None,
    num_rows: int,
    max_cols: int | None = None,
    *,
    prompt_token_weight: float = 0.15,
) -> list[torch.Tensor] | None:
    """Load optional per-token float32 weights (combining ``tmask``/``assistant_mask`` if present)."""
    if cal_path is None or int(num_rows) <= 0:
        return None
    path = Path(cal_path)
    if not path.is_file():
        return None

    limit_rows = int(num_rows)
    col_cap = int(max_cols) if max_cols is not None else None
    raw_w: Any = None
    raw_m: Any = None
    raw_lengths: Any = None
    p_w = max(0.0, float(prompt_token_weight))

    try:
        suffix = path.suffix.lower()
        if suffix == ".safetensors":
            from safetensors import SafetensorError, safe_open

            try:
                with safe_open(str(path), framework="pt", device="cpu") as sf:
                    keys = set(sf.keys())
                    if "token_weights" in keys:
                        raw_w = sf.get_tensor("token_weights")
                    if "tmask" in keys:
                        raw_m = sf.get_tensor("tmask")
                    elif "assistant_mask" in keys:
                        raw_m = sf.get_tensor("assistant_mask")
                    if raw_w is None and raw_m is None:
                        return None
                    if "lengths" in keys:
                        raw_lengths = sf.get_tensor("lengths")
            except (OSError, RuntimeError, ValueError, SafetensorError):
                return None
        elif suffix in {".pt", ".pth"}:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                return None
            raw_w = payload.get("token_weights")
            raw_m = payload.get("tmask", payload.get("assistant_mask"))
            if raw_w is None and raw_m is None:
                return None
            raw_lengths = payload.get("lengths")
        else:
            return None
    except (OSError, RuntimeError, ValueError, EOFError):
        return None

    lengths_list: list[int] | None = None
    if isinstance(raw_lengths, torch.Tensor):
        lengths_list = [int(v) for v in raw_lengths.detach().cpu().reshape(-1).tolist()]
    elif isinstance(raw_lengths, Sequence) and not isinstance(raw_lengths, (str, bytes)):
        lengths_list = [int(v) for v in raw_lengths]

    def _extract_rows(src: Any) -> list[torch.Tensor] | None:
        if src is None:
            return None
        out: list[torch.Tensor] = []
        if isinstance(src, torch.Tensor):
            if src.ndim == 1:
                for i in range(min(limit_rows, 1)):
                    r_cap = col_cap
                    if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                        r_cap = (
                            min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
                        )
                    out.append(_sanitize_weight_row(src, r_cap))
            elif src.ndim >= 2:
                for i in range(min(limit_rows, int(src.shape[0]))):
                    r_cap = col_cap
                    if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                        r_cap = (
                            min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
                        )
                    out.append(_sanitize_weight_row(src[i], r_cap))
            else:
                return None
        elif isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for i in range(min(limit_rows, len(src))):
                item = src[i]
                t_item = item if isinstance(item, torch.Tensor) else torch.tensor(item)
                r_cap = col_cap
                if lengths_list is not None and i < len(lengths_list) and lengths_list[i] >= 0:
                    r_cap = min(r_cap, lengths_list[i]) if r_cap is not None else lengths_list[i]
                out.append(_sanitize_weight_row(t_item, r_cap))
        else:
            return None
        return out if out else None

    w_rows = _extract_rows(raw_w)
    m_rows = _extract_rows(raw_m)
    if w_rows is not None and m_rows is None:
        return w_rows
    if m_rows is not None and w_rows is None:
        return [
            torch.where(mr > 0.5, torch.ones_like(mr), torch.full_like(mr, p_w)) for mr in m_rows
        ]
    assert w_rows is not None and m_rows is not None
    combined: list[torch.Tensor] = []
    for wr, mr in zip(w_rows, m_rows, strict=False):
        n_c = min(wr.numel(), mr.numel())
        scale = torch.where(
            mr[:n_c] > 0.5, torch.ones_like(mr[:n_c]), torch.full_like(mr[:n_c], p_w)
        )
        combined.append((wr[:n_c] * scale).contiguous())
    return combined if combined else None


def load_cal_aligned_rows(
    cal_path: Path | str,
    *,
    max_len: int = 2048,
    max_rows: int | None = None,
    dedup: bool = True,
    prompt_token_weight: float = 0.15,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor] | None,
    list[torch.Tensor] | None,
    list[str] | None,
]:
    """Load ``(input_ids, token_weights, tmask, pool_labels)`` in lockstep through filtering and dedup."""
    import json

    from safetensors import safe_open

    path = Path(cal_path)
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        ids = sf.get_tensor("input_ids") if "input_ids" in keys else sf.get_tensor(next(iter(keys)))
        lengths = sf.get_tensor("lengths") if "lengths" in keys else None
        raw_w = sf.get_tensor("token_weights") if "token_weights" in keys else None
        raw_m = (
            sf.get_tensor("tmask")
            if "tmask" in keys
            else (sf.get_tensor("assistant_mask") if "assistant_mask" in keys else None)
        )
        raw_pids = sf.get_tensor("pool_ids") if "pool_ids" in keys else None
        meta = sf.metadata() or {}

    pool_names: list[str] | None = None
    if raw_pids is not None and "pool_names" in meta:
        try:
            parsed_names = json.loads(meta["pool_names"])
            if isinstance(parsed_names, list):
                pool_names = [str(x) for x in parsed_names]
        except ValueError:
            pool_names = None

    p_w = max(0.0, float(prompt_token_weight))
    n_total = int(ids.shape[0])
    seen: set[bytes] = set()
    rows: list[torch.Tensor] = []
    weights_out: list[torch.Tensor] | None = (
        [] if (raw_w is not None or raw_m is not None) else None
    )
    tmasks_out: list[torch.Tensor] | None = [] if raw_m is not None else None
    labels_out: list[str] | None = [] if (raw_pids is not None and pool_names is not None) else None

    for i in range(n_total):
        if max_rows is not None and len(rows) >= int(max_rows):
            break
        r_len = min(int(max_len), int(ids.shape[1]))
        if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
            r_len = min(r_len, int(lengths[i].item()))
        if r_len < 2:
            continue
        r_t = ids[i, :r_len].contiguous()
        if dedup:
            key_b = r_t.to(torch.int64).numpy().tobytes()
            if key_b in seen:
                continue
            seen.add(key_b)
        rows.append(r_t.unsqueeze(0))
        if weights_out is not None:
            w_r = (
                _sanitize_weight_row(raw_w[i], r_len)
                if raw_w is not None
                else torch.ones((r_len,), dtype=torch.float32)
            )
            if raw_m is not None:
                m_r = _sanitize_weight_row(raw_m[i], r_len)
                scale = torch.where(m_r > 0.5, torch.ones_like(m_r), torch.full_like(m_r, p_w))
                w_r = (w_r * scale).contiguous()
            weights_out.append(w_r)
        if tmasks_out is not None and raw_m is not None:
            tmasks_out.append(_sanitize_weight_row(raw_m[i], r_len))
        if labels_out is not None and raw_pids is not None and pool_names is not None:
            pid = int(raw_pids[i].item())
            labels_out.append(pool_names[pid] if 0 <= pid < len(pool_names) else f"pool_{pid}")
    return rows, weights_out, tmasks_out, labels_out


def resolve_auto_polish_row_weights(
    pool_kl_gaps: dict[str, float],
    row_pool_labels: Sequence[str],
    *,
    prior_weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute per-row Stage-5 weights via Tier-0 ``calibrate.solve_polish_cal_mix``.

    Returns ``(row_weights, pool_mix_weights)`` where ``row_weights`` is a float32 1D tensor
    of length ``len(row_pool_labels)`` normalized to mean 1.0 so loss magnitude is preserved.
    """
    from ..calibration import solve_polish_cal_mix

    labels = [str(lbl) for lbl in row_pool_labels]
    if not labels:
        return torch.empty((0,), dtype=torch.float32), {}

    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    n_rows = float(len(labels))

    if prior_weights is None:
        eff_prior = {k: float(c) / n_rows for k, c in sorted(counts.items())}
    else:
        eff_prior = dict(prior_weights)

    mix_weights = solve_polish_cal_mix(pool_kl_gaps, eff_prior)
    raw = [max(0.0, float(mix_weights.get(lbl, 0.0))) / float(counts[lbl]) for lbl in labels]
    weights = torch.tensor(raw, dtype=torch.float32)
    mean_w = float(weights.mean().item())
    if not math.isfinite(mean_w) or mean_w <= 1e-12:
        weights = torch.ones((len(labels),), dtype=torch.float32)
    else:
        weights = weights / mean_w
    return weights, mix_weights


def resolve_onq_fraction(
    target_bpw: float,
    polish_onpolicy_frac: float | None = None,
    *,
    disable_onq: bool = False,
) -> float:
    """Resolve OnQ student-rollout fraction: 0.30 at <=3.0 bpw, 0.0 above unless set."""
    if disable_onq:
        return 0.0
    if polish_onpolicy_frac is not None:
        val = float(polish_onpolicy_frac)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"polish_onpolicy_frac must be finite and within [0.0, 1.0], got {polish_onpolicy_frac}"
            )
        return val
    return 0.30 if float(target_bpw) <= 3.0 else 0.0


def compute_onq_dynamic_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    skew_alpha: float = 0.1,
) -> torch.Tensor:
    """Compute finite, non-negative skewed forward KL on dynamic student-rollout logits.

    Teacher logits are detached; gradients flow cleanly through ``student_logits``.
    """
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(
            f"teacher_logits shape {tuple(teacher_logits.shape)} != "
            f"student_logits shape {tuple(student_logits.shape)}"
        )
    alpha = max(0.0, min(1.0, float(skew_alpha)))
    t_f = teacher_logits.detach().to(torch.float32)
    s_f = student_logits.to(torch.float32)
    log_p = F.log_softmax(t_f, dim=-1)
    log_q = F.log_softmax(s_f, dim=-1)
    p = log_p.exp()
    if alpha > 0.0:
        q = log_q.exp()
        mix = (alpha * p + (1.0 - alpha) * q).clamp(min=1e-12)
        kl_tok = (p * (log_p - torch.log(mix))).sum(dim=-1)
    else:
        kl_tok = (p * (log_p - log_q)).sum(dim=-1)
    return kl_tok.clamp(min=0.0).mean()


def build_onq_weights(
    n_tok: int,
    onq_frac: float,
    device: torch.device,
    *,
    per_row_len: int | None = None,
    row_weights: Sequence[float] | None = None,
    token_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build normalized per-token OnQ weights (onq_frac / |S|) * m_i matching onq_loss_from_hidden.

    When ``per_row_len`` is provided (equal-length bucketed batch), selects the exact same
    strided suffix subset per row and applies optional ``row_weights`` normalized by their sum.
    When ``token_weights`` is provided, masks out positions where ``token_weights <= 0``.
    """
    n_total = max(0, int(n_tok))
    frac = float(onq_frac)
    weights = torch.zeros((n_total,), dtype=torch.float32, device=device)
    if n_total <= 0 or frac <= 0.0:
        return weights

    if per_row_len is not None and int(per_row_len) > 0 and n_total % int(per_row_len) == 0:
        row_t = int(per_row_len)
        n_rows = n_total // row_t
        n_sel = max(1, min(row_t, int(round(row_t * frac))))
        if n_sel < row_t:
            step = max(1, row_t // n_sel)
            sel_local = torch.arange(row_t - 1, -1, -step, device=device)[:n_sel].flip(0)
        else:
            sel_local = torch.arange(row_t, device=device)
        if row_weights is not None and len(row_weights) == n_rows:
            rw_vals = [float(v) for v in row_weights]
            rw_sum = sum(rw_vals)
            if rw_sum <= 1e-12:
                return weights
            for r_i, rw in enumerate(rw_vals):
                weights[r_i * row_t + sel_local] = (frac * (rw / rw_sum)) / float(sel_local.numel())
        else:
            inv_denom = frac / float(max(1, n_rows) * sel_local.numel())
            for r_i in range(n_rows):
                weights[r_i * row_t + sel_local] = inv_denom
    else:
        n_sel = max(1, min(n_total, int(round(n_total * frac))))
        if n_sel < n_total:
            step = max(1, n_total // n_sel)
            sel_idx = torch.arange(n_total - 1, -1, -step, device=device)[:n_sel].flip(0)
        else:
            sel_idx = torch.arange(n_total, device=device)
        weights[sel_idx] = frac / float(sel_idx.numel())

    if token_weights is not None and token_weights.numel() >= n_total:
        mask = token_weights.reshape(-1)[:n_total].to(device=device) > 0.0
        if bool(mask.any()):
            weights = torch.where(mask, weights, torch.zeros_like(weights))
    return weights


def onq_loss_from_hidden(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    onq_frac: float,
    skew_alpha: float = 0.1,
    chunk_size: int = 2048,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    max_dense_elements: int = 4_000_000,
) -> torch.Tensor:
    """Compute OnQ dynamic KL on a suffix/strided token slice using pre-head hidden states."""
    d_model = int(h_student.shape[-1])
    hs_flat = h_student.reshape(-1, d_model)
    ht_flat = h_teacher.detach().reshape(-1, d_model)
    n_tok = int(hs_flat.shape[0])
    if n_tok <= 0 or float(onq_frac) <= 0.0:
        return h_student.new_zeros(())
    n_sel = max(1, min(n_tok, int(round(n_tok * float(onq_frac)))))
    if n_sel < n_tok:
        step = max(1, n_tok // n_sel)
        sel_idx = torch.arange(n_tok - 1, -1, -step, device=hs_flat.device)[:n_sel].flip(0)
        hs_sel = hs_flat.index_select(0, sel_idx)
        ht_sel = ht_flat.index_select(0, sel_idx)
    else:
        hs_sel = hs_flat
        ht_sel = ht_flat

    w = lm_head_weight.detach().to(device=hs_sel.device)
    transposed = w.shape[1] != d_model
    vocab = int(w.shape[1] if transposed else w.shape[0])
    if n_sel * vocab <= int(max_dense_elements):
        wf = w.to(torch.float32)
        if transposed:
            s_logits = (hs_sel.to(torch.float32) @ wf) * float(output_multiplier)
            t_logits = (ht_sel.to(torch.float32) @ wf) * float(output_multiplier)
        else:
            s_logits = (hs_sel.to(torch.float32) @ wf.T) * float(output_multiplier)
            t_logits = (ht_sel.to(torch.float32) @ wf.T) * float(output_multiplier)
        sc = float(final_logit_softcapping)
        if sc > 0.0:
            s_logits = sc * torch.tanh(s_logits / sc)
            t_logits = sc * torch.tanh(t_logits / sc)
        return compute_onq_dynamic_kl(t_logits, s_logits, skew_alpha=skew_alpha)

    ones = torch.ones((n_sel,), dtype=torch.float32, device=hs_sel.device)
    return weighted_chunked_skewed_fkl(
        hs_sel,
        ht_sel,
        w,
        ones,
        alpha=skew_alpha,
        chunk_size=chunk_size,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
    )


def has_16gram_loop(
    token_ids: Sequence[int] | torch.Tensor,
    *,
    window: int = 16,
    max_repeats: int = 4,
) -> bool:
    """Pure-Python/torch n-gram repetition loop detector (default: 16-gram, >=4 repeats)."""
    if isinstance(token_ids, torch.Tensor):
        seq = token_ids.detach().reshape(-1).cpu().tolist()
    else:
        seq = list(token_ids)
    n = len(seq)
    win = int(window)
    lim = int(max_repeats)
    if win <= 0 or lim <= 1 or n < win * lim:
        return False
    counts: dict[tuple[Any, ...], int] = {}
    for i in range(n - win + 1):
        span = tuple(seq[i : i + win])
        c = counts.get(span, 0) + 1
        if c >= lim:
            return True
        counts[span] = c
    return False


def compute_loop_rate_16gram(
    sequences: Sequence[Sequence[int] | torch.Tensor],
    *,
    window: int = 16,
    max_repeats: int = 4,
) -> float:
    """Return fraction of sequences triggering 16-gram repetition loop detection."""
    if not sequences:
        return 0.0
    hits = sum(
        1 for seq in sequences if has_16gram_loop(seq, window=window, max_repeats=max_repeats)
    )
    return float(hits) / float(len(sequences))


@torch.no_grad()
def greedy_loop_rate_from_hidden(
    hiddens: Sequence[torch.Tensor],
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    window: int = 16,
    max_repeats: int = 4,
) -> float:
    """Compute 16-gram repetition loop rate from pre-head hidden states using chunked argmax."""
    if not hiddens:
        return 0.0
    w = lm_head_weight.detach()
    csize = max(1, int(chunk_size))
    seqs: list[torch.Tensor] = []
    for h in hiddens:
        hf = h.detach().to(device=w.device, dtype=torch.float32)
        if hf.ndim == 2:
            hf = hf.unsqueeze(0)
        d_model = hf.shape[-1]
        transposed = w.shape[1] != d_model
        vocab = w.shape[1] if transposed else w.shape[0]
        for b in range(hf.shape[0]):
            hb = hf[b]
            best_val = torch.full(
                (hb.shape[0],), float("-inf"), dtype=torch.float32, device=w.device
            )
            best_idx = torch.zeros((hb.shape[0],), dtype=torch.long, device=w.device)
            for c0 in range(0, vocab, csize):
                c1 = min(vocab, c0 + csize)
                wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
                val_c, idx_c = (hb @ wc.T).max(dim=-1)
                mask = val_c > best_val
                best_val = torch.where(mask, val_c, best_val)
                best_idx = torch.where(mask, idx_c + c0, best_idx)
            seqs.append(best_idx.cpu())
    return compute_loop_rate_16gram(seqs, window=window, max_repeats=max_repeats)


def check_onq_rollback_gate(
    *,
    val_kld_before: float,
    val_kld_after: float,
    loop_rate_before: float,
    loop_rate_after: float,
) -> tuple[bool, str]:
    """Reject OnQ update on any non-finite metric, val KLD regression, or loop-rate increase."""
    for name, val in (
        ("val_kld_before", val_kld_before),
        ("val_kld_after", val_kld_after),
        ("loop_rate_before", loop_rate_before),
        ("loop_rate_after", loop_rate_after),
    ):
        if not math.isfinite(float(val)):
            return False, f"rejected: non-finite {name}={val}"
    kb = float(val_kld_before)
    ka = float(val_kld_after)
    lb = float(loop_rate_before)
    la = float(loop_rate_after)
    if ka > kb:
        return False, f"rejected: onq val KLD regressed ({kb:.6g} -> {ka:.6g})"
    if la > lb:
        return False, f"rejected: onq 16-gram loop rate increased ({lb:.6g} -> {la:.6g})"
    return (
        True,
        f"accepted: onq val_kld {kb:.6g}->{ka:.6g}, loop_rate {lb:.6g}->{la:.6g}",
    )


def cap_batches_for_oom(
    batches: Sequence[torch.Tensor],
    *,
    max_seq_len: int = 4096,
    ratios: tuple[float, float, float] = (0.50, 0.40, 0.10),
    token_weights: list[torch.Tensor] | None = None,
    teacher_hiddens: list[torch.Tensor] | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, list[torch.Tensor] | None, int]:
    """Cap rows longer than ``max_seq_len`` (4096) on OOM using 50/40/10 target lengths."""
    cap = max(1, int(max_seq_len))
    long_indices = [i for i, b in enumerate(batches) if int(b.shape[-1]) > cap]
    if not long_indices:
        return list(batches), token_weights, teacher_hiddens, 0

    emit = log_fn if log_fn is not None else (lambda msg: print(msg, file=sys.stderr, flush=True))
    n_total = len(batches)
    r0, r1, _r2 = ratios
    n_2k = int(round(n_total * float(r0)))
    n_4k = int(round(n_total * float(r0 + r1)))
    short_cap = min(cap, 2048)

    out_batches = list(batches)
    out_weights = list(token_weights) if token_weights is not None else None
    out_teacher = list(teacher_hiddens) if teacher_hiddens is not None else None

    for rank, idx in enumerate(long_indices):
        row_cap = short_cap if rank < n_2k else (cap if rank < n_4k else cap)
        b = out_batches[idx]
        if int(b.shape[-1]) > row_cap:
            out_batches[idx] = b[..., :row_cap].contiguous()
            if out_weights is not None and idx < len(out_weights):
                out_weights[idx] = out_weights[idx][:row_cap].contiguous()
            if out_teacher is not None and idx < len(out_teacher):
                out_teacher[idx] = out_teacher[idx][:, :row_cap].contiguous()

    emit(
        f"[pack-llama] stage5 OOM row cap: capped {len(long_indices)}/{n_total} rows > {cap} "
        f"(50/40/10 schedule, max_seq_len={cap})"
    )
    return out_batches, out_weights, out_teacher, len(long_indices)


def oom_ladder_receipt(
    ladder: Sequence[str],
    *,
    ckpt_stride: int,
    mbs: int,
    lm_head_w: torch.Tensor | None,
    batches: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """JSON-serializable Stage-5 batching state after the OOM ladder steps in ``ladder``."""
    row_lens = Counter(int(b.shape[-1]) for b in batches)
    return {
        "oom_ladder": list(ladder),
        "final_mbs": int(mbs),
        "final_ckpt_stride": int(ckpt_stride),
        "final_max_row_len": max(row_lens, default=0),
        "final_row_len_hist": {str(n): row_lens[n] for n in sorted(row_lens)},
        "lm_head_device": str(lm_head_w.device) if lm_head_w is not None else "none",
    }


def log_oom_ladder_step(receipt: dict[str, Any]) -> None:
    """Report the latest ladder step and the resulting state on stderr."""
    print(
        f"[pack-llama] stage5 OOM ladder: {receipt['oom_ladder'][-1]} "
        f"(ckpt_stride={receipt['final_ckpt_stride']} mbs={receipt['final_mbs']} "
        f"lm_head={receipt['lm_head_device']} max_row_len={receipt['final_max_row_len']})",
        file=sys.stderr,
        flush=True,
    )


def align_token_weights_for_batch(
    weights: torch.Tensor | None,
    n_tokens: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Align a per-row 1D token weight tensor to ``n_tokens`` on ``device``."""
    if weights is None or n_tokens <= 0:
        return None
    w = weights.detach().to(device=device, dtype=torch.float32).reshape(-1)
    w = torch.nan_to_num(w, nan=1.0, posinf=1.0, neginf=0.0).clamp(min=0.0)
    if w.numel() == n_tokens:
        return w
    if w.numel() > n_tokens:
        return w[:n_tokens].contiguous()
    if w.numel() == 0:
        return torch.ones((n_tokens,), dtype=torch.float32, device=device)
    pad = torch.ones((n_tokens - w.numel(),), dtype=torch.float32, device=device)
    return torch.cat((w, pad), dim=0)


try:
    from exllamav3.ext import exllamav3_ext as _exllamav3_ext
except Exception:  # ignore: optional CUDA extension absent on CPU
    _exllamav3_ext = None


def _can_use_hgemm(device: torch.device, ext_mod: Any = None) -> bool:
    ext = ext_mod if ext_mod is not None else _exllamav3_ext
    return bool(device.type == "cuda" and ext is not None and hasattr(ext, "hgemm"))


def prepare_fp16_with_pow2_scale(
    x: torch.Tensor,
    *,
    threshold: float = 32768.0,
) -> tuple[torch.Tensor, float]:
    """Cast tensor to FP16 with exact power-of-2 scaling when absmax exceeds threshold."""
    if x.numel() == 0:
        return x.to(torch.float16), 1.0
    absmax = float(x.detach().abs().max().item())
    if not math.isfinite(absmax) or absmax <= float(threshold):
        return (x if x.dtype == torch.float16 else x.to(torch.float16)), 1.0
    scale = 2.0 ** math.ceil(math.log2(absmax / float(threshold)))
    scaled = (x.detach().float() / scale).to(torch.float16)
    return scaled, float(scale)


def _tc_matmul_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    b_transposed: bool = False,
    a_f16_pre: torch.Tensor | None = None,
    a_t_f16_pre: torch.Tensor | None = None,
    a_scale: float = 1.0,
    out_buf: torch.Tensor | None = None,
    ext_mod: Any = None,
) -> torch.Tensor:
    """Compute a @ b (or a @ b.T) returning FP32 using hgemm FP16->FP32 TC with graceful fallback."""
    ext = ext_mod if ext_mod is not None else _exllamav3_ext
    if _can_use_hgemm(a.device, ext_mod=ext) and b.dtype == torch.float16:
        if a_f16_pre is not None:
            a_f16 = a_f16_pre
            scale = float(a_scale)
        else:
            a_f16, scale = prepare_fp16_with_pow2_scale(a)
        m_dim = int(a_f16.shape[0])
        if b_transposed:
            n_dim = int(b.shape[0])
            if b.is_contiguous():
                # Zero-copy wc: (a @ b.T)^T = b @ a.T -> [N, M] FP32.
                a_t = (
                    a_t_f16_pre
                    if (a_t_f16_pre is not None and a_t_f16_pre.is_contiguous())
                    else a_f16.T.contiguous()
                )
                out_nm = (
                    out_buf[: n_dim * m_dim].view(n_dim, m_dim)
                    if (out_buf is not None and out_buf.numel() >= n_dim * m_dim)
                    else torch.empty((n_dim, m_dim), dtype=torch.float32, device=a.device)
                )
                ext.hgemm(b, a_t, out_nm)
                out = out_nm.T
            else:
                b_c = b.T.contiguous()
                out = (
                    out_buf[: m_dim * n_dim].view(m_dim, n_dim)
                    if (out_buf is not None and out_buf.numel() >= m_dim * n_dim)
                    else torch.empty((m_dim, n_dim), dtype=torch.float32, device=a.device)
                )
                ext.hgemm(a_f16.contiguous(), b_c, out)
        else:
            n_dim = int(b.shape[1])
            b_c = b if b.is_contiguous() else b.contiguous()
            out = (
                out_buf[: m_dim * n_dim].view(m_dim, n_dim)
                if (out_buf is not None and out_buf.numel() >= m_dim * n_dim)
                else torch.empty((m_dim, n_dim), dtype=torch.float32, device=a.device)
            )
            ext.hgemm(a_f16.contiguous(), b_c, out)
        if scale != 1.0:
            out = out * scale
        return out

    if a.is_cuda and b.dtype in (torch.bfloat16, torch.float16):
        # Avoid per-chunk FP32 weight casts by running TC matmul directly in weight dtype.
        if b.dtype == torch.float16:
            if a_f16_pre is not None:
                a_tc = a_f16_pre
                scale = float(a_scale)
            else:
                a_tc, scale = prepare_fp16_with_pow2_scale(a)
        else:
            a_tc = a if a.dtype == torch.bfloat16 else a.to(torch.bfloat16)
            scale = 1.0
        res = (a_tc @ (b.T if b_transposed else b)).to(torch.float32)
        if scale != 1.0:
            res = res * scale
        return res

    a32 = a if a.dtype == torch.float32 else a.to(torch.float32)
    b32 = b if b.dtype == torch.float32 else b.to(torch.float32)
    return a32 @ (b32.T if b_transposed else b32)


def run_unified_chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    off_scale: float = 1.0,
    onq_weights: torch.Tensor | None = None,
    need_grad: bool = True,
    return_per_token: bool = False,
    triton_pass2_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
    ext_mod: Any = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Unified 2-pass vocab-chunked skewed forward KL using hgemm TC, Triton Pass-2, and fused OnQ.

    Supports both training (need_grad=True) and eval (return_per_token=True, need_grad=False)
    with zero per-chunk FP32 weight casts when lm_head_weight is FP16/BF16 on CUDA.
    """
    d_model = int(h_student.shape[-1])
    hs = h_student.detach().reshape(-1, d_model)
    ht = h_teacher.detach().reshape(-1, d_model)
    if hs.shape != ht.shape:
        raise ValueError(f"h_student shape {tuple(hs.shape)} != h_teacher shape {tuple(ht.shape)}")

    w = lm_head_weight.detach().to(device=hs.device)
    if w.ndim != 2:
        raise ValueError(f"lm_head_weight must be 2D, got shape {tuple(w.shape)}")
    if w.shape[1] == d_model:
        transposed = False
    elif w.shape[0] == d_model:
        transposed = True
    else:
        raise ValueError(
            f"lm_head_weight shape {tuple(w.shape)} incompatible with hidden dim {d_model}"
        )

    n_tok = int(hs.shape[0])
    vocab = int(w.shape[1] if transposed else w.shape[0])
    if n_tok == 0:
        empty_tok = torch.empty((0,), dtype=torch.float32, device=hs.device)
        zero_loss = torch.zeros((), dtype=torch.float32, device=hs.device)
        zero_grad = (
            torch.zeros((0, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
        )
        return (empty_tok if return_per_token else zero_loss), zero_grad

    inv_t = 1.0 / max(float(temperature), 1e-6)
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    h_delta = float(huber_delta)
    c_gamma = max(0.0, float(conf_gamma))
    a = max(0.0, min(1.0 - 1e-7, float(alpha)))
    csize = max(1, int(chunk_size))
    eps = 1e-12
    base_jac = out_mult * inv_t
    eff_off_scale = float(off_scale)

    use_hgemm = _can_use_hgemm(hs.device, ext_mod=ext_mod) and w.dtype == torch.float16
    use_tc_w = bool(hs.is_cuda and w.dtype in (torch.bfloat16, torch.float16))
    hs_f16: torch.Tensor | None = None
    ht_f16: torch.Tensor | None = None
    hs_t_f16: torch.Tensor | None = None
    ht_t_f16: torch.Tensor | None = None
    hs_scale = 1.0
    ht_scale = 1.0
    if use_hgemm or (use_tc_w and w.dtype == torch.float16):
        hs_f16, hs_scale = prepare_fp16_with_pow2_scale(hs)
        ht_f16, ht_scale = prepare_fp16_with_pow2_scale(ht)
        if use_hgemm and not transposed:
            hs_t_f16 = hs_f16.T.contiguous()
            ht_t_f16 = ht_f16.T.contiguous()

    logits_s_buf: torch.Tensor | None = None
    logits_t_buf: torch.Tensor | None = None
    if use_hgemm:
        buf_numel = n_tok * min(csize, vocab)
        logits_s_buf = torch.empty((buf_numel,), dtype=torch.float32, device=hs.device)
        logits_t_buf = torch.empty((buf_numel,), dtype=torch.float32, device=hs.device)

    def _chunk_logits(
        h_mat: torch.Tensor,
        wc: torch.Tensor,
        *,
        h_f16_pre: torch.Tensor | None,
        h_t_f16_pre: torch.Tensor | None,
        h_scale: float,
        want_jac: bool,
        out_buf: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        z_raw = (
            _tc_matmul_fp32(
                h_mat,
                wc,
                b_transposed=True,
                a_f16_pre=h_f16_pre,
                a_t_f16_pre=h_t_f16_pre,
                a_scale=h_scale,
                out_buf=out_buf,
                ext_mod=ext_mod,
            )
            * out_mult
        )
        if softcap > 0.0:
            t_val = torch.tanh(z_raw / softcap)
            jac = (out_mult * inv_t) * (1.0 - t_val * t_val) if want_jac else None
            return (softcap * t_val) * inv_t, jac
        return z_raw * inv_t, None

    # Pass 1: exact streaming log-sum-exp (and teacher max logit for confidence weighting).
    lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    max_lt = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = w[:, c0:c1].T if transposed else w[c0:c1]
        if transposed and use_hgemm and not wc.is_contiguous():
            wc = wc.contiguous()
        ls_c, _ = _chunk_logits(
            hs,
            wc,
            h_f16_pre=hs_f16,
            h_t_f16_pre=hs_t_f16,
            h_scale=hs_scale,
            want_jac=False,
            out_buf=logits_s_buf,
        )
        lt_c, _ = _chunk_logits(
            ht,
            wc,
            h_f16_pre=ht_f16,
            h_t_f16_pre=ht_t_f16,
            h_scale=ht_scale,
            want_jac=False,
            out_buf=logits_t_buf,
        )
        lse_s = torch.logaddexp(lse_s, torch.logsumexp(ls_c, dim=-1))
        lse_t = torch.logaddexp(lse_t, torch.logsumexp(lt_c, dim=-1))
        if c_gamma > 0.0:
            max_lt = torch.maximum(max_lt, lt_c.amax(dim=-1))

    if c_gamma > 0.0:
        max_p = torch.exp((max_lt - lse_t).clamp(max=0.0))
        c_tok = 1.0 + c_gamma * max_p
    else:
        c_tok = torch.ones((n_tok,), dtype=torch.float32, device=hs.device)

    # Pass 2: exact per-token skewed FKL + optional softcap-Jacobian-weighted d(D_t)/dh_t.
    d_tok = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
    w_dot_q = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device) if need_grad else None
    qw_acc = (
        torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
    )
    qrw_acc = (
        torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
    )
    pass2_f16_safe = bool(
        use_hgemm
        and abs(base_jac) <= 100.0
        and a <= 0.99
        and os.environ.get("PACK_LLAMA_STAGE5_PASS2_FP32") != "1"
    )
    triton_out_dt = torch.float16 if pass2_f16_safe else torch.float32

    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = w[:, c0:c1].T if transposed else w[c0:c1]
        if transposed and use_hgemm and not wc.is_contiguous():
            wc = wc.contiguous()
        ls_c, jac_s = _chunk_logits(
            hs,
            wc,
            h_f16_pre=hs_f16,
            h_t_f16_pre=hs_t_f16,
            h_scale=hs_scale,
            want_jac=need_grad,
            out_buf=logits_s_buf,
        )
        lt_c, _ = _chunk_logits(
            ht,
            wc,
            h_f16_pre=ht_f16,
            h_t_f16_pre=ht_t_f16,
            h_scale=ht_scale,
            want_jac=False,
            out_buf=logits_t_buf,
        )
        if need_grad and w_dot_q is not None and qw_acc is not None and qrw_acc is not None:
            if hs.is_cuda and triton_pass2_fn is not None:
                qj, qjr, d_c, wdq_c = triton_pass2_fn(
                    ls_c,
                    lt_c,
                    lse_s,
                    lse_t,
                    jac_s,
                    a,
                    base_jac,
                    eps,
                    out_dtype=triton_out_dt,
                )
                d_tok = d_tok + d_c
                w_dot_q = w_dot_q + wdq_c
                qw_acc = qw_acc + _tc_matmul_fp32(
                    qj,
                    wc,
                    b_transposed=False,
                    a_f16_pre=qj if qj.dtype == torch.float16 else None,
                    a_scale=1.0,
                    ext_mod=ext_mod,
                )
                qrw_acc = qrw_acc + _tc_matmul_fp32(
                    qjr,
                    wc,
                    b_transposed=False,
                    a_f16_pre=qjr if qjr.dtype == torch.float16 else None,
                    a_scale=1.0,
                    ext_mod=ext_mod,
                )
            else:
                log_q = ls_c - lse_s.unsqueeze(-1)
                log_p = lt_c - lse_t.unsqueeze(-1)
                q = torch.exp(log_q)
                p = torch.exp(log_p)
                qj = q * jac_s if jac_s is not None else q * base_jac
                if a > 0.0:
                    mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                    d_tok = d_tok + (p * (log_p - torch.log(mix))).sum(dim=-1)
                    r = (1.0 - a) * (p / mix)
                    w_dot_q = w_dot_q + (r * q).sum(dim=-1)
                    qjr = qj * r
                else:
                    d_tok = d_tok + (p * (log_p - log_q)).sum(dim=-1)
                    w_dot_q = w_dot_q + p.sum(dim=-1)
                    qjr = p * jac_s if jac_s is not None else p * base_jac
                qw_acc = qw_acc + _tc_matmul_fp32(qj, wc, b_transposed=False, ext_mod=ext_mod)
                qrw_acc = qrw_acc + _tc_matmul_fp32(qjr, wc, b_transposed=False, ext_mod=ext_mod)
        else:
            log_q = ls_c - lse_s.unsqueeze(-1)
            log_p = lt_c - lse_t.unsqueeze(-1)
            p = torch.exp(log_p)
            if a > 0.0:
                q = torch.exp(log_q)
                mix = (a * p + (1.0 - a) * q).clamp(min=eps)
                d_tok = d_tok + (p * (log_p - torch.log(mix))).sum(dim=-1)
            else:
                d_tok = d_tok + (p * (log_p - log_q)).sum(dim=-1)

    d_tok_pos = d_tok.clamp(min=0.0)
    if return_per_token:
        return d_tok_pos, None

    if token_weights is not None:
        wt = token_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        off_denom = float(wt.sum().item())
        w_tok = wt * c_tok
    else:
        off_denom = float(max(1, n_tok))
        w_tok = c_tok

    if off_denom > 1e-12 and eff_off_scale != 0.0:
        if h_delta > 0.0:
            loss_tok = (
                (eff_off_scale / off_denom) * w_tok * h_delta * torch.log1p(d_tok_pos / h_delta)
            )
            tok_mult = (eff_off_scale / off_denom) * (w_tok / (1.0 + d_tok_pos / h_delta))
        else:
            loss_tok = (eff_off_scale / off_denom) * w_tok * d_tok_pos
            tok_mult = (eff_off_scale / off_denom) * w_tok
    else:
        loss_tok = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
        tok_mult = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)

    if onq_weights is not None:
        onq_w = onq_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        loss_tok = loss_tok + onq_w * d_tok_pos
        tok_mult = tok_mult + onq_w

    total_loss = loss_tok.sum()
    if not need_grad or w_dot_q is None or qw_acc is None or qrw_acc is None:
        return total_loss, None
    grad_h = tok_mult.unsqueeze(-1) * (w_dot_q.unsqueeze(-1) * qw_acc - qrw_acc)
    return total_loss, grad_h


class _WeightedChunkedSkewedFKLFn(torch.autograd.Function):
    """Exact 2-pass vocab-chunked skewed forward KL with per-token weighting and optional fused OnQ."""

    @staticmethod
    def forward(
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        token_weights: torch.Tensor | None,
        alpha: float = 0.1,
        temperature: float = 1.0,
        chunk_size: int = 2048,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
        huber_delta: float = 0.0,
        conf_gamma: float = 0.0,
        onq_frac: float = 0.0,
        onq_weights: torch.Tensor | None = None,
        triton_pass2_fn: Any = None,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        d_model = int(orig_shape[-1])
        n_tok = int(h_student.numel() // max(1, d_model))
        wt = (
            align_token_weights_for_batch(token_weights, n_tok, h_student.device)
            if token_weights is not None
            else None
        )
        eff_onq_frac = max(0.0, min(1.0, float(onq_frac)))
        eff_onq_w: torch.Tensor | None = onq_weights
        if eff_onq_w is None and eff_onq_frac > 0.0:
            eff_onq_w = build_onq_weights(n_tok, eff_onq_frac, h_student.device, token_weights=wt)
        off_scale = (1.0 - eff_onq_frac) if eff_onq_frac > 0.0 else 1.0

        loss, grad_h = run_unified_chunked_skewed_fkl(
            h_student,
            h_teacher,
            lm_head_weight,
            token_weights=wt,
            alpha=alpha,
            temperature=temperature,
            chunk_size=chunk_size,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            off_scale=off_scale,
            onq_weights=eff_onq_w,
            need_grad=True,
            triton_pass2_fn=triton_pass2_fn,
        )
        assert grad_h is not None
        ctx.save_for_backward(grad_h.reshape(orig_shape).to(h_student.dtype))
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        return (
            grad_h * grad_out.to(grad_h.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def weighted_chunked_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor | None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    chunk_size: int = 2048,
    *,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    onq_frac: float = 0.0,
    onq_weights: torch.Tensor | None = None,
    triton_pass2_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    | None = None,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked skewed FKL weighted by per-token weights with optional fused OnQ."""
    return _WeightedChunkedSkewedFKLFn.apply(
        h_student,
        h_teacher,
        lm_head_weight,
        token_weights,
        alpha,
        temperature,
        chunk_size,
        output_multiplier,
        final_logit_softcapping,
        huber_delta,
        conf_gamma,
        onq_frac,
        onq_weights,
        triton_pass2_fn,
    )
