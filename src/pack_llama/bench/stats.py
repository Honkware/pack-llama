"""Statistical summaries, block bootstrap CIs, paired McNemar, and think-health scorers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from pack_llama.bench.release_stats import (
    compute_conversation_bootstrap_ci as compute_conversation_bootstrap_ci,
)
from pack_llama.bench.release_stats import (
    compute_hm_flip_from_logits as compute_hm_flip_from_logits,
)
from pack_llama.bench.release_stats import (
    evaluate_release_tier as evaluate_release_tier,
)

from .verify_metrics import compute_ppl_from_nll, detect_reasoning_loop


def block_bootstrap_ci(
    values: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    block_size: int | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 2026,
    stat: str = "mean",
) -> dict[str, float]:
    """Compute moving-block bootstrap confidence intervals over sequential token/sample metrics."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().to(torch.float64).cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        raise ValueError("values must contain at least one finite element")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")
    if stat not in ("mean", "median"):
        raise ValueError(f"unsupported stat {stat!r}; expected 'mean' or 'median'")

    def _agg(x: np.ndarray) -> float:
        return float(np.mean(x)) if stat == "mean" else float(np.median(x))

    est = _agg(arr)
    b = max(1, int(round(n ** (1.0 / 3.0)))) if block_size is None else max(1, int(block_size))
    b = min(b, n)

    if n == 1:
        return {
            "estimate": est,
            "ci_low": est,
            "ci_high": est,
            "se": 0.0,
            "alpha": float(alpha),
            "block_size": float(b),
            "n": float(n),
            "n_boot": float(n_boot),
        }

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / b))
    max_start = max(1, n - b + 1)
    # Circular block bootstrap ensures uniform token inclusion probability across positions.
    circ = np.concatenate([arr, arr[: max(0, b - 1)]]) if max_start == 1 else None
    boot_stats = np.empty(n_boot, dtype=np.float64)

    for i in range(n_boot):
        if circ is not None:
            starts = rng.integers(0, n, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + b) for s in starts])[:n]
            sample = circ[idx]
        else:
            starts = rng.integers(0, n, size=n_blocks)
            idx = (starts[:, None] + np.arange(b)[None, :]).reshape(-1)[:n] % n
            sample = arr[idx]
        boot_stats[i] = float(np.mean(sample)) if stat == "mean" else float(np.median(sample))

    lo = float(np.quantile(boot_stats, alpha / 2.0))
    hi = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    se = float(np.std(boot_stats, ddof=1)) if n_boot > 1 else 0.0

    return {
        "estimate": est,
        "ci_low": lo,
        "ci_high": hi,
        "se": se,
        "alpha": float(alpha),
        "block_size": float(b),
        "n": float(n),
        "n_boot": float(n_boot),
    }


def _exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided Binom(n, 0.5) p-value computed in log-space without scipy."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    log_half_n = -n * math.log(2.0)
    log_probs = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        for i in range(m + 1)
    ]
    max_lp = max(log_probs)
    tail = math.exp(max_lp) * sum(math.exp(lp - max_lp) for lp in log_probs)
    return float(min(1.0, 2.0 * tail))


def paired_mcnemar_test(
    correct_a: Sequence[bool | int] | np.ndarray,
    correct_b: Sequence[bool | int] | np.ndarray,
) -> dict[str, float]:
    """Paired McNemar test comparing two binary correctness vectors on identical prompts/tokens."""
    a = np.asarray(correct_a, dtype=bool).reshape(-1)
    b = np.asarray(correct_b, dtype=bool).reshape(-1)
    if a.size != b.size or a.size == 0:
        raise ValueError("correct_a and correct_b must be non-empty arrays of equal length")

    n = int(a.size)
    b_only_a = int(np.sum(a & (~b)))
    c_only_b = int(np.sum((~a) & b))
    discordant = b_only_a + c_only_b

    if discordant == 0:
        chi2_cc = 0.0
        p_val = 1.0
    else:
        num = max(0.0, abs(b_only_a - c_only_b) - 1.0)
        chi2_cc = float((num * num) / discordant)
        if discordant <= 2000:
            p_val = _exact_binomial_two_sided_p(min(b_only_a, c_only_b), discordant)
        else:
            z = math.sqrt(max(0.0, chi2_cc))
            p_val = float(math.erfc(z / math.sqrt(2.0)))

    return {
        "n": float(n),
        "b_only_a": float(b_only_a),
        "c_only_b": float(c_only_b),
        "chi2_cc": chi2_cc,
        "p_value": p_val,
        "diff": float((b_only_a - c_only_b) / n),
    }


def summarize_logit_metrics(
    logits_fp: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    target_ids: torch.Tensor | Sequence[int] | None = None,
    block_size: int | None = None,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute free-logit quantization diagnostics and moving-block bootstrap 95% CIs."""
    z_p = logits_fp.detach().to(torch.float32)
    z_q = logits_q.detach().to(torch.float32)
    if z_p.shape != z_q.shape or z_p.numel() == 0:
        raise ValueError(
            f"logits_fp {tuple(logits_fp.shape)} and logits_q {tuple(logits_q.shape)} must match and be non-empty"
        )
    vocab = z_p.shape[-1]
    z_p = z_p.reshape(-1, vocab)
    z_q = z_q.reshape(-1, vocab)
    n = int(z_p.shape[0])

    lp_p = F.log_softmax(z_p, dim=-1)
    lp_q = F.log_softmax(z_q, dim=-1)
    p = torch.exp(lp_p)
    q = torch.exp(lp_q)

    kld = (p * (lp_p - lp_q)).sum(dim=-1).clamp(min=0.0)
    rev_kl = (q * (lp_q - lp_p)).sum(dim=-1).clamp(min=0.0)
    tvd = 0.5 * torch.abs(p - q).sum(dim=-1).clamp(min=0.0, max=2.0)

    h_p = -(p * lp_p).sum(dim=-1)
    h_q = -(q * lp_q).sum(dim=-1)
    delta_h = float((h_q - h_p).mean().item())

    k_top2 = min(2, vocab)
    top_vals, top_idx = torch.topk(p, k=k_top2, dim=-1)
    p_max = top_vals[:, 0]
    p_second = top_vals[:, 1] if k_top2 == 2 else torch.zeros_like(p_max)
    margin = p_max - p_second

    arg_p = top_idx[:, 0]
    arg_q = q.argmax(dim=-1)
    flips = (arg_p != arg_q).to(torch.float32)

    low_ent_mask = p_max >= 0.95
    high_ent_mask = h_p > 1.0
    high_margin_mask = margin > 0.20

    def _masked_mean(vals: torch.Tensor, mask: torch.Tensor) -> float:
        if not bool(mask.any()):
            return 0.0
        return float(vals[mask].mean().item())

    kld_np = kld.cpu().numpy().astype(np.float64)
    rev_np = rev_kl.cpu().numpy().astype(np.float64)
    tvd_np = tvd.cpu().numpy().astype(np.float64)
    flip_np = flips.cpu().numpy().astype(np.float64)

    out: dict[str, Any] = {
        "n_tokens": float(n),
        "kld_mean": float(np.mean(kld_np)),
        "kld_median": float(np.median(kld_np)),
        "kld_p95": float(np.quantile(kld_np, 0.95)),
        "kld_p99": float(np.quantile(kld_np, 0.99)),
        "reverse_kl_mean": float(np.mean(rev_np)),
        "reverse_kl_median": float(np.median(rev_np)),
        "tvd_mean": float(np.mean(tvd_np)),
        "tvd_median": float(np.median(tvd_np)),
        "tvd_p95": float(np.quantile(tvd_np, 0.95)),
        "top1_agree": float(1.0 - np.mean(flip_np)),
        "top1_flip_rate": float(np.mean(flip_np)),
        "kld_low_entropy_mean": _masked_mean(kld, low_ent_mask),
        "low_entropy_frac": float(low_ent_mask.to(torch.float32).mean().item()),
        "kld_high_entropy_mean": _masked_mean(kld, high_ent_mask),
        "high_entropy_frac": float(high_ent_mask.to(torch.float32).mean().item()),
        "high_margin_flip_rate": _masked_mean(flips, high_margin_mask),
        "high_margin_frac": float(high_margin_mask.to(torch.float32).mean().item()),
        "delta_H": delta_h,
        "ci_95": {
            "kld_mean": block_bootstrap_ci(
                kld_np, block_size=block_size, n_boot=n_boot, alpha=0.05, seed=seed
            ),
            "reverse_kl_mean": block_bootstrap_ci(
                rev_np, block_size=block_size, n_boot=n_boot, alpha=0.05, seed=seed + 1
            ),
            "tvd_mean": block_bootstrap_ci(
                tvd_np, block_size=block_size, n_boot=n_boot, alpha=0.05, seed=seed + 2
            ),
            "top1_flip_rate": block_bootstrap_ci(
                flip_np, block_size=block_size, n_boot=n_boot, alpha=0.05, seed=seed + 3
            ),
        },
    }

    if target_ids is not None:
        if isinstance(target_ids, torch.Tensor):
            t_ids = target_ids.detach().to(device=z_p.device, dtype=torch.long).reshape(-1)
        else:
            t_ids = torch.as_tensor(list(target_ids), device=z_p.device, dtype=torch.long).reshape(
                -1
            )
        if t_ids.numel() != n:
            raise ValueError(f"target_ids length {t_ids.numel()} != token count {n}")
        nll_fp = float(-lp_p.gather(-1, t_ids.unsqueeze(-1)).mean().item())
        nll_q = float(-lp_q.gather(-1, t_ids.unsqueeze(-1)).mean().item())
        ppl_fp = compute_ppl_from_nll(nll_fp)
        ppl_q = compute_ppl_from_nll(nll_q)
        out["nll_fp"] = nll_fp
        out["nll_q"] = nll_q
        out["ppl_fp"] = ppl_fp
        out["ppl_q"] = ppl_q
        out["ppl_delta"] = float(ppl_q - ppl_fp)
        out["ppl_ratio"] = float(ppl_q / max(ppl_fp, 1e-12))

    return out


def compute_think_health(
    token_ids_list: Sequence[Sequence[int] | torch.Tensor],
    *,
    think_open_id: int | None = None,
    think_close_id: int | None = None,
    eos_token_ids: Sequence[int] = (),
    max_new_tokens: int | None = None,
    loop_ngram: int = 16,
    loop_repeats: int = 3,
) -> dict[str, float]:
    """Compute closed-think integrity rate (CTIR), truncation rate, and 16-gram loop rate."""
    if not token_ids_list:
        return {
            "n_samples": 0.0,
            "ctir": 1.0,
            "truncation_rate": 0.0,
            "loop_rate_16gram": 0.0,
            "think_open_rate": 0.0,
            "think_close_rate": 0.0,
            "mean_len": 0.0,
        }

    eos_set = {int(x) for x in eos_token_ids}
    n = len(token_ids_list)
    unclosed = 0
    opened = 0
    closed = 0
    truncated = 0
    looped = 0
    total_len = 0

    for item in token_ids_list:
        seq = (
            [int(x) for x in item.detach().cpu().reshape(-1).tolist()]
            if isinstance(item, torch.Tensor)
            else [int(x) for x in item]
        )
        total_len += len(seq)

        if detect_reasoning_loop(seq, ngram=loop_ngram, min_repeats=loop_repeats):
            looped += 1

        has_open = (think_open_id is not None) and (int(think_open_id) in seq)
        has_close = (think_close_id is not None) and (int(think_close_id) in seq)
        if has_open:
            opened += 1
        if has_close:
            closed += 1
        if has_open and not has_close:
            unclosed += 1

        is_trunc = False
        if max_new_tokens is not None and len(seq) >= int(max_new_tokens):
            if not eos_set or (len(seq) > 0 and seq[-1] not in eos_set):
                is_trunc = True
        elif eos_set and (len(seq) == 0 or seq[-1] not in eos_set):
            is_trunc = True
        if is_trunc:
            truncated += 1

    return {
        "n_samples": float(n),
        "ctir": float(1.0 - (unclosed / n)),
        "truncation_rate": float(truncated / n),
        "loop_rate_16gram": float(looped / n),
        "think_open_rate": float(opened / n),
        "think_close_rate": float(closed / n),
        "mean_len": float(total_len / n),
    }
