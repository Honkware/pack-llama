"""Conversation-level selfgen bootstrap CI, canonical HM-Flip, and release tier verdict."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_OTHER_SUITES: tuple[str, ...] = ("owt", "long_8k", "hm_flip")
_DOMAIN_KEYS: tuple[str, ...] = ("domain", "category", "task", "source", "split")
_CONV_ID_KEYS: tuple[str, ...] = ("conversation_id", "conv_id", "session_id", "dialogue_id", "id")
_LEN_KEYS: tuple[str, ...] = ("n_tokens", "num_tokens", "length", "response_len", "token_count")
_TOKEN_SEQ_KEYS: tuple[str, ...] = ("response_ids", "tokens", "token_ids")


def _to_1d_f64(values: Sequence[float] | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        arr = values.detach().to(torch.float64).cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr


def _infer_row_domain(row: Mapping[str, Any]) -> str:
    if bool(row.get("has_tools")) or bool(row.get("is_tool")):
        return "tools"
    tools_val = row.get("tools")
    if isinstance(tools_val, (list, tuple)) and len(tools_val) > 0:
        return "tools"
    if isinstance(tools_val, str) and tools_val.strip():
        return "tools"
    for key in _DOMAIN_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            low = val.strip().lower()
            if "tool" in low or "func" in low or "agent" in low:
                return "tools"
    return "general"


def _infer_conv_id(row: Mapping[str, Any], idx: int) -> str:
    for key in _CONV_ID_KEYS:
        val = row.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"row_{idx}"


def _infer_row_length(row: Mapping[str, Any]) -> int | None:
    for key in _LEN_KEYS:
        val = row.get(key)
        if val is not None:
            return int(val)
    for key in _TOKEN_SEQ_KEYS:
        val = row.get(key)
        if isinstance(val, (list, tuple)):
            return len(val)
        if isinstance(val, torch.Tensor):
            return int(val.numel())
        if isinstance(val, np.ndarray):
            return int(val.size)
    return None


def _is_nested_kld(
    per_token_kld: Any,
    n_rows: int,
) -> bool:
    if isinstance(per_token_kld, (torch.Tensor, np.ndarray)):
        return False
    if not isinstance(per_token_kld, Sequence) or isinstance(per_token_kld, (str, bytes)):
        return False
    if len(per_token_kld) != n_rows or n_rows == 0:
        return False
    first = per_token_kld[0]
    return isinstance(first, (Sequence, np.ndarray, torch.Tensor)) and not isinstance(
        first, (str, bytes)
    )


def _split_row_klds(
    per_token_kld: Sequence[Any] | np.ndarray | torch.Tensor | Mapping[str, Any],
    trace_rows: Sequence[Mapping[str, Any]],
) -> list[np.ndarray]:
    n_rows = len(trace_rows)
    if isinstance(per_token_kld, Mapping):
        out: list[np.ndarray] = []
        for idx, row in enumerate(trace_rows):
            cid = _infer_conv_id(row, idx)
            if cid not in per_token_kld:
                raise KeyError(f"Missing conversation_id {cid!r} in per_token_kld mapping")
            out.append(_to_1d_f64(per_token_kld[cid]))
        return out

    if _is_nested_kld(per_token_kld, n_rows):
        return [_to_1d_f64(item) for item in per_token_kld]

    flat = _to_1d_f64(per_token_kld)
    lengths: list[int] = []
    for idx, row in enumerate(trace_rows):
        ln = _infer_row_length(row)
        if ln is None:
            raise ValueError(
                f"trace_rows[{idx}] missing token length field ({', '.join(_LEN_KEYS)}) "
                "for flat per_token_kld array"
            )
        if ln < 0:
            raise ValueError(f"trace_rows[{idx}] has negative token length {ln}")
        lengths.append(ln)
    expected = sum(lengths)
    if int(flat.size) != expected:
        raise ValueError(
            f"per_token_kld length {int(flat.size)} does not match sum of trace_rows lengths {expected}"
        )
    slices: list[np.ndarray] = []
    pos = 0
    for ln in lengths:
        slices.append(flat[pos : pos + ln])
        pos += ln
    return slices


def _cluster_bootstrap_summary(
    kld_sums: np.ndarray,
    tok_counts: np.ndarray,
    base_sums: np.ndarray | None,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    m = int(kld_sums.size)
    total_tok = int(np.sum(tok_counts)) if m > 0 else 0
    if m == 0 or total_tok <= 0:
        empty: dict[str, Any] = {
            "n_conversations": 0,
            "n_tokens": 0,
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "se": None,
            "n_boot": int(n_boot),
        }
        if base_sums is not None:
            empty.update(
                {
                    "baseline_mean": None,
                    "paired_ratio": None,
                    "paired_ratio_ci_low": None,
                    "paired_ratio_ci_high": None,
                    "paired_delta": None,
                    "paired_delta_ci_low": None,
                    "paired_delta_ci_high": None,
                }
            )
        return empty

    mean = float(np.sum(kld_sums) / total_tok)
    base_mean = float(np.sum(base_sums) / total_tok) if base_sums is not None else None

    if m == 1:
        out: dict[str, Any] = {
            "n_conversations": 1,
            "n_tokens": total_tok,
            "mean": mean,
            "ci_low": mean,
            "ci_high": mean,
            "se": 0.0,
            "n_boot": int(n_boot),
        }
        if base_mean is not None:
            ratio = float(mean / max(base_mean, 1e-12))
            delta = float(mean - base_mean)
            out.update(
                {
                    "baseline_mean": base_mean,
                    "paired_ratio": ratio,
                    "paired_ratio_ci_low": ratio,
                    "paired_ratio_ci_high": ratio,
                    "paired_delta": delta,
                    "paired_delta_ci_low": delta,
                    "paired_delta_ci_high": delta,
                }
            )
        return out

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot_tok = np.sum(tok_counts[idx], axis=1)
    boot_kld = np.sum(kld_sums[idx], axis=1) / np.maximum(boot_tok, 1.0)

    out = {
        "n_conversations": m,
        "n_tokens": total_tok,
        "mean": mean,
        "ci_low": float(np.quantile(boot_kld, 0.025)),
        "ci_high": float(np.quantile(boot_kld, 0.975)),
        "se": float(np.std(boot_kld, ddof=1)),
        "n_boot": int(n_boot),
    }

    if base_sums is not None and base_mean is not None:
        boot_base = np.sum(base_sums[idx], axis=1) / np.maximum(boot_tok, 1.0)
        boot_ratio = boot_kld / np.maximum(boot_base, 1e-12)
        boot_delta = boot_kld - boot_base
        out.update(
            {
                "baseline_mean": base_mean,
                "paired_ratio": float(mean / max(base_mean, 1e-12)),
                "paired_ratio_ci_low": float(np.quantile(boot_ratio, 0.025)),
                "paired_ratio_ci_high": float(np.quantile(boot_ratio, 0.975)),
                "paired_delta": float(mean - base_mean),
                "paired_delta_ci_low": float(np.quantile(boot_delta, 0.025)),
                "paired_delta_ci_high": float(np.quantile(boot_delta, 0.975)),
            }
        )
    return out


def compute_conversation_bootstrap_ci(
    per_token_kld: Sequence[Any] | np.ndarray | torch.Tensor | Mapping[str, Any],
    trace_rows: Sequence[Mapping[str, Any]],
    *,
    baseline_per_token_kld: Sequence[Any] | np.ndarray | torch.Tensor | Mapping[str, Any] | None = None,
    n_boot: int = 5000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Compute conversation-clustered 95% percentile bootstrap CI over selfgen per-token KLDs.

    Aggregates per-token KLDs at the conversation ID level before resampling so within-conversation
    autocorrelation is preserved. Returns overall token-weighted mean, 95% CI, optional paired
    ratio/delta CI vs baseline, and breakdowns by domain (tools vs general) and length
    (<512 vs >=512 tokens).
    """
    if not trace_rows:
        raise ValueError("trace_rows must be non-empty")
    if n_boot < 10:
        raise ValueError(f"n_boot must be >= 10, got {n_boot}")

    row_klds = _split_row_klds(per_token_kld, trace_rows)
    row_base = (
        _split_row_klds(baseline_per_token_kld, trace_rows)
        if baseline_per_token_kld is not None
        else None
    )

    conv_order: list[str] = []
    conv_kld_sum: dict[str, float] = {}
    conv_base_sum: dict[str, float] = {}
    conv_tok_count: dict[str, int] = {}
    conv_domain: dict[str, str] = {}

    for idx, row in enumerate(trace_rows):
        cid = _infer_conv_id(row, idx)
        arr = row_klds[idx]
        if row_base is not None:
            b_arr = row_base[idx]
            if b_arr.size != arr.size:
                raise ValueError(
                    f"baseline_per_token_kld length {b_arr.size} != per_token_kld length "
                    f"{arr.size} at row {idx} (conversation {cid!r})"
                )
            mask = np.isfinite(arr) & np.isfinite(b_arr)
            arr_f = arr[mask]
            b_arr_f = b_arr[mask]
        else:
            mask = np.isfinite(arr)
            arr_f = arr[mask]
            b_arr_f = None

        if cid not in conv_kld_sum:
            conv_order.append(cid)
            conv_kld_sum[cid] = 0.0
            conv_base_sum[cid] = 0.0
            conv_tok_count[cid] = 0
            conv_domain[cid] = "general"

        conv_kld_sum[cid] += float(np.sum(arr_f))
        if b_arr_f is not None:
            conv_base_sum[cid] += float(np.sum(b_arr_f))
        conv_tok_count[cid] += int(arr_f.size)
        if _infer_row_domain(row) == "tools":
            conv_domain[cid] = "tools"

    valid_cids = [cid for cid in conv_order if conv_tok_count[cid] > 0]
    if not valid_cids:
        raise ValueError("No finite per-token KLD values found across trace_rows")

    kld_sums = np.asarray([conv_kld_sum[c] for c in valid_cids], dtype=np.float64)
    tok_counts = np.asarray([conv_tok_count[c] for c in valid_cids], dtype=np.float64)
    base_sums = (
        np.asarray([conv_base_sum[c] for c in valid_cids], dtype=np.float64)
        if row_base is not None
        else None
    )
    domains = [conv_domain[c] for c in valid_cids]

    overall = _cluster_bootstrap_summary(
        kld_sums, tok_counts, base_sums, n_boot=n_boot, seed=seed
    )

    def _subset(indices: list[int], sub_seed: int) -> dict[str, Any]:
        if not indices:
            return _cluster_bootstrap_summary(
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64) if base_sums is not None else None,
                n_boot=n_boot,
                seed=sub_seed,
            )
        arr_i = np.asarray(indices, dtype=np.int64)
        return _cluster_bootstrap_summary(
            kld_sums[arr_i],
            tok_counts[arr_i],
            base_sums[arr_i] if base_sums is not None else None,
            n_boot=n_boot,
            seed=sub_seed,
        )

    tools_idx = [i for i, d in enumerate(domains) if d == "tools"]
    general_idx = [i for i, d in enumerate(domains) if d != "tools"]
    lt512_idx = [i for i, c in enumerate(tok_counts) if c < 512.0]
    ge512_idx = [i for i, c in enumerate(tok_counts) if c >= 512.0]

    result: dict[str, Any] = dict(overall)
    result["by_domain"] = {
        "tools": _subset(tools_idx, seed + 101),
        "general": _subset(general_idx, seed + 102),
    }
    result["by_length"] = {
        "lt_512": _subset(lt512_idx, seed + 201),
        "ge_512": _subset(ge512_idx, seed + 202),
    }
    return result


def compute_hm_flip_from_logits(
    ref_logits: torch.Tensor | np.ndarray,
    cand_logits: torch.Tensor | np.ndarray,
    *,
    margin: float = 0.20,
    chunk_size: int = 2048,
) -> dict[str, Any]:
    """Canonical High-Margin Flip metric: (top1_p - top2_p) > margin and argmax(ref) != argmax(cand).

    Processes arbitrary (..., V) logit tensors in chunks so large vocabularies and long-context
    suites (wiki2, owt, selfgen, long_8k) share one identical implementation without OOM.
    """
    t_ref = ref_logits if isinstance(ref_logits, torch.Tensor) else torch.as_tensor(ref_logits)
    t_cand = cand_logits if isinstance(cand_logits, torch.Tensor) else torch.as_tensor(cand_logits)
    if t_ref.shape != t_cand.shape or t_ref.numel() == 0:
        raise ValueError(
            f"ref_logits {tuple(t_ref.shape)} and cand_logits {tuple(t_cand.shape)} "
            "must match and be non-empty"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    vocab = int(t_ref.shape[-1])
    z_ref = t_ref.detach().reshape(-1, vocab)
    z_cand = t_cand.detach().reshape(-1, vocab)
    n_tokens = int(z_ref.shape[0])
    m_thr = float(margin)

    top1_flips = 0
    hm_flips = 0
    hm_total = 0

    with torch.no_grad():
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            r_c = z_ref[start:end].to(torch.float32)
            c_c = z_cand[start:end].to(torch.float32)
            p_ref = F.softmax(r_c, dim=-1)
            if vocab >= 2:
                top_vals, top_idx = torch.topk(p_ref, k=2, dim=-1)
                p_margin = top_vals[:, 0] - top_vals[:, 1]
                arg_ref = top_idx[:, 0]
            else:
                p_margin = p_ref[:, 0]
                arg_ref = torch.zeros(end - start, dtype=torch.long, device=p_ref.device)
            arg_cand = c_c.argmax(dim=-1)
            is_flip = arg_ref != arg_cand
            is_hm = p_margin > m_thr

            top1_flips += int(is_flip.sum().item())
            hm_total += int(is_hm.sum().item())
            hm_flips += int((is_flip & is_hm).sum().item())

    return {
        "top1_flips": int(top1_flips),
        "hm_flips": int(hm_flips),
        "hm_total": int(hm_total),
        "tokens": int(n_tokens),
        "margin": m_thr,
        "top1_flip_rate": float(top1_flips / n_tokens) if n_tokens > 0 else 0.0,
        "high_margin_flip_rate": float(hm_flips / hm_total) if hm_total > 0 else 0.0,
        "high_margin_frac": float(hm_total / n_tokens) if n_tokens > 0 else 0.0,
    }


def _extract_v1_targets(
    targets: Mapping[str, Any],
    suite: str,
) -> list[float] | None:
    if suite in targets and targets[suite] is not None:
        raw = targets[suite]
        if isinstance(raw, Mapping):
            vals = [float(v) for v in raw.values() if v is not None]
            return vals if vals else None
        if isinstance(raw, (list, tuple)):
            vals = [float(v) for v in raw if v is not None]
            return vals if vals else None
        return [float(raw)]

    v1_builds = targets.get("v1_builds")
    if isinstance(v1_builds, Mapping):
        vals = []
        for build_scores in v1_builds.values():
            if isinstance(build_scores, Mapping) and suite in build_scores and build_scores[suite] is not None:
                vals.append(float(build_scores[suite]))
        if vals:
            return vals
    return None


def _get_target_scalar(targets: Mapping[str, Any], *keys: str) -> float | None:
    for k in keys:
        if k in targets and targets[k] is not None:
            return float(targets[k])
    return None


def evaluate_release_tier(
    scores: Mapping[str, Any],
    targets: Mapping[str, Any],
    *,
    wiki_slack: float = 0.02,
    selfgen_slack: float = 0.03,
) -> dict[str, Any]:
    """Evaluate automated release tier verdict under the pre-registered release rule.

    - FULL PASS: wiki2 < target_wiki2 AND selfgen < target_selfgen AND all other suites
      (owt, long_8k, hm_flip) beat both v1 builds AND all gates pass.
    - UNIFIED PASS: wiki2 <= target_wiki2 * (1 + wiki_slack) AND
      selfgen <= target_selfgen * (1 + selfgen_slack) AND selfgen_ci_low <= target_selfgen AND
      all other suites beat both v1 builds AND all gates pass.
    - FAIL: anything else, with exact list of failing conditions and deltas vs targets/ceilings.
    """
    t_wiki2 = _get_target_scalar(targets, "wiki2", "target_wiki2")
    t_selfgen = _get_target_scalar(targets, "selfgen", "target_selfgen")
    if t_wiki2 is None or not math.isfinite(t_wiki2):
        raise ValueError("targets must define finite 'wiki2' (or 'target_wiki2')")
    if t_selfgen is None or not math.isfinite(t_selfgen):
        raise ValueError("targets must define finite 'selfgen' (or 'target_selfgen')")

    w_slack = float(wiki_slack)
    s_slack = float(selfgen_slack)
    wiki2_ceiling = t_wiki2 * (1.0 + w_slack)
    selfgen_ceiling = t_selfgen * (1.0 + s_slack)

    s_wiki2 = float(scores["wiki2"]) if scores.get("wiki2") is not None else None
    s_selfgen = float(scores["selfgen"]) if scores.get("selfgen") is not None else None
    s_ci_low = (
        float(scores["selfgen_ci_low"]) if scores.get("selfgen_ci_low") is not None else None
    )

    deltas: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    common_failures: list[str] = []
    full_only_misses: list[str] = []
    unified_failures: list[str] = []

    if s_wiki2 is None or not math.isfinite(s_wiki2):
        checks["wiki2_full"] = False
        checks["wiki2_unified"] = False
        common_failures.append("missing or non-finite score for wiki2")
    else:
        deltas["wiki2"] = {
            "score": s_wiki2,
            "target": t_wiki2,
            "ceiling": wiki2_ceiling,
            "delta_vs_target": s_wiki2 - t_wiki2,
            "rel_delta_vs_target": (s_wiki2 - t_wiki2) / max(abs(t_wiki2), 1e-12),
            "delta_vs_ceiling": s_wiki2 - wiki2_ceiling,
        }
        checks["wiki2_full"] = s_wiki2 < t_wiki2
        checks["wiki2_unified"] = s_wiki2 <= wiki2_ceiling + 1e-15
        if not checks["wiki2_full"]:
            full_only_misses.append(
                f"wiki2 {s_wiki2:.6f} >= target {t_wiki2:.6f} (delta={s_wiki2 - t_wiki2:+.6f})"
            )
        if not checks["wiki2_unified"]:
            unified_failures.append(
                f"wiki2 {s_wiki2:.6f} > ceiling {wiki2_ceiling:.6f} "
                f"(+{w_slack * 100:.1f}%, delta={s_wiki2 - wiki2_ceiling:+.6f})"
            )

    if s_selfgen is None or not math.isfinite(s_selfgen):
        checks["selfgen_full"] = False
        checks["selfgen_unified"] = False
        common_failures.append("missing or non-finite score for selfgen")
    else:
        deltas["selfgen"] = {
            "score": s_selfgen,
            "target": t_selfgen,
            "ceiling": selfgen_ceiling,
            "delta_vs_target": s_selfgen - t_selfgen,
            "rel_delta_vs_target": (s_selfgen - t_selfgen) / max(abs(t_selfgen), 1e-12),
            "delta_vs_ceiling": s_selfgen - selfgen_ceiling,
        }
        checks["selfgen_full"] = s_selfgen < t_selfgen
        checks["selfgen_unified"] = s_selfgen <= selfgen_ceiling + 1e-15
        if not checks["selfgen_full"]:
            full_only_misses.append(
                f"selfgen {s_selfgen:.6f} >= target {t_selfgen:.6f} "
                f"(delta={s_selfgen - t_selfgen:+.6f})"
            )
        if not checks["selfgen_unified"]:
            unified_failures.append(
                f"selfgen {s_selfgen:.6f} > ceiling {selfgen_ceiling:.6f} "
                f"(+{s_slack * 100:.1f}%, delta={s_selfgen - selfgen_ceiling:+.6f})"
            )

    if s_ci_low is None or not math.isfinite(s_ci_low):
        checks["selfgen_ci_low_unified"] = False
        unified_failures.append("missing or non-finite selfgen_ci_low for UNIFIED PASS")
    else:
        deltas["selfgen_ci_low"] = {
            "score": s_ci_low,
            "target": t_selfgen,
            "delta_vs_target": s_ci_low - t_selfgen,
        }
        checks["selfgen_ci_low_unified"] = s_ci_low <= t_selfgen + 1e-15
        if not checks["selfgen_ci_low_unified"]:
            unified_failures.append(
                f"selfgen_ci_low {s_ci_low:.6f} > target {t_selfgen:.6f} "
                f"(delta={s_ci_low - t_selfgen:+.6f})"
            )

    other_ok = True
    for suite in _OTHER_SUITES:
        v1_vals = _extract_v1_targets(targets, suite)
        s_val = float(scores[suite]) if scores.get(suite) is not None else None
        if v1_vals is None or len(v1_vals) == 0:
            checks[f"{suite}_beats_v1"] = False
            other_ok = False
            common_failures.append(f"missing v1 comparison target for {suite}")
            continue
        if s_val is None or not math.isfinite(s_val):
            checks[f"{suite}_beats_v1"] = False
            other_ok = False
            common_failures.append(f"missing or non-finite score for {suite}")
            continue
        v1_best = min(v1_vals)
        beats_all = all(s_val < v for v in v1_vals)
        checks[f"{suite}_beats_v1"] = beats_all
        deltas[suite] = {
            "score": s_val,
            "v1_values": v1_vals,
            "v1_best": v1_best,
            "delta_vs_v1_best": s_val - v1_best,
        }
        if not beats_all:
            other_ok = False
            common_failures.append(
                f"{suite} {s_val:.6f} did not beat all v1 builds {v1_vals} "
                f"(delta_vs_best={s_val - v1_best:+.6f})"
            )

    gates_ok = True
    gates_map = scores.get("gates")
    if isinstance(gates_map, Mapping):
        for g_name, g_pass in gates_map.items():
            ok = bool(g_pass)
            checks[f"gate_{g_name}"] = ok
            if not ok:
                gates_ok = False
                common_failures.append(f"gate failed: {g_name}")
    if "gates_passed" in scores and not bool(scores["gates_passed"]):
        gates_ok = False
        common_failures.append("gate failed: gates_passed is False")
    checks["all_gates_pass"] = gates_ok

    full_pass = (
        checks["wiki2_full"] and checks["selfgen_full"] and other_ok and gates_ok
    )
    unified_pass = (
        checks["wiki2_unified"]
        and checks["selfgen_unified"]
        and checks["selfgen_ci_low_unified"]
        and other_ok
        and gates_ok
    )

    if full_pass:
        tier = "FULL PASS"
        failing_conditions: list[str] = []
    elif unified_pass:
        tier = "UNIFIED PASS"
        failing_conditions = []
    else:
        tier = "FAIL"
        failing_conditions = list(common_failures) + list(unified_failures)

    return {
        "tier": tier,
        "passed": tier in ("FULL PASS", "UNIFIED PASS"),
        "wiki_slack": w_slack,
        "selfgen_slack": s_slack,
        "ceilings": {
            "wiki2": wiki2_ceiling,
            "selfgen": selfgen_ceiling,
        },
        "checks": checks,
        "deltas": deltas,
        "failing_conditions": failing_conditions,
        "full_pass_misses": full_only_misses,
    }
