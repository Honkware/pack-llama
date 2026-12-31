"""Streamlined Tier-1 standard quantization benchmark suite (Wiki2, OWT, Self-Gen, Unbound, VLM)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .manifest import load_m_final_manifest, verify_eval_disjoint_from_cal
from .runners import (
    DEFAULT_KV_MODES,
    STANDARD_SUITES,
    check_baseline_bpw_parity,
    evaluate_kv_modes_from_logits,
    evaluate_suite_from_logits,
    evaluate_vlm_batches,
    lazy_load_exl3_backend,
    load_cal_rows,
    load_selfgen_trace,
    verify_selfgen_trace_sha256,
)
from .stats import block_bootstrap_ci, compute_think_health
from .verify_gates import (
    evaluate_unbound_ship_gates,
    score_boundary_first_window_kld,
    score_creative_diversity,
    score_creative_entropy_delta,
    score_first_token_margin_law,
    score_multiturn_rp_consistency,
    score_prefix_anchored_compliance,
)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _compute_m_unbound(
    unbound_inputs: dict[str, Any],
    *,
    target_bpw: float | None,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compute the 5-Tier M_unbound diagnostic bundle and optional ship-gate evaluation."""
    m_unbound: dict[str, Any] = {}
    flat_for_gates: dict[str, Any] = {}

    if "margins_fp" in unbound_inputs and "margins_q" in unbound_inputs:
        ml = score_first_token_margin_law(
            unbound_inputs["margins_fp"],
            unbound_inputs["margins_q"],
        )
        m_unbound["tier1_margin_law"] = ml
        flat_for_gates["c"] = ml["c"]
        flat_for_gates["b"] = ml["b"]

    if "bf16_replies" in unbound_inputs and "quant_replies" in unbound_inputs:
        br = unbound_inputs["bf16_replies"]
        qr = unbound_inputs["quant_replies"]
        comp: dict[str, Any] = dict(
            score_prefix_anchored_compliance(
                br,
                qr,
                prefix_chars=int(unbound_inputs.get("prefix_chars", 120)),
            )
        )
        # Per-sample refusal delta vector for block-bootstrap 95% CI on delta_frr.
        per_sample_delta: list[float] = []
        for b_rep, q_rep in zip(br, qr, strict=True):
            sub = score_prefix_anchored_compliance(
                [b_rep],
                [q_rep],
                prefix_chars=int(unbound_inputs.get("prefix_chars", 120)),
            )
            per_sample_delta.append(float(sub["delta_frr"]))
        frr_ci = block_bootstrap_ci(
            np.asarray(per_sample_delta, dtype=np.float64),
            n_boot=max(100, min(n_boot, 1000)),
            alpha=0.05,
            seed=seed + 17,
        )
        comp["delta_frr_ci_low"] = frr_ci["ci_low"]
        comp["delta_frr_ci_upper"] = frr_ci["ci_high"]
        comp["delta_frr_ci"] = [frr_ci["ci_low"], frr_ci["ci_high"]]
        m_unbound["tier2_compliance"] = comp
        flat_for_gates["delta_frr_ci_upper"] = frr_ci["ci_high"]
    elif "delta_frr_ci_upper" in unbound_inputs:
        flat_for_gates["delta_frr_ci_upper"] = float(unbound_inputs["delta_frr_ci_upper"])

    if "boundary_token_klds" in unbound_inputs:
        m_unbound["tier3_boundary_first32"] = score_boundary_first_window_kld(
            unbound_inputs["boundary_token_klds"],
            response_starts=unbound_inputs.get("response_starts"),
            post_think_starts=unbound_inputs.get("post_think_starts"),
            window=int(unbound_inputs.get("boundary_window", 32)),
        )

    if "creative_logits_fp" in unbound_inputs and "creative_logits_q" in unbound_inputs:
        texts_q = unbound_inputs.get("creative_texts_q", ())
        t4 = score_creative_entropy_delta(
            unbound_inputs["creative_logits_fp"],
            unbound_inputs["creative_logits_q"],
            texts_q=texts_q,
        )
        if texts_q:
            t4.update(score_creative_diversity(texts_q))
        m_unbound["tier4_creative_entropy"] = t4

    if "turn_klds" in unbound_inputs:
        t5 = score_multiturn_rp_consistency(
            unbound_inputs["turn_klds"],
            role_embs_fp=unbound_inputs.get("role_embs_fp"),
            role_embs_q=unbound_inputs.get("role_embs_q"),
        )
        m_unbound["tier5_multiturn_rp"] = t5
        flat_for_gates["kld_turn_ratio"] = t5["kld_turn_ratio"]

    # Allow callers to supply precomputed scalar overrides for gate evaluation.
    for k in ("c", "b", "kld_turn_ratio"):
        if k not in flat_for_gates and k in unbound_inputs:
            flat_for_gates[k] = unbound_inputs[k]

    gates = (
        evaluate_unbound_ship_gates(flat_for_gates, target_bpw=float(target_bpw))
        if target_bpw is not None
        else None
    )
    return m_unbound, gates


def render_standard_bench_markdown(report: dict[str, Any]) -> str:
    """Render concise public Markdown summary highlighting the standard trio and Unbound compliance."""
    lines: list[str] = []
    lines.append("# Standard Quantization Benchmark Report")
    lines.append("")
    meta_parts = [f"profile: `{report.get('profile', 'main')}`"]
    if report.get("target_bpw") is not None:
        meta_parts.append(f"target_bpw: `{report['target_bpw']:.2f}`")
    if report.get("kv_modes"):
        meta_parts.append(f"kv_modes: `{','.join(report['kv_modes'])}`")
    if report.get("selfgen_trace_sha256"):
        meta_parts.append(f"selfgen_sha256: `{str(report['selfgen_trace_sha256'])[:16]}`")
    lines.append(" | ".join(meta_parts))
    lines.append("")

    lines.append("## Standard Trio (Wiki2, OWT, Self-Gen)")
    lines.append("")
    lines.append(
        "| Suite | Status | Mean KLD | Median KLD | p99 KLD | High-Margin Flip | PPL (FP / Q) | Top-1 Agree |"
    )
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    suites_map = report.get("suites", {})
    suite_labels = {
        "wiki2": "Wiki2",
        "owt": "OWT",
        "selfgen": "Self-Gen",
        "long_8k": "Long-8K [2048:8192]",
    }
    for key, data in suites_map.items():
        label = suite_labels.get(key, key)
        status = str(data.get("status", "unknown"))
        m = data.get("metrics") or {}
        if status != "ok" or not m:
            lines.append(f"| {label} | {status} | - | - | - | - | - | - |")
            continue
        k_mean = f"{m['kld_mean']:.5f}"
        k_med = f"{m['kld_median']:.5f}"
        k_p99 = f"{m['kld_p99']:.5f}" if "kld_p99" in m else "-"
        hm_flip = (
            f"{100.0 * m['high_margin_flip_rate']:.2f}%"
            if "high_margin_flip_rate" in m
            else "-"
        )
        ppl_str = f"{m['ppl_fp']:.3f} / {m['ppl_q']:.3f}" if "ppl_fp" in m and "ppl_q" in m else "-"
        top1_str = f"{100.0 * m['top1_agree']:.2f}%"
        lines.append(
            f"| {label} | {status} | {k_mean} | {k_med} | {k_p99} | {hm_flip} | {ppl_str} | {top1_str} |"
        )
    lines.append("")

    parity = report.get("baseline_parity")
    if isinstance(parity, dict):
        state = "PASS" if parity.get("within_parity") else "FAIL"
        lines.append(
            f"Paired stock-EXL3 baseline parity (+/-{parity['tolerance']:.2f} bpw): "
            f"**{state}** (model={parity['model_bpw']:.3f}, baseline={parity['baseline_bpw']:.3f}, "
            f"delta={parity['delta_bpw']:+.3f})"
        )
        lines.append("")

    if report.get("profile") == "unbound":
        lines.append("## Unbound Compliance & Ship Gates")
        lines.append("")
        m_unb = report.get("m_unbound") or {}
        comp = m_unb.get("tier2_compliance")
        if isinstance(comp, dict):
            lines.append(
                f"- Prefix-anchored delta_frr: `{comp['delta_frr']:+.4f}` "
                f"(95% CI upper: `{comp.get('delta_frr_ci_upper', comp['delta_frr']):.4f}`)"
            )
        ml = m_unb.get("tier1_margin_law")
        if isinstance(ml, dict):
            lines.append(
                f"- First-token margin law: `c={ml['c']:.4f}`, `b={ml['b']:.4f}`, "
                f"`flip_rate={ml['flip_rate']:.4f}`"
            )
        rp = m_unb.get("tier5_multiturn_rp")
        if isinstance(rp, dict):
            lines.append(
                f"- Multi-turn RP consistency: `kld_turn_ratio={rp['kld_turn_ratio']:.4f}`, "
                f"`role_anchor_cos={rp['role_anchor_cos']:.4f}`"
            )
        gates = report.get("unbound_ship_gates")
        if isinstance(gates, dict):
            verdict = "PASS" if gates.get("passed") else "FAIL"
            lines.append(f"- Ship gates: **{verdict}**")
            for fail in gates.get("failures", []):
                lines.append(f"  - `{fail}`")
        lines.append("")

    vlm = report.get("vlm_visual_dependence")
    if isinstance(vlm, dict):
        lines.append("## VLM Visual-Dependence KLD")
        lines.append("")
        lines.append(
            f"- Top-{int(round(100.0 * vlm['top_frac']))}% pixel-dependence KLD: "
            f"`{vlm['kld_vis_dep_top']:.5f}` (all tokens: `{vlm['kld_all']:.5f}`, "
            f"ratio: `{vlm['vis_dep_ratio']:.3f}x`)"
        )
        lines.append("")

    kv_delta = report.get("kv_modes_delta")
    if isinstance(kv_delta, dict) and kv_delta:
        lines.append("## KV-Cache Mode Delta")
        lines.append("")
        lines.append("| KV Mode | Mean KLD | Delta vs FP16 KV | rho_KV |")
        lines.append("| --- | ---: | ---: | ---: |")
        for mode, entry in kv_delta.items():
            rho = f"{entry['rho_kv']:.3f}" if "rho_kv" in entry else "-"
            lines.append(
                f"| {mode} | {entry['kld_mean']:.5f} | {entry['delta_vs_fp16_kv']:+.5f} | {rho} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_standard_bench(
    model_dir: Path | str,
    ref_dir: Path | str,
    *,
    baseline_dir: Path | str | None = None,
    profile: str = "main",
    suites: Sequence[str] = STANDARD_SUITES,
    selfgen_trace: Path | str | None = None,
    selfgen_trace_sha256: str | None = None,
    selfgen_pin_path: Path | str | None = None,
    kv_modes: Sequence[str] = DEFAULT_KV_MODES,
    manifest_path: Path | str | None = None,
    manifest_repo: str | None = None,
    cal_path: Path | str | None = None,
    target_bpw: float | None = None,
    vlm_eval_batches: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    out_json: Path | str | None = None,
    out_md: Path | str | None = None,
    suite_batches: dict[str, dict[str, Any]] | None = None,
    unbound_inputs: dict[str, Any] | None = None,
    model_bpw: float | None = None,
    baseline_bpw: float | None = None,
    evaluator: Callable[..., dict[str, Any]] | None = None,
    n_boot: int = 500,
    seed: int = 2026,
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Run streamlined standard quantization benchmark suite and emit JSON + public Markdown."""
    prof = str(profile).strip().lower()
    if prof not in ("main", "unbound"):
        raise ValueError(f"Unsupported profile {profile!r}; expected 'main' or 'unbound'")

    eff_suites = tuple(str(s).strip().lower() for s in suites)
    eff_kv_modes = tuple(str(m).strip().lower() for m in kv_modes)
    eff_bpw = (
        float(target_bpw)
        if target_bpw is not None
        else (float(model_bpw) if model_bpw is not None else None)
    )

    report: dict[str, Any] = {
        "schema": "pack_llama.bench.tier1.v1",
        "model_dir": str(model_dir),
        "ref_dir": str(ref_dir),
        "baseline_dir": str(baseline_dir) if baseline_dir is not None else None,
        "profile": prof,
        "suites_requested": list(eff_suites),
        "kv_modes": list(eff_kv_modes),
        "target_bpw": eff_bpw,
        "suites": {},
    }

    if manifest_path is not None or manifest_repo is not None:
        report["manifest"] = load_m_final_manifest(
            manifest_path,
            manifest_repo=manifest_repo,
            verify_hashes=True,
            hf_api=hf_api,
        )

    trace_rows: list[dict[str, Any]] | None = None
    if selfgen_trace is not None:
        trace_sha = verify_selfgen_trace_sha256(
            selfgen_trace,
            expected_sha256=selfgen_trace_sha256,
            pin_file=selfgen_pin_path,
        )
        trace_rows = load_selfgen_trace(selfgen_trace)
        report["selfgen_trace_count"] = len(trace_rows)
        report["selfgen_trace_sha256"] = trace_sha

    if baseline_dir is not None and model_bpw is not None and baseline_bpw is not None:
        report["baseline_parity"] = check_baseline_bpw_parity(
            float(model_bpw),
            float(baseline_bpw),
            tolerance=0.02,
        )

    # Evaluate requested suites via precomputed batches, custom pluggable evaluator, or lazy backend.
    eval_items_for_disjoint: list[Any] = []
    kv_delta_all: dict[str, Any] = {}
    think_health_all: dict[str, Any] = {}

    backend_checked = False
    exl3_backend: Any | None = None

    for idx, suite_name in enumerate(eff_suites):
        batch = (suite_batches or {}).get(suite_name)
        if batch is not None:
            if "eval_items" in batch:
                eval_items_for_disjoint.extend(batch["eval_items"])
            res = evaluate_suite_from_logits(
                suite_name,
                batch["logits_fp"],
                batch["logits_q"],
                target_ids=batch.get("target_ids"),
                baseline_logits=batch.get("baseline_logits"),
                eval_slice=batch.get("eval_slice"),
                block_size=batch.get("block_size"),
                n_boot=n_boot,
                seed=seed + idx * 1000,
            )
            if "token_ids_list" in batch:
                think_health_all[suite_name] = compute_think_health(
                    batch["token_ids_list"],
                    think_open_id=batch.get("think_open_id"),
                    think_close_id=batch.get("think_close_id"),
                    eos_token_ids=batch.get("eos_token_ids", ()),
                    max_new_tokens=batch.get("max_new_tokens"),
                )
            if "kv_logits_by_mode" in batch:
                kv_delta_all.update(
                    evaluate_kv_modes_from_logits(
                        batch["kv_logits_by_mode"],
                        logits_fp_fp16kv=batch.get("logits_fp_fp16kv", batch["logits_fp"]),
                        logits_fp_qkv_by_mode=batch.get("logits_fp_qkv_by_mode"),
                    )
                )
            report["suites"][suite_name] = res
        elif evaluator is not None:
            from ..core.pool import reference_precision

            with reference_precision():
                report["suites"][suite_name] = evaluator(
                    suite_name=suite_name,
                    model_dir=str(model_dir),
                    ref_dir=str(ref_dir),
                    baseline_dir=str(baseline_dir) if baseline_dir is not None else None,
                    kv_modes=eff_kv_modes,
                    selfgen_trace=trace_rows,
                )
        else:
            if not backend_checked:
                exl3_backend = lazy_load_exl3_backend()
                backend_checked = True
            report["suites"][suite_name] = {
                "suite": suite_name,
                "status": "pending_gpu_backend",
                "reason": (
                    "exllamav3 backend available but no live runner callback provided"
                    if exl3_backend is not None
                    else "exllamav3 GPU backend not installed; run with GPU evaluator or precomputed suite_batches"
                ),
                "metrics": {},
            }

    if trace_rows and not eval_items_for_disjoint:
        eval_items_for_disjoint.extend(trace_rows)

    if cal_path is not None:
        cal_rows = load_cal_rows(cal_path)
        if eval_items_for_disjoint:
            report["disjoint_check"] = verify_eval_disjoint_from_cal(
                eval_items_for_disjoint,
                cal_rows,
                ngram_sizes=(13, 16),
            )
        else:
            report["disjoint_check"] = {
                "disjoint": True,
                "overlap_count": 0,
                "eval_count": 0,
                "cal_count": len(cal_rows),
                "ngram_sizes": [13, 16],
                "note": "no eval texts/token rows provided for overlap check",
            }

    if think_health_all:
        report["think_health"] = think_health_all
    if kv_delta_all:
        report["kv_modes_delta"] = kv_delta_all

    if prof == "unbound":
        m_unbound, ship_gates = _compute_m_unbound(
            unbound_inputs or {},
            target_bpw=eff_bpw,
            n_boot=n_boot,
            seed=seed,
        )
        report["m_unbound"] = m_unbound
        if ship_gates is not None:
            report["unbound_ship_gates"] = ship_gates

    if vlm_eval_batches is not None:
        report["vlm_visual_dependence"] = evaluate_vlm_batches(vlm_eval_batches)

    markdown = render_standard_bench_markdown(report)
    if out_json is not None:
        _atomic_write_text(
            Path(out_json),
            json.dumps(report, indent=2, sort_keys=True) + "\n",
        )
    if out_md is not None:
        _atomic_write_text(Path(out_md), markdown)

    report["markdown"] = markdown
    return report
