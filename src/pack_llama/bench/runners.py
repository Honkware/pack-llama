"""Pluggable evaluation runners for standard trio suites, KV modes, and VLM visual-dependence."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .manifest import compute_file_sha256
from .stats import paired_mcnemar_test, summarize_logit_metrics
from .verify_gates import score_vlm_visual_dependence_kld
from .verify_metrics import kv_amplification_ratio

STANDARD_SUITES: tuple[str, ...] = ("wiki2", "owt", "selfgen")
LONG_8K_SUITE: str = "long_8k"
LONG_8K_SLICE: tuple[int, int] = (2048, 8192)
EXTENDED_SUITES: tuple[str, ...] = ("wiki2", "owt", "selfgen", "long_8k")
DEFAULT_KV_MODES: tuple[str, ...] = ("fp16",)


def check_baseline_bpw_parity(
    model_bpw: float,
    baseline_bpw: float,
    *,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Check paired stock-EXL3 baseline bitrate parity within +/- tolerance bpw."""
    delta = float(model_bpw) - float(baseline_bpw)
    abs_delta = abs(delta)
    tol = float(tolerance)
    return {
        "model_bpw": float(model_bpw),
        "baseline_bpw": float(baseline_bpw),
        "delta_bpw": delta,
        "abs_delta_bpw": abs_delta,
        "tolerance": tol,
        "within_parity": abs_delta <= tol + 1e-12,
    }


def _read_pinned_sha256(pin_path: Path) -> str:
    raw = pin_path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Empty SHA-256 pin file: {pin_path}")
    if raw.startswith("{"):
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("sha256"), str):
            raise ValueError(f"Invalid SHA-256 pin JSON in {pin_path}")
        return obj["sha256"].strip().lower()
    return raw.split()[0].strip().lower()


def verify_selfgen_trace_sha256(
    path: Path | str,
    expected_sha256: str | None = None,
    *,
    pin_file: Path | str | None = None,
) -> str:
    """Compute and verify (or atomically pin) the SHA-256 digest of a self-gen trace file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Self-gen trace file not found: {p}")
    actual = compute_file_sha256(p).lower()
    if expected_sha256 is not None:
        exp = str(expected_sha256).strip().lower()
        if not exp:
            raise ValueError("expected_sha256 must be a non-empty hex digest")
        if actual != exp:
            raise ValueError(
                f"Self-gen trace SHA-256 mismatch for {p}: expected {exp}, got {actual}"
            )
    if pin_file is not None:
        pin_p = Path(pin_file).expanduser().resolve()
        if pin_p.is_file():
            pinned = _read_pinned_sha256(pin_p)
            if actual != pinned:
                raise ValueError(
                    f"Self-gen trace SHA-256 drift against pin {pin_p}: "
                    f"pinned {pinned}, got {actual}"
                )
        else:
            pin_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = pin_p.with_suffix(pin_p.suffix + ".tmp")
            payload = {"trace_file": p.name, "sha256": actual}
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, pin_p)
    return actual


def load_selfgen_trace(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    pin_file: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load self-generated rollout trace records from JSON or JSONL with optional SHA-256 check."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Self-gen trace file not found: {p}")
    if expected_sha256 is not None or pin_file is not None:
        verify_selfgen_trace_sha256(p, expected_sha256=expected_sha256, pin_file=pin_file)
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if p.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("rows"), list):
        return list(data["rows"])
    return [data]


def load_cal_rows(cal_path: Path | str) -> list[Any]:
    """Load calibration rows (token IDs or texts) from safetensors, JSON, or JSONL."""
    p = Path(cal_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Calibration file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".safetensors":
        from safetensors.torch import load_file

        tensors = load_file(str(p))
        if "input_ids" not in tensors:
            return []
        ids = tensors["input_ids"].detach().cpu()
        lengths = tensors.get("lengths")
        rows: list[list[int]] = []
        for i in range(ids.shape[0]):
            if lengths is not None:
                ln = int(lengths[i].item())
                rows.append([int(x) for x in ids[i, :ln].tolist()])
            else:
                rows.append([int(x) for x in ids[i].tolist()])
        return rows
    if suf == ".jsonl":
        return [
            json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    if suf == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("rows"), list):
            return list(obj["rows"])
        return [obj]
    raise ValueError(f"Unsupported calibration file extension: {p.suffix}")


def lazy_load_exl3_backend() -> Any | None:
    """Lazily import ExLlamaV3 only when live GPU evaluation is requested."""
    try:
        import exllamav3
    except (ImportError, OSError, RuntimeError):
        return None
    return exllamav3


def _mean_fkl_from_logits(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    zp = logits_p.detach().to(torch.float32).reshape(-1, logits_p.shape[-1])
    zq = logits_q.detach().to(torch.float32).reshape(-1, logits_q.shape[-1])
    lp_p = F.log_softmax(zp, dim=-1)
    lp_q = F.log_softmax(zq, dim=-1)
    p = torch.exp(lp_p)
    return float((p * (lp_p - lp_q)).sum(dim=-1).clamp(min=0.0).mean().item())


def slice_suite_window(
    logits_fp: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    target_ids: torch.Tensor | Sequence[int] | None = None,
    baseline_logits: torch.Tensor | None = None,
    start: int = LONG_8K_SLICE[0],
    end: int = LONG_8K_SLICE[1],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | Sequence[int] | None,
    torch.Tensor | None,
    tuple[int, int],
]:
    """Slice logits and optional targets along the sequence axis [start:end] (e.g. [2048:8192])."""
    if logits_fp.shape != logits_q.shape:
        raise ValueError(
            f"logits_fp {tuple(logits_fp.shape)} and logits_q {tuple(logits_q.shape)} must match"
        )
    if logits_fp.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (T, V) or 3D (B, T, V) logits, got shape {tuple(logits_fp.shape)}")
    seq_len = int(logits_fp.shape[-2])
    s_i = max(0, int(start))
    e_i = min(seq_len, int(end))
    if e_i <= s_i:
        raise ValueError(
            f"Empty suite slice [{s_i}:{e_i}] for sequence length {seq_len} "
            f"(requested [{start}:{end}])"
        )
    if logits_fp.ndim == 3:
        fp_s = logits_fp[:, s_i:e_i, :]
        q_s = logits_q[:, s_i:e_i, :]
        base_s = baseline_logits[:, s_i:e_i, :] if baseline_logits is not None else None
    else:
        fp_s = logits_fp[s_i:e_i, :]
        q_s = logits_q[s_i:e_i, :]
        base_s = baseline_logits[s_i:e_i, :] if baseline_logits is not None else None

    tgt_s: torch.Tensor | Sequence[int] | None = target_ids
    if target_ids is not None:
        if isinstance(target_ids, torch.Tensor):
            if target_ids.ndim == 2 and logits_fp.ndim == 3:
                tgt_s = target_ids[:, s_i:e_i]
            elif target_ids.ndim == 1 and target_ids.numel() == seq_len:
                tgt_s = target_ids[s_i:e_i]
            elif logits_fp.ndim == 3 and target_ids.numel() == int(logits_fp.shape[0]) * seq_len:
                tgt_s = target_ids.reshape(int(logits_fp.shape[0]), seq_len)[:, s_i:e_i]
        else:
            t_list = list(target_ids)
            if len(t_list) == seq_len:
                tgt_s = t_list[s_i:e_i]
            elif logits_fp.ndim == 3 and len(t_list) == int(logits_fp.shape[0]) * seq_len:
                bsz = int(logits_fp.shape[0])
                tgt_s = [
                    tok
                    for b in range(bsz)
                    for tok in t_list[b * seq_len + s_i : b * seq_len + e_i]
                ]
    return fp_s, q_s, tgt_s, base_s, (s_i, e_i)


def evaluate_suite_from_logits(
    suite_name: str,
    logits_fp: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    target_ids: torch.Tensor | Sequence[int] | None = None,
    baseline_logits: torch.Tensor | None = None,
    eval_slice: tuple[int, int] | None = None,
    block_size: int | None = None,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Score one benchmark suite from paired teacher/quant (and optional stock-EXL3) logits."""
    sname = str(suite_name).strip().lower()
    eff_slice = eval_slice
    if (
        eff_slice is None
        and sname == LONG_8K_SUITE
        and logits_fp.ndim in (2, 3)
        and int(logits_fp.shape[-2]) > LONG_8K_SLICE[0]
    ):
        eff_slice = LONG_8K_SLICE

    applied_slice: tuple[int, int] | None = None
    seq_len_full: int | None = int(logits_fp.shape[-2]) if logits_fp.ndim in (2, 3) else None
    if eff_slice is not None:
        logits_fp, logits_q, target_ids, baseline_logits, applied_slice = slice_suite_window(
            logits_fp,
            logits_q,
            target_ids=target_ids,
            baseline_logits=baseline_logits,
            start=eff_slice[0],
            end=eff_slice[1],
        )

    metrics = summarize_logit_metrics(
        logits_fp,
        logits_q,
        target_ids=target_ids,
        block_size=block_size,
        n_boot=n_boot,
        seed=seed,
    )
    result: dict[str, Any] = {
        "suite": str(suite_name),
        "status": "ok",
        "metrics": metrics,
    }
    if applied_slice is not None:
        result["eval_slice"] = [int(applied_slice[0]), int(applied_slice[1])]
        if seq_len_full is not None:
            result["seq_len_full"] = seq_len_full
    if baseline_logits is not None:
        base_metrics = summarize_logit_metrics(
            logits_fp,
            baseline_logits,
            target_ids=target_ids,
            block_size=block_size,
            n_boot=n_boot,
            seed=seed + 100,
        )
        zp = logits_fp.detach().to(torch.float32).reshape(-1, logits_fp.shape[-1])
        zq = logits_q.detach().to(torch.float32).reshape(-1, logits_q.shape[-1])
        zb = baseline_logits.detach().to(torch.float32).reshape(-1, baseline_logits.shape[-1])
        if target_ids is not None:
            ref_tok = (
                target_ids.detach().to(device=zp.device, dtype=torch.long).reshape(-1)
                if isinstance(target_ids, torch.Tensor)
                else torch.as_tensor(list(target_ids), device=zp.device, dtype=torch.long).reshape(
                    -1
                )
            )
        else:
            ref_tok = zp.argmax(dim=-1)
        correct_q = (zq.argmax(dim=-1) == ref_tok).cpu().numpy()
        correct_b = (zb.argmax(dim=-1) == ref_tok).cpu().numpy()
        result["baseline_metrics"] = base_metrics
        result["paired_vs_baseline"] = {
            "kld_mean_delta": float(metrics["kld_mean"] - base_metrics["kld_mean"]),
            "kld_mean_ratio": float(
                metrics["kld_mean"] / max(float(base_metrics["kld_mean"]), 1e-12)
            ),
            "tvd_mean_delta": float(metrics["tvd_mean"] - base_metrics["tvd_mean"]),
            "mcnemar_top1": paired_mcnemar_test(correct_q, correct_b),
        }
    return result


def evaluate_kv_modes_from_logits(
    kv_logits_by_mode: dict[str, torch.Tensor],
    *,
    logits_fp_fp16kv: torch.Tensor,
    logits_fp_qkv_by_mode: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Compute per-KV-mode KLD, delta vs FP16 KV cache, and amplification ratio rho_KV."""
    out: dict[str, Any] = {}
    kld_by_mode: dict[str, float] = {}
    for mode, z_q in kv_logits_by_mode.items():
        kld_by_mode[mode] = _mean_fkl_from_logits(logits_fp_fp16kv, z_q)

    kld_q_fp16 = kld_by_mode.get("fp16", 0.0)
    for mode, kld_q_kv in kld_by_mode.items():
        entry: dict[str, float] = {
            "kld_mean": kld_q_kv,
            "delta_vs_fp16_kv": float(kld_q_kv - kld_q_fp16),
        }
        if mode != "fp16" and logits_fp_qkv_by_mode is not None and mode in logits_fp_qkv_by_mode:
            kld_fp16_kv = _mean_fkl_from_logits(logits_fp_fp16kv, logits_fp_qkv_by_mode[mode])
            entry["kld_fp16_qkv"] = kld_fp16_kv
            entry["rho_kv"] = kv_amplification_ratio(kld_q_kv, kld_q_fp16, kld_fp16_kv)
        out[mode] = entry
    return out


def evaluate_vlm_batches(
    vlm_eval_batches: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    top_frac: float = 0.25,
) -> dict[str, Any]:
    """Aggregate VLM visual-dependence KLD over one or more paired (img, empty, quant) batches."""
    batches = [vlm_eval_batches] if isinstance(vlm_eval_batches, dict) else list(vlm_eval_batches)
    if not batches:
        raise ValueError("vlm_eval_batches must be non-empty")

    per_batch: list[dict[str, float]] = []
    for batch in batches:
        if (
            "logits_fp_img" not in batch
            or "logits_fp_empty" not in batch
            or "logits_q_img" not in batch
        ):
            raise ValueError(
                "Each VLM eval batch must contain 'logits_fp_img', 'logits_fp_empty', and 'logits_q_img'"
            )
        b_top_frac = float(batch.get("top_frac", top_frac))
        per_batch.append(
            score_vlm_visual_dependence_kld(
                batch["logits_fp_img"],
                batch["logits_fp_empty"],
                batch["logits_q_img"],
                top_frac=b_top_frac,
            )
        )

    agg_keys = (
        "kld_all",
        "kld_vis_dep_top",
        "kld_non_vis",
        "vis_dep_mean_vt",
        "vis_dep_top_vt",
        "vis_dep_ratio",
        "top1_agree_vis_dep",
    )
    summary: dict[str, Any] = {k: float(np.mean([b[k] for b in per_batch])) for k in agg_keys}
    summary["top_frac"] = float(top_frac)
    summary["n_batches"] = len(per_batch)
    summary["n_tokens"] = float(sum(b["n_tokens"] for b in per_batch))
    summary["n_vis_dep_tokens"] = float(sum(b["n_vis_dep_tokens"] for b in per_batch))
    return summary


def write_release_summary(
    out_path: Path | str,
    scores: dict[str, Any],
    targets: dict[str, Any],
    *,
    wiki_slack: float = 0.02,
    selfgen_slack: float = 0.03,
    selfgen_ci: dict[str, Any] | None = None,
    hm_flip: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate release tier verdict and atomically write a structured JSON release summary."""
    from .stats import evaluate_release_tier

    eff_scores = dict(scores)
    if (
        selfgen_ci is not None
        and "selfgen_ci_low" not in eff_scores
        and selfgen_ci.get("ci_low") is not None
    ):
        eff_scores["selfgen_ci_low"] = float(selfgen_ci["ci_low"])
    if (
        hm_flip is not None
        and "hm_flip" not in eff_scores
        and hm_flip.get("high_margin_flip_rate") is not None
    ):
        eff_scores["hm_flip"] = float(hm_flip["high_margin_flip_rate"])

    verdict = evaluate_release_tier(
        eff_scores,
        targets,
        wiki_slack=wiki_slack,
        selfgen_slack=selfgen_slack,
    )
    payload: dict[str, Any] = {
        "verdict": verdict,
        "scores": eff_scores,
        "targets": dict(targets),
    }
    if selfgen_ci is not None:
        payload["selfgen_ci"] = selfgen_ci
    if hm_flip is not None:
        payload["hm_flip"] = hm_flip
    if metadata is not None:
        payload["metadata"] = dict(metadata)

    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dest)
    return payload
