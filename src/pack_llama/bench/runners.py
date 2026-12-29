"""Pluggable evaluation runners for standard trio suites, KV modes, and VLM visual-dependence."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .stats import paired_mcnemar_test, summarize_logit_metrics
from .verify_gates import score_vlm_visual_dependence_kld
from .verify_metrics import kv_amplification_ratio

STANDARD_SUITES: tuple[str, ...] = ("wiki2", "owt", "selfgen")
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


def load_selfgen_trace(path: Path | str) -> list[dict[str, Any]]:
    """Load self-generated rollout trace records from JSON or JSONL."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Self-gen trace file not found: {p}")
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


def evaluate_suite_from_logits(
    suite_name: str,
    logits_fp: torch.Tensor,
    logits_q: torch.Tensor,
    *,
    target_ids: torch.Tensor | Sequence[int] | None = None,
    baseline_logits: torch.Tensor | None = None,
    block_size: int | None = None,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Score one benchmark suite from paired teacher/quant (and optional stock-EXL3) logits."""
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
