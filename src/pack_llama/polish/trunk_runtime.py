"""HF model loading, micro-batch packing, optimizer setup, and diagnostics for trunk polish."""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from typing import Any

import torch

from .loss_stream import align_token_weights_for_batch, build_onq_weights
from .surgery_hf import _find_decoder_layers
from .teacher_cache import StreamedBlockOffloader, find_out_of_memory


def load_hf_causal_or_vlm_model(
    ref_dir: Any,
    *,
    dev: torch.device,
    load_dt: torch.dtype,
    on_cpu: bool,
) -> Any:
    """Load an HF CausalLM or VLM (`AutoModelForImageTextToText` / `AutoModelForVision2Seq`)."""
    from transformers import AutoModelForCausalLM

    dmap = None if on_cpu else {"": dev}
    kw: dict[str, Any] = {
        "torch_dtype": load_dt,
        "trust_remote_code": True,
    }
    if on_cpu:
        kw["low_cpu_mem_usage"] = True
    else:
        kw["device_map"] = dmap

    def _try_load(cls_obj: Any) -> Any:
        try:
            return cls_obj.from_pretrained(str(ref_dir), attn_implementation="sdpa", **kw)
        except (TypeError, NotImplementedError):
            return cls_obj.from_pretrained(str(ref_dir), **kw)
        except ValueError as exc:
            if "unrecognized configuration class" in str(exc).lower():
                raise
            return cls_obj.from_pretrained(str(ref_dir), **kw)

    try:
        return _try_load(AutoModelForCausalLM)
    except ValueError:
        import transformers as _tf

        last_exc: Exception | None = None
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
            cls_obj = getattr(_tf, cls_name, None)
            if cls_obj is None:
                continue
            try:
                return _try_load(cls_obj)
            except ValueError as exc:
                last_exc = exc
        raise (last_exc or ValueError(f"Could not load model from {ref_dir}")) from last_exc


def get_pre_head_hidden(mdl: Any, batch: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Run HF text trunk forward and return pre-lm_head hidden states."""
    ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
    base = getattr(mdl, "model", getattr(mdl, "transformer", None))
    if base is not None:
        base = getattr(base, "language_model", base)
        out = base(input_ids=ids, use_cache=False)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
    return out.hidden_states[-1]


def setup_stream_offloader(
    teacher: Any,
    train_batches: Sequence[torch.Tensor],
    dev: torch.device,
) -> dict[str, Any]:
    """Configure and probe a `StreamedBlockOffloader` for layer-streamed trunk polish."""
    stream_blocks = _find_decoder_layers(teacher)
    if not stream_blocks:
        return {"error": "stream_layers_unsupported: could not locate decoder ModuleList"}
    base_m = getattr(teacher, "model", getattr(teacher, "transformer", None))
    base_m = getattr(base_m, "language_model", base_m) if base_m is not None else teacher
    stream_emb = teacher.get_input_embeddings()
    stream_norm = getattr(base_m, "norm", getattr(base_m, "ln_f", None))
    stream_rot = getattr(base_m, "rotary_emb", None)
    if stream_norm is not None:
        stream_norm.to(dev)
    stream_offloader = StreamedBlockOffloader(
        stream_blocks,
        dev,
        inner_tensor_attrs=("trellis", "w_unit", "weight", "q_weight"),
    )
    try:
        probe_ids = (
            train_batches[0] if train_batches[0].ndim == 2 else train_batches[0].unsqueeze(0)
        ).to("cpu")
        with torch.no_grad():
            h0 = stream_emb(probe_ids).to(dev)
            pos_ids = torch.arange(h0.shape[1], device=dev).unsqueeze(0).expand(h0.shape[0], -1)
            p_emb = stream_rot(h0, pos_ids) if stream_rot is not None else None
            stream_offloader.activate(0)
            if p_emb is not None:
                _ = stream_blocks[0](h0, position_embeddings=p_emb, use_cache=False)
            else:
                _ = stream_blocks[0](h0, use_cache=False)
            stream_offloader.evict(0)
        del h0, p_emb
    except Exception as exc:
        stream_offloader.evict_all()
        if find_out_of_memory(exc) is not None:
            raise
        return {"error": f"stream_layers_unsupported: {exc}"}
    return {
        "stream_offloader": stream_offloader,
        "stream_blocks": stream_blocks,
        "stream_emb": stream_emb,
        "stream_norm": stream_norm,
        "stream_rot": stream_rot,
    }


def build_polish_optimizer_and_scheduler(
    trainable: Sequence[tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]],
    *,
    bits: float,
    eff_lr: float,
    lr_explicit: bool,
    bitrate_lr_scale: bool,
    eff_norm_lr_mult: float,
    damp_eps: float,
    total_steps: int,
    eff_warmup: int,
    dev: torch.device,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR, float, float]:
    """Build bitrate-scaled AdamW optimizer + cosine warmup scheduler without >=4.0 bpw double-attenuation."""
    grouped_params: dict[float, list[torch.nn.Parameter]] = {}
    lr_ref_bpw = 2.5 if lr_explicit else float(bits)
    for key_p, p, _, _, is_rel, k_b, _ in trainable:
        if is_rel:
            mult = (
                min(2.0, max(0.25, 2.0 ** (-(float(k_b) - lr_ref_bpw))))
                if bitrate_lr_scale
                else 1.0
            )
            base_lr_p = eff_lr * mult
            if "norm" in key_p.lower():
                base_lr_p *= eff_norm_lr_mult
            lr_grp = round(base_lr_p, 10)
        else:
            lr_grp = eff_lr * 0.3
        grouped_params.setdefault(lr_grp, []).append(p)
    sorted_groups = sorted(grouped_params.items())
    param_groups: list[dict[str, Any]] = [{"params": ps, "lr": g_lr} for g_lr, ps in sorted_groups]
    lr_min = float(sorted_groups[0][0]) if sorted_groups else eff_lr
    lr_max = float(sorted_groups[-1][0]) if sorted_groups else eff_lr
    all_cuda = dev.type == "cuda" and all(p.is_cuda for _, p, *_ in trainable)
    opt_eps = max(1e-8, float(damp_eps))
    if all_cuda:
        try:
            opt: torch.optim.Optimizer = torch.optim.AdamW(
                param_groups, eps=opt_eps, weight_decay=0.0, fused=True
            )
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)
    else:
        opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)

    wu = max(0, min(eff_warmup, total_steps - 1))

    def _lr_lambda(s: int) -> float:
        if wu > 0 and s < wu:
            return float(s + 1) / float(wu)
        prog = float(s - wu) / float(max(1, total_steps - wu))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    return opt, sched, lr_min, lr_max


def build_bucket_micro_batch(
    grp_indices: Sequence[int],
    *,
    train_batches: Sequence[torch.Tensor],
    teacher_train: Sequence[torch.Tensor],
    eff_token_weights: Sequence[torch.Tensor] | None,
    row_weights: torch.Tensor | None,
    onq_frac: float,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]:
    """Collate a length-bucketed micro-batch with aligned token weights and fused OnQ weights."""
    if len(grp_indices) == 1:
        idx = int(grp_indices[0])
        bx = train_batches[idx]
        bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
        row_len = int(bx2.shape[-1])
        tw = (
            align_token_weights_for_batch(eff_token_weights[idx], row_len, torch.device("cpu"))
            if (eff_token_weights is not None and idx < len(eff_token_weights))
            else None
        )
        rw = float(row_weights[idx].item()) if row_weights is not None else 1.0
        return bx2, teacher_train[idx].to(dev), tw, None, rw

    picked_x: list[torch.Tensor] = []
    picked_t: list[torch.Tensor] = []
    picked_tw: list[torch.Tensor] = []
    picked_rw: list[float] = []
    has_any_tw = False
    row_len = 0
    for raw_idx in grp_indices:
        idx = int(raw_idx)
        bx = train_batches[idx]
        bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
        row_len = int(bx2.shape[-1])
        picked_x.append(bx2)
        picked_t.append(teacher_train[idx])
        if eff_token_weights is not None and idx < len(eff_token_weights):
            has_any_tw = True
            w_row = align_token_weights_for_batch(
                eff_token_weights[idx], row_len, torch.device("cpu")
            )
            assert w_row is not None
            picked_tw.append(w_row)
        else:
            picked_tw.append(torch.ones((row_len,), dtype=torch.float32))
        picked_rw.append(float(row_weights[idx].item()) if row_weights is not None else 1.0)

    sum_rw = sum(picked_rw)
    rw_uniform = all(abs(r - picked_rw[0]) <= 1e-12 for r in picked_rw)
    if has_any_tw or not rw_uniform:
        eff_w_rows: list[torch.Tensor] = []
        for w_row, rw in zip(picked_tw, picked_rw, strict=True):
            denom_r = float(w_row.sum().item())
            if denom_r > 1e-12:
                eff_w_rows.append(w_row * (rw / denom_r))
            else:
                eff_w_rows.append(torch.zeros_like(w_row))
        cat_tw: torch.Tensor | None = torch.cat(eff_w_rows, dim=0)
    else:
        cat_tw = None

    onq_w = (
        build_onq_weights(
            len(grp_indices) * row_len,
            onq_frac,
            dev,
            per_row_len=row_len,
            row_weights=picked_rw,
            token_weights=cat_tw,
        )
        if onq_frac > 0.0
        else None
    )
    return (
        torch.cat(picked_x, dim=0),
        torch.cat(picked_t, dim=0).to(dev),
        cat_tw,
        onq_w,
        sum_rw,
    )


def build_polish_diagnostics(
    *,
    bits: float,
    eff_lr: float,
    lr_min: float,
    lr_max: float,
    eff_steps: int,
    eff_eval_every: int,
    eff_anchor_wd: float,
    eff_max_med_regress: float,
    eff_max_gen_regress: float,
    best_step: int,
    val_history: Sequence[dict[str, Any]],
    before_kld: dict[str, float],
    after_kld: dict[str, float],
    rejection_stage: str,
    accepted: bool,
    reason: str,
    trainable: Sequence[tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]],
    best_state: dict[str, torch.Tensor],
    originals: dict[str, torch.Tensor],
    lm_head_polished: bool,
    ulp_snap_mode: str,
    used_token_tiled_fkl: bool,
) -> dict[str, Any]:
    """Assemble structured acceptance diagnostics and emit a concise stderr summary on rejection."""
    max_param_abs_delta = 0.0
    with torch.no_grad():
        for key, *_ in trainable:
            d_max = float((best_state[key] - originals[key]).abs().max().item())
            if d_max > max_param_abs_delta:
                max_param_abs_delta = d_max

    def _rel_pct(b_val: float, a_val: float) -> float:
        return 100.0 * (a_val - b_val) / max(abs(b_val), 1e-12)

    diagnostics: dict[str, Any] = {
        "bits": float(bits),
        "eff_lr": eff_lr,
        "lr_min": lr_min,
        "lr_max": lr_max,
        "eff_steps": eff_steps,
        "eff_eval_every": eff_eval_every,
        "eff_anchor_wd": eff_anchor_wd,
        "eff_max_med_regress": eff_max_med_regress,
        "eff_max_general_regress": eff_max_gen_regress,
        "best_step": best_step,
        "n_eval_snapshots": max(0, len(val_history) - 1),
        "n_feasible_snapshots": sum(1 for h in val_history[1:] if h.get("ok")),
        "rejection_stage": rejection_stage,
        "val_mean_delta_pct": _rel_pct(before_kld["mean"], after_kld["mean"]),
        "val_med_delta_pct": _rel_pct(before_kld["med"], after_kld["med"]),
        "val_p99_delta_pct": _rel_pct(before_kld["p99"], after_kld["p99"]),
        "max_param_abs_delta": max_param_abs_delta,
        "lm_head_polished": lm_head_polished,
        "ulp_snap_mode": ulp_snap_mode,
        "used_token_tiled_fkl": used_token_tiled_fkl,
    }
    if not accepted:
        print(
            f"[pack-llama] stage5 rejected ({rejection_stage}): {reason} | "
            f"bpw={bits:.2f} lr=[{lr_min:.2e},{lr_max:.2e}] best_step={best_step} "
            f"feasible={diagnostics['n_feasible_snapshots']}/{diagnostics['n_eval_snapshots']} "
            f"max_delta={max_param_abs_delta:.4g}",
            file=sys.stderr,
            flush=True,
        )
    return diagnostics


__all__ = [
    "build_bucket_micro_batch",
    "build_polish_diagnostics",
    "build_polish_optimizer_and_scheduler",
    "get_pre_head_hidden",
    "load_hf_causal_or_vlm_model",
    "setup_stream_offloader",
]
