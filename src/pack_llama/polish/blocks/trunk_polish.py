"""Differentiable scale polish loop for trait-composed trunk fallback models."""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ...core.contract import (
    load_shard_map,
    patch_tensors_in_place_batched,
)
from ...core.specs import POLISH_AUTO_MAX_BPW, POLISH_HARD_DISABLE_BPW
from ..autograd import (
    chunked_skewed_fkl,
    should_run_polish,
)
from ..layer_teacher import (
    build_polish_checkpoint_state,
    emit_polish_telemetry,
    load_polish_checkpoint,
    restore_polish_checkpoint_state,
    save_polish_checkpoint,
)
from ..loss_stream import (
    align_token_weights_for_batch,
    cap_batches_for_oom,
    check_onq_rollback_gate,
    greedy_loop_rate_from_hidden,
    load_cal_token_weights,
    log_oom_ladder_step,
    onq_loss_from_hidden,
    oom_ladder_receipt,
    resolve_auto_polish_row_weights,
    resolve_onq_fraction,
    weighted_chunked_skewed_fkl,
)
from ..teacher_cache import (
    PolishOutOfMemoryError,
    find_out_of_memory,
    resolve_teacher_cache_path,
)
from .hyper_residual import PerLayerEmbeddingBlock, _FallbackCompressedLinear
from .linear_attn import _HAS_FLA_AUTOGRAD, _build_rope_tables
from .trunk_builder import (
    _backup_shard_tensors,
    _build_trait_runner_from_shards,
    _chunked_kl_tokens,
    _collect_exl3_pre_head_hiddens,
    _load_cpu_ple_embeddings,
    _load_teacher_cache_any,
    _resolve_trait_runtime_batching,
    _restore_shard_tensors,
    _snap_fp16_local,
    _stats_from_kls,
    evaluate_engine_gate,
    evaluate_step0_parity,
    parse_trait_trunk_config,
)


def run_trait_trunk_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    steps: int = 24,
    dense_lr: float = 1.2e-3,
    expert_lr: float = 4.0e-4,
    norm_lr: float = 3.0e-4,
    warmup_steps: int = 4,
    grad_accum: int = 4,
    anchor_wd: float = 1e-3,
    eval_every: int = 8,
    val_eval_limit: int = 8,
    alpha: float = 0.1,
    chunk_size: int = 8192,
    shuffle_seed: int = 2026,
    force: bool = False,
    ulp_snap: bool = True,
    slice_cols: int = 2048,
    teacher_cache_path: Path | str | None = None,
    device: str | torch.device | None = None,
    multi_gpu: bool = True,
    output_multiplier: float | None = None,
    final_logit_softcapping: float | None = None,
    parity_max_rel_err: float = 0.25,
    parity_min_cos_sim: float = 0.98,
    engine_min_improve_ratio: float = 0.998,
    engine_max_p99_ratio: float = 1.02,
    compressed_linear_cls: type[nn.Module] | None = None,
    collect_teacher_fn: Callable[
        [Path, Sequence[torch.Tensor], Sequence[torch.Tensor], torch.device],
        tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float],
    ]
    | None = None,
    exl3_hidden_fn: Callable[
        [Path, Sequence[torch.Tensor], torch.device], tuple[list[torch.Tensor], torch.Tensor | None]
    ]
    | None = None,
    ple_embeddings: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    use_checkpoint: bool = True,
    micro_batch_size: int | None = None,
    checkpoint_stride: int | None = None,
    use_grouped_moe: bool | None = None,
    token_weights: list[torch.Tensor] | None = None,
    cal_data_path: Path | str | None = None,
    row_pool_labels: Sequence[str] | None = None,
    auto_polish_mix: bool = True,
    polish_onpolicy_frac: float | None = None,
    disable_onq: bool = False,
    polish_ckpt_path: Path | str | None = None,
    polish_resume: bool = False,
    polish_ckpt_every: int = 16,
    telemetry_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Native compressed-EXL3 differentiable polish for Qwen4 / Qwen4Exp checkpoints."""
    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"skipped: polish disabled for bpw={bits:.2f} "
                f"(auto_max={POLISH_AUTO_MAX_BPW:g}, hard_disable={POLISH_HARD_DISABLE_BPW:g})"
            ),
        }
    if not train_batches or not val_batches:
        return {"applied": False, "accepted": False, "reason": "skipped: empty batches"}

    root = Path(out_dir)
    ref_path = Path(ref_dir)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = parse_trait_trunk_config(cfg_raw)
    shard_map = load_shard_map(root)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    eff_out_mult = cfg.output_multiplier if output_multiplier is None else float(output_multiplier)
    eff_softcap = (
        cfg.final_logit_softcapping
        if final_logit_softcapping is None
        else float(final_logit_softcapping)
    )
    onq_frac = resolve_onq_fraction(bits, polish_onpolicy_frac, disable_onq=disable_onq)
    eff_token_weights = token_weights
    if eff_token_weights is None and cal_data_path is not None:
        eff_token_weights = load_cal_token_weights(cal_data_path, len(train_batches))

    # 1. Load or compute teacher pre-head hidden states (<4 GB VRAM, PLE on CPU RAM).
    teacher_train: list[torch.Tensor] | None = None
    teacher_val: list[torch.Tensor] | None = None
    teacher_lm_head: torch.Tensor | None = None
    resolved_cache = resolve_teacher_cache_path(root, teacher_cache_path)
    if resolved_cache is not None and resolved_cache.is_file():
        loaded = _load_teacher_cache_any(
            resolved_cache, len(train_batches), len(val_batches), allow_prefix=True
        )
        if loaded is not None:
            teacher_train, teacher_val, teacher_lm_head = loaded
            if len(teacher_train) < len(train_batches):
                train_batches = list(train_batches[: len(teacher_train)])
                if eff_token_weights is not None:
                    eff_token_weights = list(eff_token_weights[: len(teacher_train)])
                print(
                    f"[qwen4-polish] loaded budgeted teacher cache: "
                    f"train={len(teacher_train)}, val={len(teacher_val)}",
                    flush=True,
                )

    teacher_mode = "disk_cache"
    if teacher_train is None or teacher_val is None:
        teacher_mode = "streamed"
        if collect_teacher_fn is None:
            return {
                "applied": False,
                "accepted": False,
                "reason": "qwen4_teacher_cache_missing: supply teacher_cache_path or collect_teacher_fn",
            }
        try:
            teacher_train, teacher_val, teacher_lm_head, s_mult, s_cap = collect_teacher_fn(
                ref_path, train_batches, val_batches, dev
            )
        except RuntimeError as exc:
            if find_out_of_memory(exc) is None:
                raise
            raise PolishOutOfMemoryError("teacher_cache", teacher_mode, exc) from exc
        if output_multiplier is None:
            eff_out_mult = s_mult
        if final_logit_softcapping is None:
            eff_softcap = s_cap

    # 2. Build native compressed-EXL3 Qwen4 runner (NO HF BF16 model loaded).
    def _noop_cleanup() -> None:
        return None

    ple_cleanup: Callable[[], None] = _noop_cleanup
    eff_ple_embeddings = ple_embeddings
    if cfg.ple_layer_ids and eff_ple_embeddings is None:
        eff_ple_embeddings, ple_cleanup = _load_cpu_ple_embeddings(root, cfg, device=dev)
    lin_cls = compressed_linear_cls or _FallbackCompressedLinear
    try:
        (
            embed,
            blocks,
            final_mixer,
            lm_head_w,
            trainable,
            layer_devs,
            head_dev,
            used_compressed,
        ) = _build_trait_runner_from_shards(
            root,
            cfg,
            shard_map,
            dev,
            compressed_linear_cls=lin_cls,
            slice_cols=slice_cols,
            multi_gpu=multi_gpu,
            ple_embeddings=eff_ple_embeddings,
            use_grouped_moe=use_grouped_moe,
        )
    except Exception:
        ple_cleanup()
        raise
    if teacher_lm_head is not None and "lm_head.weight" not in shard_map:
        lm_head_w = teacher_lm_head.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    rope_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(seq_len: int, r_dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, r_dev)
        if key not in rope_cache:
            rope_cache[key] = _build_rope_tables(seq_len, cfg.rotary_dim, cfg.rope_theta, r_dev)
        return rope_cache[key]

    def _build_ple_hist(ids_cpu: torch.Tensor) -> torch.Tensor:
        ctx = max(0, cfg.ngram_size - 1)
        pad = torch.full((ids_cpu.shape[0], ctx), cfg.eos_token_id, dtype=torch.long, device="cpu")
        return torch.cat((pad, ids_cpu), dim=1)

    def _forward_pre_head(
        batch: torch.Tensor,
        *,
        use_ckpt: bool,
        ckpt_stride: int = 1,
        precomputed_ple: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(
            device=layer_devs[0], dtype=torch.long
        )
        x = embed(ids).float()
        streams = x.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
        seq_len = int(ids.shape[1])

        ple_hist: torch.Tensor | None = None
        if cfg.ple_layer_ids and precomputed_ple is None:
            ple_hist = _build_ple_hist(ids.detach().cpu())

        for li, blk in enumerate(blocks):
            l_dev = layer_devs[li]
            if streams.device != l_dev:
                streams = streams.to(l_dev)
            cos, sin = _get_rope(seq_len, l_dev)
            ple_emb_li: torch.Tensor | None = None
            if blk.ple is not None:
                if precomputed_ple is not None and li in precomputed_ple:
                    ple_emb_li = precomputed_ple[li]
                elif (
                    ple_hist is not None
                    and isinstance(blk.ple, PerLayerEmbeddingBlock)
                    and blk.ple._ple_embedding_fn is not None
                ):
                    with torch.no_grad():
                        ple_emb_li = blk.ple._ple_embedding_fn(ple_hist)
            do_ckpt = bool(
                use_ckpt
                and ckpt_stride >= 1
                and (li % ckpt_stride == 0)
                and torch.is_grad_enabled()
                and streams.requires_grad
            )
            if do_ckpt:

                def _run_blk(
                    s_in: torch.Tensor,
                    _blk: nn.Module = blk,
                    _cos: torch.Tensor = cos,
                    _sin: torch.Tensor = sin,
                    _ple_emb: torch.Tensor | None = ple_emb_li,
                ) -> torch.Tensor:
                    return _blk(s_in, cos=_cos, sin=_sin, token_history=None, ple_emb=_ple_emb)

                streams = torch_checkpoint(_run_blk, streams, use_reentrant=False)
            else:
                streams = blk(
                    streams,
                    cos=cos,
                    sin=sin,
                    token_history=None if ple_emb_li is not None else ple_hist,
                    ple_emb=ple_emb_li,
                )

        if streams.device != head_dev:
            streams = streams.to(head_dev)
        return final_mixer(streams)

    # 3. Mandatory Step-0 parity gate against actual exllamav3 Model forward.
    exl3_hidden_runner = exl3_hidden_fn or _collect_exl3_pre_head_hiddens
    before_exl3_h, exl3_lm_head = exl3_hidden_runner(root, val_batches, head_dev)
    if exl3_lm_head is not None and "lm_head.weight" not in shard_map:
        lm_head_w = exl3_lm_head.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    with torch.no_grad():
        h_student_0 = _forward_pre_head(val_batches[0], use_ckpt=False)
    parity_cos_sim = float(
        F.cosine_similarity(
            h_student_0.detach().float().cpu().reshape(-1),
            before_exl3_h[0].detach().float().cpu().reshape(-1),
            dim=0,
        ).item()
    )
    parity_ok, parity_rel_err = evaluate_step0_parity(
        h_student_0,
        before_exl3_h[0],
        max_rel_err=parity_max_rel_err,
        min_cos_sim=parity_min_cos_sim,
    )
    if not parity_ok:
        ple_cleanup()
        gc.collect()
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"step0_parity_failed: rel_err={parity_rel_err:.6g} "
                f"(max={parity_max_rel_err:.6g}), cos_sim={parity_cos_sim:.6g} "
                f"(min={parity_min_cos_sim:.6g})"
            ),
            "step0_rel_err": parity_rel_err,
            "step0_cos_sim": parity_cos_sim,
            "used_compressed": used_compressed,
        }

    # Compute baseline exllamav3 engine KLD before any shard edits.
    before_eng_kls: list[torch.Tensor] = []
    with torch.no_grad():
        for idx, h_e in enumerate(before_exl3_h):
            h_t = teacher_val[idx].to(head_dev)
            before_eng_kls.append(
                _chunked_kl_tokens(
                    h_e.to(head_dev),
                    h_t,
                    lm_head_w,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                ).cpu()
            )
    before_engine_kld = _stats_from_kls(torch.cat(before_eng_kls, dim=0))
    loop_rate_before = (
        greedy_loop_rate_from_hidden(before_exl3_h, lm_head_w, chunk_size=chunk_size)
        if onq_frac > 0.0
        else 0.0
    )
    loop_rate_after = loop_rate_before

    eval_val_count = (
        min(len(val_batches), int(val_eval_limit)) if int(val_eval_limit) > 0 else len(val_batches)
    )
    eval_val_batches = val_batches[:eval_val_count]

    val_ple_cache: list[dict[int, torch.Tensor]] = []
    if cfg.ple_layer_ids:
        with torch.no_grad():
            for batch in eval_val_batches:
                ids_cpu = (
                    (batch if batch.ndim == 2 else batch.unsqueeze(0))
                    .detach()
                    .to(device="cpu", dtype=torch.long)
                )
                ple_hist = _build_ple_hist(ids_cpu)
                entry: dict[int, torch.Tensor] = {}
                for li, blk in enumerate(blocks):
                    if (
                        isinstance(blk.ple, PerLayerEmbeddingBlock)
                        and blk.ple._ple_embedding_fn is not None
                    ):
                        entry[li] = blk.ple._ple_embedding_fn(ple_hist).detach().cpu()
                val_ple_cache.append(entry)

    def _eval_runner_kld() -> dict[str, float]:
        from ...core.pool import reference_precision

        kls: list[torch.Tensor] = []
        with torch.no_grad(), reference_precision():
            for idx, batch in enumerate(eval_val_batches):
                ple_entry = val_ple_cache[idx] if idx < len(val_ple_cache) else None
                h_s = _forward_pre_head(batch, use_ckpt=False, precomputed_ple=ple_entry)
                h_t = teacher_val[idx].to(head_dev)
                kls.append(
                    _chunked_kl_tokens(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    ).cpu()
                )
        return _stats_from_kls(torch.cat(kls, dim=0))

    before_kld = _eval_runner_kld()
    best_kld = dict(before_kld)
    originals = {k: p.detach().clone() for k, p, *_ in trainable}
    best_state = {k: p.detach().clone() for k, p, *_ in trainable}

    # Optional automatic pool KL scan & Group-DRO row weighting via solve_polish_cal_mix.
    auto_polish_mix_weights: dict[str, float] | None = None
    row_weights: torch.Tensor | None = None
    if auto_polish_mix and row_pool_labels is not None and len(row_pool_labels) > 0:
        eff_labels = [str(lbl) for lbl in row_pool_labels[: len(train_batches)]]
        if len(eff_labels) == len(train_batches):
            scan_limit = min(len(train_batches), 64)
            scan_step = max(1, len(train_batches) // scan_limit)
            scan_indices = list(range(0, len(train_batches), scan_step))[:scan_limit]
            pool_kl_sums: dict[str, float] = {}
            pool_kl_cnts: dict[str, int] = {}
            with torch.no_grad():
                for s_idx in scan_indices:
                    h_s = _forward_pre_head(train_batches[s_idx], use_ckpt=False)
                    h_t = teacher_train[s_idx].to(head_dev)
                    tok_kl = _chunked_kl_tokens(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    )
                    lbl = eff_labels[s_idx]
                    pool_kl_sums[lbl] = pool_kl_sums.get(lbl, 0.0) + float(tok_kl.mean().item())
                    pool_kl_cnts[lbl] = pool_kl_cnts.get(lbl, 0) + 1
            pool_kl_gaps = {
                lbl: pool_kl_sums[lbl] / float(pool_kl_cnts[lbl]) for lbl in pool_kl_sums
            }
            row_weights, auto_polish_mix_weights = resolve_auto_polish_row_weights(
                pool_kl_gaps, eff_labels
            )
            print(
                f"[qwen4-polish] auto_polish_mix weights={auto_polish_mix_weights}",
                flush=True,
            )

    # 4. Split AdamW param groups: dense svh, routed expert svh, norms (routers & HC projections frozen).
    dense_params = [p for _, p, _, _, is_rel, g in trainable if is_rel and g == "dense"]
    expert_params = [p for _, p, _, _, is_rel, g in trainable if is_rel and g == "expert"]
    norm_params = [p for _, p, _, _, is_rel, g in trainable if (not is_rel) and g == "norm"]

    param_groups: list[dict[str, Any]] = []
    if dense_params:
        param_groups.append({"params": dense_params, "lr": float(dense_lr)})
    if expert_params:
        param_groups.append({"params": expert_params, "lr": float(expert_lr)})
    if norm_params:
        param_groups.append({"params": norm_params, "lr": float(norm_lr)})
    if not param_groups:
        val_ple_cache.clear()
        ple_cleanup()
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: no trainable Qwen4 svh or norm parameters found",
            "step0_rel_err": parity_rel_err,
        }

    t_start = time.monotonic()
    total_steps = max(1, int(steps))
    accum = max(1, int(grad_accum))
    ev_every = max(1, int(eval_every))
    log_every = max(1, min(8, total_steps))
    cur_mbs, cur_stride = _resolve_trait_runtime_batching(
        dev, accum, micro_batch_size, checkpoint_stride, use_checkpoint
    )
    used_grouped_moe = any(
        getattr(getattr(blk, "mlp", None), "grouped_experts", None) is not None for blk in blocks
    )
    print(
        f"[qwen4-polish] start arch={cfg.arch} params={len(trainable)} "
        f"compressed={used_compressed} steps={total_steps} accum={accum} "
        f"mbs={cur_mbs} ckpt_stride={cur_stride} fla={int(_HAS_FLA_AUTOGRAD)} "
        f"grouped_moe={int(used_grouped_moe)} "
        f"val={eval_val_count}/{len(val_batches)} step0_rel={parity_rel_err:.4f} step0_cos={parity_cos_sim:.5f} "
        f"before_eng={before_engine_kld['mean']:.5f} (p99={before_engine_kld['p99']:.5f}) "
        f"before_run={before_kld['mean']:.5f}",
        flush=True,
    )

    all_cuda = dev.type == "cuda" and all(p.is_cuda for _, p, *_ in trainable)
    if all_cuda:
        try:
            opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, fused=True)
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, foreach=None)
    else:
        opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, foreach=None)
    wu = max(0, min(int(warmup_steps), total_steps - 1))

    def _lr_lambda(s: int) -> float:
        if wu > 0 and s < wu:
            return float(s + 1) / float(wu)
        prog = float(s - wu) / float(max(1, total_steps - wu))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    n_train = len(train_batches)
    g_shuf = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
    train_order = torch.randperm(n_train, generator=g_shuf).tolist()
    cursor = 0
    losses: list[float] = []
    # Keep EMA grads on each parameter's own device to avoid 30k+ blocking D2H copies per step.
    ema_grads: dict[str, torch.Tensor] = {}
    ema_start = max(0, total_steps - 8)
    ema_decay = 0.8
    oom_ladder: list[str] = []

    def _oom_receipt() -> dict[str, Any]:
        return oom_ladder_receipt(
            oom_ladder,
            ckpt_stride=cur_stride,
            mbs=cur_mbs,
            lm_head_w=lm_head_w,
            batches=train_batches,
        )

    start_step = 0
    best_step = 0
    val_history_trait: list[dict[str, Any]] = []
    if polish_resume and polish_ckpt_path is not None:
        ckpt = load_polish_checkpoint(polish_ckpt_path)
        if ckpt is not None:
            start_step, cursor, best_step = restore_polish_checkpoint_state(
                ckpt,
                trainable=trainable,
                opt=opt,
                sched=sched,
                best_kld=best_kld,
                best_state=best_state,
                oom_ladder=oom_ladder,
                losses=losses,
                val_history=val_history_trait,
                ema_grads=ema_grads,
            )

    for step in range(start_step, total_steps):
        step_indices = [train_order[(cursor + j) % n_train] for j in range(accum)]
        while True:
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            # Group equal-seqlen samples greedily into chunks of up to cur_mbs rows.
            mb_groups: list[list[int]] = []
            by_len: dict[int, list[int]] = {}
            for i in step_indices:
                slen = int(train_batches[i].shape[-1])
                bucket = by_len.get(slen)
                if bucket is None or len(bucket) >= cur_mbs:
                    bucket = [i]
                    by_len[slen] = bucket
                    mb_groups.append(bucket)
                else:
                    bucket.append(i)
            try:
                for mb_ids in mb_groups:
                    k = len(mb_ids)
                    if k == 1:
                        x_mb = train_batches[mb_ids[0]]
                        ht_mb = teacher_train[mb_ids[0]].to(head_dev)
                        tw_mb = (
                            eff_token_weights[mb_ids[0]]
                            if (
                                eff_token_weights is not None and mb_ids[0] < len(eff_token_weights)
                            )
                            else None
                        )
                    else:
                        x_mb = torch.cat(
                            [
                                b if b.ndim == 2 else b.unsqueeze(0)
                                for b in (train_batches[i] for i in mb_ids)
                            ],
                            dim=0,
                        )
                        ht_mb = torch.cat(
                            [
                                t if t.ndim == 3 else t.unsqueeze(0)
                                for t in (teacher_train[i] for i in mb_ids)
                            ],
                            dim=0,
                        ).to(head_dev)
                        tw_parts: list[torch.Tensor] = []
                        has_any_tw = False
                        for i in mb_ids:
                            row_len = int(train_batches[i].shape[-1])
                            if eff_token_weights is not None and i < len(eff_token_weights):
                                has_any_tw = True
                                w_row = align_token_weights_for_batch(
                                    eff_token_weights[i], row_len, torch.device("cpu")
                                )
                                assert w_row is not None
                                tw_parts.append(w_row)
                            else:
                                tw_parts.append(torch.ones((row_len,), dtype=torch.float32))
                        tw_mb = torch.cat(tw_parts, dim=0) if has_any_tw else None
                    h_s = _forward_pre_head(
                        x_mb,
                        use_ckpt=use_checkpoint,
                        ckpt_stride=cur_stride,
                    )
                    if tw_mb is not None:
                        off_loss = weighted_chunked_skewed_fkl(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            tw_mb,
                            alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                    else:
                        off_loss = chunked_skewed_fkl(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                    if onq_frac > 0.0:
                        onq_loss = onq_loss_from_hidden(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            onq_frac=onq_frac,
                            skew_alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                        kl_loss = (1.0 - onq_frac) * off_loss + onq_frac * onq_loss
                    else:
                        kl_loss = off_loss
                    row_w = (
                        sum(float(row_weights[i].item()) for i in mb_ids) / float(max(1, k))
                        if row_weights is not None
                        else 1.0
                    )
                    weight = (float(k) / float(accum)) * row_w
                    (kl_loss * weight).backward()
                    step_loss += float(kl_loss.detach().item()) * weight
                break
            except torch.cuda.OutOfMemoryError as exc:
                opt.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_mbs > 1 or cur_stride > 1:
                    if cur_mbs > 1:
                        action = f"mbs {cur_mbs}->{cur_mbs // 2}"
                        oom_ladder.append(f"step={step + 1} {action}")
                        cur_mbs = max(1, cur_mbs // 2)
                    else:
                        action = f"ckpt_stride {cur_stride}->1"
                        oom_ladder.append(f"step={step + 1} {action}")
                        cur_stride = 1
                    rc = _oom_receipt()
                    log_oom_ladder_step(rc)
                    emit_polish_telemetry(
                        telemetry_cb, "polish_oom_step", {"step": step + 1, "action": action, **rc}
                    )
                    print(
                        f"[qwen4-polish] OOM at step={step + 1}; retrying with "
                        f"mbs={cur_mbs} ckpt_stride={cur_stride}",
                        flush=True,
                    )
                    continue
                capped_b, capped_tw, capped_th, n_cap = cap_batches_for_oom(
                    train_batches,
                    max_seq_len=4096,
                    token_weights=eff_token_weights,
                    teacher_hiddens=teacher_train,
                )
                if n_cap > 0:
                    train_batches = capped_b
                    eff_token_weights = capped_tw
                    if capped_th is not None:
                        teacher_train = capped_th
                    action = f"row cap 4096 on {n_cap} rows"
                    oom_ladder.append(f"step={step + 1} {action}")
                    rc = _oom_receipt()
                    log_oom_ladder_step(rc)
                    emit_polish_telemetry(
                        telemetry_cb, "polish_oom_step", {"step": step + 1, "action": action, **rc}
                    )
                    continue
                raise PolishOutOfMemoryError("train", teacher_mode, exc) from exc
        cursor += accum

        if anchor_wd > 0.0:
            with torch.no_grad():
                by_dev: dict[
                    torch.device, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]
                ] = {}
                for key, p, *_ in trainable:
                    if p.grad is None:
                        continue
                    g_l, p_l, o_l = by_dev.setdefault(p.device, ([], [], []))
                    g_l.append(p.grad)
                    p_l.append(p.detach())
                    o_l.append(originals[key])
                for g_l, p_l, o_l in by_dev.values():
                    diff_l = torch._foreach_sub(p_l, o_l)
                    torch._foreach_add_(g_l, diff_l, alpha=float(anchor_wd))

        if ulp_snap and step >= ema_start:
            with torch.no_grad():
                upd_by_dev: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
                for key, p, _, dt, is_rel, _ in trainable:
                    if is_rel and dt == torch.float16 and p.grad is not None:
                        g_cur = p.grad.detach()
                        if key in ema_grads:
                            e_l, g_l_upd = upd_by_dev.setdefault(p.device, ([], []))
                            e_l.append(ema_grads[key])
                            g_l_upd.append(g_cur.to(ema_grads[key].dtype))
                        else:
                            ema_grads[key] = g_cur.float().clone()
                for e_l, g_l_upd in upd_by_dev.values():
                    torch._foreach_mul_(e_l, ema_decay)
                    torch._foreach_add_(e_l, g_l_upd, alpha=1.0 - ema_decay)

        torch.nn.utils.clip_grad_norm_([p for _, p, *_ in trainable], max_norm=1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

        is_eval = ((step + 1) % ev_every == 0) or (step + 1 == total_steps)
        if is_eval or (step == 0) or ((step + 1) % log_every == 0):
            elapsed = time.monotonic() - t_start
            eta = (elapsed / float(step + 1)) * float(total_steps - step - 1)
            msg = (
                f"[qwen4-polish] step={step + 1}/{total_steps} loss={step_loss:.5f} "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s eta={eta:.1f}s"
            )
            if is_eval:
                cand_kld = _eval_runner_kld()
                improved = (
                    math.isfinite(cand_kld["mean"])
                    and cand_kld["mean"] < best_kld["mean"]
                    and cand_kld["p99"] <= before_kld["p99"] * engine_max_p99_ratio
                )
                if improved:
                    best_kld = dict(cand_kld)
                    best_state = {k: p.detach().clone() for k, p, *_ in trainable}
                    best_step = step + 1
                msg += (
                    f" | val_mean={cand_kld['mean']:.5f} val_med={cand_kld['med']:.5f} "
                    f"val_p99={cand_kld['p99']:.5f} best={best_kld['mean']:.5f}"
                    f"{' *' if improved else ''}"
                )
            print(msg, flush=True)

        emit_polish_telemetry(
            telemetry_cb,
            "polish_step",
            {
                "step": step + 1,
                "total_steps": total_steps,
                "loss": step_loss,
                "best_val_kld": dict(best_kld),
            },
        )
        if (
            polish_ckpt_path is not None
            and polish_ckpt_every > 0
            and (((step + 1) % int(polish_ckpt_every) == 0) or (step + 1 == total_steps))
        ):
            save_polish_checkpoint(
                polish_ckpt_path,
                build_polish_checkpoint_state(
                    trainable=trainable,
                    opt=opt,
                    sched=sched,
                    step=step + 1,
                    batch_cursor=cursor,
                    best_val_kld=best_kld,
                    best_state=best_state,
                    best_step=best_step,
                    oom_ladder=oom_ladder,
                    losses=losses,
                    val_history=val_history_trait,
                    ema_grads=ema_grads,
                ),
            )

    val_ple_cache.clear()

    with torch.no_grad():
        for key, p, *_ in trainable:
            p.copy_(best_state[key])

    # Optional gradient-guided FP16 ULP snapping for relative svh scales.
    export_updates: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for key, _p, export_fn, dt, is_rel, _ in trainable:
            row_keys = getattr(export_fn, "_row_keys", None)
            if row_keys is not None:
                eff_t = export_fn().detach().float()
                g_snap = (
                    ema_grads.get(key) if (ulp_snap and is_rel and dt == torch.float16) else None
                )
                snapped = (
                    _snap_fp16_local(eff_t, g_snap.to(eff_t.device), midpoint_band=0.5).to(dt).cpu()
                    if g_snap is not None
                    else eff_t.to(dt).cpu()
                )
                for e_idx, ek in enumerate(row_keys):
                    if ek in shard_map:
                        export_updates[ek] = snapped[e_idx].contiguous()
                continue
            if key not in shard_map:
                continue
            eff_t = export_fn().detach().float()
            g_snap = ema_grads.get(key) if (ulp_snap and is_rel and dt == torch.float16) else None
            if g_snap is not None:
                cand16 = _snap_fp16_local(eff_t, g_snap.to(eff_t.device), midpoint_band=0.5)
                export_updates[key] = cand16.to(dt).cpu()
            else:
                export_updates[key] = eff_t.to(dt).cpu()

    # 5. Mandatory post-polish actual exllamav3 engine acceptance gate with exact byte rollback.
    backup = _backup_shard_tensors(root, shard_map, list(export_updates.keys()))
    header_cache: dict[Any, Any] = {}
    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for key, val_t in export_updates.items():
        rel = shard_map[key]
        by_shard.setdefault(rel, {})[key] = val_t
    for rel, updates in by_shard.items():
        patch_tensors_in_place_batched(root / rel, updates, header_cache=header_cache)

    try:
        after_exl3_h, _ = exl3_hidden_runner(root, val_batches, head_dev)
        after_eng_kls: list[torch.Tensor] = []
        with torch.no_grad():
            for idx, h_e in enumerate(after_exl3_h):
                h_t = teacher_val[idx].to(head_dev)
                after_eng_kls.append(
                    _chunked_kl_tokens(
                        h_e.to(head_dev),
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    ).cpu()
                )
        after_engine_kld = _stats_from_kls(torch.cat(after_eng_kls, dim=0))
        accepted, reason = evaluate_engine_gate(
            before_engine_kld["mean"],
            before_engine_kld["p99"],
            after_engine_kld["mean"],
            after_engine_kld["p99"],
            min_improve_ratio=engine_min_improve_ratio,
            max_p99_ratio=engine_max_p99_ratio,
        )
        onq_gate_ok = True
        if onq_frac > 0.0:
            loop_rate_after = greedy_loop_rate_from_hidden(
                after_exl3_h, lm_head_w, chunk_size=chunk_size
            )
            if accepted:
                onq_gate_ok, onq_reason = check_onq_rollback_gate(
                    val_kld_before=before_engine_kld["mean"],
                    val_kld_after=after_engine_kld["mean"],
                    loop_rate_before=loop_rate_before,
                    loop_rate_after=loop_rate_after,
                )
                if not onq_gate_ok:
                    accepted = False
                    reason = onq_reason
    except Exception as exc:
        ple_cleanup()
        _restore_shard_tensors(root, backup)
        raise RuntimeError(
            f"Post-polish engine gate failed; restored original shards: {exc}"
        ) from exc

    if not accepted:
        _restore_shard_tensors(root, backup)

    print(
        f"[qwen4-polish] gate accepted={accepted} reason={reason} "
        f"before_eng={before_engine_kld['mean']:.5f} (p99={before_engine_kld['p99']:.5f}) "
        f"after_eng={after_engine_kld['mean']:.5f} (p99={after_engine_kld['p99']:.5f}) "
        f"patched={len(export_updates) if accepted else 0} "
        f"elapsed={time.monotonic() - t_start:.1f}s",
        flush=True,
    )
    ple_cleanup()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "arch": cfg.arch,
        "teacher_mode": teacher_mode,
        "num_params": len(trainable),
        "used_compressed": used_compressed,
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "step0_rel_err": parity_rel_err,
        "before_kld": before_kld,
        "after_kld": best_kld,
        "before_engine_kld": before_engine_kld,
        "after_engine_kld": after_engine_kld,
        "patched_keys": len(export_updates) if accepted else 0,
        "rolled_back": not accepted,
        "onq_frac": onq_frac,
        "onq_gate_ok": onq_gate_ok,
        "loop_rate_before": loop_rate_before,
        "loop_rate_after": loop_rate_after,
        "auto_polish_mix_weights": auto_polish_mix_weights,
        "used_token_weights": eff_token_weights is not None,
        **_oom_receipt(),
    }
