"""Differentiable trunk EXL3 scale polish runner with HF surgery and trait fallback."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from .alpha_blend import (
    apply_decoupled_anchor_and_clamp,
    resolve_bitrate_polish_hparams,
    select_pareto_alpha_blend,
)
from .autograd import (
    chunked_skewed_fkl,
    clear_autograd_scratch_caches,
    evaluate_polish_rollback,
    should_run_polish,
)
from .layer_teacher import (
    build_polish_checkpoint_state,
    emit_polish_telemetry,
    load_polish_checkpoint,
    restore_polish_checkpoint_state,
    save_polish_checkpoint,
)
from .loss_stream import (
    cap_batches_for_oom,
    check_onq_rollback_gate,
    greedy_loop_rate_from_hidden,
    load_cal_token_weights,
    log_oom_ladder_step,
    oom_ladder_receipt,
    resolve_auto_polish_row_weights,
    resolve_onq_fraction,
    weighted_chunked_skewed_fkl,
)
from .surgery_hf import (
    _check_gdn_long_context_batches,
    _chunked_kl_per_token,
    _CompressedEXL3Linear,
    _enable_train_for_grad_ckpt_with_zero_dropout_guard,
    _find_decoder_layers,
    _is_gdn_dense_architecture,
    _is_lm_head_module_name,
    _is_non_text_module_name,
    set_decoder_ckpt_stride,
)
from .teacher_cache import (
    PolishOutOfMemoryError,
    StreamedBlockOffloader,
    TemporaryDeviceContext,
    _collect_streamed_teacher_pre_head,
    _plan_length_bucketed_microbatches,
    _resolve_stage5_mbs,
    _should_keep_lm_head_on_gpu,
    find_out_of_memory,
    load_shard_map,
    recommend_stage5_tuning,
    streamed_layer_stage5_step,
)
from .tiled_fkl import (
    eval_student_head_kl_per_token,
    student_head_tiled_skewed_fkl_backward,
    token_tiled_skewed_fkl,
)
from .triton_kernels import _HAS_TRITON, triton_skewed_fkl_chunk_pass2
from .trunk_runtime import (
    build_bucket_micro_batch,
    build_polish_diagnostics,
    build_polish_optimizer_and_scheduler,
    get_pre_head_hidden,
    load_hf_causal_or_vlm_model,
    setup_stream_offloader,
)
from .trunk_surgery import apply_exl3_decoder_surgery, prepare_teacher_and_cache
from .ulp_snap import apply_post_polish_ulp_snap


def run_exl3_torch_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    polish_suh: bool = True,
    polish_norms: bool = True,
    polish_bias: bool = True,
    polish_lm_head: bool = True,
    steps: int | None = None,
    lr: float | None = None,
    warmup_steps: int | None = None,
    grad_accum: int = 8,
    anchor_wd: float | None = None,
    eval_every: int | None = None,
    alpha: float = 0.1,
    chunk_size: int = 8192,
    micro_batch_size: int = 1,
    max_p99_regress: float = 0.03,
    max_med_regress: float | None = None,
    shuffle_seed: int = 42,
    force: bool = False,
    bitrate_lr_scale: bool = True,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    damp_eps: float = 1e-4,
    ulp_snap: bool = True,
    ulp_snap_use_ema: bool = True,
    ulp_snap_mode: str = "fisher_cd",
    use_token_tiled_fkl: bool = True,
    token_tile_size: int = 512,
    use_compressed_exl3: bool = True,
    stream_layers: bool = False,
    auto_teacher: str | None = None,
    slice_cols: int | None = None,
    teacher_cache_path: Path | str | None = None,
    output_multiplier: float | None = None,
    final_logit_softcapping: float | None = None,
    device: str | torch.device | None = None,
    token_weights: list[torch.Tensor] | None = None,
    cal_data_path: Path | str | None = None,
    row_pool_labels: Sequence[str] | None = None,
    auto_polish_mix: bool = True,
    polish_onpolicy_frac: float | None = None,
    disable_onq: bool = False,
    general_val_batches: list[torch.Tensor] | None = None,
    max_general_regress: float | None = None,
    alpha_blend_grid: Sequence[float] = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.0),
    max_scale_delta: float | None = None,
    max_norm_delta: float | None = None,
    norm_lr_mult: float | None = None,
    prompt_token_weight: float = 0.15,
    polish_ckpt_path: Path | str | None = None,
    polish_resume: bool = False,
    polish_ckpt_every: int = 16,
    telemetry_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Differentiable PyTorch-autograd skewed-FKL scale polish for stock EXL3 checkpoints.

    Uses compressed _CompressedEXL3Linear (EXL3BilateralAutograd) when CUDA + exllamav3_ext are
    available (4-5x lower VRAM than FP16 reconstruction), optionally streams 1 decoder block at
    a time via StreamedBlockOffloader when stream_layers=True, jointly optimizes relative FP16
    suh + svh (+ optional RMSNorm weights & biases) against exact softcap-aware log-Huber
    confidence-weighted ChunkedSkewedFKL, and patches safetensors in-place only if held-out
    per-token Mean/Med/p99 KLD improves. Dispatches Qwen4* / Qwen4Exp* checkpoints to the
    native compressed-EXL3 differentiable Qwen4 runner with mandatory dual safety gates.
    """
    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": f"skipped: polish disabled for bpw={bits:.2f}",
        }
    if not train_batches or not val_batches:
        return {"applied": False, "accepted": False, "reason": "skipped: empty batches"}

    import gc
    import sys
    from pathlib import Path

    from ..core.contract import patch_tensors_in_place_batched
    from .blocks import is_trait_trunk_architecture, run_trait_trunk_polish

    root = Path(out_dir)
    ref_path = Path(ref_dir)
    if is_trait_trunk_architecture(root) or is_trait_trunk_architecture(ref_path):
        eff_q4_slice = (
            int(slice_cols) if slice_cols is not None else int(recommend_stage5_tuning()["slice_cols"])
        )
        q4_hp = resolve_bitrate_polish_hparams(bits)
        q4_max_steps = 48 if str(mode).lower() == "deep" else 24
        return run_trait_trunk_polish(
            root, ref_path, bits=bits, train_batches=train_batches, val_batches=val_batches,
            mode=mode, steps=min(int(q4_hp["steps"] if steps is None else steps), q4_max_steps),
            warmup_steps=min(int(q4_hp["warmup_steps"] if warmup_steps is None else warmup_steps), 4),
            grad_accum=min(int(grad_accum), 4),
            anchor_wd=float(q4_hp["l2_anchor"] if anchor_wd is None else anchor_wd),
            eval_every=min(int(q4_hp["eval_every"] if eval_every is None else eval_every), 8),
            val_eval_limit=8, alpha=alpha, chunk_size=chunk_size, shuffle_seed=shuffle_seed,
            force=force, ulp_snap=ulp_snap, slice_cols=eff_q4_slice,
            teacher_cache_path=teacher_cache_path, device=device,
            output_multiplier=output_multiplier, final_logit_softcapping=final_logit_softcapping,
            compressed_linear_cls=_CompressedEXL3Linear,
            collect_teacher_fn=_collect_streamed_teacher_pre_head,
            micro_batch_size=int(micro_batch_size) if int(micro_batch_size) > 1 else None,
            token_weights=token_weights, cal_data_path=cal_data_path,
            row_pool_labels=row_pool_labels, auto_polish_mix=auto_polish_mix,
            polish_onpolicy_frac=polish_onpolicy_frac, disable_onq=disable_onq,
            polish_ckpt_path=polish_ckpt_path, polish_resume=polish_resume,
            polish_ckpt_every=polish_ckpt_every, telemetry_cb=telemetry_cb,
        )

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    load_dt = (
        torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    )
    eff_slice_cols = (
        int(slice_cols) if slice_cols is not None else int(recommend_stage5_tuning()["slice_cols"])
    )
    shard_map = load_shard_map(root)
    use_stream = bool(stream_layers)
    is_gdn_dense = _is_gdn_dense_architecture(root) or _is_gdn_dense_architecture(ref_path)
    gdn_long_ctx_ok, gdn_max_val_seqlen = _check_gdn_long_context_batches(val_batches)
    if is_gdn_dense and not gdn_long_ctx_ok:
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"gdn_dense_long_ctx_guard: max val seqlen {gdn_max_val_seqlen} < 2048; "
                "refusing short-context polish without long-context GDN validation"
            ),
            "gdn_dense": True,
            "gdn_max_val_seqlen": gdn_max_val_seqlen,
        }

    def _load_hf_model(on_cpu: bool) -> Any:
        return load_hf_causal_or_vlm_model(ref_dir, dev=dev, load_dt=load_dt, on_cpu=on_cpu)

    def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
        return get_pre_head_hidden(mdl, batch, dev)

    br_hp = resolve_bitrate_polish_hparams(bits)
    eff_steps = int(br_hp["steps"]) if steps is None else int(steps)
    eff_lr = float(br_hp["lr"]) if lr is None else float(lr)
    eff_warmup = int(br_hp["warmup_steps"]) if warmup_steps is None else int(warmup_steps)
    eff_eval_every = int(br_hp["eval_every"]) if eval_every is None else int(eval_every)
    eff_anchor_wd = float(br_hp["l2_anchor"]) if anchor_wd is None else float(anchor_wd)
    eff_max_scale_delta = (
        float(br_hp["max_scale_delta"]) if max_scale_delta is None else float(max_scale_delta)
    )
    eff_max_norm_delta = (
        float(br_hp["max_norm_delta"]) if max_norm_delta is None else float(max_norm_delta)
    )
    eff_norm_lr_mult = float(br_hp["norm_lr_mult"]) if norm_lr_mult is None else float(norm_lr_mult)
    eff_max_gen_regress = (
        float(br_hp["max_general_regress"])
        if max_general_regress is None
        else float(max_general_regress)
    )
    eff_max_med_regress = (
        (0.01 if float(bits) >= 3.75 else 0.0)
        if max_med_regress is None
        else max(0.0, float(max_med_regress))
    )

    try:
        _prep = prepare_teacher_and_cache(
            root=root,
            ref_path=ref_path,
            shard_map=shard_map,
            train_batches=train_batches,
            val_batches=val_batches,
            steps=eff_steps,
            token_weights=token_weights,
            row_pool_labels=list(row_pool_labels) if row_pool_labels is not None else None,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            teacher_cache_path=teacher_cache_path,
            use_stream=use_stream,
            dev=dev,
            load_dt=load_dt,
            load_hf_model=_load_hf_model,
            get_pre_head=_get_pre_head,
            general_val_batches=general_val_batches,
            auto_teacher=auto_teacher,
        )
    except RuntimeError as exc:
        if isinstance(exc, PolishOutOfMemoryError) or find_out_of_memory(exc) is None:
            raise
        mode_tag = auto_teacher or ("streamed" if use_stream else "resident")
        raise PolishOutOfMemoryError("teacher_cache", mode_tag, exc) from exc
    if "error" in _prep:
        return {"applied": False, "accepted": False, "reason": _prep["error"]}
    train_batches = _prep["train_batches"]
    eff_token_weights_in = _prep["eff_token_weights_in"]
    eff_row_pool_labels = _prep["eff_row_pool_labels"]
    teacher_train = _prep["teacher_train"]
    teacher_val = _prep["teacher_val"]
    teacher_general_val = _prep.get("teacher_general_val")
    lm_head_w = _prep["lm_head_w"]
    eff_out_mult = _prep["eff_out_mult"]
    eff_softcap = _prep["eff_softcap"]
    teacher = _prep["teacher"]
    teacher_mode = str(_prep.get("teacher_mode", "unknown"))
    teacher_oom_retry = bool(_prep.get("teacher_oom_retry", False))
    reused_quant_skeleton = _prep["reused_quant_skeleton"]

    trainable, used_compressed = apply_exl3_decoder_surgery(
        teacher=teacher,
        root=root,
        shard_map=shard_map,
        dev=dev,
        bits=bits,
        use_compressed_exl3=use_compressed_exl3,
        use_stream=use_stream,
        slice_cols=slice_cols,
        eff_slice_cols=eff_slice_cols,
        polish_suh=polish_suh,
        polish_norms=polish_norms,
        polish_bias=polish_bias,
        polish_lm_head=polish_lm_head,
        max_scale_delta=eff_max_scale_delta,
        max_norm_delta=eff_max_norm_delta,
    )
    if not trainable:
        del teacher, lm_head_w
        gc.collect()
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: no EXL3 svh tensors matched",
        }

    student_lm_head: torch.nn.Module | None = None
    if polish_lm_head:
        for key_t, *_ in trainable:
            mod_prefix = key_t.rsplit(".", 1)[0]
            if _is_lm_head_module_name(mod_prefix):
                try:
                    student_lm_head = teacher.get_submodule(mod_prefix)
                except AttributeError:
                    student_lm_head = None
                break

    # Move remaining CPU non-trellis text decoder params/buffers (embeddings, norms, rotary) to dev
    # while keeping vision/MTP/unpolished lm_head stubs on CPU so they consume zero VRAM.
    if not use_stream:
        has_base = getattr(teacher, "model", getattr(teacher, "transformer", None)) is not None
        for m_name, mod in teacher.named_modules():
            if _is_non_text_module_name(m_name):
                continue
            if (
                (has_base or reused_quant_skeleton)
                and _is_lm_head_module_name(m_name)
                and mod is not student_lm_head
            ):
                continue
            for param in mod._parameters.values():
                if param is None or param.device == dev or param.requires_grad:
                    continue
                param.data = param.data.to(dev)
            for bname, buf in list(mod._buffers.items()):
                if buf is None or buf.device == dev:
                    continue
                mod._buffers[bname] = buf.to(dev)

    # Configure optional double-buffered block streaming for large models.
    stream_offloader: StreamedBlockOffloader | None = None
    stream_blocks: list[torch.nn.Module] | None = None
    stream_emb: Any = None
    stream_norm: Any = None
    stream_rot: Any = None
    stream_pos_embs: list[Any] = []
    if use_stream:
        s_cfg = setup_stream_offloader(teacher, train_batches, dev)
        if "error" in s_cfg:
            del teacher, lm_head_w
            gc.collect()
            return {"applied": False, "accepted": False, "reason": s_cfg["error"]}
        stream_offloader = s_cfg["stream_offloader"]
        stream_blocks = s_cfg["stream_blocks"]
        stream_emb = s_cfg["stream_emb"]
        stream_norm = s_cfg["stream_norm"]
        stream_rot = s_cfg["stream_rot"]
    orig_teacher_training: bool | None = None
    orig_layer_gc_flags: list[tuple[Any, bool]] = []
    gc_guard_info: dict[str, Any] = {}
    try:
        if not use_stream and hasattr(teacher, "gradient_checkpointing_enable"):
            orig_teacher_training = bool(getattr(teacher, "training", False))
            orig_layer_gc_flags = [
                (layer, bool(layer.gradient_checkpointing))
                for layer in (_find_decoder_layers(teacher) or ())
                if hasattr(layer, "gradient_checkpointing")
            ]
            gc_guard_info = _enable_train_for_grad_ckpt_with_zero_dropout_guard(teacher)
            if gc_guard_info["pinned_dropouts"] and gc_guard_info["training_enabled"]:
                with torch.no_grad():
                    probe_b = train_batches[0]
                    p_out1 = _get_pre_head(teacher, probe_b)
                    p_out2 = _get_pre_head(teacher, probe_b)
                    if not torch.equal(p_out1, p_out2):
                        teacher.eval()
                        gc_guard_info["training_enabled"] = False
                        gc_guard_info["gc_enabled"] = False
                        gc_guard_info["failed_closed"] = True
                        gc_guard_info["reason"] = "non_deterministic_after_pinning_dropout"
            print(
                f"[pack-llama] stage5 gc_guard={gc_guard_info}",
                file=sys.stderr,
                flush=True,
            )

        cur_ckpt_stride = int(gc_guard_info.get("ckpt_stride", 1) or 1)
        if not use_stream and _should_keep_lm_head_on_gpu(lm_head_w, dev):
            lm_head_w = lm_head_w.to(dev)

        def _embed_for_stream(batch: torch.Tensor) -> tuple[torch.Tensor, Any]:
            ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to("cpu")
            with torch.no_grad():
                h0 = stream_emb(ids).to(dev)
                if stream_rot is not None:
                    pos_ids = (
                        torch.arange(h0.shape[1], device=dev).unsqueeze(0).expand(h0.shape[0], -1)
                    )
                    p_emb = stream_rot(h0, pos_ids)
                else:
                    p_emb = None
            return h0, p_emb

        def _stream_block_fwd(blk: torch.nn.Module, h_in: torch.Tensor, m_idx: int) -> torch.Tensor:
            p_emb = stream_pos_embs[m_idx] if m_idx < len(stream_pos_embs) else None
            out = (
                blk(h_in, position_embeddings=p_emb, use_cache=False)
                if p_emb is not None
                else blk(h_in, use_cache=False)
            )
            return out[0] if isinstance(out, tuple) else out

        originals = {k: p.detach().clone() for k, p, *_ in trainable}

        def _eval_batches_kld(
            batches: Sequence[torch.Tensor],
            t_hiddens: Sequence[torch.Tensor],
            *,
            return_loop_rate: bool = False,
        ) -> tuple[dict[str, float], float] | dict[str, float]:
            kls: list[torch.Tensor] = []
            val_hiddens: list[torch.Tensor] = []
            assert lm_head_w is not None
            from ..core.pool import reference_precision

            with (
                torch.no_grad(),
                reference_precision(),
                TemporaryDeviceContext(lm_head_w, dev) as lhw_dev,
            ):
                for idx, batch in enumerate(batches):
                    if use_stream and stream_offloader is not None and stream_blocks is not None:
                        h_s, p_emb = _embed_for_stream(batch)
                        for li in range(len(stream_blocks)):
                            stream_offloader.activate(li)
                            b_out = (
                                stream_blocks[li](h_s, position_embeddings=p_emb, use_cache=False)
                                if p_emb is not None
                                else stream_blocks[li](h_s, use_cache=False)
                            )
                            h_s = b_out[0] if isinstance(b_out, tuple) else b_out
                            stream_offloader.evict(li)
                        if stream_norm is not None:
                            h_s = stream_norm(h_s)
                    else:
                        h_s = _get_pre_head(teacher, batch)
                    if return_loop_rate:
                        val_hiddens.append(h_s.detach().cpu())
                    h_t = t_hiddens[idx].to(dev)
                    if student_lm_head is not None:
                        with TemporaryDeviceContext(student_lm_head, dev) as sh_dev:
                            tok_kl = eval_student_head_kl_per_token(
                                h_s,
                                h_t,
                                sh_dev,
                                lhw_dev,
                                token_tile=token_tile_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                            )
                    else:
                        tok_kl = _chunked_kl_per_token(
                            h_s,
                            h_t,
                            lhw_dev,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                    kls.append(tok_kl.cpu())
                loop_r = (
                    greedy_loop_rate_from_hidden(val_hiddens, lhw_dev, chunk_size=chunk_size)
                    if return_loop_rate
                    else 0.0
                )
            vec = torch.cat(kls, dim=0).to(torch.float32)
            stats = {
                "mean": float(vec.mean().item()),
                "med": float(vec.median().item()),
                "p99": float(torch.quantile(vec, 0.99).item())
                if vec.numel() > 1
                else float(vec.max().item()),
            }
            if return_loop_rate:
                return stats, loop_r
            return stats

        def _eval_val_kld(
            *, return_loop_rate: bool = False
        ) -> tuple[dict[str, float], float] | dict[str, float]:
            return _eval_batches_kld(val_batches, teacher_val, return_loop_rate=return_loop_rate)

        def _run_student_hidden_no_grad(batch: torch.Tensor) -> torch.Tensor:
            if use_stream and stream_offloader is not None and stream_blocks is not None:
                h_s, p_emb = _embed_for_stream(batch)
                for li in range(len(stream_blocks)):
                    stream_offloader.activate(li)
                    b_out = (
                        stream_blocks[li](h_s, position_embeddings=p_emb, use_cache=False)
                        if p_emb is not None
                        else stream_blocks[li](h_s, use_cache=False)
                    )
                    h_s = b_out[0] if isinstance(b_out, tuple) else b_out
                    stream_offloader.evict(li)
                if stream_norm is not None:
                    h_s = stream_norm(h_s)
                return h_s
            return _get_pre_head(teacher, batch)

        onq_frac = resolve_onq_fraction(bits, polish_onpolicy_frac, disable_onq=disable_onq)
        eff_token_weights = eff_token_weights_in
        if eff_token_weights is None and cal_data_path is not None:
            eff_token_weights = load_cal_token_weights(
                cal_data_path,
                len(train_batches),
                prompt_token_weight=prompt_token_weight,
            )

        if onq_frac > 0.0:
            before_res = _eval_val_kld(return_loop_rate=True)
            assert isinstance(before_res, tuple)
            before_kld, loop_rate_before = before_res
        else:
            before_raw = _eval_val_kld()
            assert isinstance(before_raw, dict)
            before_kld = before_raw
            loop_rate_before = 0.0
        general_before_kld: dict[str, float] | None = None
        if general_val_batches and teacher_general_val is not None:
            gv_raw = _eval_batches_kld(general_val_batches, teacher_general_val)
            assert isinstance(gv_raw, dict)
            general_before_kld = gv_raw
        loop_rate_after = loop_rate_before
        best_kld = dict(before_kld)
        best_state = {k: p.detach().clone() for k, p, *_ in trainable}

        # Optional automatic pool KL scan & Group-DRO row weighting via solve_polish_cal_mix.
        auto_polish_mix_weights: dict[str, float] | None = None
        row_weights: torch.Tensor | None = None
        if auto_polish_mix and eff_row_pool_labels is not None and len(eff_row_pool_labels) > 0:
            eff_labels = [str(lbl) for lbl in eff_row_pool_labels[: len(train_batches)]]
            if len(eff_labels) == len(train_batches):
                scan_limit = min(len(train_batches), 64)
                scan_step = max(1, len(train_batches) // scan_limit)
                scan_indices = list(range(0, len(train_batches), scan_step))[:scan_limit]
                pool_kl_sums: dict[str, float] = {}
                pool_kl_cnts: dict[str, int] = {}
                with torch.no_grad(), TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                    for s_idx in scan_indices:
                        h_s = _run_student_hidden_no_grad(train_batches[s_idx])
                        h_t = teacher_train[s_idx].to(dev)
                        tok_kl = _chunked_kl_per_token(
                            h_s,
                            h_t,
                            lhw_dev,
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
                    f"[pack-llama] stage5 auto_polish_mix weights={auto_polish_mix_weights}",
                    file=sys.stderr,
                    flush=True,
                )

        eff_huber_delta = (
            2.5 * max(float(before_kld["med"]), 1e-4)
            if float(huber_delta) < 0.0
            else float(huber_delta)
        )
        eff_conf_gamma = max(0.0, float(conf_gamma))

        total_steps = max(1, eff_steps)
        opt, sched, lr_min, lr_max = build_polish_optimizer_and_scheduler(
            trainable,
            bits=bits,
            eff_lr=eff_lr,
            lr_explicit=lr is not None,
            bitrate_lr_scale=bitrate_lr_scale,
            eff_norm_lr_mult=eff_norm_lr_mult,
            damp_eps=damp_eps,
            total_steps=total_steps,
            eff_warmup=eff_warmup,
            dev=dev,
        )

        t_cfg = getattr(
            getattr(teacher, "config", None), "text_config", getattr(teacher, "config", None)
        )
        m_hidden = int(getattr(t_cfg, "hidden_size", 0) or 0)
        m_layers = int(
            getattr(t_cfg, "num_hidden_layers", 0) or len(_find_decoder_layers(teacher) or ())
        )
        max_tr_seq = max((int(b.shape[-1]) for b in train_batches), default=0)
        accum = max(1, int(grad_accum))
        mbs = _resolve_stage5_mbs(
            micro_batch_size,
            hidden_size=m_hidden,
            n_layers=m_layers,
            max_seq_len=max_tr_seq,
        )
        n_train = len(train_batches)
        g_shuf = torch.Generator(device="cpu")
        g_shuf.manual_seed(int(shuffle_seed))
        train_order = torch.randperm(n_train, generator=g_shuf).tolist()
        losses: list[float] = []
        val_history: list[dict[str, Any]] = [{"step": 0, **before_kld}]
        best_step = 0
        batch_cursor = 0
        ema_start_step = max(0, total_steps - 8)
        ema_decay = 0.8
        ema_grads: dict[str, torch.Tensor] = {}
        ema_grad_sq: dict[str, torch.Tensor] = {}

        def _build_bucket_micro_batch(
            grp_indices: Sequence[int],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]:
            assert teacher_train is not None
            return build_bucket_micro_batch(
                grp_indices,
                train_batches=train_batches,
                teacher_train=teacher_train,
                eff_token_weights=eff_token_weights,
                row_weights=row_weights,
                onq_frac=onq_frac,
                dev=dev,
            )

        def _compute_batch_loss(
            h_s: torch.Tensor,
            h_t: torch.Tensor,
            lm_w: torch.Tensor,
            tok_w: torch.Tensor | None,
            onq_w: torch.Tensor | None,
            weight_sum: float,
        ) -> torch.Tensor:
            lm_w_dev = lm_w if lm_w.device == h_s.device else lm_w.to(h_s.device)
            if use_token_tiled_fkl:
                base_loss = token_tiled_skewed_fkl(
                    h_s,
                    h_t,
                    lm_w_dev,
                    token_weights=tok_w,
                    alpha=alpha,
                    token_tile=token_tile_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                    onq_frac=onq_frac,
                    onq_weights=onq_w,
                )
            elif tok_w is not None or onq_frac > 0.0 or onq_w is not None:
                # Fused single 2-pass loop handles token_weights + OnQ with 0 extra lm_head matmuls.
                base_loss = weighted_chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_w_dev,
                    tok_w,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                    onq_frac=onq_frac,
                    onq_weights=onq_w,
                    triton_pass2_fn=triton_skewed_fkl_chunk_pass2 if _HAS_TRITON else None,
                )
            else:
                base_loss = chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_w_dev,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                )
            return base_loss * float(weight_sum)

        oom_capped_rows = 0
        oom_ladder: list[str] = []

        def _oom_receipt() -> dict[str, Any]:
            assert lm_head_w is not None
            return oom_ladder_receipt(
                oom_ladder, ckpt_stride=cur_ckpt_stride, mbs=mbs, lm_head_w=lm_head_w, batches=train_batches
            )

        def _record_oom(step_idx: int, action: str) -> None:
            oom_ladder.append(f"step={step_idx + 1} {action}")
            rc = _oom_receipt()
            log_oom_ladder_step(rc)
            emit_polish_telemetry(telemetry_cb, "polish_oom_step", {"step": step_idx + 1, "action": action, **rc})

        start_step = 0
        if polish_resume and polish_ckpt_path is not None:
            ckpt = load_polish_checkpoint(polish_ckpt_path)
            if ckpt is not None:
                start_step, batch_cursor, best_step = restore_polish_checkpoint_state(
                    ckpt, trainable=trainable, opt=opt, sched=sched, best_kld=best_kld,
                    best_state=best_state, oom_ladder=oom_ladder, losses=losses,
                    val_history=val_history, ema_grads=ema_grads, ema_grad_sq=ema_grad_sq,
                )

        for step in range(start_step, total_steps):
            while True:
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                saved_cursor = batch_cursor
                step_indices = [train_order[(batch_cursor + j) % n_train] for j in range(accum)]
                batch_cursor += accum
                seq_lens = [int(b.shape[-1]) for b in train_batches]
                bucket_groups = _plan_length_bucketed_microbatches(
                    step_indices,
                    seq_lens,
                    base_mbs=mbs,
                    max_mbs_short=4 if mbs >= 2 else 1,
                )
                try:
                    if use_stream and stream_offloader is not None and stream_blocks is not None:
                        micro_h0: list[torch.Tensor] = []
                        micro_ht: list[torch.Tensor] = []
                        micro_tw: list[torch.Tensor | None] = []
                        micro_onqw: list[torch.Tensor | None] = []
                        micro_ws: list[float] = []
                        stream_pos_embs.clear()
                        for grp in bucket_groups:
                            bx, h_t, tw, onq_w, ws = _build_bucket_micro_batch(grp)
                            h0, p_emb = _embed_for_stream(bx)
                            micro_h0.append(h0)
                            micro_ht.append(h_t.cpu())
                            micro_tw.append(tw)
                            micro_onqw.append(onq_w)
                            micro_ws.append(ws)
                            stream_pos_embs.append(p_emb)
                        n_mb_grp = float(max(1, len(micro_h0)))

                        with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:

                            def _stream_loss_fn(
                                h_last: torch.Tensor,
                                m_idx: int,
                                _lw: torch.Tensor = lhw_dev,
                                _mht: list[torch.Tensor] = micro_ht,
                                _mtw: list[torch.Tensor | None] = micro_tw,
                                _monq: list[torch.Tensor | None] = micro_onqw,
                                _mws: list[float] = micro_ws,
                                _nm: float = n_mb_grp,
                            ) -> torch.Tensor:
                                h_s = stream_norm(h_last) if stream_norm is not None else h_last
                                return _compute_batch_loss(
                                    h_s,
                                    _mht[m_idx].to(dev),
                                    _lw,
                                    _mtw[m_idx],
                                    _monq[m_idx],
                                    _mws[m_idx],
                                ) * (_nm / float(accum))

                            s_info = streamed_layer_stage5_step(
                                stream_blocks,
                                micro_h0,
                                _stream_loss_fn,
                                block_forward=_stream_block_fwd,
                                offloader=stream_offloader,
                                compute_device=dev,
                            )
                        step_loss = float(s_info["loss"])
                        stream_pos_embs.clear()
                    else:
                        with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                            for grp in bucket_groups:
                                bx, h_t, tw, onq_w, ws = _build_bucket_micro_batch(grp)
                                h_s = _get_pre_head(teacher, bx)
                                if student_lm_head is not None:
                                    loss_scale = float(ws) / float(accum)
                                    kl_unscaled, grad_h = student_head_tiled_skewed_fkl_backward(
                                        h_s,
                                        h_t,
                                        student_lm_head,
                                        lhw_dev,
                                        loss_scale=loss_scale,
                                        token_weights=tw,
                                        alpha=alpha,
                                        token_tile=token_tile_size,
                                        output_multiplier=eff_out_mult,
                                        final_logit_softcapping=eff_softcap,
                                        huber_delta=eff_huber_delta,
                                        conf_gamma=eff_conf_gamma,
                                        onq_frac=onq_frac,
                                        onq_weights=onq_w,
                                    )
                                    h_s.backward(grad_h)
                                    step_loss += float(kl_unscaled.detach().item()) * loss_scale
                                else:
                                    kl_loss = _compute_batch_loss(h_s, h_t, lhw_dev, tw, onq_w, ws)
                                    (kl_loss / float(accum)).backward()
                                    step_loss += float(kl_loss.detach().item()) / float(accum)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    stream_pos_embs.clear()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if not use_stream and cur_ckpt_stride > 1:
                        prev_stride = cur_ckpt_stride
                        cur_ckpt_stride = 1
                        set_decoder_ckpt_stride(teacher, 1)
                        _record_oom(step, f"ckpt_stride {prev_stride}->1")
                        batch_cursor = saved_cursor
                        continue
                    if mbs > 1:
                        prev_mbs = mbs
                        mbs = max(1, mbs // 2)
                        _record_oom(step, f"mbs {prev_mbs}->{mbs}")
                        batch_cursor = saved_cursor
                        continue
                    if lm_head_w is not None and lm_head_w.is_cuda:
                        lm_head_w = lm_head_w.cpu()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        _record_oom(step, "lm_head to cpu")
                        batch_cursor = saved_cursor
                        continue
                    cur_max_seq = max((int(b.shape[-1]) for b in train_batches), default=0)
                    cap_target = max(1024, cur_max_seq // 2) if cur_max_seq > 1024 else 1024
                    capped_b, capped_tw, capped_th, n_cap = cap_batches_for_oom(
                        train_batches,
                        max_seq_len=cap_target,
                        token_weights=eff_token_weights,
                        teacher_hiddens=teacher_train,
                    )
                    if n_cap > 0:
                        train_batches = capped_b
                        eff_token_weights = capped_tw
                        if capped_th is not None:
                            teacher_train = capped_th
                        oom_capped_rows += n_cap
                        _record_oom(step, f"row cap {cap_target} on {n_cap} rows")
                        batch_cursor = saved_cursor
                        continue
                    raise

            if ulp_snap and ulp_snap_use_ema and step >= ema_start_step:
                with torch.no_grad():
                    for key, p, _, dt, is_rel, _, _ in trainable:
                        if is_rel and dt in (torch.float16, torch.bfloat16) and p.grad is not None:
                            g_cur = p.grad.detach().float()
                            g_sq = g_cur * g_cur
                            if key in ema_grads:
                                ema_grads[key].mul_(ema_decay).add_(g_cur, alpha=1.0 - ema_decay)
                                ema_grad_sq[key].mul_(ema_decay).add_(g_sq, alpha=1.0 - ema_decay)
                            else:
                                ema_grads[key] = g_cur.clone()
                                ema_grad_sq[key] = g_sq.clone()

            torch.nn.utils.clip_grad_norm_([p for _, p, *_ in trainable], max_norm=1.0)
            opt.step()
            apply_decoupled_anchor_and_clamp(
                opt,
                trainable,
                originals,
                anchor_wd=eff_anchor_wd,
                max_scale_delta=eff_max_scale_delta,
                max_norm_delta=eff_max_norm_delta,
            )
            sched.step()
            losses.append(step_loss)

            if ((step + 1) % max(1, eff_eval_every) == 0) or (step + 1 == total_steps):
                if onq_frac > 0.0:
                    cand_res = _eval_val_kld(return_loop_rate=True)
                    assert isinstance(cand_res, tuple)
                    cand_kld, cand_loop = cand_res
                else:
                    cand_raw = _eval_val_kld()
                    assert isinstance(cand_raw, dict)
                    cand_kld = cand_raw
                    cand_loop = loop_rate_before
                ok_cand, cand_reason = evaluate_polish_rollback(
                    before_kld,
                    cand_kld,
                    max_p99_regress=max_p99_regress,
                    max_med_regress=eff_max_med_regress,
                )
                val_history.append(
                    {
                        "step": step + 1,
                        "train_loss": step_loss,
                        **cand_kld,
                        "ok": ok_cand,
                        "reason": cand_reason,
                        "loop_rate": cand_loop,
                    }
                )
                if ok_cand and cand_kld["mean"] < best_kld["mean"]:
                    best_kld = dict(cand_kld)
                    best_state = {k: p.detach().clone() for k, p, *_ in trainable}
                    best_step = step + 1
                    loop_rate_after = cand_loop

            emit_polish_telemetry(
                telemetry_cb, "polish_step",
                {"step": step + 1, "total_steps": total_steps, "loss": step_loss, "best_val_kld": dict(best_kld)},
            )
            if polish_ckpt_path is not None and polish_ckpt_every > 0 and (
                ((step + 1) % int(polish_ckpt_every) == 0) or (step + 1 == total_steps)
            ):
                save_polish_checkpoint(
                    polish_ckpt_path,
                    build_polish_checkpoint_state(
                        trainable=trainable, opt=opt, sched=sched, step=step + 1,
                        batch_cursor=batch_cursor, best_val_kld=best_kld, best_state=best_state,
                        best_step=best_step, oom_ladder=oom_ladder, losses=losses,
                        val_history=val_history, ema_grads=ema_grads, ema_grad_sq=ema_grad_sq,
                    ),
                )

        # Restore best held-out snapshot and run continuous Pareto general-domain alpha-blend guard.
        with torch.no_grad():
            for key, p, *_ in trainable:
                p.copy_(best_state[key])

        after_kld = best_kld
        general_after_kld: dict[str, float] | None = general_before_kld
        selected_alpha = 1.0
        alpha_blend_history: list[dict[str, Any]] = []
        rejection_stage = "none"
        accepted, reason = evaluate_polish_rollback(
            before_kld,
            after_kld,
            max_p99_regress=max_p99_regress,
            max_med_regress=eff_max_med_regress,
        )
        if not accepted:
            rejection_stage = "val_rollback"
        elif after_kld["mean"] >= before_kld["mean"]:
            accepted = False
            selected_alpha = 0.0
            rejection_stage = "no_mean_improvement"
            reason = f"rejected: no held-out mean improvement ({before_kld['mean']:.5g} -> {after_kld['mean']:.5g})"

        def _kld_only(x: Any) -> dict[str, float]:
            return dict(x[0]) if isinstance(x, tuple) else dict(x)

        if accepted and general_val_batches and teacher_general_val is not None:
            blend_res = select_pareto_alpha_blend(
                [(k, p) for k, p, *_ in trainable],
                originals,
                best_state,
                before_kld=before_kld,
                best_val_kld=after_kld,
                eval_val_fn=lambda: _kld_only(_eval_val_kld()),
                eval_general_fn=lambda: _kld_only(
                    _eval_batches_kld(general_val_batches, teacher_general_val)
                ),
                general_before_kld=general_before_kld,
                alpha_grid=alpha_blend_grid,
                max_p99_regress=max_p99_regress,
                max_general_regress=eff_max_gen_regress,
            )
            selected_alpha = float(blend_res["selected_alpha"])
            alpha_blend_history = list(blend_res["history"])
            after_kld = dict(blend_res["val_kld"])
            general_after_kld = blend_res["general_kld"]
            if not blend_res["accepted"]:
                accepted = False
                rejection_stage = "alpha_blend_general"
                reason = "rejected: general_domain_regression_at_all_alphas"
            elif selected_alpha < 1.0:
                reason = f"accepted_alpha_blend({selected_alpha:g})"
                best_state = {k: p.detach().clone() for k, p, *_ in trainable}

        onq_gate_ok = True
        if accepted and onq_frac > 0.0:
            onq_gate_ok, onq_reason = check_onq_rollback_gate(
                val_kld_before=before_kld["mean"],
                val_kld_after=after_kld["mean"],
                loop_rate_before=loop_rate_before,
                loop_rate_after=loop_rate_after,
            )
            if not onq_gate_ok:
                accepted = False
                selected_alpha = 0.0
                rejection_stage = "onq_gate"
                reason = onq_reason

        ulp_snap_kept = False
        snapped_export: dict[str, torch.Tensor] = {}
        if accepted and ulp_snap and str(ulp_snap_mode).lower() not in ("off", "none", "false"):
            snap_grads: dict[str, torch.Tensor] = {}
            snap_fisher: dict[str, torch.Tensor] = {}
            if ulp_snap_use_ema and ema_grads:
                snap_grads = ema_grads
                snap_fisher = ema_grad_sq
            else:
                opt.zero_grad(set_to_none=True)
                n_snap = min(4, n_train)
                with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                    for s_i in range(n_snap):
                        idx = train_order[s_i]
                        h_s = _get_pre_head(teacher, train_batches[idx])
                        h_t = teacher_train[idx].to(dev)
                        if student_lm_head is not None:
                            _, gh = student_head_tiled_skewed_fkl_backward(
                                h_s,
                                h_t,
                                student_lm_head,
                                lhw_dev,
                                loss_scale=1.0 / float(n_snap),
                                alpha=alpha,
                                token_tile=token_tile_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                                huber_delta=eff_huber_delta,
                                conf_gamma=eff_conf_gamma,
                            )
                            h_s.backward(gh)
                        else:
                            kl_s = _compute_batch_loss(h_s, h_t, lhw_dev, None, None, 1.0)
                            (kl_s / float(n_snap)).backward()
                for key, p, _, dt, is_rel, _, _ in trainable:
                    if is_rel and dt in (torch.float16, torch.bfloat16) and p.grad is not None:
                        g_det = p.grad.detach().float()
                        snap_grads[key] = g_det
                        snap_fisher[key] = g_det * g_det

            ulp_snap_kept, snapped_export, after_kld, general_after_kld = (
                apply_post_polish_ulp_snap(
                    trainable=trainable,
                    best_state=best_state,
                    snap_grads=snap_grads,
                    snap_fisher=snap_fisher,
                    after_kld=after_kld,
                    general_before_kld=general_before_kld,
                    general_after_kld=general_after_kld,
                    eval_val_fn=lambda: _kld_only(_eval_val_kld()),
                    eval_general_fn=(
                        (
                            lambda: _kld_only(
                                _eval_batches_kld(general_val_batches, teacher_general_val)
                            )
                        )
                        if (general_val_batches and teacher_general_val is not None)
                        else None
                    ),
                    ulp_snap_mode=ulp_snap_mode,
                    max_p99_regress=max_p99_regress,
                    max_general_regress=eff_max_gen_regress,
                )
            )

        diagnostics = build_polish_diagnostics(
            bits=bits,
            eff_lr=eff_lr,
            lr_min=lr_min,
            lr_max=lr_max,
            eff_steps=eff_steps,
            eff_eval_every=eff_eval_every,
            eff_anchor_wd=eff_anchor_wd,
            eff_max_med_regress=eff_max_med_regress,
            eff_max_gen_regress=eff_max_gen_regress,
            best_step=best_step,
            val_history=val_history,
            before_kld=before_kld,
            after_kld=after_kld,
            rejection_stage=rejection_stage,
            accepted=accepted,
            reason=reason,
            trainable=trainable,
            best_state=best_state,
            originals=originals,
            lm_head_polished=student_lm_head is not None,
            ulp_snap_mode=ulp_snap_mode,
            used_token_tiled_fkl=bool(use_token_tiled_fkl),
        )

        patched_keys: list[str] = []
        if accepted:
            with torch.no_grad():
                by_shard: dict[str, dict[str, torch.Tensor]] = {}
                for key, _, export_fn, dt, *_ in trainable:
                    rel = shard_map.get(key)
                    if rel is not None:
                        if key in snapped_export:
                            val_t = snapped_export[key].to(dt).cpu()
                        else:
                            val_t = export_fn().detach().to(dt).cpu()
                        by_shard.setdefault(rel, {})[key] = val_t
                        patched_keys.append(key)
                header_cache: dict[Any, Any] = {}
                for rel, updates in by_shard.items():
                    patch_tensors_in_place_batched(root / rel, updates, header_cache=header_cache)
        else:
            with torch.no_grad():
                for key, p, *_ in trainable:
                    p.copy_(originals[key])

        if stream_offloader is not None:
            stream_offloader.evict_all()
    except RuntimeError as exc:
        if find_out_of_memory(exc) is None:
            raise
        raise PolishOutOfMemoryError(
            "train", teacher_mode, exc, oom_retry=teacher_oom_retry
        ) from exc
    finally:
        if teacher is not None and orig_teacher_training is not None:
            teacher.train(orig_teacher_training)
            for _layer_ref, _orig_gc in orig_layer_gc_flags:
                if hasattr(_layer_ref, "gradient_checkpointing"):
                    _layer_any: Any = _layer_ref
                    _layer_any.gradient_checkpointing = _orig_gc
        clear_autograd_scratch_caches()
    oom_receipt = _oom_receipt()
    teacher = None
    lm_head_w = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "num_params": len(trainable),
        "used_compressed": used_compressed,
        "stream_layers": use_stream,
        "teacher_mode": teacher_mode,
        "teacher_oom_retry": teacher_oom_retry,
        "reused_quant_skeleton": reused_quant_skeleton,
        "gdn_dense": is_gdn_dense,
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "before_kld": before_kld,
        "after_kld": after_kld,
        "general_before_kld": general_before_kld,
        "general_after_kld": general_after_kld,
        "selected_alpha": selected_alpha,
        "alpha_blend_history": alpha_blend_history,
        "gc_guard": gc_guard_info,
        "val_history": val_history,
        "patched_keys": len(patched_keys),
        "ulp_snap_kept": ulp_snap_kept,
        "ulp_snap_mode": ulp_snap_mode,
        "lm_head_polished": student_lm_head is not None,
        "diagnostics": diagnostics,
        "output_multiplier": eff_out_mult,
        "final_logit_softcapping": eff_softcap,
        "huber_delta": eff_huber_delta,
        "conf_gamma": eff_conf_gamma,
        "onq_frac": onq_frac,
        "onq_gate_ok": onq_gate_ok,
        "loop_rate_before": loop_rate_before,
        "loop_rate_after": loop_rate_after,
        "auto_polish_mix_weights": auto_polish_mix_weights,
        "used_token_weights": eff_token_weights is not None,
        "oom_capped_rows": oom_capped_rows,
        **oom_receipt,
    }
