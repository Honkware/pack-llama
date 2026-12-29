"""Differentiable trunk EXL3 scale polish runner with HF surgery and trait fallback."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .alpha_blend import (
    apply_decoupled_anchor_and_clamp,
    is_dual_domain_feasible,
    resolve_bitrate_polish_hparams,
    select_pareto_alpha_blend,
)
from .autograd import (
    chunked_skewed_fkl,
    clear_autograd_scratch_caches,
    evaluate_polish_rollback,
    should_run_polish,
)
from .loss_stream import (
    align_token_weights_for_batch,
    build_onq_weights,
    cap_batches_for_oom,
    check_onq_rollback_gate,
    greedy_loop_rate_from_hidden,
    load_cal_token_weights,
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
    snap_fp16_with_grad,
)
from .teacher_cache import (
    StreamedBlockOffloader,
    TemporaryDeviceContext,
    _collect_streamed_teacher_pre_head,
    _plan_length_bucketed_microbatches,
    _resolve_stage5_mbs,
    _should_keep_lm_head_on_gpu,
    load_shard_map,
    recommend_stage5_tuning,
    streamed_layer_stage5_step,
)
from .triton_kernels import _HAS_TRITON, triton_skewed_fkl_chunk_pass2
from .trunk_surgery import apply_exl3_decoder_surgery, prepare_teacher_and_cache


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
    shuffle_seed: int = 42,
    force: bool = False,
    bitrate_lr_scale: bool = True,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    damp_eps: float = 1e-4,
    ulp_snap: bool = True,
    ulp_snap_use_ema: bool = True,
    use_compressed_exl3: bool = True,
    stream_layers: bool = False,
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
            int(slice_cols)
            if slice_cols is not None
            else int(recommend_stage5_tuning()["slice_cols"])
        )
        q4_hp = resolve_bitrate_polish_hparams(bits)
        q4_max_steps = 48 if str(mode).lower() == "deep" else 24
        return run_trait_trunk_polish(
            root,
            ref_path,
            bits=bits,
            train_batches=train_batches,
            val_batches=val_batches,
            mode=mode,
            steps=min(int(q4_hp["steps"] if steps is None else steps), q4_max_steps),
            warmup_steps=min(
                int(q4_hp["warmup_steps"] if warmup_steps is None else warmup_steps), 4
            ),
            grad_accum=min(int(grad_accum), 4),
            anchor_wd=float(q4_hp["l2_anchor"] if anchor_wd is None else anchor_wd),
            eval_every=min(int(q4_hp["eval_every"] if eval_every is None else eval_every), 8),
            val_eval_limit=8,
            alpha=alpha,
            chunk_size=chunk_size,
            shuffle_seed=shuffle_seed,
            force=force,
            ulp_snap=ulp_snap,
            slice_cols=eff_q4_slice,
            teacher_cache_path=teacher_cache_path,
            device=device,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            compressed_linear_cls=_CompressedEXL3Linear,
            collect_teacher_fn=_collect_streamed_teacher_pre_head,
            micro_batch_size=int(micro_batch_size) if int(micro_batch_size) > 1 else None,
            token_weights=token_weights,
            cal_data_path=cal_data_path,
            row_pool_labels=row_pool_labels,
            auto_polish_mix=auto_polish_mix,
            polish_onpolicy_frac=polish_onpolicy_frac,
            disable_onq=disable_onq,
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

    def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        base = getattr(mdl, "model", getattr(mdl, "transformer", None))
        if base is not None:
            base = getattr(base, "language_model", base)
            out = base(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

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
    )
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

    # Move remaining CPU non-trellis text decoder params/buffers (embeddings, norms, rotary) to dev
    # while keeping vision/MTP/lm_head stubs on CPU so they consume zero VRAM.
    if not use_stream:
        has_base = getattr(teacher, "model", getattr(teacher, "transformer", None)) is not None
        for m_name, mod in teacher.named_modules():
            if _is_non_text_module_name(m_name):
                continue
            if (has_base or reused_quant_skeleton) and _is_lm_head_module_name(m_name):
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
        stream_blocks = _find_decoder_layers(teacher)
        if not stream_blocks:
            del teacher, lm_head_w
            gc.collect()
            return {
                "applied": False,
                "accepted": False,
                "reason": "stream_layers_unsupported: could not locate decoder ModuleList",
            }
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
        # Validate decoder block forward signature once on a tiny dummy pass.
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
            del teacher, lm_head_w
            gc.collect()
            return {
                "applied": False,
                "accepted": False,
                "reason": f"stream_layers_unsupported: {exc}",
            }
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
            assert lm_head_w is not None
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
            with torch.no_grad(), TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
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

        grouped_params: dict[float, list[torch.nn.Parameter]] = {}
        for key_p, p, _, _, is_rel, k_b, _ in trainable:
            if is_rel:
                mult = (
                    min(2.0, max(0.15, 2.0 ** (-(float(k_b) - 2.5)))) if bitrate_lr_scale else 1.0
                )
                base_lr_p = eff_lr * mult
                if "norm" in key_p.lower():
                    base_lr_p *= eff_norm_lr_mult
                lr_grp = round(base_lr_p, 10)
            else:
                lr_grp = eff_lr * 0.3
            grouped_params.setdefault(lr_grp, []).append(p)
        param_groups = [{"params": ps, "lr": g_lr} for g_lr, ps in sorted(grouped_params.items())]
        all_cuda = dev.type == "cuda" and all(p.is_cuda for _, p, *_ in trainable)
        opt_eps = max(1e-8, float(damp_eps))
        if all_cuda:
            try:
                opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, fused=True)
            except (RuntimeError, TypeError):
                opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)
        else:
            opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)
        total_steps = max(1, eff_steps)
        wu = max(0, min(eff_warmup, total_steps - 1))

        def _lr_lambda(s: int) -> float:
            if wu > 0 and s < wu:
                return float(s + 1) / float(wu)
            prog = float(s - wu) / float(max(1, total_steps - wu))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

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
        batch_cursor = 0
        ema_start_step = max(0, total_steps - 8)
        ema_decay = 0.8
        ema_grads: dict[str, torch.Tensor] = {}

        def _build_bucket_micro_batch(
            grp_indices: Sequence[int],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]:
            assert teacher_train is not None
            if len(grp_indices) == 1:
                idx = int(grp_indices[0])
                bx = train_batches[idx]
                bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
                row_len = int(bx2.shape[-1])
                tw = (
                    align_token_weights_for_batch(
                        eff_token_weights[idx], row_len, torch.device("cpu")
                    )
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

        def _compute_batch_loss(
            h_s: torch.Tensor,
            h_t: torch.Tensor,
            lm_w: torch.Tensor,
            tok_w: torch.Tensor | None,
            onq_w: torch.Tensor | None,
            weight_sum: float,
        ) -> torch.Tensor:
            lm_w_dev = lm_w if lm_w.device == h_s.device else lm_w.to(h_s.device)
            if tok_w is not None or onq_frac > 0.0 or onq_w is not None:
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
        for step in range(total_steps):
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
                        cur_ckpt_stride = 1
                        set_decoder_ckpt_stride(teacher, 1)
                        batch_cursor = saved_cursor
                        continue
                    if mbs > 1:
                        mbs = max(1, mbs // 2)
                        batch_cursor = saved_cursor
                        continue
                    if lm_head_w is not None and lm_head_w.is_cuda:
                        lm_head_w = lm_head_w.cpu()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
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
                        batch_cursor = saved_cursor
                        continue
                    raise

            if ulp_snap and ulp_snap_use_ema and step >= ema_start_step:
                with torch.no_grad():
                    for key, p, _, dt, is_rel, _, _ in trainable:
                        if is_rel and dt == torch.float16 and p.grad is not None:
                            g_cur = p.grad.detach().float()
                            if key in ema_grads:
                                ema_grads[key].mul_(ema_decay).add_(g_cur, alpha=1.0 - ema_decay)
                            else:
                                ema_grads[key] = g_cur.clone()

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
                ok_cand, _cand_reason = evaluate_polish_rollback(
                    best_kld, cand_kld, max_p99_regress=max_p99_regress
                )
                val_history.append(
                    {
                        "step": step + 1,
                        "train_loss": step_loss,
                        **cand_kld,
                        "ok": ok_cand,
                        "loop_rate": cand_loop,
                    }
                )
                if ok_cand and cand_kld["mean"] < best_kld["mean"]:
                    best_kld = dict(cand_kld)
                    best_state = {k: p.detach().clone() for k, p, *_ in trainable}
                    loop_rate_after = cand_loop

        # Restore best held-out snapshot and run continuous Pareto general-domain alpha-blend guard.
        with torch.no_grad():
            for key, p, *_ in trainable:
                p.copy_(best_state[key])

        after_kld = best_kld
        general_after_kld: dict[str, float] | None = general_before_kld
        selected_alpha = 1.0
        alpha_blend_history: list[dict[str, Any]] = []
        accepted, reason = evaluate_polish_rollback(
            before_kld, after_kld, max_p99_regress=max_p99_regress
        )
        if after_kld["mean"] >= before_kld["mean"]:
            accepted = False
            selected_alpha = 0.0
            reason = f"rejected: no held-out mean improvement ({before_kld['mean']:.5g} -> {after_kld['mean']:.5g})"

        if accepted and general_val_batches and teacher_general_val is not None:

            def _kld_only(x: Any) -> dict[str, float]:
                return dict(x[0]) if isinstance(x, tuple) else dict(x)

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
                reason = onq_reason

        ulp_snap_kept = False
        snapped_export: dict[str, torch.Tensor] = {}
        if accepted and ulp_snap:
            snap_grads: dict[str, torch.Tensor] = {}
            if ulp_snap_use_ema and ema_grads:
                snap_grads = ema_grads
            else:
                opt.zero_grad(set_to_none=True)
                n_snap = min(4, n_train)
                if use_stream and stream_offloader is not None and stream_blocks is not None:
                    snap_h0: list[torch.Tensor] = []
                    snap_ht: list[torch.Tensor] = []
                    stream_pos_embs.clear()
                    for s_i in range(n_snap):
                        idx = train_order[s_i]
                        h0, p_emb = _embed_for_stream(train_batches[idx])
                        snap_h0.append(h0)
                        snap_ht.append(teacher_train[idx].cpu())
                        stream_pos_embs.append(p_emb)
                    with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:

                        def _snap_loss_fn(
                            h_last: torch.Tensor, m_idx: int, _lw: torch.Tensor = lhw_dev
                        ) -> torch.Tensor:
                            h_s = stream_norm(h_last) if stream_norm is not None else h_last
                            return chunked_skewed_fkl(
                                h_s,
                                snap_ht[m_idx].to(dev),
                                _lw,
                                alpha=alpha,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                                huber_delta=eff_huber_delta,
                                conf_gamma=eff_conf_gamma,
                            )

                        streamed_layer_stage5_step(
                            stream_blocks,
                            snap_h0,
                            _snap_loss_fn,
                            block_forward=_stream_block_fwd,
                            offloader=stream_offloader,
                            compute_device=dev,
                        )
                    stream_pos_embs.clear()
                else:
                    with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                        for s_i in range(n_snap):
                            idx = train_order[s_i]
                            h_s = _get_pre_head(teacher, train_batches[idx])
                            h_t = teacher_train[idx].to(dev)
                            kl_s = chunked_skewed_fkl(
                                h_s,
                                h_t,
                                lhw_dev,
                                alpha=alpha,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                                huber_delta=eff_huber_delta,
                                conf_gamma=eff_conf_gamma,
                            )
                            (kl_s / float(n_snap)).backward()
                snap_grads = {
                    key: p.grad.detach().float()
                    for key, p, _, dt, is_rel, _, _ in trainable
                    if is_rel and dt == torch.float16 and p.grad is not None
                }

            with torch.no_grad():
                for key, p, export_fn, dt, is_rel, _, base_t in trainable:
                    g_snap = snap_grads.get(key)
                    if is_rel and dt == torch.float16 and g_snap is not None and base_t is not None:
                        g_snap_dev = g_snap.to(device=base_t.device, dtype=torch.float32)
                        eff = export_fn().detach().float()
                        g_eff = g_snap_dev * torch.where(base_t.detach().float() >= 0.0, 1.0, -1.0)
                        cand16 = snap_fp16_with_grad(eff, g_eff, midpoint_band=0.5)
                        snapped_export[key] = cand16
                        # Inverse-map snapped gain back into log-delta coordinates.
                        safe_base = torch.where(
                            base_t.abs() > 1e-12, base_t, torch.ones_like(base_t)
                        )
                        ratio = cand16.float() / safe_base
                        same_sign = (base_t.abs() > 1e-12) & (ratio > 1e-6)
                        p.copy_(torch.where(same_sign, torch.log(ratio.clamp(min=1e-6)), p))
                snap_kld = _eval_val_kld()
                assert isinstance(snap_kld, dict)
                snap_gen_kld: dict[str, float] | None = None
                if general_val_batches and teacher_general_val is not None:
                    gv_s = _eval_batches_kld(general_val_batches, teacher_general_val)
                    assert isinstance(gv_s, dict)
                    snap_gen_kld = gv_s
                ok_snap = is_dual_domain_feasible(
                    snap_kld,
                    after_kld,
                    snap_gen_kld,
                    general_before_kld,
                    max_p99_regress=max_p99_regress,
                    max_general_regress=eff_max_gen_regress,
                )
                if ok_snap and snap_kld["mean"] < after_kld["mean"]:
                    after_kld = snap_kld
                    if snap_gen_kld is not None:
                        general_after_kld = snap_gen_kld
                    ulp_snap_kept = True
                else:
                    snapped_export.clear()
                    for key, p, *_ in trainable:
                        p.copy_(best_state[key])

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
    finally:
        if teacher is not None and orig_teacher_training is not None:
            teacher.train(orig_teacher_training)
            for _layer_ref, _orig_gc in orig_layer_gc_flags:
                if hasattr(_layer_ref, "gradient_checkpointing"):
                    _layer_any: Any = _layer_ref
                    _layer_any.gradient_checkpointing = _orig_gc
        clear_autograd_scratch_caches()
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
    }
