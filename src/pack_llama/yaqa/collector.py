"""Primary 1-pass host-RAM buffered YAQA Hessian collector and public entrypoints."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import threading
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from .ckpt import (
    _DEFAULT_SAVE_PARTIAL_CKPT,
    _AsyncPartialCkptWriter,
    _build_partial_ckpt_meta,
    _cleanup_partial_ckpt,
    _hash_cal_rows,
    _hash_moe_blocks,
    _hash_targets,
    _load_partial_ckpt,
    _save_partial_ckpt,
    _should_save_partial_ckpt,
    _yaqa_partial_ckpt_path,
)
from .dma import (
    _detect_available_ram_bytes,
    _fallback_slice_8k_rows,
    _load_cal_token_weights_and_multimodal,
    _PinnedSlabPool,
    async_ckpt_snapshots_fit,
    group_targets_by_device,
    plan_collection_passes,
    select_gpu_accum_devs,
)
from .flush import flush_all_devices, save_hessian_shards, stage_tensor_d2h
from .hz_guard import reject_moe_and_stale_shards, reject_partial_ckpt, reject_stream_path
from .moe_hout import (
    _compute_moe_routing,
    _discover_hf_moe_blocks,
    _extract_hf_moe_expert_tensors,
    _extract_layer_idx_and_prefix,
    _extract_moe_router_and_norm,
    _finalize_moe_accum_state,
    _import_yaqa_hessians,
    _init_moe_accum_state,
    _is_routed_moe_expert_key,
    collect_routed_moe_hout,
    is_gdn_recurrent_in_key,
)
from .shrinkage import (
    accumulate_lm_head_exact_diag,
    compute_hz_token_weights,
    detect_dead_neurons,
)
from .stream_layers import (
    _collect_yaqa_exl3_fallback,
    _collect_yaqa_stream_hf_model,
    should_stream_yaqa_layers,
)


def collect_yaqa_1pass(
    model_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    devices: list[int],
    reserve_vram: list[float] | None = None,
    rows: int | None = None,
    cols: int | None = None,
    flush_rows: int = 16,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    tf32: bool = True,
    save_workers: int = 8,
    grad_ckpt: bool = True,
    logit_chunk_tokens: int = 256,
    max_ram_gb: float | None = None,
    resume: bool = True,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = False,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    alpha_vis: float = 0.10,
    image_token_id: int | None = None,
    multimodal_batches: Any = None,
    processor: Any = None,
    model_key_prefix: str | None = None,
    backend: str = "auto",
    diag_only_suffixes: Sequence[str] | None = None,
    collect_lm_head_diag: bool = True,
    ledoit_wolf_shrink: bool = False,
    harvest_dead_neurons: bool = False,
    dead_neuron_threshold: float = 1e-6,
    hz_weighted_hin: bool = False,
    hz_weight_gamma: float = 0.5,
) -> int:
    """Collect full FP32 `Hout` (or diag-only for `diag_only_suffixes`) for decoder layers, auto-batching by host RAM.

    Streams BF16 backward gradients `d` asynchronously to pinned host RAM for
    `flush_rows` rows, then runs Triton BF16 upper-triangular packed SYRK on all GPUs
    in parallel and accumulates into packed upper-tri FP32 host arrays. Automatically
    shrinks `flush_rows` or splits into multiple target passes when RAM is tight, and
    skips already-saved `.safetensors` files when `resume=True`.
    """
    from safetensors.torch import save_file

    if hz_weighted_hin and backend != "exl3" and should_stream_yaqa_layers(model_dir):
        reject_stream_path()
    yh = _import_yaqa_hessians()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)

    if reserve_vram is None:
        # With gradient checkpointing enabled, peak activation VRAM is ~2-4 GB/GPU,
        # so keeping reserve_vram low (8 GB, 10 GB on last GPU) keeps 30B BF16 100%
        # resident on 2x 48 GB GPUs without accelerate CPU/disk offload.
        if grad_ckpt:
            eff_reserve = [8.0] * len(devices)
            if eff_reserve:
                eff_reserve[-1] = 10.0
        else:
            eff_reserve = [24.0] * len(devices)
    else:
        eff_reserve = list(reserve_vram)

    ns = argparse.Namespace(
        model_dir=str(model_dir),
        cal_data=str(cal_data),
        out_dir=str(out_path),
        device=",".join(str(d) for d in devices),
        hessian_device=None,
        reserve_vram=eff_reserve,
        layers=None,
        head=False,
        rows=rows,
        skip_rows=0,
        cols=cols,
        sides="out",
        passes=None,
        unweighted=True,
        diag=False,
        samples=samples,
        temperature=temperature,
        seed=seed,
        tf32=tf32,
        pattern=".*",
        key_prefix=None,
        dry_run=False,
        log_interval=16,
    )

    if backend not in ("auto", "hf", "exl3"):
        raise ValueError(f"backend must be 'auto', 'hf', or 'exl3', got {backend!r}")

    t0 = time.time()
    cal_rows = yh.load_rows(ns)
    row_token_weights, mm_meta = _load_cal_token_weights_and_multimodal(
        cal_data,
        cal_rows,
        image_token_id=image_token_id,
        alpha_vis=alpha_vis,
        multimodal_batches=multimodal_batches,
        processor=processor,
    )
    if mm_meta:
        print(
            f" -- [yaqa_fast] Loaded token weights/multimodal metadata: "
            f"has_token_weights={mm_meta.get('has_token_weights')}, "
            f"visual_tokens={mm_meta.get('visual_tokens')}, "
            f"alpha_vis={mm_meta.get('alpha_vis')}",
            file=sys.stderr,
            flush=True,
        )
    if backend == "exl3":
        try:
            saved_exl3 = _collect_yaqa_exl3_fallback(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                model_key_prefix=model_key_prefix,
                samples=samples,
                temperature=temperature,
                seed=seed,
                save_workers=save_workers,
                hz_weighted_hin=hz_weighted_hin,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        return saved_exl3

    if should_stream_yaqa_layers(model_dir):
        print(
            " -- [yaqa_fast] Model exceeds 0.8 * host RAM; attempting batch-over-layer streaming",
            file=sys.stderr,
            flush=True,
        )
        try:
            saved_stream = _collect_yaqa_stream_hf_model(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                samples=samples,
                temperature=temperature,
                seed=seed,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                feed_cold_experts=feed_cold_experts,
                cold_tau=cold_tau,
                model_key_prefix=model_key_prefix,
                row_token_weights=row_token_weights,
                resume=resume,
                save_workers=save_workers,
                logit_chunk_tokens=logit_chunk_tokens,
            )
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            return saved_stream
        except Exception as stream_exc:
            print(
                f" -- [yaqa_fast] Batch-over-layer streaming unavailable ({type(stream_exc).__name__}: "
                f"{stream_exc}); falling back to standard loader",
                file=sys.stderr,
                flush=True,
            )

    try:
        model = yh.load_model(ns, devices)
    except (ValueError, KeyError, ImportError, OSError, RuntimeError) as exc:
        if backend == "hf":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            raise
        print(
            f" -- [yaqa_fast] HF model load failed ({type(exc).__name__}: {exc}); "
            "falling back to exllamav3 backend",
            file=sys.stderr,
            flush=True,
        )
        try:
            saved_exl3 = _collect_yaqa_exl3_fallback(
                model_dir,
                cal_rows,
                out_path,
                devices=devices,
                skip_gdn_in_hout=skip_gdn_in_hout,
                collect_moe_experts=collect_moe_experts,
                expert_gateup_full_hout=expert_gateup_full_hout,
                expert_shrink_tau=expert_shrink_tau,
                model_key_prefix=model_key_prefix,
                samples=samples,
                temperature=temperature,
                seed=seed,
                save_workers=save_workers,
                hz_weighted_hin=hz_weighted_hin,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        return saved_exl3

    gc_active = False
    if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            gc_active = True
        except TypeError:
            try:
                model.gradient_checkpointing_enable()
                gc_active = True
            except (TypeError, ValueError, RuntimeError) as exc:
                print(
                    f"[yaqa_fast] gradient_checkpointing_enable failed: {exc}",
                    file=sys.stderr,
                )
                gc_active = False
        except (ValueError, RuntimeError) as exc:
            print(
                f"[yaqa_fast] gradient_checkpointing_enable failed: {exc}",
                file=sys.stderr,
            )
            gc_active = False
    if gc_active:
        # HuggingFace GradientCheckpointingLayer only checkpoints when module.training is True.
        # Keep any Dropout submodules in eval() so forward/backward remains 100% deterministic.
        model.train()
        for sub_m in model.modules():
            if isinstance(sub_m, torch.nn.Dropout):
                sub_m.eval()
    targets, first, _last, head_mod = yh.find_targets(ns, model)
    lm_head_key: str | None = None
    for _n, (k, _m) in targets.items():
        if k == "lm_head" or k.endswith(".lm_head"):
            lm_head_key = k
            break
    if collect_lm_head_diag and lm_head_key is None and head_mod is not None:
        lm_head_key = "lm_head"
    targets = {k: v for k, v in targets.items() if v[0] != "lm_head"}

    if skip_gdn_in_hout:
        before_gdn = len(targets)
        targets = {
            name: (key, mod)
            for name, (key, mod) in targets.items()
            if not (is_gdn_recurrent_in_key(name) or is_gdn_recurrent_in_key(key))
        }
        skipped_gdn = before_gdn - len(targets)
        if skipped_gdn > 0:
            print(
                f" -- [yaqa_fast] GDN guard: skipping 2-sided hout on {skipped_gdn} recurrent in_proj tensors",
                file=sys.stderr,
                flush=True,
            )

    moe_blocks: list[tuple[str, int, Any]] = []
    if collect_moe_experts:
        eff_model_key_prefix = model_key_prefix
        if eff_model_key_prefix is None:
            prefix_counts: dict[str, int] = {}
            for _name, (key, _mod) in targets.items():
                parsed = _extract_layer_idx_and_prefix(key)
                if parsed is not None:
                    pref, _l_idx = parsed
                    prefix_counts[pref] = prefix_counts.get(pref, 0) + 1
            if prefix_counts:
                eff_model_key_prefix = max(prefix_counts.items(), key=lambda kv: kv[1])[0]
        moe_blocks = _discover_hf_moe_blocks(model, key_prefix=eff_model_key_prefix)
        if moe_blocks:
            before_exp = len(targets)
            targets = {
                name: (key, mod)
                for name, (key, mod) in targets.items()
                if not (_is_routed_moe_expert_key(name) or _is_routed_moe_expert_key(key))
            }
            skipped_exp = before_exp - len(targets)
            print(
                f" -- [yaqa_fast] MoE H_out: discovered {len(moe_blocks)} MoE mlp blocks "
                f"(prefix={eff_model_key_prefix!r}, excluded {skipped_exp} per-expert linear targets from dense buffer)",
                file=sys.stderr,
                flush=True,
            )

    if not targets and not moe_blocks:
        raise RuntimeError("No decoder linear targets found")
    resume_keys = [key for key, _mod in targets.values()] if resume else []
    reject_moe_and_stale_shards(hz_weighted_hin, moe_blocks, out_path, resume_keys)

    pending_lm_head = bool(collect_lm_head_diag and lm_head_key is not None)
    pending_moe_blocks: list[tuple[str, int, Any]] = []
    if resume:
        if pending_lm_head and lm_head_key is not None:
            lm_existing = out_path / f"{lm_head_key}.safetensors"
            if lm_existing.is_file() and lm_existing.stat().st_size > 64:
                pending_lm_head = False
        pending_targets = {}
        for name, (key, mod) in targets.items():
            existing = out_path / f"{key}.safetensors"
            if existing.is_file() and existing.stat().st_size > 64:
                continue
            pending_targets[name] = (key, mod)
        skipped_cnt = len(targets) - len(pending_targets)
        if skipped_cnt > 0:
            print(
                f" -- [yaqa_fast] Resume: skipping {skipped_cnt}/{len(targets)} existing files",
                file=sys.stderr,
                flush=True,
            )
        for pref, l_idx, mlp_mod in moe_blocks:
            shared_p = out_path / f"_shared_layer_{l_idx}_experts_down.safetensors"
            if shared_p.is_file() and shared_p.stat().st_size > 64:
                continue
            pending_moe_blocks.append((pref, l_idx, mlp_mod))
        if not pending_targets and not pending_moe_blocks and not pending_lm_head:
            del model
            torch.cuda.empty_cache()
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            return len(targets)
    else:
        pending_targets = dict(targets)
        pending_moe_blocks = list(moe_blocks)

    max_seq_len = max((int(r.numel()) for r in cal_rows), default=int(cols or 2048))
    cal_hash = _hash_cal_rows(cal_rows)
    avail_bytes = (
        int(max_ram_gb * (1024**3))
        if (max_ram_gb is not None and max_ram_gb > 0)
        else _detect_available_ram_bytes()
    )
    diag_only_sfx = tuple(str(s) for s in (diag_only_suffixes or ()) if s)
    pass_batches, eff_flush_rows = plan_collection_passes(
        pending_targets,
        devices=devices,
        diag_only_suffixes=diag_only_sfx,
        seq_len=max_seq_len,
        avail_ram_bytes=avail_bytes,
        requested_flush_rows=flush_rows,
        samples=samples,
        hz_weighted_hin=hz_weighted_hin,
    )
    if not pass_batches and (pending_moe_blocks or pending_lm_head):
        pass_batches = [[]]

    in_device = model.get_input_embeddings().weight.device
    d2h_streams: dict[int, torch.cuda.Stream] = {
        d: torch.cuda.Stream(device=torch.device(f"cuda:{d}")) for d in devices
    }

    print(
        f" -- [yaqa_fast] Collection plan: {len(pending_targets)} pending tensors "
        f"({len(pass_batches)} pass(es)), flush_rows={eff_flush_rows}, "
        f"avail_ram={avail_bytes / (1024**3):.1f} GiB, GPUs={devices}, "
        f"{len(cal_rows)} rows, grad_ckpt={gc_active}, reserve_vram={eff_reserve}",
        file=sys.stderr,
        flush=True,
    )

    saved_total = len(targets) - len(pending_targets)
    chunk_t = max(1, int(logit_chunk_tokens))

    try:
        for pass_idx, batch_names in enumerate(pass_batches, start=1):
            batch_targets = {name: pending_targets[name] for name in batch_names}
            by_dev = group_targets_by_device(batch_targets, devices)
            for dev_idx, dev_items in by_dev.items():
                if dev_items and dev_idx >= 0 and dev_idx not in d2h_streams:
                    d2h_streams[dev_idx] = torch.cuda.Stream(device=torch.device(f"cuda:{dev_idx}"))

            cuda_devs = [d for d in by_dev if d >= 0 and torch.cuda.is_available()]
            per_dev_pin_budget = (
                max(64 * 1024**2, int(avail_bytes * 0.25) // max(1, len(cuda_devs)))
                if cuda_devs
                else 0
            )
            slab_pools: dict[int, _PinnedSlabPool] = {
                d: _PinnedSlabPool(
                    slab_bytes=min(256 * 1024**2, max(64 * 1024**2, per_dev_pin_budget // 4)),
                    max_total_bytes=per_dev_pin_budget,
                    pin_memory=True,
                )
                for d in cuda_devs
            }
            diag_only_keys: set[str] = {
                key
                for _n, (key, _m) in batch_targets.items()
                if diag_only_sfx and any(key.endswith(s) for s in diag_only_sfx)
            }
            gpu_accum_devs = select_gpu_accum_devs(
                by_dev, cuda_devs, diag_only_keys, hz_seq_len=max_seq_len if hz_weighted_hin else 0
            )

            hout_packed: dict[str, torch.Tensor] = {}
            hout_diag: dict[str, torch.Tensor] = {}
            hin_hz_packed: dict[str, torch.Tensor] = {}
            hin_hz_diag: dict[str, torch.Tensor] = {}
            tok_counts: dict[str, int] = {}
            tok_weight_sums: dict[str, float] = {}
            d_buffers: dict[str, list[torch.Tensor]] = {}
            x_hz_buffers: dict[str, list[torch.Tensor]] = {}
            out_dims: dict[str, int] = {}
            in_dims: dict[str, int] = {}
            key_dev: dict[str, int] = {}

            for dev_idx, items in by_dev.items():
                acc_device = (
                    torch.device(f"cuda:{dev_idx}")
                    if dev_idx in gpu_accum_devs
                    else torch.device("cpu")
                )
                for _name, key, mod in items:
                    n = int(mod.out_features)
                    k_in = int(mod.in_features)
                    out_dims[key] = n
                    in_dims[key] = k_in
                    key_dev[key] = dev_idx
                    if key in diag_only_keys:
                        hout_packed[key] = torch.zeros((0,), dtype=torch.float32, device="cpu")
                    else:
                        hout_packed[key] = torch.zeros(
                            (n * (n + 1) // 2,), dtype=torch.float32, device=acc_device
                        )
                    hout_diag[key] = torch.zeros((n,), dtype=torch.float32, device=acc_device)
                    if hz_weighted_hin:
                        hin_hz_packed[key] = torch.zeros(
                            (k_in * (k_in + 1) // 2,), dtype=torch.float32, device=acc_device
                        )
                        hin_hz_diag[key] = torch.zeros(
                            (k_in,), dtype=torch.float32, device=acc_device
                        )
                        x_hz_buffers[key] = []
                    tok_counts[key] = 0
                    tok_weight_sums[key] = 0.0
                    d_buffers[key] = []

            ckpt_path = _yaqa_partial_ckpt_path(out_path, pass_idx)
            active_moe_blocks = pending_moe_blocks if pass_idx == 1 else []
            ckpt_meta = _build_partial_ckpt_meta(
                model_dir=model_dir,
                rows=len(cal_rows),
                seqlen=max_seq_len,
                cal_hash=cal_hash,
                samples=samples,
                temperature=temperature,
                seed=seed,
                tf32=tf32,
                targets_hash=_hash_targets(out_dims),
                moe_layers_hash=_hash_moe_blocks(active_moe_blocks),
                expert_gateup_full_hout=bool(expert_gateup_full_hout),
                pass_index=pass_idx,
                total_passes=len(pass_batches),
            )
            start_row = 0
            moe_accum_init: dict[int, tuple[str, dict[str, Any]]] | None = None
            collect_lm_head_this_pass = bool(pending_lm_head and pass_idx == 1)
            lm_head_diag: torch.Tensor | None = None
            lm_head_w_sum: float = 0.0
            if resume and not diag_only_keys:
                loaded_ckpt = _load_partial_ckpt(
                    ckpt_path,
                    ckpt_meta,
                    out_dims,
                    expected_moe_layers={int(l_idx) for _p, l_idx, _m in active_moe_blocks},
                )
                if loaded_ckpt is not None:
                    start_row = int(loaded_ckpt["completed_rows"])
                    loaded_tws = loaded_ckpt.get("tok_weight_sums") or {}
                    loaded_hhz = loaded_ckpt.get("hin_hz_packed") or {}
                    reject_partial_ckpt(hz_weighted_hin, out_dims, loaded_hhz, ckpt_path)
                    for key in out_dims:
                        hout_packed[key].copy_(loaded_ckpt["hout_packed"][key])
                        hout_diag[key].copy_(loaded_ckpt["hout_diag"][key])
                        tok_counts[key] = int(loaded_ckpt["tok_counts"][key])
                        tok_weight_sums[key] = float(loaded_tws.get(key, tok_counts[key]))
                        if hz_weighted_hin and key in hin_hz_packed and key in loaded_hhz:
                            hin_hz_packed[key].copy_(loaded_hhz[key])
                    if active_moe_blocks and loaded_ckpt.get("moe_accum") is not None:
                        moe_accum_init = loaded_ckpt["moe_accum"]
                    if collect_lm_head_this_pass and isinstance(
                        loaded_ckpt.get("lm_head_diag"), torch.Tensor
                    ):
                        lm_head_diag = loaded_ckpt["lm_head_diag"].to(torch.float64).clone()
                        lm_head_w_sum = float(loaded_ckpt.get("lm_head_w_sum") or 0.0)
                    print(
                        f" -- [yaqa_fast] Resume: loaded partial checkpoint for pass "
                        f"{pass_idx}/{len(pass_batches)} at row {start_row}/{len(cal_rows)} "
                        f"from {ckpt_path.name}",
                        file=sys.stderr,
                        flush=True,
                    )
            last_ckpt_rows = start_row
            last_ckpt_t = time.monotonic()
            eff_ckpt_every_rows = max(1, int(ckpt_every_rows))
            eff_ckpt_min_interval_s = max(0.0, float(ckpt_min_interval_s))
            sync_ckpt = _save_partial_ckpt is not _DEFAULT_SAVE_PARTIAL_CKPT
            if hz_weighted_hin and not async_ckpt_snapshots_fit(
                [*hout_packed.values(), *hin_hz_packed.values()],
                staging_bytes=eff_flush_rows
                * max_seq_len
                * max(1, int(samples))
                * sum(
                    2 * (0 if key in diag_only_keys else int(mod.out_features))
                    + (2 if mod.weight.is_cuda else 4) * int(mod.in_features)
                    for key, mod in batch_targets.values()
                ),
                avail_ram_bytes=avail_bytes,
            ):
                sync_ckpt = True
                print(
                    " -- [yaqa_fast] RAM too tight for two HZ checkpoint snapshots; "
                    "using synchronous partial checkpoints",
                    file=sys.stderr,
                    flush=True,
                )
            ckpt_writer = _AsyncPartialCkptWriter(
                save_fn=_save_partial_ckpt,
                force_sync=sync_ckpt,
            )

            cur_step = [0, 0]
            cur_row_w: list[torch.Tensor | None] = [None]
            seen_lock = threading.Lock()
            seen_bwd: set[tuple[int, int, str]] = set()
            down_act_max: dict[str, torch.Tensor] = {}

            def _make_fwd_hook(
                key: str,
                _cur_step=cur_step,
                _cur_row_w=cur_row_w,
                _seen_bwd=seen_bwd,
                _seen_lock=seen_lock,
                _d_buffers=d_buffers,
                _x_hz_buffers=x_hz_buffers,
                _slab_pools=slab_pools,
                _diag_only_keys=diag_only_keys,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
                _tok_w_sums=tok_weight_sums,
            ):
                is_diag_only = key in _diag_only_keys

                def _fwd(_mod, inp, mod_out):
                    if mod_out.requires_grad:
                        rw_snap = _cur_row_w[0]
                        x_snap = (
                            inp[0].detach()
                            if (hz_weighted_hin and inp and isinstance(inp[0], torch.Tensor))
                            else None
                        )

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], key)
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, grad.shape[-1])
                            n_g = int(g2.shape[0])
                            w_use: torch.Tensor | None = None
                            if rw_snap is not None and rw_snap.numel() > 0:
                                w_use = (
                                    rw_snap.reshape(-1)[:n_g].to(dtype=torch.float32).clamp(min=0.0)
                                )
                                w_sum = float(w_use.sum().item())
                            else:
                                w_sum = float(n_g)
                            _tok_w_sums[key] += w_sum
                            if x_snap is not None and key in _x_hz_buffers:
                                x2 = x_snap.reshape(-1, int(x_snap.shape[-1]))
                                if int(x2.shape[0]) == n_g:
                                    w_hz = compute_hz_token_weights(
                                        g2, gamma=hz_weight_gamma, token_weights=w_use
                                    )
                                    x_sc = x2.to(torch.float32) * torch.sqrt(w_hz).unsqueeze(-1)
                                    stage_tensor_d2h(
                                        x_sc,
                                        _x_hz_buffers[key],
                                        d2h_streams=d2h_streams,
                                        slab_pools=_slab_pools,
                                    )
                            if is_diag_only:
                                d_acc = g2.float().square().sum(dim=0)
                                _hout_diag[key].add_(d_acc.to(_hout_diag[key].device))
                                _tok_counts[key] += n_g
                                return
                            stage_tensor_d2h(
                                g2.to(torch.bfloat16),
                                _d_buffers[key],
                                d2h_streams=d2h_streams,
                                slab_pools=_slab_pools,
                            )

                        mod_out.register_hook(_bwd)

                return _fwd

            hooks = []
            for _name, (key, mod) in batch_targets.items():
                hooks.append(mod.register_forward_hook(_make_fwd_hook(key)))
                if harvest_dead_neurons and (
                    key.endswith("down_proj") or key.endswith(".w2") or key.endswith(".fc2")
                ):

                    def _make_dead_pre(k_down: str, _act_map=down_act_max):
                        def _pre_dead(_m, args):
                            if args and isinstance(args[0], torch.Tensor):
                                x_in = args[0].detach().reshape(-1, args[0].shape[-1])
                                ch_max = x_in.abs().amax(dim=0).to(torch.float32).cpu()
                                prev = _act_map.get(k_down)
                                _act_map[k_down] = (
                                    ch_max if prev is None else torch.maximum(prev, ch_max)
                                )

                        return _pre_dead

                    hooks.append(mod.register_forward_pre_hook(_make_dead_pre(key)))

            moe_accum: dict[int, tuple[str, dict[str, Any]]] = {}
            if moe_accum_init:
                moe_accum.update(moe_accum_init)
            moe_x_cache: dict[int, torch.Tensor] = {}
            moe_block_map: dict[int, Any] = {
                int(l_idx): mlp_mod for _p, l_idx, mlp_mod in pending_moe_blocks
            }
            if pass_idx == 1 and pending_moe_blocks:

                def _make_moe_pre_hook(layer_idx: int, _moe_x=moe_x_cache):
                    def _pre(_mod, args):
                        if args and isinstance(args[0], torch.Tensor):
                            _moe_x[layer_idx] = args[0].detach().to(torch.bfloat16)

                    return _pre

                def _make_moe_fwd_hook(
                    pref: str,
                    layer_idx: int,
                    mlp_mod: Any,
                    _cur_step=cur_step,
                    _cur_row_w=cur_row_w,
                    _seen_bwd=seen_bwd,
                    _seen_lock=seen_lock,
                    _moe_accum=moe_accum,
                    _moe_x=moe_x_cache,
                    _root_mod=model,
                ):
                    def _fwd(_mod, _inp, mod_out):
                        y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
                        if not isinstance(y, torch.Tensor) or not y.requires_grad:
                            return

                        def _bwd_moe(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], f"__moe_mlp_{layer_idx}")
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(
                                mlp_mod, root_mod=_root_mod
                            )
                            if n_exp <= 0 or dw is None:
                                return
                            g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                            if layer_idx not in _moe_accum:
                                _moe_accum[layer_idx] = (
                                    pref,
                                    _init_moe_accum_state(
                                        n_exp,
                                        int(g2.shape[-1]),
                                        inter_m,
                                        expert_gateup_full_hout=expert_gateup_full_hout,
                                    ),
                                )
                            x_l = _moe_x.pop(layer_idx, None)
                            routing = (
                                _compute_moe_routing(mlp_mod, x_l, n_exp, root_mod=_root_mod)
                                if x_l is not None
                                else None
                            )
                            tk_i, tk_w = routing if routing is not None else (None, None)
                            collect_routed_moe_hout(
                                out_path,
                                layer_idx,
                                key_prefix=pref,
                                g_mlp=g2,
                                num_experts=n_exp,
                                intermediate_size=inter_m,
                                x_mlp=x_l,
                                topk_idx=tk_i,
                                topk_weights=tk_w,
                                down_weights=dw,
                                gate_weights=gw,
                                up_weights=uw,
                                expert_gateup_full_hout=expert_gateup_full_hout,
                                shrink_tau=expert_shrink_tau,
                                accum_state=_moe_accum[layer_idx][1],
                                finalize=False,
                                weight_layout=layout,
                            )

                        y.register_hook(_bwd_moe)

                    return _fwd

                for pref, l_idx, mlp_mod in pending_moe_blocks:
                    hooks.append(mlp_mod.register_forward_pre_hook(_make_moe_pre_hook(l_idx)))
                    hooks.append(
                        mlp_mod.register_forward_hook(_make_moe_fwd_hook(pref, l_idx, mlp_mod))
                    )

            def _start_graph(_mod, a, kw):
                if len(a):
                    return (a[0].detach().requires_grad_(True),) + tuple(a[1:]), kw
                kw2 = dict(kw)
                kw2["hidden_states"] = kw2["hidden_states"].detach().requires_grad_(True)
                return a, kw2

            hooks.append(first.register_forward_pre_hook(_start_graph, with_kwargs=True))

            flush_devs = sorted(by_dev.keys())

            try:
                oom_fallback_done = False
                r = start_row
                while r < len(cal_rows):
                    row = cal_rows[r]
                    row_len = int(row.shape[-1])
                    cur_row_w[0] = (
                        row_token_weights[r]
                        if (row_token_weights is not None and r < len(row_token_weights))
                        else None
                    )
                    ids = row.to(in_device)
                    if ids.ndim == 1:
                        ids = ids.unsqueeze(0)
                    elif ids.ndim > 2:
                        ids = ids.reshape(-1, ids.shape[-1])
                    # Run >4096 rows with microbatch=1 (already single row) and gradient checkpointing.
                    if row_len > 4096 and ids.shape[0] > 1:
                        ids = ids[:1]
                    gen: torch.Generator | None = None
                    out: Any = None
                    logits: Any = None
                    logits_flat: Any = None
                    vocab = 0
                    n_toks = 0
                    try:
                        for k in range(samples):
                            cur_step[0] = r
                            cur_step[1] = k
                            with seen_lock:
                                seen_bwd.clear()
                            if k == 0 or gc_active:
                                out = model(input_ids=ids, use_cache=False)
                                logits = out.logits
                                vocab = int(logits.shape[-1])
                                logits_flat = logits.detach().reshape(-1, vocab)
                                n_toks = int(logits_flat.shape[0])
                                if gen is None:
                                    gen = torch.Generator(device=logits.device).manual_seed(
                                        seed + r
                                    )
                            assert (
                                logits is not None and logits_flat is not None and gen is not None
                            )
                            grad_flat = torch.empty_like(logits_flat)
                            for t0_idx in range(0, n_toks, chunk_t):
                                t1_idx = min(n_toks, t0_idx + chunk_t)
                                probs_c = torch.softmax(
                                    logits_flat[t0_idx:t1_idx].float() / temperature, dim=-1
                                )
                                rw_cur = cur_row_w[0]
                                w_slice: torch.Tensor | None = None
                                if rw_cur is not None and rw_cur.numel() > 0:
                                    w_cand = (
                                        rw_cur.reshape(-1)[t0_idx:t1_idx]
                                        .to(device=probs_c.device, dtype=probs_c.dtype)
                                        .clamp(min=0.0)
                                    )
                                    if w_cand.numel() == (t1_idx - t0_idx):
                                        w_slice = w_cand
                                if collect_lm_head_this_pass and k == 0:
                                    if lm_head_diag is None:
                                        lm_head_diag = torch.zeros(
                                            (vocab,), dtype=torch.float64, device=probs_c.device
                                        )
                                    elif lm_head_diag.device != probs_c.device:
                                        lm_head_diag = lm_head_diag.to(device=probs_c.device)
                                    lm_head_w_sum += accumulate_lm_head_exact_diag(
                                        probs_c, lm_head_diag, token_weights=w_slice
                                    )
                                toks = torch.multinomial(probs_c, 1, generator=gen)
                                probs_c.scatter_add_(
                                    -1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype)
                                )
                                grad_c = (
                                    probs_c * torch.sqrt(w_slice).unsqueeze(-1)
                                    if w_slice is not None
                                    else probs_c
                                )
                                grad_flat[t0_idx:t1_idx] = grad_c.to(logits.dtype)
                                del probs_c, toks, grad_c
                            keep_graph = (not gc_active) and (k < samples - 1)
                            if not keep_graph:
                                grad_logits = grad_flat.reshape(logits.shape)
                                del out, logits_flat, grad_flat
                                logits.backward(grad_logits, retain_graph=False)
                                del logits, grad_logits
                                out = None
                                logits = None
                                logits_flat = None
                            else:
                                logits.backward(grad_flat.reshape(logits.shape), retain_graph=True)
                                del grad_flat
                    except torch.cuda.OutOfMemoryError:
                        moe_x_cache.clear()
                        out = None
                        logits = None
                        logits_flat = None
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        if row_len > 4096 and not oom_fallback_done:
                            cal_rows, row_token_weights, n_sliced = _fallback_slice_8k_rows(
                                cal_rows,
                                row_token_weights,
                                split_threshold=4096,
                                start_idx=r,
                            )
                            oom_fallback_done = True
                            if n_sliced > 0:
                                print(
                                    "[yaqa_fast] 8K OOM fallback -> 50% 2K / 50% 4K",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                continue
                        raise
                    moe_x_cache.clear()
                    del out, logits, logits_flat

                    if (r + 1) % eff_flush_rows == 0 or (r + 1) == len(cal_rows):
                        dt = time.time() - t0
                        print(
                            f" -- [yaqa_fast] pass {pass_idx}/{len(pass_batches)} row {r + 1}/{len(cal_rows)}, "
                            f"{dt:.0f}s elapsed",
                            file=sys.stderr,
                            flush=True,
                        )
                        flush_all_devices(
                            flush_devs,
                            pass_idx=pass_idx,
                            total_passes=len(pass_batches),
                            by_dev=by_dev,
                            out_dims=out_dims,
                            d_buffers=d_buffers,
                            hout_packed=hout_packed,
                            hout_diag=hout_diag,
                            tok_counts=tok_counts,
                            gpu_accum_devs=gpu_accum_devs,
                            slab_pools=slab_pools,
                            d2h_streams=d2h_streams,
                            x_hz_buffers=x_hz_buffers if hz_weighted_hin else None,
                            hin_hz_packed=hin_hz_packed if hz_weighted_hin else None,
                            hin_hz_diag=hin_hz_diag if hz_weighted_hin else None,
                            in_dims=in_dims if hz_weighted_hin else None,
                        )
                        rows_done = r + 1
                        total_rows = len(cal_rows)
                        now_mono = time.monotonic()
                        if rows_done < total_rows and _should_save_partial_ckpt(
                            rows_done,
                            total_rows,
                            last_ckpt_rows,
                            now_mono - last_ckpt_t,
                            ckpt_every_rows=eff_ckpt_every_rows,
                            ckpt_min_interval_s=eff_ckpt_min_interval_s,
                        ):
                            ckpt_payload: dict[str, Any] = {
                                "meta": {**ckpt_meta, "completed_rows": int(rows_done)},
                                "hout_packed": hout_packed,
                                "hout_diag": hout_diag,
                                "tok_counts": tok_counts,
                                "tok_weight_sums": tok_weight_sums,
                            }
                            if active_moe_blocks:
                                ckpt_payload["moe_accum"] = moe_accum
                            if lm_head_diag is not None:
                                ckpt_payload["lm_head_diag"] = lm_head_diag
                                ckpt_payload["lm_head_w_sum"] = lm_head_w_sum
                            if hz_weighted_hin and hin_hz_packed:
                                ckpt_payload["hin_hz_packed"] = hin_hz_packed
                            if ckpt_writer.submit(ckpt_path, ckpt_payload):
                                last_ckpt_rows = rows_done
                                last_ckpt_t = now_mono
                                print(
                                    f" -- [yaqa_fast] Queued partial checkpoint "
                                    f"{ckpt_path.name} at row {rows_done}/{total_rows}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    r += 1
            finally:
                cur_row_w[0] = None
                for h in hooks:
                    h.remove()
                ckpt_writer.close()
                for s_pool in slab_pools.values():
                    s_pool.close()

            if moe_accum:
                t_moe = time.time()
                moe_saved = 0
                for l_idx, (pref, st) in sorted(moe_accum.items()):
                    feed_router_w: torch.Tensor | None = None
                    feed_rms_g: torch.Tensor | None = None
                    feed_gw: Any = None
                    feed_uw: Any = None
                    feed_layout = "out_in"
                    if feed_cold_experts and int(l_idx) in moe_block_map:
                        mlp_mod = moe_block_map[int(l_idx)]
                        feed_router_w, feed_rms_g = _extract_moe_router_and_norm(
                            mlp_mod, root_mod=model
                        )
                        _ne, _im, feed_layout, _dw, feed_gw, feed_uw = (
                            _extract_hf_moe_expert_tensors(mlp_mod, root_mod=model)
                        )
                    _finalize_moe_accum_state(
                        out_path,
                        l_idx,
                        pref,
                        st,
                        shrink_tau=expert_shrink_tau,
                        save_workers=save_workers,
                        feed_cold_experts=feed_cold_experts,
                        cold_tau=cold_tau,
                        router_weight=feed_router_w,
                        rms_gamma=feed_rms_g,
                        gate_weights=feed_gw,
                        up_weights=feed_uw,
                        weight_layout=feed_layout,
                    )
                    moe_saved += 1 + 2 * int(st["num_experts"])
                saved_total += moe_saved
                print(
                    f" -- [yaqa_fast] Finalized {len(moe_accum)} MoE layers "
                    f"({moe_saved} files+symlinks) in {time.time() - t_moe:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                moe_accum.clear()
                moe_x_cache.clear()

            ts = time.time()
            saved = save_hessian_shards(
                out_path,
                hout_packed=hout_packed,
                hout_diag=hout_diag,
                tok_counts=tok_counts,
                tok_weight_sums=tok_weight_sums,
                diag_only_keys=diag_only_keys,
                save_workers=save_workers,
                ledoit_wolf_shrink=ledoit_wolf_shrink,
                hin_hz_packed=hin_hz_packed if hz_weighted_hin else None,
            )
            saved_total += len(saved)

            if collect_lm_head_this_pass and lm_head_diag is not None and lm_head_key is not None:
                lm_denom = max(1e-12, float(lm_head_w_sum))
                lm_tensors = {
                    "hout_diag": (lm_head_diag / lm_denom).to(torch.float32).cpu().contiguous(),
                }
                lm_tmp = (
                    out_path / f"{lm_head_key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                )
                lm_dst = out_path / f"{lm_head_key}.safetensors"
                save_file(lm_tensors, str(lm_tmp))
                os.replace(lm_tmp, lm_dst)
                saved_total += 1
                pending_lm_head = False

            if harvest_dead_neurons and down_act_max:
                dead_tensors: dict[str, torch.Tensor] = {}
                for k_down, act_max in sorted(down_act_max.items()):
                    mask = detect_dead_neurons(act_max, threshold=dead_neuron_threshold)
                    dead_tensors[f"{k_down}.dead_mask"] = mask.to(torch.uint8).cpu().contiguous()
                    dead_tensors[f"{k_down}.act_max_abs"] = (
                        act_max.to(torch.float32).cpu().contiguous()
                    )
                dn_tmp = (
                    out_path / f"_dead_neurons.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                )
                dn_dst = out_path / "_dead_neurons.safetensors"
                save_file(dead_tensors, str(dn_tmp))
                os.replace(dn_tmp, dn_dst)

            _cleanup_partial_ckpt(ckpt_path)
            print(
                f" -- [yaqa_fast] Pass {pass_idx}/{len(pass_batches)} saved {len(saved)} Hessian files "
                f"in {time.time() - ts:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            del (
                hout_packed,
                hout_diag,
                hin_hz_packed,
                hin_hz_diag,
                d_buffers,
                x_hz_buffers,
                tok_counts,
                tok_weight_sums,
                out_dims,
                in_dims,
                slab_pools,
                gpu_accum_devs,
                key_dev,
            )
            gc.collect()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        del model
        torch.cuda.empty_cache()

    print(
        f" -- [yaqa_fast] Finished {saved_total}/{len(targets)} Hessian files in {time.time() - t0:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    return saved_total


def run_fast_yaqa_hessians(
    model_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    devices: list[int],
    reserve_vram: list[float] | None = None,
    rows: int | None = None,
    cols: int | None = None,
    flush_rows: int = 16,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    tf32: bool = True,
    save_workers: int = 8,
    grad_ckpt: bool = True,
    logit_chunk_tokens: int = 256,
    max_ram_gb: float | None = None,
    resume: bool = True,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    alpha_vis: float = 0.10,
    image_token_id: int | None = None,
    multimodal_batches: Any = None,
    processor: Any = None,
    model_key_prefix: str | None = None,
    backend: str = "auto",
    diag_only_suffixes: Sequence[str] | None = None,
    collect_lm_head_diag: bool = True,
    ledoit_wolf_shrink: bool = False,
    harvest_dead_neurons: bool = False,
    dead_neuron_threshold: float = 1e-6,
    hz_weighted_hin: bool = False,
    hz_weight_gamma: float = 0.5,
) -> int:
    """High-level entry point for fast YAQA H_out collection with GDN guard and routed MoE support."""
    return collect_yaqa_1pass(
        model_dir,
        cal_data,
        out_dir,
        devices=devices,
        reserve_vram=reserve_vram,
        rows=rows,
        cols=cols,
        flush_rows=flush_rows,
        ckpt_every_rows=ckpt_every_rows,
        ckpt_min_interval_s=ckpt_min_interval_s,
        samples=samples,
        temperature=temperature,
        seed=seed,
        tf32=tf32,
        save_workers=save_workers,
        grad_ckpt=grad_ckpt,
        logit_chunk_tokens=logit_chunk_tokens,
        max_ram_gb=max_ram_gb,
        resume=resume,
        skip_gdn_in_hout=skip_gdn_in_hout,
        collect_moe_experts=collect_moe_experts,
        expert_gateup_full_hout=expert_gateup_full_hout,
        expert_shrink_tau=expert_shrink_tau,
        feed_cold_experts=feed_cold_experts,
        cold_tau=cold_tau,
        alpha_vis=alpha_vis,
        image_token_id=image_token_id,
        multimodal_batches=multimodal_batches,
        processor=processor,
        model_key_prefix=model_key_prefix,
        backend=backend,
        diag_only_suffixes=diag_only_suffixes,
        collect_lm_head_diag=collect_lm_head_diag,
        ledoit_wolf_shrink=ledoit_wolf_shrink,
        harvest_dead_neurons=harvest_dead_neurons,
        dead_neuron_threshold=dead_neuron_threshold,
        hz_weighted_hin=hz_weighted_hin,
        hz_weight_gamma=hz_weight_gamma,
    )
