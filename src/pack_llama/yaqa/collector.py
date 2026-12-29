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
from concurrent.futures import ThreadPoolExecutor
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
    can_accumulate_on_gpu,
    plan_yaqa_ram_batches,
)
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
from .stream_layers import (
    _collect_yaqa_exl3_fallback,
    _collect_yaqa_stream_hf_model,
    should_stream_yaqa_layers,
)
from .syrk import (
    _syrk_upper_bf16_to_f32_add_,
    accumulate_hessian_from_buffers,
    pack_sym_gpu,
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
) -> int:
    """Collect full FP32 `Hout` (or diag-only for `diag_only_suffixes`) for decoder layers, auto-batching by host RAM.

    Streams BF16 backward gradients `d` asynchronously to pinned host RAM for
    `flush_rows` rows, then runs Triton BF16 upper-triangular packed SYRK on all GPUs
    in parallel and accumulates into packed upper-tri FP32 host arrays. Automatically
    shrinks `flush_rows` or splits into multiple target passes when RAM is tight, and
    skips already-saved `.safetensors` files when `resume=True`.
    """
    from safetensors.torch import save_file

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
    targets, first, _last, _head = yh.find_targets(ns, model)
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

    pending_moe_blocks: list[tuple[str, int, Any]] = []
    if resume:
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
        if not pending_targets and not pending_moe_blocks:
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
    plan_dims = [
        (
            name,
            1
            if (diag_only_sfx and any(key.endswith(s) for s in diag_only_sfx))
            else int(mod.out_features),
        )
        for name, (key, mod) in pending_targets.items()
    ]
    pass_batches, eff_flush_rows = plan_yaqa_ram_batches(
        plan_dims,
        seq_len=max_seq_len,
        avail_ram_bytes=avail_bytes,
        requested_flush_rows=flush_rows,
    )
    if not pass_batches and pending_moe_blocks:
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
            by_dev: dict[int, list[tuple[str, str, Any]]] = {d: [] for d in devices}
            for name, (key, mod) in batch_targets.items():
                if mod.weight.device.type == "cuda":
                    dev_idx = (
                        int(mod.weight.device.index) if mod.weight.device.index is not None else 0
                    )
                else:
                    dev_idx = int(devices[0]) if devices else -1
                by_dev.setdefault(dev_idx, []).append((name, key, mod))
                if dev_idx >= 0 and dev_idx not in d2h_streams:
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
            gpu_accum_devs: set[int] = set()
            for d in cuda_devs:
                dev_dims = [
                    (key, int(mod.out_features))
                    for _n, key, mod in by_dev.get(d, [])
                    if key not in diag_only_keys
                ]
                if not dev_dims:
                    continue
                try:
                    free_vram, _tot_vram = torch.cuda.mem_get_info(torch.device(f"cuda:{d}"))
                except Exception:
                    free_vram = 0
                if can_accumulate_on_gpu(
                    dev_dims, free_vram_bytes=int(free_vram), token_chunk=2048
                ):
                    gpu_accum_devs.add(d)
                else:
                    print(
                        f" -- [yaqa_fast] VRAM tight on cuda:{d}; using CPU Hessian accumulation fallback",
                        file=sys.stderr,
                        flush=True,
                    )

            hout_packed: dict[str, torch.Tensor] = {}
            hout_diag: dict[str, torch.Tensor] = {}
            tok_counts: dict[str, int] = {}
            tok_weight_sums: dict[str, float] = {}
            d_buffers: dict[str, list[torch.Tensor]] = {}
            out_dims: dict[str, int] = {}
            key_dev: dict[str, int] = {}

            for dev_idx, items in by_dev.items():
                acc_device = (
                    torch.device(f"cuda:{dev_idx}")
                    if dev_idx in gpu_accum_devs
                    else torch.device("cpu")
                )
                for _name, key, mod in items:
                    n = int(mod.out_features)
                    out_dims[key] = n
                    key_dev[key] = dev_idx
                    if key in diag_only_keys:
                        hout_packed[key] = torch.zeros((0,), dtype=torch.float32, device="cpu")
                    else:
                        hout_packed[key] = torch.zeros(
                            (n * (n + 1) // 2,), dtype=torch.float32, device=acc_device
                        )
                    hout_diag[key] = torch.zeros((n,), dtype=torch.float32, device=acc_device)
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
                    for key in out_dims:
                        hout_packed[key].copy_(loaded_ckpt["hout_packed"][key])
                        hout_diag[key].copy_(loaded_ckpt["hout_diag"][key])
                        tok_counts[key] = int(loaded_ckpt["tok_counts"][key])
                        tok_weight_sums[key] = float(loaded_tws.get(key, tok_counts[key]))
                    if active_moe_blocks and loaded_ckpt.get("moe_accum") is not None:
                        moe_accum_init = loaded_ckpt["moe_accum"]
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
            ckpt_writer = _AsyncPartialCkptWriter(
                save_fn=_save_partial_ckpt,
                force_sync=(_save_partial_ckpt is not _DEFAULT_SAVE_PARTIAL_CKPT),
            )

            cur_step = [0, 0]
            cur_row_w: list[torch.Tensor | None] = [None]
            seen_lock = threading.Lock()
            seen_bwd: set[tuple[int, int, str]] = set()

            def _make_fwd_hook(
                key: str,
                _cur_step=cur_step,
                _cur_row_w=cur_row_w,
                _seen_bwd=seen_bwd,
                _seen_lock=seen_lock,
                _d_buffers=d_buffers,
                _slab_pools=slab_pools,
                _diag_only_keys=diag_only_keys,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
                _tok_w_sums=tok_weight_sums,
            ):
                is_diag_only = key in _diag_only_keys

                def _fwd(_mod, _inp, mod_out):
                    if mod_out.requires_grad:
                        rw_snap = _cur_row_w[0]

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_step[0], _cur_step[1], key)
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, grad.shape[-1])
                            n_g = int(g2.shape[0])
                            if rw_snap is not None and rw_snap.numel() > 0:
                                w_use = (
                                    rw_snap.reshape(-1)[:n_g].to(dtype=torch.float32).clamp(min=0.0)
                                )
                                w_sum = float(w_use.sum().item())
                            else:
                                w_sum = float(n_g)
                            _tok_w_sums[key] += w_sum
                            if is_diag_only:
                                d_acc = g2.float().square().sum(dim=0)
                                _hout_diag[key].add_(d_acc.to(_hout_diag[key].device))
                                _tok_counts[key] += n_g
                                return
                            g2 = g2.to(torch.bfloat16)
                            if g2.is_cuda:
                                dev_idx = g2.device.index
                                cstream = d2h_streams.get(dev_idx)
                                if cstream is not None:
                                    cstream.wait_stream(torch.cuda.current_stream(g2.device))
                                    pool = _slab_pools.get(dev_idx)
                                    with torch.cuda.stream(cstream):
                                        if pool is not None:
                                            host_buf = pool.alloc(g2.shape, torch.bfloat16)
                                        else:
                                            host_buf = torch.empty(
                                                g2.shape, dtype=torch.bfloat16, pin_memory=True
                                            )
                                        host_buf.copy_(g2, non_blocking=True)
                                    g2.record_stream(cstream)
                                    _d_buffers[key].append(host_buf)
                                    return
                            _d_buffers[key].append(g2.cpu())

                        mod_out.register_hook(_bwd)

                return _fwd

            hooks = []
            for _name, (key, mod) in batch_targets.items():
                hooks.append(mod.register_forward_hook(_make_fwd_hook(key)))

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

            def _flush_device(
                dev_idx: int,
                _by_dev=by_dev,
                _out_dims=out_dims,
                _d_buffers=d_buffers,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
                _gpu_accum_devs=gpu_accum_devs,
                _slab_pools=slab_pools,
            ) -> None:
                if dev_idx < 0:
                    items = _by_dev.get(dev_idx, [])
                    for _name, key, _mod in items:
                        bufs = _d_buffers[key]
                        if not bufs:
                            continue
                        if _hout_packed[key].numel() == 0:
                            for buf in bufs:
                                _hout_diag[key].add_(buf.float().square().sum(dim=0))
                                _tok_counts[key] += int(buf.shape[0])
                        else:
                            _tok_counts[key] += accumulate_hessian_from_buffers(
                                bufs, _hout_packed[key], _hout_diag[key]
                            )
                        bufs.clear()
                    return
                dev = torch.device(f"cuda:{dev_idx}")
                torch.cuda.set_device(dev)
                d2h_streams[dev_idx].synchronize()
                items = _by_dev.get(dev_idx, [])
                if not items:
                    return
                full_dims = [_out_dims[key] for _, key, _ in items if _hout_packed[key].numel() > 0]
                max_n = max(full_dims, default=0)
                scratch: torch.Tensor | None = (
                    torch.empty((max_n, max_n), dtype=torch.float32, device=dev)
                    if max_n > 0
                    else None
                )
                f32_stage: torch.Tensor | None = (
                    torch.empty((2048, max_n), dtype=torch.float32, device=dev)
                    if max_n > 0
                    else None
                )
                use_gpu_acc = dev_idx in _gpu_accum_devs
                try:
                    if use_gpu_acc:
                        for _name, key, _mod in items:
                            bufs = _d_buffers[key]
                            if not bufs:
                                continue
                            if _hout_packed[key].numel() == 0:
                                for buf in bufs:
                                    sub = buf.to(dev, non_blocking=True)
                                    _hout_diag[key].add_(
                                        sub.float().square().sum(dim=0).to(_hout_diag[key].device)
                                    )
                                    _tok_counts[key] += int(sub.shape[0])
                                continue
                            _tok_counts[key] += accumulate_hessian_from_buffers(
                                bufs,
                                _hout_packed[key],
                                _hout_diag[key],
                                scratch=scratch,
                                f32_stage=f32_stage,
                                token_chunk=2048,
                                non_blocking_h2d=True,
                            )
                        # Single sync per device per flush before resetting the pinned slab pool.
                        torch.cuda.current_stream(dev).synchronize()
                        for _name, key, _mod in items:
                            _d_buffers[key].clear()
                    else:
                        for _name, key, _mod in items:
                            bufs = _d_buffers[key]
                            if not bufs:
                                continue
                            if _hout_packed[key].numel() == 0:
                                for buf in bufs:
                                    sub = buf.to(dev, non_blocking=True)
                                    _hout_diag[key].add_(sub.float().square().sum(dim=0).cpu())
                                    _tok_counts[key] += int(sub.shape[0])
                                continue
                            assert scratch is not None and f32_stage is not None
                            n = _out_dims[key]
                            mat = scratch[:n, :n]
                            mat.zero_()
                            n_tok = 0
                            for buf in bufs:
                                sub = buf.to(dev, non_blocking=True)
                                n_tok += int(sub.shape[0])
                                _syrk_upper_bf16_to_f32_add_(
                                    sub, mat, token_chunk=2048, f32_stage=f32_stage
                                )
                                del sub
                            packed_delta = pack_sym_gpu(mat).cpu()
                            diag_delta = mat.diagonal().contiguous().cpu()
                            _hout_packed[key].add_(packed_delta)
                            _hout_diag[key].add_(diag_delta)
                            _tok_counts[key] += n_tok
                            del packed_delta, diag_delta
                        torch.cuda.current_stream(dev).synchronize()
                        for _name, key, _mod in items:
                            _d_buffers[key].clear()
                finally:
                    pool = _slab_pools.get(dev_idx)
                    if pool is not None:
                        pool.reset()
                    if scratch is not None:
                        del scratch
                    if f32_stage is not None:
                        del f32_stage
                    if not use_gpu_acc:
                        torch.cuda.empty_cache()

            flush_devs = sorted(by_dev.keys())

            def _flush_all(
                _flush_dev=_flush_device, _pass_idx=pass_idx, _flush_devs=flush_devs
            ) -> None:
                tf = time.time()
                with ThreadPoolExecutor(max_workers=max(1, len(_flush_devs))) as pool:
                    futs = [pool.submit(_flush_dev, d) for d in _flush_devs]
                    for f in futs:
                        f.result()
                print(
                    f" -- [yaqa_fast] Flushed pass {_pass_idx}/{len(pass_batches)} "
                    f"across {len(_flush_devs)} GPUs in {time.time() - tf:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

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
                                toks = torch.multinomial(probs_c, 1, generator=gen)
                                probs_c.scatter_add_(
                                    -1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype)
                                )
                                grad_c = probs_c
                                rw_cur = cur_row_w[0]
                                if rw_cur is not None and rw_cur.numel() > 0:
                                    w_slice = (
                                        rw_cur.reshape(-1)[t0_idx:t1_idx]
                                        .to(device=probs_c.device, dtype=probs_c.dtype)
                                        .clamp(min=0.0)
                                    )
                                    if w_slice.numel() == (t1_idx - t0_idx):
                                        grad_c = probs_c * torch.sqrt(w_slice).unsqueeze(-1)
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
                        _flush_all()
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

            def _save_one(
                key: str,
                _hout_packed=hout_packed,
                _hout_diag=hout_diag,
                _tok_counts=tok_counts,
                _tok_w_sums=tok_weight_sums,
                _diag_only_keys=diag_only_keys,
            ) -> str:
                denom = max(
                    1e-12, float(_tok_w_sums.get(key, 0.0)) or float(max(1, _tok_counts[key]))
                )
                if key in _diag_only_keys:
                    tensors = {
                        "hout_diag": (_hout_diag[key] / denom).detach().cpu().contiguous(),
                    }
                else:
                    tensors = {
                        "hout": (_hout_packed[key] / denom).detach().cpu().contiguous(),
                        "hout_diag": (_hout_diag[key] / denom).detach().cpu().contiguous(),
                    }
                tmp = out_path / f"{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                dst = out_path / f"{key}.safetensors"
                save_file(tensors, str(tmp))
                os.replace(tmp, dst)
                return key

            with ThreadPoolExecutor(max_workers=max(1, save_workers)) as pool:
                saved = list(pool.map(_save_one, list(hout_packed.keys())))
            saved_total += len(saved)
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
                d_buffers,
                tok_counts,
                tok_weight_sums,
                out_dims,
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
    )
