"""Pass-1 teacher cache resolution and Pass-2 in-place EXL3 decoder surgery."""

from __future__ import annotations

import gc
import os
import sys
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .autograd import _HAS_EXLLAMAV3_EXT, compute_l2_slice_cols
from .loss_stream import _can_use_hgemm
from .surgery_hf import (
    _build_skeleton_from_quant_dir,
    _CompressedEXL3Linear,
    _find_decoder_layers,
    _is_lm_head_module_name,
    _is_non_text_module_name,
    _LogCoordNormState,
    _probe_norm_weight_offset,
    _reconstruct_exl3_unit_weight,
    _ScaledFrozenLinear,
)
from .teacher_cache import (
    PolishOutOfMemoryError,
    StreamedBlockOffloader,
    _collect_pre_head_batched,
    _collect_streamed_teacher_pre_head,
    _extract_logit_scaling,
    _load_teacher_cache_with_general,
    _read_logit_scaling_from_dir,
    _save_teacher_cache,
    _teacher_cache_fingerprint,
    find_out_of_memory,
    layer_offloaded_forward,
    require_host_ram_for_teacher,
    resolve_teacher_cache_path,
)


def _collect_hf_teacher(
    *,
    offload: bool,
    ref_path: Path,
    batch_groups: Sequence[list[torch.Tensor]],
    dev: torch.device,
    load_dt: torch.dtype,
    load_hf_model: Callable[..., Any],
    get_pre_head: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, list[list[torch.Tensor]], tuple[float, float]]:
    """Return lm_head, pre-head hiddens per batch group and logit scaling of the HF teacher.

    The teacher lives only in this frame, so returning or raising drops it. With offload it
    stays in host RAM and its decoder layers visit dev one at a time.
    """
    if offload:
        require_host_ram_for_teacher(ref_path, [b for group in batch_groups for b in group])
    model = load_hf_model(on_cpu=offload)
    model.eval()
    lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
    # Cast on dev in both modes; a combined device and dtype move would cast on the CPU.
    lm_head_w = model.get_output_embeddings().weight.detach().to(dev).to(dtype=lm_head_dt).cpu()
    forward_ctx: Any = nullcontext()
    if offload:
        layers = _find_decoder_layers(model)
        if layers is None:
            raise RuntimeError("could not locate decoder layers for the layer_offload teacher")
        base = getattr(model, "model", getattr(model, "transformer", None))
        trunk = model if base is None else getattr(base, "language_model", base)
        forward_ctx = layer_offloaded_forward(trunk, layers, dev)
    with torch.no_grad(), forward_ctx:
        hiddens = [
            _collect_pre_head_batched(
                model, group, get_pre_head_fn=get_pre_head, max_mbs_short=8, max_mbs_mid=4
            )
            for group in batch_groups
        ]
    return lm_head_w, hiddens, _extract_logit_scaling(getattr(model, "config", None))


def prepare_teacher_and_cache(
    *,
    root: Path,
    ref_path: Path,
    shard_map: dict[str, str],
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    steps: int,
    token_weights: list[torch.Tensor] | None,
    row_pool_labels: list[str] | None,
    output_multiplier: float | None,
    final_logit_softcapping: float | None,
    teacher_cache_path: Path | str | None,
    use_stream: bool,
    dev: torch.device,
    load_dt: torch.dtype,
    load_hf_model: Callable[..., Any],
    get_pre_head: Callable[..., torch.Tensor],
    general_val_batches: list[torch.Tensor] | None = None,
    auto_teacher: str | None = None,
) -> dict[str, Any]:
    """Load or collect Pass-1 teacher pre-head states and build the student skeleton.

    auto_teacher is the HF teacher mode picked by a preflight check. It replaces the exllamav3
    teacher that use_stream alone selects, and PACK_LLAMA_STAGE5_TEACHER overrides it.
    """
    # Pass 1: Collect teacher pre-lm_head hidden states and lm_head weight.
    # Budget Pass-1 teacher collection to the rows actually needed by `steps` so 64-128 step runs
    # do not compute BF16 hidden states for unused tail rows, while allowing prefix reuse across rungs.
    orig_train_batches = list(train_batches)
    n_needed = min(len(orig_train_batches), max(64, int(steps)))
    if len(orig_train_batches) > 128 and int(steps) <= 128:
        n_needed = min(n_needed, 128)
    train_batches = list(orig_train_batches[:n_needed])
    eff_token_weights_in: list[torch.Tensor] | None = (
        list(token_weights[:n_needed]) if token_weights is not None else None
    )
    eff_row_pool_labels: list[str] | None = (
        [str(lbl) for lbl in row_pool_labels[:n_needed]] if row_pool_labels is not None else None
    )
    gv_batches = list(general_val_batches or ())

    teacher_train: list[torch.Tensor] | None = None
    teacher_val: list[torch.Tensor] | None = None
    teacher_general_val: list[torch.Tensor] | None = None
    lm_head_w: torch.Tensor | None = None
    eff_out_mult = 1.0 if output_multiplier is None else float(output_multiplier)
    eff_softcap = 0.0 if final_logit_softcapping is None else float(final_logit_softcapping)
    teacher: Any = None
    forced_mode = os.environ.get("PACK_LLAMA_STAGE5_TEACHER", "").strip()
    if forced_mode not in ("", "resident", "layer_offload"):
        raise ValueError(
            f"PACK_LLAMA_STAGE5_TEACHER must be resident or layer_offload, got {forced_mode!r}"
        )

    reused_quant_skeleton = False
    resolved_cache_path = resolve_teacher_cache_path(root, teacher_cache_path)
    save_cache_target = (
        resolved_cache_path
        if (resolved_cache_path is not None and resolved_cache_path.suffix.lower() != ".pt")
        else None
    )
    cache_fp = (
        _teacher_cache_fingerprint(ref_path, train_batches, val_batches, gv_batches or None)
        if resolved_cache_path is not None
        else None
    )

    def _prefix_fp(n_cached_tr: int) -> str | None:
        if n_cached_tr <= 0 or n_cached_tr > len(orig_train_batches):
            return None
        return _teacher_cache_fingerprint(
            ref_path, orig_train_batches[:n_cached_tr], val_batches, gv_batches or None
        )

    def _try_save_cache(
        lm_head_t: torch.Tensor,
        tr_h: list[torch.Tensor],
        va_h: list[torch.Tensor],
        gv_h: list[torch.Tensor] | None = None,
    ) -> None:
        if save_cache_target is None:
            return
        try:
            _save_teacher_cache(
                save_cache_target,
                lm_head_t,
                tr_h,
                va_h,
                teacher_general_val=gv_h,
                fingerprint=cache_fp,
            )
            print(
                f"[pack-llama] stage5 saved teacher cache: {save_cache_target} "
                f"(tr={len(tr_h)}, va={len(va_h)}, gva={len(gv_h or ())})",
                file=sys.stderr,
                flush=True,
            )
        except OSError as exc:
            print(
                f"[pack-llama] warn: could not save teacher cache {save_cache_target}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if resolved_cache_path is not None and not forced_mode:
        cached = _load_teacher_cache_with_general(
            resolved_cache_path,
            len(train_batches),
            len(val_batches),
            n_general_val=len(gv_batches),
            expected_fingerprint=cache_fp,
            allow_prefix=True,
            prefix_fingerprint_fn=_prefix_fp,
        )
        if cached is not None:
            lm_head_cpu, teacher_train, teacher_val, teacher_general_val = cached
            if len(teacher_train) < len(train_batches):
                n_used = len(teacher_train)
                train_batches = train_batches[:n_used]
                if eff_token_weights_in is not None:
                    eff_token_weights_in = eff_token_weights_in[:n_used]
                if eff_row_pool_labels is not None:
                    eff_row_pool_labels = eff_row_pool_labels[:n_used]
            lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
            lm_head_w = lm_head_cpu.to(dtype=lm_head_dt).cpu()
            c_mult, c_cap = _read_logit_scaling_from_dir(ref_path)
            if output_multiplier is None:
                eff_out_mult = c_mult
            if final_logit_softcapping is None:
                eff_softcap = c_cap
            print(
                f"[pack-llama] stage5 reused teacher cache: {resolved_cache_path} "
                f"(tr={len(teacher_train)}, va={len(teacher_val)}, gva={len(teacher_general_val or ())})",
                file=sys.stderr,
                flush=True,
            )

    if teacher_train is not None:
        teacher_mode = "disk_cache"
    else:
        teacher_mode = "streamed" if use_stream else "resident"
    teacher_oom_retry = False
    selected_mode = forced_mode or auto_teacher
    if teacher_train is None and (selected_mode or not use_stream):
        modes = (selected_mode,) if selected_mode else ("resident", "layer_offload")
        collected = None
        for teacher_mode in modes:
            try:
                collected = _collect_hf_teacher(
                    offload=teacher_mode == "layer_offload",
                    ref_path=ref_path,
                    batch_groups=(train_batches, val_batches, gv_batches),
                    dev=dev,
                    load_dt=load_dt,
                    load_hf_model=load_hf_model,
                    get_pre_head=get_pre_head,
                )
            except (RuntimeError, MemoryError) as exc:
                if not isinstance(exc, MemoryError) and find_out_of_memory(exc) is None:
                    raise
                if teacher_mode == modes[-1]:
                    raise PolishOutOfMemoryError(
                        "teacher_cache", teacher_mode, exc, oom_retry=teacher_oom_retry
                    ) from exc
                teacher_oom_retry = True
                print(
                    f"[pack-llama] stage5 teacher cache: {teacher_mode} OOM, retrying with {modes[-1]}",
                    file=sys.stderr,
                    flush=True,
                )
            # Outside the handler: the exception's traceback keeps the failed teacher alive.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if collected is not None:
                break
        assert collected is not None
        lm_head_w, (teacher_train, teacher_val, gv_hiddens), (cfg_mult, cfg_cap) = collected
        teacher_general_val = gv_hiddens or None
        if output_multiplier is None:
            eff_out_mult = cfg_mult
        if final_logit_softcapping is None:
            eff_softcap = cfg_cap
        _try_save_cache(lm_head_w, teacher_train, teacher_val, teacher_general_val)
    if use_stream:
        if teacher_train is None or teacher_val is None or lm_head_w is None:
            try:
                all_val_in = val_batches + gv_batches if gv_batches else val_batches
                (
                    teacher_train,
                    all_va_out,
                    lm_head_cpu,
                    s_mult,
                    s_cap,
                ) = _collect_streamed_teacher_pre_head(ref_path, train_batches, all_val_in, dev)
                teacher_val = all_va_out[: len(val_batches)]
                teacher_general_val = all_va_out[len(val_batches) :] if gv_batches else None
                lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
                lm_head_w = lm_head_cpu.to(dtype=lm_head_dt).cpu()
                if output_multiplier is None:
                    eff_out_mult = s_mult
                if final_logit_softcapping is None:
                    eff_softcap = s_cap
                _try_save_cache(lm_head_cpu, teacher_train, teacher_val, teacher_general_val)
            except (
                ImportError,
                RuntimeError,
                ValueError,
                OSError,
                KeyError,
                AttributeError,
            ) as exc:
                if find_out_of_memory(exc) is not None:
                    raise
                print(
                    f"[pack-llama] stage5 streamed teacher failed, using CPU-resident HF teacher: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                teacher_mode = "cpu_offload"
                teacher_train = None
                teacher_val = None
                lm_head_w = None
        if teacher_train is None or teacher_val is None or lm_head_w is None:
            # Fallback to CPU-resident HF teacher and reuse it directly for Pass 2 (no double 100 GB load).
            t_hf = load_hf_model(on_cpu=True)
            t_hf.eval()
            cfg_out_mult, cfg_softcap = _extract_logit_scaling(getattr(t_hf, "config", None))
            eff_out_mult = cfg_out_mult if output_multiplier is None else float(output_multiplier)
            eff_softcap = (
                cfg_softcap if final_logit_softcapping is None else float(final_logit_softcapping)
            )
            lm_head_w = t_hf.get_output_embeddings().weight.detach().to(dtype=load_dt).cpu()
            with torch.no_grad():
                old_dev = dev
                try:
                    t_hf_layers = _find_decoder_layers(t_hf)
                    if t_hf_layers is None:
                        raise RuntimeError(
                            "Could not locate decoder layers for streamed teacher fallback"
                        )
                    base_m = getattr(t_hf, "model", getattr(t_hf, "transformer", None))
                    base_m = (
                        getattr(base_m, "language_model", base_m) if base_m is not None else t_hf
                    )
                    emb = t_hf.get_input_embeddings()
                    final_norm = getattr(base_m, "norm", getattr(base_m, "ln_f", None))
                    rot_fn = getattr(base_m, "rotary_emb", None)
                    t_off = StreamedBlockOffloader(t_hf_layers, old_dev)

                    def _stream_teacher_one(batch: torch.Tensor) -> torch.Tensor:
                        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to("cpu")
                        h = emb(ids).to(old_dev)
                        seq_len = int(ids.shape[1])
                        pos_ids = (
                            torch.arange(seq_len, device=old_dev)
                            .unsqueeze(0)
                            .expand(ids.shape[0], -1)
                        )
                        pos_emb = rot_fn(h, pos_ids) if rot_fn is not None else None
                        for li in range(len(t_hf_layers)):
                            t_off.activate(li)
                            blk = t_hf_layers[li]
                            if pos_emb is not None:
                                b_out = blk(h, position_embeddings=pos_emb, use_cache=False)
                            else:
                                b_out = blk(h, use_cache=False)
                            h = b_out[0] if isinstance(b_out, tuple) else b_out
                            t_off.evict(li)
                        if final_norm is not None:
                            final_norm.to(old_dev)
                            h = final_norm(h)
                            final_norm.to("cpu")
                        return h.detach().to(torch.float16).cpu()

                    teacher_train = [_stream_teacher_one(b) for b in train_batches]
                    teacher_val = [_stream_teacher_one(b) for b in val_batches]
                    teacher_general_val = (
                        [_stream_teacher_one(b) for b in gv_batches] if gv_batches else None
                    )
                    t_off.evict_all()
                except Exception as exc:
                    if find_out_of_memory(exc) is not None:
                        raise
                    del t_hf
                    gc.collect()
                    return {"error": f"stream_layers_unsupported: {exc}"}
            _try_save_cache(lm_head_w, teacher_train, teacher_val, teacher_general_val)
            teacher = t_hf
        else:
            # Avoid loading a 100 GB CPU BF16 model when quant_dir already supplies non-trellis weights.
            skel = _build_skeleton_from_quant_dir(ref_path, root, shard_map, load_dt)
            if skel is not None:
                teacher = skel
                reused_quant_skeleton = True
            else:
                teacher = load_hf_model(on_cpu=True)
                teacher.eval()
    else:
        skel = _build_skeleton_from_quant_dir(ref_path, root, shard_map, load_dt)
        if skel is not None:
            teacher = skel
            reused_quant_skeleton = True
        else:
            teacher = load_hf_model(on_cpu=True)
            teacher.eval()

    # Pass 2: Replace every quantized decoder nn.Linear in-place with _CompressedEXL3Linear or _ScaledFrozenLinear!
    shard_tensors: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_tensors:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_tensors[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_tensors[rel].get(key)

    return {
        "train_batches": train_batches,
        "eff_token_weights_in": eff_token_weights_in,
        "eff_row_pool_labels": eff_row_pool_labels,
        "teacher_train": teacher_train,
        "teacher_val": teacher_val,
        "teacher_general_val": teacher_general_val,
        "lm_head_w": lm_head_w,
        "eff_out_mult": eff_out_mult,
        "eff_softcap": eff_softcap,
        "teacher": teacher,
        "teacher_mode": teacher_mode,
        "teacher_oom_retry": teacher_oom_retry,
        "reused_quant_skeleton": reused_quant_skeleton,
        "resolved_cache_path": resolved_cache_path,
    }


def apply_exl3_decoder_surgery(
    *,
    teacher: Any,
    root: Path,
    shard_map: dict[str, str],
    dev: torch.device,
    bits: float,
    use_compressed_exl3: bool,
    use_stream: bool,
    slice_cols: int | None,
    eff_slice_cols: int,
    polish_suh: bool,
    polish_norms: bool,
    polish_bias: bool,
    polish_lm_head: bool = True,
    max_scale_delta: float = 0.12,
    max_norm_delta: float = 0.06,
) -> tuple[
    list[tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]], int
]:
    """Replace quantized decoder (and optional lm_head) nn.Linear submodules with EXL3 wrappers."""
    shard_tensors: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_tensors:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_tensors[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_tensors[rel].get(key)

    for p in teacher.parameters():
        p.requires_grad_(False)

    param_dev = dev
    # Each entry: (checkpoint_key, trainable_param, export_fn, orig_dtype, is_relative_delta, k_bits, base_tensor_or_none)
    trainable: list[
        tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]
    ] = []
    used_compressed = 0
    replaced_cuda_linears = 0
    # Store only module name strings so replaced nn.Linear weights are freed immediately.
    mod_names = [n for n, _ in teacher.named_modules()]
    for name in mod_names:
        is_lm_head = _is_lm_head_module_name(name)
        if (
            not name
            or (is_lm_head and not polish_lm_head)
            or "embed_tokens" in name
            or _is_non_text_module_name(name)
        ):
            continue
        try:
            mod = teacher.get_submodule(name)
        except AttributeError:
            continue
        if isinstance(mod, torch.nn.Linear):
            trellis = _load_key(f"{name}.trellis")
            suh = _load_key(f"{name}.suh")
            svh = _load_key(f"{name}.svh")
            if trellis is not None and suh is not None and svh is not None:
                k_bits = float(trellis.shape[2]) / 16.0
                mcg = _load_key(f"{name}.mcg") is not None
                mul1 = (_load_key(f"{name}.mul1") is not None) or (not mcg)
                bias_t = _load_key(f"{name}.bias")
                if bias_t is None and mod.bias is not None:
                    bias_t = mod.bias.detach().cpu()
                was_on_cuda = any(p.is_cuda for p in mod.parameters(recurse=False))
                k_dim = int(trellis.shape[0]) * 16
                n_dim = int(trellis.shape[1]) * 16
                can_compress = (
                    bool(use_compressed_exl3)
                    and _HAS_EXLLAMAV3_EXT
                    and dev.type == "cuda"
                    and k_dim % 128 == 0
                    and n_dim % 128 == 0
                )
                if can_compress:
                    layer_slice_cols = (
                        int(eff_slice_cols)
                        if slice_cols is not None
                        else compute_l2_slice_cols(k_dim, device=dev)
                    )
                    wrapped: Any = _CompressedEXL3Linear(
                        trellis.cpu() if use_stream else trellis.to(dev),
                        svh.to(param_dev),
                        suh.to(param_dev) if polish_suh else suh.to(param_dev),
                        bias_t.to(param_dev) if bias_t is not None else None,
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                        slice_cols=layer_slice_cols,
                        train_suh=polish_suh,
                        train_bias=polish_bias and (f"{name}.bias" in shard_map),
                        max_scale_delta=max_scale_delta,
                    )
                    if not use_stream:
                        wrapped = wrapped.to(dev)
                    used_compressed += 1
                else:
                    w_rec_dev = dev if not use_stream else torch.device("cpu")
                    w_unit = _reconstruct_exl3_unit_weight(
                        trellis.to(dev),
                        None if polish_suh else suh.to(dev),
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                    ).to(w_rec_dev)
                    wrapped = _ScaledFrozenLinear(
                        w_unit,
                        svh.to(param_dev),
                        suh.to(param_dev) if polish_suh else None,
                        bias_t.to(param_dev) if bias_t is not None else None,
                        train_suh=polish_suh,
                        train_bias=polish_bias and (f"{name}.bias" in shard_map),
                        max_scale_delta=max_scale_delta,
                    )
                    if not use_stream:
                        wrapped = wrapped.to(dev)
                parent_name, _, child_name = name.rpartition(".")
                parent = teacher.get_submodule(parent_name) if parent_name else teacher
                setattr(parent, child_name, wrapped)
                del mod
                if was_on_cuda:
                    replaced_cuda_linears += 1
                    if torch.cuda.is_available() and replaced_cuda_linears % 32 == 0:
                        torch.cuda.empty_cache()
                if polish_suh and wrapped.suh_delta is not None:
                    trainable.append(
                        (
                            f"{name}.suh",
                            wrapped.suh_delta,
                            wrapped.effective_suh,
                            suh.dtype,
                            True,
                            k_bits,
                            wrapped.suh_base,
                        )
                    )
                trainable.append(
                    (
                        f"{name}.svh",
                        wrapped.svh_delta,
                        wrapped.effective_svh,
                        svh.dtype,
                        True,
                        k_bits,
                        wrapped.svh_base,
                    )
                )
                if polish_bias and isinstance(wrapped.bias, torch.nn.Parameter):
                    dt_b = bias_t.dtype if bias_t is not None else torch.float16
                    trainable.append(
                        (
                            f"{name}.bias",
                            wrapped.bias,
                            lambda w=wrapped: w.bias,
                            dt_b,
                            False,
                            k_bits,
                            None,
                        )
                    )
            else:
                del mod
        elif (
            polish_norms
            and "norm" in name.lower()
            and "qk_norm" not in name.lower()
            and hasattr(mod, "weight")
        ):
            w = getattr(mod, "weight", None)
            w_key = f"{name}.weight"
            w_disk = _load_key(w_key)
            if isinstance(w, torch.nn.Parameter) and w.ndim == 1 and w_disk is not None:
                w0_dev = w_disk.detach().to(device=param_dev, dtype=torch.float32).clone()
                w.data = w0_dev
                offset_c, mode_n = _probe_norm_weight_offset(mod, w0_dev)
                if mode_n == "log":
                    n_state = _LogCoordNormState(
                        mod,
                        w_disk,
                        offset_c=offset_c,
                        max_norm_delta=max_norm_delta,
                    )
                    trainable.append(
                        (
                            w_key,
                            n_state.delta,
                            n_state.effective_weight,
                            w_disk.dtype,
                            True,
                            float(bits),
                            n_state.g_base,
                        )
                    )
                else:
                    w.requires_grad_(True)
                    trainable.append(
                        (w_key, w, lambda p=w: p, w_disk.dtype, False, float(bits), None)
                    )
            del mod
        else:
            del mod

    shard_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not trainable:
        return [], used_compressed

    return trainable, used_compressed
