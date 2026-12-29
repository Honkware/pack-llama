"""Batch-over-layer disk-spilled YAQA streaming and layer-by-layer HF loader."""

from __future__ import annotations

import json
import os
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

from .dma import (
    _apply_row_token_weight_scale,
    _detect_available_ram_bytes,
    _detect_total_ram_bytes,
    can_accumulate_on_gpu,
)
from .moe_hout import (
    _atomic_save_safetensors,
    _compute_moe_routing,
    _extract_hf_moe_expert_tensors,
    _extract_layer_idx_and_prefix,
    _extract_moe_router_and_norm,
    _finalize_moe_accum_state,
    _init_moe_accum_state,
    _is_routed_moe_expert_key,
    collect_routed_moe_hout,
    is_gdn_recurrent_in_key,
)
from .syrk import accumulate_hessian_from_buffers, pack_sym_gpu


def _collect_yaqa_exl3_fallback(
    model_dir: str | Path,
    cal_rows: list[torch.Tensor],
    out_path: Path,
    *,
    devices: list[int],
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    model_key_prefix: str | None = None,
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    save_workers: int = 4,
    exl3_model: Any = None,
) -> int:
    """ExLlamaV3-backed YAQA/MoE H_out collector when transformers lacks the model class."""
    owns_model = False
    model = exl3_model
    if model is None:
        from exllamav3 import Config, Model

        cfg = Config.from_directory(str(model_dir))
        model = Model.from_config(cfg)
        load_kwargs: dict[str, Any] = {"prefer_cpu": True}
        if devices:
            load_kwargs["use_per_device"] = [float(0)] * len(devices)
        model.load(**load_kwargs)
        owns_model = True

    try:
        modules = list(getattr(model, "modules", ()))
        if not modules:
            raise RuntimeError("exllamav3 model exposes no modules for H_out collection")

        # Locate embedding, decoder blocks, final norm, and lm_head.
        logit_idx = int(getattr(model, "logit_layer_idx", len(modules) - 1))
        head_mod = modules[logit_idx]
        head_inner = getattr(head_mod, "inner", head_mod)
        lm_head_w = getattr(head_inner, "weight", None)
        if not isinstance(lm_head_w, torch.Tensor):
            raise RuntimeError("exllamav3 lm_head has no readable weight tensor")

        # Collect input activations and final hidden states per layer via forward hooks/stepping.
        moe_states: dict[int, tuple[str, dict[str, Any], Any]] = {}
        linear_acc: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
        x_cache_by_layer: dict[int, list[torch.Tensor]] = {}
        default_prefix = model_key_prefix or "model.language_model"

        def _acc_linear(key: str, g_mat: torch.Tensor) -> None:
            if skip_gdn_in_hout and is_gdn_recurrent_in_key(key):
                return
            g2 = g_mat.detach().reshape(-1, int(g_mat.shape[-1])).float().cpu()
            n_dim = int(g2.shape[1])
            if key not in linear_acc:
                linear_acc[key] = (
                    torch.zeros((n_dim * (n_dim + 1) // 2,), dtype=torch.float32),
                    torch.zeros((n_dim,), dtype=torch.float32),
                    0,
                )
            p_acc, d_acc, cnt = linear_acc[key]
            m = g2.T @ g2
            p_acc.add_(pack_sym_gpu(m))
            d_acc.add_(m.diagonal().contiguous())
            linear_acc[key] = (p_acc, d_acc, cnt + int(g2.shape[0]))

        def _get_w_in_out(mod: Any) -> torch.Tensor | None:
            inner = getattr(mod, "inner", None)
            w = (
                getattr(inner, "weight", None)
                if inner is not None
                else getattr(mod, "weight", None)
            )
            return w if isinstance(w, torch.Tensor) else None

        # Run forward per calibration row; compute exact sampled-logit gradient dL/dh at lm_head.
        saved_files = 0
        for r_idx, row in enumerate(cal_rows):
            ids = row.reshape(1, -1) if row.ndim == 1 else row
            layer_inputs: dict[int, torch.Tensor] = {}
            hidden: torch.Tensor | None = None

            if hasattr(model, "forward_modules"):
                hidden = model.forward_modules(ids, layer_inputs)
            else:
                state_x = ids
                for m_idx, mod in enumerate(modules[: logit_idx + 1]):
                    m_key = str(getattr(mod, "key", ""))
                    parsed = _extract_layer_idx_and_prefix(f"{m_key}.") if m_key else None
                    if parsed is not None:
                        layer_inputs[parsed[1]] = state_x.detach().cpu()
                    if m_idx == logit_idx:
                        break
                    out_m = mod.forward(state_x)
                    state_x = out_m[0] if isinstance(out_m, tuple) else out_m
                hidden = state_x

            if hidden is None:
                continue
            h2 = hidden.detach().reshape(-1, int(hidden.shape[-1])).float()
            w_h = lm_head_w.detach().to(device=h2.device, dtype=torch.float32)
            # EXL3 lm_head weight is [D, V]; HF is [V, D].
            if int(w_h.shape[0]) == int(h2.shape[-1]):
                logits = h2 @ w_h
                w_h_dv = w_h
            else:
                logits = h2 @ w_h.T
                w_h_dv = w_h.T

            gen = torch.Generator(device=logits.device).manual_seed(seed + r_idx)
            for _k in range(max(1, samples)):
                probs = torch.softmax(logits / max(1e-6, float(temperature)), dim=-1)
                toks = torch.multinomial(probs, 1, generator=gen)
                probs.scatter_add_(-1, toks, torch.full_like(toks, -1.0, dtype=probs.dtype))
                g_cur = probs @ w_h_dv.T
                g_rms_ref = g_cur.square().mean().sqrt().clamp(min=1e-12)

                # Reverse-propagate residual gradient across decoder blocks.
                for mod in reversed(modules[:logit_idx]):
                    m_key = str(getattr(mod, "key", ""))
                    parsed = _extract_layer_idx_and_prefix(f"{m_key}.") if m_key else None
                    if parsed is None:
                        continue
                    pref, l_idx = parsed
                    eff_pref = model_key_prefix or pref or default_prefix
                    mlp = getattr(mod, "mlp", None)
                    x_l = layer_inputs.get(l_idx)
                    if mlp is not None:
                        n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(mlp)
                        if collect_moe_experts and n_exp > 0 and dw is not None:
                            if l_idx not in moe_states:
                                moe_states[l_idx] = (
                                    eff_pref,
                                    _init_moe_accum_state(
                                        n_exp,
                                        int(g_cur.shape[-1]),
                                        inter_m,
                                        expert_gateup_full_hout=expert_gateup_full_hout,
                                    ),
                                    mlp,
                                )
                            routing = (
                                _compute_moe_routing(mlp, x_l, n_exp) if x_l is not None else None
                            )
                            tk_i, tk_w = routing if routing is not None else (None, None)
                            collect_routed_moe_hout(
                                out_path,
                                l_idx,
                                key_prefix=eff_pref,
                                g_mlp=g_cur,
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
                                accum_state=moe_states[l_idx][1],
                                finalize=False,
                                weight_layout=layout,
                            )
                        else:
                            for sub_name in ("down_proj", "gate_proj", "up_proj"):
                                sub = getattr(mlp, sub_name, None)
                                if sub is not None and _get_w_in_out(sub) is not None:
                                    sub_key = str(
                                        getattr(
                                            sub, "key", f"{eff_pref}.layers.{l_idx}.mlp.{sub_name}"
                                        )
                                    )
                                    if sub_name == "down_proj":
                                        _acc_linear(sub_key, g_cur)
                    attn = getattr(mod, "attn", None) or getattr(mod, "self_attn", None)
                    if attn is not None:
                        o_mod = getattr(attn, "o_proj", None) or getattr(attn, "out_proj", None)
                        if o_mod is not None:
                            o_key = str(
                                getattr(o_mod, "key", f"{eff_pref}.layers.{l_idx}.self_attn.o_proj")
                            )
                            _acc_linear(o_key, g_cur)
                    # Keep residual gradient RMS bounded across depth during surrogate pullback.
                    cur_rms = g_cur.square().mean().sqrt().clamp(min=1e-12)
                    g_cur = g_cur * (g_rms_ref / cur_rms)
            x_cache_by_layer.clear()

        for l_idx, (eff_pref, st, _mlp) in sorted(moe_states.items()):
            _finalize_moe_accum_state(
                out_path,
                l_idx,
                eff_pref,
                st,
                shrink_tau=expert_shrink_tau,
                save_workers=save_workers,
            )
            saved_files += 1 + 2 * int(st["num_experts"])

        for key, (p_acc, d_acc, cnt) in linear_acc.items():
            denom = float(max(1, cnt))
            _atomic_save_safetensors(
                {"hout": (p_acc / denom).contiguous(), "hout_diag": (d_acc / denom).contiguous()},
                out_path / f"{key}.safetensors",
            )
            saved_files += 1

        return saved_files
    finally:
        if owns_model and hasattr(model, "unload"):
            model.unload()


def estimate_model_safetensors_bytes(model_dir: str | Path) -> int:
    """Estimate total model weight shard bytes inside `model_dir`."""
    p = Path(model_dir)
    if not p.is_dir():
        return 0
    st_files = [f for f in p.glob("*.safetensors") if f.is_file() and not f.name.startswith(".")]
    if st_files:
        return sum(int(f.stat().st_size) for f in st_files)
    bin_files = [f for f in p.glob("*.bin") if f.is_file() and not f.name.startswith(".")]
    if bin_files:
        return sum(int(f.stat().st_size) for f in bin_files)
    return 0


def should_stream_yaqa_layers(
    model_dir: str | Path,
    *,
    avail_ram_bytes: int | None = None,
    ram_fraction: float = 0.8,
) -> bool:
    """Return True when model shards exceed `ram_fraction * host_ram` (>0.8 * RAM by default).

    Prevents HF `accelerate` offload from thrashing disk across every calibration row.
    """
    env_override = os.environ.get("PACK_LLAMA_YAQA_STREAM_LAYERS", "")
    if env_override == "1":
        return True
    if env_override == "0":
        return False
    model_bytes = estimate_model_safetensors_bytes(model_dir)
    if model_bytes <= 0:
        return False
    host_ram = (
        int(avail_ram_bytes)
        if (avail_ram_bytes is not None and avail_ram_bytes > 0)
        else _detect_total_ram_bytes()
    )
    if host_ram <= 0:
        return False
    return model_bytes > int(host_ram * float(ram_fraction))


def _advise_dontneed(path: Path) -> None:
    """Best-effort POSIX_FADV_DONTNEED so read-once >RAM shard pages do not evict hot RAM."""
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return
    with suppress(OSError):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def _save_layer_input_spill(spill_dir: Path, layer_idx: int, rows: list[torch.Tensor]) -> Path:
    from safetensors.torch import save_file

    spill_dir.mkdir(parents=True, exist_ok=True)
    path = spill_dir / f"_act_layer_{int(layer_idx)}.safetensors"
    tmp = spill_dir / f"_act_layer_{int(layer_idx)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tensors = {f"r.{i}": r.detach().cpu().contiguous() for i, r in enumerate(rows)}
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, path)
    except Exception:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise
    return path


def _load_layer_input_spill(path: Path) -> list[torch.Tensor]:
    from safetensors import safe_open

    rows: list[torch.Tensor] = []
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys(), key=lambda k: int(k.split(".", 1)[1]))
        for k in keys:
            rows.append(f.get_tensor(k))
    _advise_dontneed(path)
    with suppress(OSError):
        path.unlink(missing_ok=True)
    return rows


def collect_yaqa_batch_over_layer(
    *,
    num_layers: int,
    cal_rows: list[torch.Tensor],
    out_dir: str | Path,
    embed_fn: Callable[[torch.Tensor], torch.Tensor],
    load_layer_fn: Callable[[int], torch.nn.Module],
    unload_layer_fn: Callable[[int, torch.nn.Module], None],
    lm_head_grad_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    find_layer_targets_fn: Callable[[int, torch.nn.Module], dict[str, torch.nn.Module]],
    compute_device: torch.device | str = "cpu",
    samples: int = 1,
    skip_gdn_in_hout: bool = True,
    row_token_weights: list[torch.Tensor] | None = None,
    resume: bool = True,
    save_workers: int = 4,
    token_chunk: int = 2048,
    max_act_ram_bytes: int | None = None,
    act_spill_dir: Path | None = None,
    layer_forward_fn: Callable[[torch.nn.Module, torch.Tensor], torch.Tensor] | None = None,
    register_layer_hooks_fn: Callable[
        [int, torch.nn.Module, list[Any], list[torch.Tensor | None], list[int]], None
    ]
    | None = None,
    finalize_layer_fn: Callable[[int, torch.nn.Module], int] | None = None,
) -> int:
    """Collect YAQA H_out with batch-over-layer streaming (at most 1 layer resident at a time).

    Processes ALL calibration rows through layer `l` before unloading it and loading layer
    `l + 1`, cutting disk reads on >RAM models from `O(rows * model_size)` to `O(2 * model_size)`.
    Saves each layer's `.safetensors` Hessian files immediately after its backward pass so peak
    Hessian accumulator memory is bounded by a single decoder layer.
    """
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    dev = torch.device(compute_device)
    n_rows = len(cal_rows)
    n_samples = max(1, int(samples))
    if num_layers <= 0 or n_rows == 0:
        return 0

    def _call_layer(mod: torch.nn.Module, x_in: torch.Tensor) -> torch.Tensor:
        out = layer_forward_fn(mod, x_in) if layer_forward_fn is not None else mod(x_in)
        return out[0] if isinstance(out, tuple) else out

    # Step 1: Embed all calibration rows once.
    acts: list[torch.Tensor] = [embed_fn(row).detach().cpu() for row in cal_rows]
    per_layer_act_bytes = sum(a.numel() * a.element_size() for a in acts)
    total_act_bytes = per_layer_act_bytes * int(num_layers)
    spill_budget = (
        int(max_act_ram_bytes)
        if max_act_ram_bytes is not None
        else int(_detect_available_ram_bytes() * 0.45)
    )
    use_spill = total_act_bytes > max(0, spill_budget)
    spill_dir = Path(act_spill_dir) if act_spill_dir is not None else out_path / "_yaqa_stream_acts"
    ram_layer_inputs: list[list[torch.Tensor] | None] = [None] * int(num_layers)
    spill_paths: list[Path | None] = [None] * int(num_layers)

    try:
        for l_idx in range(int(num_layers)):
            if use_spill:
                spill_paths[l_idx] = _save_layer_input_spill(spill_dir, l_idx, acts)
            else:
                ram_layer_inputs[l_idx] = [a.clone() for a in acts]
            layer_mod = load_layer_fn(l_idx)
            try:
                with torch.no_grad():
                    for r_idx in range(n_rows):
                        x_dev = acts[r_idx].to(dev)
                        y_dev = _call_layer(layer_mod, x_dev)
                        acts[r_idx] = y_dev.detach().cpu()
                        del x_dev, y_dev
            finally:
                unload_layer_fn(l_idx, layer_mod)
                del layer_mod

        # Step 3: Compute dL/dh gradients at lm_head for all rows and samples.
        grads: list[list[torch.Tensor]] = [
            [lm_head_grad_fn(acts[r_idx], r_idx, k).detach().cpu() for k in range(n_samples)]
            for r_idx in range(n_rows)
        ]
        del acts

        saved_total = 0
        for l_idx in range(int(num_layers) - 1, -1, -1):
            sp = spill_paths[l_idx]
            if sp is not None:
                x_rows = _load_layer_input_spill(sp)
                spill_paths[l_idx] = None
            else:
                cached = ram_layer_inputs[l_idx]
                ram_layer_inputs[l_idx] = None
                x_rows = cached if cached is not None else []

            layer_mod = load_layer_fn(l_idx)
            hooks: list[Any] = []
            try:
                raw_targets = find_layer_targets_fn(l_idx, layer_mod)
                targets: dict[str, torch.nn.Module] = {}
                for key, mod in raw_targets.items():
                    if skip_gdn_in_hout and is_gdn_recurrent_in_key(key):
                        continue
                    targets[key] = mod

                save_keys: list[str] = []
                for key in targets:
                    dst = out_path / f"{key}.safetensors"
                    if resume and dst.is_file() and dst.stat().st_size > 64:
                        continue
                    save_keys.append(key)

                target_dims = [(key, int(targets[key].out_features)) for key in save_keys]  # type: ignore[arg-type]
                acc_dev = torch.device("cpu")
                if dev.type == "cuda" and target_dims and torch.cuda.is_available():
                    free_vram, _tot_vram = torch.cuda.mem_get_info(dev)
                    if can_accumulate_on_gpu(
                        target_dims,
                        free_vram_bytes=int(free_vram),
                        token_chunk=token_chunk,
                    ):
                        acc_dev = dev

                hout_packed: dict[str, torch.Tensor] = {}
                hout_diag: dict[str, torch.Tensor] = {}
                tok_counts: dict[str, int] = {}
                for key, n in target_dims:
                    hout_packed[key] = torch.zeros(
                        (n * (n + 1) // 2,), dtype=torch.float32, device=acc_dev
                    )
                    hout_diag[key] = torch.zeros((n,), dtype=torch.float32, device=acc_dev)
                    tok_counts[key] = 0

                max_n = max((n for _, n in target_dims), default=0)
                scratch = (
                    torch.empty((max_n, max_n), dtype=torch.float32, device=acc_dev)
                    if max_n > 0
                    else None
                )
                f32_stage = (
                    torch.empty(
                        (max(1, int(token_chunk)), max_n), dtype=torch.float32, device=acc_dev
                    )
                    if (acc_dev.type == "cuda" and max_n > 0)
                    else None
                )

                cur_row_w: list[torch.Tensor | None] = [None]
                cur_tag = [0, 0]
                seen_bwd: set[tuple[int, int, str]] = set()
                seen_lock = threading.Lock()
                row_bufs: dict[str, list[torch.Tensor]] = {key: [] for key in save_keys}

                def _make_hook(
                    key: str,
                    _cur_row_w=cur_row_w,
                    _cur_tag=cur_tag,
                    _seen_bwd=seen_bwd,
                    _seen_lock=seen_lock,
                    _row_bufs=row_bufs,
                ):
                    def _fwd(_mod, _inp, mod_out):
                        y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
                        if not isinstance(y, torch.Tensor) or not y.requires_grad:
                            return
                        rw_snap = _cur_row_w[0]

                        def _bwd(grad: torch.Tensor):
                            tag = (_cur_tag[0], _cur_tag[1], key)
                            with _seen_lock:
                                if tag in _seen_bwd:
                                    return
                                _seen_bwd.add(tag)
                            g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                            _row_bufs[key].append(g2)

                        y.register_hook(_bwd)

                    return _fwd

                for key in save_keys:
                    hooks.append(targets[key].register_forward_hook(_make_hook(key)))
                if register_layer_hooks_fn is not None:
                    register_layer_hooks_fn(l_idx, layer_mod, hooks, cur_row_w, cur_tag)

                for r_idx in range(n_rows):
                    cur_row_w[0] = (
                        row_token_weights[r_idx]
                        if (row_token_weights is not None and r_idx < len(row_token_weights))
                        else None
                    )
                    for k in range(n_samples):
                        cur_tag[0] = r_idx
                        cur_tag[1] = k
                        with seen_lock:
                            seen_bwd.clear()
                        x_in = x_rows[r_idx].to(dev).detach().requires_grad_(True)
                        y_out = _call_layer(layer_mod, x_in)
                        g_out = grads[r_idx][k].to(device=y_out.device, dtype=y_out.dtype)
                        y_out.backward(g_out)
                        if x_in.grad is not None:
                            grads[r_idx][k] = x_in.grad.detach().cpu()
                        del x_in, y_out, g_out

                        for key in save_keys:
                            bufs = row_bufs[key]
                            if not bufs:
                                continue
                            tok_counts[key] += accumulate_hessian_from_buffers(
                                bufs,
                                hout_packed[key],
                                hout_diag[key],
                                scratch=scratch,
                                f32_stage=f32_stage,
                                token_chunk=token_chunk,
                            )
                            bufs.clear()

                def _save_layer_key(
                    key: str,
                    _hp: dict[str, torch.Tensor] = hout_packed,
                    _hd: dict[str, torch.Tensor] = hout_diag,
                    _tc: dict[str, int] = tok_counts,
                ) -> str:
                    cnt = max(1, _tc[key])
                    hp_cpu = (_hp[key] / float(cnt)).detach().cpu().contiguous()
                    hd_cpu = (_hd[key] / float(cnt)).detach().cpu().contiguous()
                    tmp = out_path / f"{key}.{os.getpid()}.{uuid.uuid4().hex[:8]}.safetensors.tmp"
                    dst = out_path / f"{key}.safetensors"
                    save_file({"hout": hp_cpu, "hout_diag": hd_cpu}, str(tmp))
                    os.replace(tmp, dst)
                    return key

                if save_keys:
                    with ThreadPoolExecutor(max_workers=max(1, int(save_workers))) as save_pool:
                        saved = list(save_pool.map(_save_layer_key, save_keys))
                    saved_total += len(saved)
                if finalize_layer_fn is not None:
                    saved_total += int(finalize_layer_fn(l_idx, layer_mod))

                del hout_packed, hout_diag, tok_counts, scratch, f32_stage, row_bufs
            finally:
                for h in hooks:
                    h.remove()
                unload_layer_fn(l_idx, layer_mod)
                del layer_mod, x_rows
        return saved_total
    finally:
        for sp in spill_paths:
            if sp is not None:
                with suppress(OSError):
                    sp.unlink(missing_ok=True)
        if use_spill and spill_dir.is_dir():
            with suppress(OSError):
                spill_dir.rmdir()


def _build_safetensors_weight_index(model_dir: Path) -> dict[str, Path]:
    """Map safetensors tensor key -> shard Path using index JSON or scanning shards."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        data = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = data.get("weight_map")
        if isinstance(wmap, dict):
            return {str(k): model_dir / str(v) for k, v in wmap.items()}
    from safetensors import safe_open

    out: dict[str, Path] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        if sf.name.startswith("."):
            continue
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in list(f.keys()):
                out[k] = sf
    return out


def _assign_module_weights_from_index(
    mod: torch.nn.Module,
    prefix: str,
    w_index: dict[str, Path],
    *,
    device: torch.device,
) -> list[Path]:
    """Load tensors for `mod` matching `prefix` from safetensors shards onto `device`."""
    from safetensors import safe_open

    by_shard: dict[Path, list[tuple[str, str]]] = {}
    for rel_name, _param in mod.named_parameters(recurse=True):
        full_key = f"{prefix}.{rel_name}" if prefix else rel_name
        shard = w_index.get(full_key)
        if shard is not None:
            by_shard.setdefault(shard, []).append((rel_name, full_key))

    loaded_shards: list[Path] = []
    for shard, entries in by_shard.items():
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for rel_name, full_key in entries:
                parts = rel_name.split(".")
                parent: Any = mod
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                attr = parts[-1]
                t = f.get_tensor(full_key).to(device=device)
                param = torch.nn.Parameter(t, requires_grad=False)
                setattr(parent, attr, param)
        loaded_shards.append(shard)
    return loaded_shards


def _release_module_to_meta(mod: torch.nn.Module, shards: list[Path]) -> None:
    """Release module parameter storage back to meta device and advise OS to drop read shards."""
    mod.to("meta")
    for s in shards:
        _advise_dontneed(s)


def _collect_yaqa_stream_hf_model(
    model_dir: str | Path,
    cal_rows: list[torch.Tensor],
    out_path: Path,
    *,
    devices: list[int],
    samples: int = 1,
    temperature: float = 1.0,
    seed: int = 0,
    skip_gdn_in_hout: bool = True,
    collect_moe_experts: bool = True,
    expert_gateup_full_hout: bool = False,
    expert_shrink_tau: float = 32.0,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    model_key_prefix: str | None = None,
    row_token_weights: list[torch.Tensor] | None = None,
    resume: bool = True,
    save_workers: int = 4,
    logit_chunk_tokens: int = 256,
) -> int:
    """Batch-over-layer streaming HF collector used when model shards exceed 0.8 * host RAM."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    mdir = Path(model_dir)
    w_index = _build_safetensors_weight_index(mdir)
    if not w_index:
        raise RuntimeError(f"No safetensors shards found in {mdir}")

    cfg = AutoConfig.from_pretrained(str(mdir), trust_remote_code=False)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(cfg)

    inner_lm = getattr(skeleton, "model", None)
    layers_attr = getattr(inner_lm, "layers", None) if inner_lm is not None else None
    embed_mod = getattr(inner_lm, "embed_tokens", None) if inner_lm is not None else None
    norm_mod = getattr(inner_lm, "norm", None) if inner_lm is not None else None
    lm_head_mod = getattr(skeleton, "lm_head", None)
    if (
        inner_lm is None
        or not isinstance(layers_attr, torch.nn.ModuleList)
        or embed_mod is None
        or lm_head_mod is None
    ):
        raise RuntimeError(
            "Streaming layer collector requires standard model.{embed_tokens,layers,norm}/lm_head layout"
        )

    dev = (
        torch.device(f"cuda:{devices[0]}")
        if (devices and torch.cuda.is_available())
        else torch.device("cpu")
    )
    loaded_shard_cache: dict[int, list[Path]] = {}
    eff_prefix = (model_key_prefix or "model").rstrip(".")
    layer_prefix_base = f"{eff_prefix}.layers"

    embed_shards = _assign_module_weights_from_index(
        embed_mod, f"{eff_prefix}.embed_tokens", w_index, device=dev
    )
    embed_weight_backup: torch.Tensor | None = None
    if "lm_head.weight" not in w_index and hasattr(embed_mod, "weight"):
        embed_weight_backup = embed_mod.weight.detach().cpu().clone()

    def _embed_fn(row: torch.Tensor) -> torch.Tensor:
        ids = row.to(dev)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        with torch.no_grad():
            return embed_mod(ids)

    # Embed immediately and unload embedding before layer sweep.
    acts_precomputed = [_embed_fn(r).detach().cpu() for r in cal_rows]
    _release_module_to_meta(embed_mod, embed_shards)

    embed_cursor = [0]

    def _pre_embed_fn(_row: torch.Tensor) -> torch.Tensor:
        i = embed_cursor[0]
        embed_cursor[0] = i + 1
        return acts_precomputed[i]

    def _load_layer(l_idx: int) -> torch.nn.Module:
        mod = layers_attr[l_idx]
        shards = _assign_module_weights_from_index(
            mod, f"{layer_prefix_base}.{l_idx}", w_index, device=dev
        )
        loaded_shard_cache[l_idx] = shards
        return mod

    def _unload_layer(l_idx: int, mod: torch.nn.Module) -> None:
        shards = loaded_shard_cache.pop(l_idx, [])
        _release_module_to_meta(mod, shards)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _find_layer_targets(l_idx: int, mod: torch.nn.Module) -> dict[str, torch.nn.Module]:
        out_t: dict[str, torch.nn.Module] = {}
        for sub_name, sub_mod in mod.named_modules():
            if isinstance(sub_mod, torch.nn.Linear) and sub_name:
                full_key = f"{layer_prefix_base}.{l_idx}.{sub_name}"
                if collect_moe_experts and _is_routed_moe_expert_key(full_key):
                    continue
                out_t[full_key] = sub_mod
        return out_t

    moe_layer_states: dict[int, dict[str, Any]] = {}
    moe_layer_x: dict[int, torch.Tensor] = {}

    def _register_moe_hooks(
        l_idx: int,
        layer_mod: torch.nn.Module,
        hooks: list[Any],
        cur_row_w: list[torch.Tensor | None],
        cur_tag: list[int],
    ) -> None:
        if not collect_moe_experts:
            return
        mlp_mod = getattr(layer_mod, "mlp", None)
        if mlp_mod is None:
            return
        has_experts = hasattr(mlp_mod, "experts") or (
            hasattr(mlp_mod, "gates") and hasattr(mlp_mod, "ups") and hasattr(mlp_mod, "downs")
        )
        has_router = (
            hasattr(mlp_mod, "gate")
            or hasattr(mlp_mod, "router")
            or hasattr(mlp_mod, "routing_gate")
        )
        if not (has_experts and has_router):
            return
        if resume:
            shared_p = out_path / f"_shared_layer_{int(l_idx)}_experts_down.safetensors"
            if shared_p.is_file() and shared_p.stat().st_size > 64:
                return
        seen_moe: set[tuple[int, int]] = set()

        def _pre(_m, args):
            if args and isinstance(args[0], torch.Tensor):
                moe_layer_x[l_idx] = args[0].detach().to(torch.bfloat16)

        def _fwd(_m, _inp, mod_out):
            y = mod_out[0] if isinstance(mod_out, tuple) else mod_out
            if not isinstance(y, torch.Tensor) or not y.requires_grad:
                return
            rw_snap = cur_row_w[0]

            def _bwd(grad: torch.Tensor):
                tag = (cur_tag[0], cur_tag[1])
                if tag in seen_moe:
                    return
                seen_moe.add(tag)
                n_exp, inter_m, layout, dw, gw, uw = _extract_hf_moe_expert_tensors(
                    mlp_mod, root_mod=layer_mod
                )
                if n_exp <= 0 or dw is None:
                    return
                g2 = grad.detach().reshape(-1, int(grad.shape[-1]))
                if rw_snap is not None:
                    g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                if l_idx not in moe_layer_states:
                    moe_layer_states[l_idx] = _init_moe_accum_state(
                        n_exp,
                        int(g2.shape[-1]),
                        inter_m,
                        expert_gateup_full_hout=expert_gateup_full_hout,
                    )
                x_l = moe_layer_x.pop(l_idx, None)
                routing = (
                    _compute_moe_routing(mlp_mod, x_l, n_exp, root_mod=layer_mod)
                    if x_l is not None
                    else None
                )
                tk_i, tk_w = routing if routing is not None else (None, None)
                collect_routed_moe_hout(
                    out_path,
                    l_idx,
                    key_prefix=eff_prefix,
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
                    accum_state=moe_layer_states[l_idx],
                    finalize=False,
                    weight_layout=layout,
                )

            y.register_hook(_bwd)

        hooks.append(mlp_mod.register_forward_pre_hook(_pre))
        hooks.append(mlp_mod.register_forward_hook(_fwd))

    def _finalize_moe(l_idx: int, layer_mod: torch.nn.Module) -> int:
        st = moe_layer_states.pop(l_idx, None)
        moe_layer_x.pop(l_idx, None)
        if st is None:
            return 0
        mlp_mod = getattr(layer_mod, "mlp", None)
        feed_router_w: torch.Tensor | None = None
        feed_rms_g: torch.Tensor | None = None
        feed_gw: Any = None
        feed_uw: Any = None
        feed_layout = "out_in"
        if feed_cold_experts and mlp_mod is not None:
            feed_router_w, feed_rms_g = _extract_moe_router_and_norm(mlp_mod, root_mod=layer_mod)
            _ne, _im, feed_layout, _dw, feed_gw, feed_uw = _extract_hf_moe_expert_tensors(
                mlp_mod, root_mod=layer_mod
            )
        _finalize_moe_accum_state(
            out_path,
            l_idx,
            eff_prefix,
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
        return 1 + 2 * int(st["num_experts"])

    head_state: dict[str, Any] = {"loaded": False, "shards": []}

    def _ensure_head_loaded() -> None:
        if head_state["loaded"]:
            return
        sh: list[Path] = []
        if norm_mod is not None:
            sh.extend(
                _assign_module_weights_from_index(
                    norm_mod, f"{eff_prefix}.norm", w_index, device=dev
                )
            )
        if "lm_head.weight" in w_index:
            sh.extend(
                _assign_module_weights_from_index(lm_head_mod, "lm_head", w_index, device=dev)
            )
        elif embed_weight_backup is not None:
            lm_head_mod.weight = torch.nn.Parameter(
                embed_weight_backup.to(dev), requires_grad=False
            )
        head_state["shards"] = sh
        head_state["loaded"] = True

    gens: dict[int, torch.Generator] = {}
    chunk_t = max(1, int(logit_chunk_tokens))

    def _lm_head_grad(h_cpu: torch.Tensor, r_idx: int, _k: int) -> torch.Tensor:
        _ensure_head_loaded()
        h_in = h_cpu.to(dev).detach().requires_grad_(True)
        h_normed = norm_mod(h_in) if norm_mod is not None else h_in
        logits = lm_head_mod(h_normed)
        vocab = int(logits.shape[-1])
        logits_flat = logits.detach().reshape(-1, vocab)
        n_toks = int(logits_flat.shape[0])
        gen = gens.get(r_idx)
        if gen is None:
            gen = torch.Generator(device=logits.device).manual_seed(seed + r_idx)
            gens[r_idx] = gen
        grad_flat = torch.empty_like(logits_flat)
        for t0_idx in range(0, n_toks, chunk_t):
            t1_idx = min(n_toks, t0_idx + chunk_t)
            probs_c = torch.softmax(logits_flat[t0_idx:t1_idx].float() / temperature, dim=-1)
            toks = torch.multinomial(probs_c, 1, generator=gen)
            probs_c.scatter_add_(-1, toks, torch.full_like(toks, -1.0, dtype=probs_c.dtype))
            grad_flat[t0_idx:t1_idx] = probs_c.to(logits.dtype)
        logits.backward(grad_flat.reshape(logits.shape))
        g_h = h_in.grad.detach().cpu() if h_in.grad is not None else torch.zeros_like(h_cpu)
        return g_h

    def _lm_head_grad_with_cleanup(h_cpu: torch.Tensor, r_idx: int, k: int) -> torch.Tensor:
        g_h = _lm_head_grad(h_cpu, r_idx, k)
        if r_idx == len(cal_rows) - 1 and k == max(1, samples) - 1 and head_state["loaded"]:
            if norm_mod is not None:
                norm_mod.to("meta")
            lm_head_mod.to("meta")
            for s in head_state["shards"]:
                _advise_dontneed(s)
            head_state["shards"] = []
            head_state["loaded"] = False
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        return g_h

    return collect_yaqa_batch_over_layer(
        num_layers=len(layers_attr),
        cal_rows=cal_rows,
        out_dir=out_path,
        embed_fn=_pre_embed_fn,
        load_layer_fn=_load_layer,
        unload_layer_fn=_unload_layer,
        lm_head_grad_fn=_lm_head_grad_with_cleanup,
        find_layer_targets_fn=_find_layer_targets,
        compute_device=dev,
        samples=samples,
        skip_gdn_in_hout=skip_gdn_in_hout,
        row_token_weights=row_token_weights,
        resume=resume,
        save_workers=save_workers,
        register_layer_hooks_fn=_register_moe_hooks,
        finalize_layer_fn=_finalize_moe,
    )
