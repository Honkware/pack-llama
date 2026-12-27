"""Probe-free LDLQ-shaped sensitivity measurement and native EXL3 H_out diagonal capture."""

from __future__ import annotations

import gc
import json
import math
import threading
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from .milp import (
    _EMPIRICAL_EXL3_RD,
    _EXPERT_IDX_RE,
    VALID_EXL3_BITS,
    TensorGroupSens,
    _move_tensor_tree,
)


def shrink_per_tensor_alpha(
    raw_alpha: float | None,
    median_alpha: float,
    *,
    shrinkage: float = 0.5,
    lo: float = 1.2,
    hi: float = 2.6,
) -> float:
    """Empirical-Bayes / James-Stein shrink a 2-point per-tensor R-D slope toward the global median."""
    base = max(lo, min(hi, float(median_alpha)))
    if raw_alpha is None or not math.isfinite(float(raw_alpha)):
        return base
    w = max(0.0, min(1.0, float(shrinkage)))
    blended = (1.0 - w) * float(raw_alpha) + w * base
    return max(lo, min(hi, blended))


def _estimate_scalar_rfn_anchor(
    weight: Any,
    *,
    su: Any | None = None,
    had_k: int = 128,
    base_rfn: float = 0.15,
    min_mult: float = 0.5,
    max_mult: float = 2.5,
) -> float:
    """Lightweight outlier-aware Hadamard scalar RFN anchor capturing heavy-tailed weights (~5 ms/tensor)."""
    import torch

    w = weight.detach().to(torch.float32)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return float(base_rfn)
    k, n = w.shape
    # Sample up to 64 columns for fast kurtosis/crest estimation without allocating full copies.
    step = max(1, n // 64)
    ws = w[:, ::step]
    if su is not None and su.numel() == k:
        ws = ws * su.detach().to(device=ws.device, dtype=torch.float32).view(k, 1)
    if k >= had_k and k % had_k == 0:
        blk = ws.view(k // had_k, had_k, -1)
        rms = blk.square().mean(dim=1).clamp(min=1e-12).sqrt()
        peak = blk.abs().amax(dim=1)
        crest = float((peak / rms).mean().item())
    else:
        rms_v = float(ws.square().mean().clamp(min=1e-12).sqrt().item())
        crest = float(ws.abs().amax().item()) / rms_v
    # Typical Gaussian Hadamard-rotated block-128 crest factor is ~2.8; super-weights push it higher.
    ratio = crest / 2.8
    mult = max(float(min_mult), min(float(max_mult), ratio))
    return float(base_rfn) * mult


def _collect_shaped_targets(
    mod: Any, *, is_moe: bool | None = None
) -> list[tuple[str, list[Any], str]]:
    """Collect kernel-aligned quantization target groups under one exllamav3 module.

    Detects MoE via BlockSparseMLP presence or use_moe flag. On non-MoE dense models,
    leaves q_proj, k_proj, and v_proj as separate targets instead of grouping into qkv
    while keeping GatedMLP gate_up and BlockSparseMLP experts.w1/w2 grouped.
    """
    from exllamav3.modules import Linear

    try:
        from exllamav3.modules import Attention, SlidingAttention
    except Exception:
        Attention = SlidingAttention = ()
    try:
        from exllamav3.modules import GatedDeltaNet
    except Exception:
        GatedDeltaNet = ()
    try:
        from exllamav3.modules import BlockSparseMLP, GatedMLP
    except Exception:
        BlockSparseMLP = GatedMLP = ()

    def _has_moe(node: Any) -> bool:
        if BlockSparseMLP and isinstance(node, BlockSparseMLP):
            return True
        if bool(getattr(node, "use_moe", False)):
            return True
        return any(_has_moe(ch) for ch in getattr(node, "modules", []))

    moe_mode = _has_moe(mod) if is_moe is None else bool(is_moe)

    targets: list[tuple[str, list[Any], str]] = []
    grouped_ids: set[int] = set()

    def _add_group(m: Any, name: str, linears: Sequence[Any]) -> None:
        valid = [
            lin
            for lin in linears
            if lin is not None
            and getattr(lin, "qmap", None) is not None
            and id(lin) not in grouped_ids
        ]
        if len(valid) > 1:
            qbk = str(getattr(valid[0], "qbits_key", "bits"))
            targets.append((f"{m.key}.{name}", valid, qbk))
            grouped_ids.update(id(lin) for lin in valid)

    def _walk(m: Any) -> None:
        if Attention and isinstance(m, (Attention, SlidingAttention)):
            if moe_mode:
                qkv = [getattr(m, "q_proj", None), getattr(m, "k_proj", None)]
                if not getattr(m, "use_k_as_v", False):
                    qkv.append(getattr(m, "v_proj", None))
                if (
                    getattr(m, "g_proj", None) is not None
                    and getattr(m, "full_gate", False)
                    and not getattr(m, "interleaved_gate", False)
                ):
                    qkv.append(m.g_proj)
                _add_group(m, "qkv", qkv)
        elif GatedDeltaNet and isinstance(m, GatedDeltaNet):
            _add_group(m, "qkvz", [getattr(m, "qkv_proj", None), getattr(m, "z_proj", None)])
        if BlockSparseMLP and isinstance(m, BlockSparseMLP):
            up_gates = [
                lin
                for lin in (list(getattr(m, "gates", [])) + list(getattr(m, "ups", [])))
                if lin is not None and getattr(lin, "qmap", None) is not None
            ]
            downs = [
                lin
                for lin in list(getattr(m, "downs", []))
                if lin is not None and getattr(lin, "qmap", None) is not None
            ]
            if up_gates:
                qbk = str(getattr(up_gates[0], "qbits_key", "bits"))
                targets.append((f"{m.key}.experts.w1", up_gates, qbk))
                grouped_ids.update(id(lin) for lin in up_gates)
            if downs:
                qbk = str(getattr(downs[0], "qbits_key", "bits"))
                targets.append((f"{m.key}.experts.w2", downs, qbk))
                grouped_ids.update(id(lin) for lin in downs)
        elif GatedMLP and isinstance(m, GatedMLP):
            gates = list(getattr(m, "gates", []))
            ups = list(getattr(m, "ups", []))
            _add_group(m, "gate_up", gates + ups)
        if (
            isinstance(m, Linear)
            and getattr(m, "qmap", None) is not None
            and id(m) not in grouped_ids
        ):
            targets.append((str(m.key), [m], str(getattr(m, "qbits_key", "bits"))))
        for ch in getattr(m, "modules", []):
            _walk(ch)

    _walk(mod)
    return targets


def _load_mod_deferred(mod: Any, dev: Any, stc: Any) -> None:
    """Load an exllamav3 module using deferred safetensors reads whenever supported."""
    can_defer = getattr(mod, "can_defer_load", None)
    defer = bool(can_defer()) if callable(can_defer) else False
    if defer and stc is not None and hasattr(stc, "begin_deferred_load"):
        stc.begin_deferred_load()
        try:
            mod.load(dev)
        finally:
            stc.end_deferred_load()
    else:
        mod.load(dev)


def measure_shaped_noise_sensitivities(
    ref_dir: Path | str,
    eval_batches: Sequence[Any],
    *,
    cal_batches: Sequence[Any] | None = None,
    out_path: Path | str | None = None,
    devices: str = "0",
    rfn_hi: float = 0.15,
    rfn_lo: float | None = None,
    had_k: int = 128,
    max_wave_gb: float = 6.0,
) -> dict[str, Any]:
    """Measure probe-free 2-point per-tensor-group LDLQ-shaped noise KL sensitivities.

    Uses exllamav3's layer-streamed forward engine (with VRAM-budgeted tail-priority caching,
    deferred loading, and zero-PCIe-bounce chunked GPU logit KL) with exact L^{-T} shaping and
    lightweight Hadamard scalar RFN anchoring. Outputs sc_measure-compatible JSON consumable
    directly by `runner.compile_recipe_from_sc_measure`.
    """
    from concurrent.futures import ThreadPoolExecutor

    import torch
    import torch.nn.functional as F
    from exllamav3 import Config, Model
    from exllamav3.modules.quant.exl3_lib.quantize import (
        finalize_capture_H,
        get_hadamard_dt,
    )

    try:
        from exllamav3.modules.hyperconnections import hc_flush as _hc_flush
    except ImportError:
        _hc_flush = None

    def _flush_hc_pending(params: dict[str, Any]) -> None:
        if "hc_pending" not in params:
            return
        if callable(_hc_flush):
            _hc_flush(params)
        else:
            raise RuntimeError(
                "params['hc_pending'] remained unflushed after forward() but hc_flush is unavailable"
            )

    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")

    hi_val = float(rfn_hi)
    lo_val = float(rfn_lo if rfn_lo is not None else 0.5 * hi_val)
    dev_idxs = [int(p.strip()) for p in str(devices).split(",") if p.strip().isdigit()] or [0]
    primary_dev = torch.device(f"cuda:{dev_idxs[0]}" if torch.cuda.is_available() else "cpu")
    vram_reserve_bytes = 12 * 1024**3

    def _norm_seqs(batches: Sequence[Any]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for b in batches:
            t = (
                (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long))
                .detach()
                .to(dtype=torch.long, device="cpu")
            )
            out.append(t if t.ndim == 2 else t.unsqueeze(0))
        return out

    eval_seqs = _norm_seqs(eval_batches)
    cap_seqs = _norm_seqs(cal_batches) if cal_batches else eval_seqs

    def _to_cpu_state(st: Any) -> Any:
        if torch.is_tensor(st):
            return st.detach().cpu() if st.device.type != "cpu" else st.detach().clone()
        return _move_tensor_tree(st, "cpu", clone=True)

    def _to_store_state(st: Any, *, keep_on_dev: bool) -> Any:
        if keep_on_dev and torch.is_tensor(st):
            return st.detach()
        return _to_cpu_state(st)

    def _gpu_has_headroom(dev: torch.device, reserve_bytes: int = vram_reserve_bytes) -> bool:
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        free_b, _total_b = torch.cuda.mem_get_info(dev)
        return free_b >= reserve_bytes

    unbatchable_steps: set[int] = set()

    def _run_rows(
        mod: Any,
        inst: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        seqs: Sequence[Any],
        *,
        step_idx: int = -1,
        keep_on_dev: bool = False,
    ) -> list[Any]:
        # Safe row batching when all rows share identical tensor shapes and have no custom per-row state.
        if (
            len(states) > 1
            and step_idx not in unbatchable_steps
            and all(torch.is_tensor(s) for s in states)
            and len({tuple(s.shape) for s in states}) == 1
            and len({tuple(s.shape) for s in seqs}) == 1
            and all(
                set(p.keys()).issubset(
                    {"input_ids", "layer_instance", "attn_mode", "quant_preserve"}
                )
                for p in params_rows
            )
        ):
            try:
                base_p = dict(params_rows[0])
                cat_seqs = torch.cat(list(seqs), dim=0)
                base_p["input_ids"] = cat_seqs
                base_p["layer_instance"] = inst
                # exllamav3 HyperConnection/dsv4 write into params["quant_preserve"] as a dict.
                base_p["quant_preserve"] = {}
                cat_in = torch.cat([s.detach() for s in states], dim=0)
                x_b = mod.prepare_for_device(cat_in, base_p)
                y_b = mod.forward(x_b, base_p)
                _flush_hc_pending(base_p)
                del x_b
                row_bsz = [int(s.shape[0]) for s in states]
                if (
                    torch.is_tensor(y_b)
                    and y_b.ndim >= 2
                    and int(y_b.shape[0]) == sum(row_bsz)
                    and bool(torch.isfinite(y_b).all().item())
                ):
                    out_b: list[Any] = []
                    pos = 0
                    for rb in row_bsz:
                        sl = y_b[pos : pos + rb]
                        out_b.append(_to_store_state(sl.contiguous(), keep_on_dev=keep_on_dev))
                        pos += rb
                    del y_b
                    return out_b
            except Exception:
                if step_idx >= 0:
                    unbatchable_steps.add(step_idx)

        out_states: list[Any] = []
        for r in range(len(states)):
            params = dict(params_rows[r])
            params.setdefault("input_ids", seqs[r])
            params["layer_instance"] = inst
            params["quant_preserve"] = {}
            st_r = states[r]
            x_arg = st_r.detach() if torch.is_tensor(st_r) else _to_cpu_state(st_r)
            x_in = mod.prepare_for_device(x_arg, params)
            y_out = mod.forward(x_in, params)
            _flush_hc_pending(params)
            out_states.append(_to_store_state(y_out, keep_on_dev=keep_on_dev))
            del x_in
        return out_states

    had_t_cache: dict[tuple[int, str], Any] = {}

    def _get_had_t(dev_w: torch.device) -> Any:
        key = (had_k, str(dev_w))
        ht = had_t_cache.get(key)
        if ht is None:
            had = get_hadamard_dt(had_k, dev_w, torch.float32, 1.0 / math.sqrt(had_k))
            ht = had.T.contiguous()
            had_t_cache[key] = ht
        return ht

    @torch.no_grad()
    def _build_shaped_noise_crn(
        lin: Any, seed: int, L: Any, su: Any
    ) -> tuple[Any | None, float, float, float]:
        """Build a single CRN shaped noise tensor (when n <= cols_per_chunk) and exact LDLQ amplification."""
        w = lin.inner.weight
        k, n = w.shape
        Lt = L.mT
        had_t = _get_had_t(w.device)
        su_col = su.view(k, 1).to(w.device, dtype=torch.float32)

        col_sq = torch.zeros(n, dtype=torch.float32, device=w.device)
        rows_per_chunk = max(1, (1 << 24) // max(n, 1))
        for a in range(0, k, rows_per_chunk):
            col_sq += w[a : a + rows_per_chunk].float().square().sum(dim=0)
        w_sq = max(float(col_sq.sum().item()), 1e-20)
        col_scale = col_sq.sqrt()
        col_scale /= col_scale.square().mean().sqrt().clamp(min=1e-20)
        col_scale.clamp_(min=1e-4)

        # Isotropic reference E[||su_col * col_scale * Z||_F^2] when L = I; sqrt(dw_sq / iso_sq) is exact LDLQ amp.
        iso_sq = max(
            float(su_col.square().sum().item()) * float(col_scale.square().sum().item()), 1e-20
        )
        cols_per_chunk = max(had_k, (1 << 26) // max(k, 1))

        if n <= cols_per_chunk:
            gen = torch.Generator(device=w.device)
            gen.manual_seed(seed)
            eta = torch.randn((k, n), generator=gen, device=w.device, dtype=torch.float32)
            x = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
            del eta
            x = (had_t @ x.view(k // had_k, had_k, n)).view(k, n)
            x *= su_col
            x *= col_scale.unsqueeze(0)
            dw_sq = max(float(x.square().sum().item()), 1e-20)
            ldlq_amp = min(max(math.sqrt(dw_sq / iso_sq), 0.75), 4.0)
            return x, dw_sq, w_sq, ldlq_amp

        gen = torch.Generator(device=w.device)
        gen.manual_seed(seed)
        dw_sq = 0.0
        for a in range(0, n, cols_per_chunk):
            b = min(a + cols_per_chunk, n)
            eta = torch.randn((k, b - a), generator=gen, device=w.device, dtype=torch.float32)
            xc = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
            del eta
            xc = (had_t @ xc.view(k // had_k, had_k, b - a)).view(k, b - a)
            xc *= su_col
            xc *= col_scale[a:b].unsqueeze(0)
            dw_sq += float(xc.square().sum().item())
            del xc
        dw_sq = max(dw_sq, 1e-20)
        ldlq_amp = min(max(math.sqrt(dw_sq / iso_sq), 0.75), 4.0)
        return None, dw_sq, w_sq, ldlq_amp

    @torch.no_grad()
    def _apply_shaped_noise_crn(
        lin: Any,
        saved: Any,
        rfn: float,
        seed: int,
        L: Any,
        su: Any,
        x_cached: Any | None,
        dw_sq: float,
        w_sq: float,
    ) -> tuple[float, float]:
        w = lin.inner.weight
        k, n = w.shape
        factor = float(rfn) * math.sqrt(w_sq / max(dw_sq, 1e-20))
        rows_per_chunk = max(1, (1 << 24) // max(n, 1))
        if x_cached is not None:
            w.copy_((saved.float() + x_cached * factor).to(w.dtype))
        else:
            Lt = L.mT
            had_t = _get_had_t(w.device)
            su_col = su.view(k, 1).to(w.device, dtype=torch.float32)
            col_sq = torch.zeros(n, dtype=torch.float32, device=w.device)
            for a in range(0, k, rows_per_chunk):
                col_sq += saved[a : a + rows_per_chunk].float().square().sum(dim=0)
            col_scale = col_sq.sqrt()
            col_scale /= col_scale.square().mean().sqrt().clamp(min=1e-20)
            col_scale.clamp_(min=1e-4)
            cols_per_chunk = max(had_k, (1 << 26) // max(k, 1))
            gen = torch.Generator(device=w.device)
            gen.manual_seed(seed)
            for a in range(0, n, cols_per_chunk):
                b = min(a + cols_per_chunk, n)
                eta = torch.randn((k, b - a), generator=gen, device=w.device, dtype=torch.float32)
                xc = torch.linalg.solve_triangular(Lt, eta, upper=True, unitriangular=True)
                del eta
                xc = (had_t @ xc.view(k // had_k, had_k, b - a)).view(k, b - a)
                xc *= su_col
                xc *= col_scale[a:b].unsqueeze(0)
                w[:, a:b] = (saved[:, a:b].float() + xc * factor).to(w.dtype)
                del xc

        err_sq = 0.0
        for a in range(0, k, rows_per_chunk):
            b = min(a + rows_per_chunk, k)
            err_sq += float((w[a:b].float() - saved[a:b].float()).square().sum().item())
        return math.sqrt(err_sq / w_sq), math.sqrt(w_sq)

    def _unpack_step(step: Any) -> tuple[Any, Any]:
        if isinstance(step, tuple):
            return step[0], step[1]
        return step.module, step

    def _head_fast_spec(head_mod: Any) -> tuple[Any, float, float] | None:
        head_inner = getattr(head_mod, "inner", None)
        fast_w = getattr(head_inner, "weight", None)
        if (
            isinstance(fast_w, torch.Tensor)
            and fast_w.ndim == 2
            and getattr(head_inner, "bias", None) is None
            and float(getattr(head_mod, "post_scale", 1.0)) == 1.0
        ):
            return (
                fast_w,
                float(getattr(head_mod, "pre_scale", 1.0)),
                float(getattr(head_mod, "softcap", 0.0)),
            )
        return None

    cfg = Config.from_directory(str(ref_dir))
    model = Model.from_config(cfg)
    steps = model.fwd_modules
    logit_idx = int(getattr(model, "logit_layer_idx", len(steps) - 1))
    if logit_idx <= 0 or logit_idx >= len(steps):
        logit_idx = len(steps) - 1

    # VRAM-budgeted tail-priority resident layer cache per device (reused across waves).
    resident_steps: set[int] = set()
    tail_residency_enabled = True
    did_ctrl_check = False
    ctrl_kl_val: float | None = None
    tail_residency_disabled = False
    cfg_stc = getattr(cfg, "stc", None)
    primary_handle: dict[str, Any] = {
        "dev": primary_dev,
        "cfg": cfg,
        "model": model,
        "steps": steps,
        "stc": cfg_stc,
        "resident_steps": resident_steps,
    }
    worker_handles: dict[str, dict[str, Any]] = {str(primary_dev): primary_handle}
    worker_lock = threading.Lock()

    def _get_worker_handle(dev: torch.device) -> dict[str, Any]:
        if dev == primary_dev:
            return primary_handle
        key = str(dev)
        with worker_lock:
            handle = worker_handles.get(key)
            if handle is None:
                w_cfg = Config.from_directory(str(ref_dir))
                w_model = Model.from_config(w_cfg)
                handle = {
                    "dev": dev,
                    "cfg": w_cfg,
                    "model": w_model,
                    "steps": w_model.fwd_modules,
                    "stc": getattr(w_cfg, "stc", None),
                    "resident_steps": set(),
                }
                worker_handles[key] = handle
            return handle

    try:
        from exllamav3.modules import BlockSparseMLP as _BlockSparseMLP
    except Exception:
        _BlockSparseMLP = ()

    def _step_has_moe(node: Any) -> bool:
        if _BlockSparseMLP and isinstance(node, _BlockSparseMLP):
            return True
        if bool(getattr(node, "use_moe", False)):
            return True
        return any(_step_has_moe(ch) for ch in getattr(node, "modules", []))

    model_is_moe = any(_step_has_moe(_unpack_step(st)[0]) for st in steps)

    def _is_cpu_heavy(mod: Any) -> bool:
        if bool((getattr(mod, "caps", None) or {}).get("prefer_cpu")):
            return True
        mkey = str(getattr(mod, "key", "")).lower()
        return "ngram" in mkey or mkey.endswith(".ple")

    def _ensure_loaded_on(handle: dict[str, Any], step_idx: int, mod: Any) -> None:
        h_res: set[int] = handle["resident_steps"]
        if step_idx in h_res:
            return
        h_dev: torch.device = handle["dev"]
        h_stc = handle["stc"]
        h_steps = handle["steps"]
        prefer_cpu = bool((getattr(mod, "caps", None) or {}).get("prefer_cpu"))
        _load_mod_deferred(mod, "cpu" if prefer_cpu else h_dev, h_stc)
        if not tail_residency_enabled or _is_cpu_heavy(mod):
            return
        if h_dev.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(h_dev)
            if free_b < vram_reserve_bytes:
                for ev_idx in sorted(h_res):
                    if ev_idx >= step_idx:
                        break
                    ev_mod, _ = _unpack_step(h_steps[ev_idx])
                    ev_mod.unload()
                    h_res.discard(ev_idx)
                    free_b, _ = torch.cuda.mem_get_info(h_dev)
                    if free_b >= vram_reserve_bytes:
                        break
            if tail_residency_enabled and free_b >= vram_reserve_bytes:
                h_res.add(step_idx)

    def _release_if_transient_on(handle: dict[str, Any], step_idx: int, mod: Any) -> None:
        h_res: set[int] = handle["resident_steps"]
        if step_idx not in h_res:
            mod.unload()
            h_stc = handle["stc"]
            if h_stc is not None:
                h_stc.close()
            if _is_cpu_heavy(mod):
                gc.collect()

    def _ensure_loaded_primary(step_idx: int, mod: Any) -> None:
        _ensure_loaded_on(primary_handle, step_idx, mod)

    def _release_if_transient_primary(step_idx: int, mod: Any) -> None:
        _release_if_transient_on(primary_handle, step_idx, mod)

    def _branch_kl_from_hidden(
        h_list: list[Any],
        w_q_in_out: torch.Tensor,
        w_ref_in_out: torch.Tensor,
        *,
        pre_scale: float = 1.0,
        softcap: float = 0.0,
        dev: torch.device = primary_dev,
    ) -> float:
        tot_kl = 0.0
        tot_tok = 0
        chunk_tok = 128
        w_q_dev = w_q_in_out if w_q_in_out.device == dev else w_q_in_out.to(dev)
        w_r_dev = w_ref_in_out if w_ref_in_out.device == dev else w_ref_in_out.to(dev)
        d_in = int(w_q_dev.shape[0])
        for r in range(len(eval_seqs)):
            hq = h_list[r]
            ht = teacher_h[r]
            if not torch.is_tensor(hq) or not torch.is_tensor(ht):
                continue
            hq_f = hq.detach().reshape(-1, hq.shape[-1])
            ht_f = ht.detach().reshape(-1, ht.shape[-1])
            n_tok = min(int(hq_f.shape[0]), int(ht_f.shape[0]))
            for t0 in range(0, n_tok, chunk_tok):
                t1 = min(t0 + chunk_tok, n_tok)
                xq = hq_f[t0:t1].to(device=dev, dtype=w_q_dev.dtype)
                xr = ht_f[t0:t1].to(device=dev, dtype=w_r_dev.dtype)
                if int(xq.shape[-1]) < d_in:
                    xq = F.pad(xq, (0, d_in - int(xq.shape[-1])))
                if int(xr.shape[-1]) < d_in:
                    xr = F.pad(xr, (0, d_in - int(xr.shape[-1])))
                zq = (xq @ w_q_dev).float()
                zr = (xr @ w_r_dev).float()
                if pre_scale != 1.0:
                    zq = zq * pre_scale
                    zr = zr * pre_scale
                if softcap != 0.0:
                    zq = softcap * torch.tanh(zq / softcap)
                    zr = softcap * torch.tanh(zr / softcap)
                log_p = F.log_softmax(zr, dim=-1)
                log_q = F.log_softmax(zq, dim=-1)
                p = log_p.exp()
                kl_chunk = (p * (log_p - log_q)).sum(dim=-1)
                tot_kl += float(kl_chunk.sum().item())
                tot_tok += int(kl_chunk.numel())
                del xq, xr, zq, zr, log_p, log_q, p, kl_chunk
        return tot_kl / max(tot_tok, 1)

    def _branch_kl_from_logits(logits_list: list[Any], dev: torch.device = primary_dev) -> float:
        tot_kl = 0.0
        tot_tok = 0
        chunk_tok = 128
        for r in range(len(eval_seqs)):
            ls = logits_list[r]
            lt = teacher_logits[r]
            if not torch.is_tensor(ls) or not torch.is_tensor(lt):
                continue
            ls_f = ls.detach().reshape(-1, ls.shape[-1])
            lt_f = lt.detach().reshape(-1, lt.shape[-1])
            n_tok = min(int(ls_f.shape[0]), int(lt_f.shape[0]))
            for t0 in range(0, n_tok, chunk_tok):
                t1 = min(t0 + chunk_tok, n_tok)
                zq = ls_f[t0:t1].to(device=dev, dtype=torch.float32)
                zr = lt_f[t0:t1].to(device=dev, dtype=torch.float32)
                log_p = F.log_softmax(zr, dim=-1)
                log_q = F.log_softmax(zq, dim=-1)
                p = log_p.exp()
                kl_chunk = (p * (log_p - log_q)).sum(dim=-1)
                tot_kl += float(kl_chunk.sum().item())
                tot_tok += int(kl_chunk.numel())
                del zq, zr, log_p, log_q, p, kl_chunk
        return tot_kl / max(tot_tok, 1)

    has_sep_cal = cal_batches is not None
    eval_params: list[dict[str, Any]] = [{} for _ in eval_seqs]
    eval_cur: list[Any] = [s for s in eval_seqs]
    targets_by_step: dict[int, list[tuple[str, list[Any], str]]] = {}
    teacher_h: list[Any] = []
    teacher_logits: list[Any] = []
    use_fast_head_kl = False

    results: list[dict[str, Any]] = []
    try:
        # Pass 1: clean reference forward on eval_seqs only to collect targets and teacher states.
        with torch.no_grad():
            for step_idx in range(logit_idx + 1):
                mod, inst = _unpack_step(steps[step_idx])
                tlist = _collect_shaped_targets(mod, is_moe=model_is_moe)
                if tlist:
                    targets_by_step[step_idx] = tlist
                _ensure_loaded_primary(step_idx, mod)
                try:
                    if step_idx == logit_idx:
                        teacher_h = [_to_cpu_state(x) for x in eval_cur]
                        use_fast_head_kl = _head_fast_spec(mod) is not None
                        if not use_fast_head_kl:
                            teacher_logits = _run_rows(
                                mod,
                                inst,
                                eval_cur,
                                eval_params,
                                eval_seqs,
                                step_idx=step_idx,
                                keep_on_dev=False,
                            )
                    else:
                        eval_cur = _run_rows(
                            mod,
                            inst,
                            eval_cur,
                            eval_params,
                            eval_seqs,
                            step_idx=step_idx,
                            keep_on_dev=False,
                        )
                finally:
                    _release_if_transient_primary(step_idx, mod)
        del eval_cur, eval_params
        max_target_step = max(targets_by_step.keys(), default=-1)
        total_target_steps = len(targets_by_step)

        # Helper to propagate a wave of perturbed branch states from start_step..logit_idx -> mean KL.
        # Keeps branch states on GPU when VRAM allows and streams chunked KL directly at logit_idx.
        def _eval_wave_kls(
            start_step: int, branch_states: list[list[Any]], dev: torch.device
        ) -> list[float]:
            cur = branch_states
            b_params: list[list[dict[str, Any]]] = [[{} for _ in eval_seqs] for _ in cur]
            handle = _get_worker_handle(dev)
            m_steps = handle["steps"]
            kls: list[float] = [0.0 for _ in cur]
            with torch.no_grad():
                for si in range(start_step, logit_idx + 1):
                    mod, inst = _unpack_step(m_steps[si])
                    _ensure_loaded_on(handle, si, mod)
                    try:
                        if si == logit_idx:
                            fw_spec = _head_fast_spec(mod) if use_fast_head_kl else None
                            if fw_spec is not None:
                                w_head, pre_sc, sc_val = fw_spec
                                for bi in range(len(cur)):
                                    kls[bi] = _branch_kl_from_hidden(
                                        cur[bi],
                                        w_head,
                                        w_head,
                                        pre_scale=pre_sc,
                                        softcap=sc_val,
                                        dev=dev,
                                    )
                                    cur[bi] = []
                            else:
                                for bi in range(len(cur)):
                                    logits_bi = _run_rows(
                                        mod,
                                        inst,
                                        cur[bi],
                                        b_params[bi],
                                        eval_seqs,
                                        step_idx=si,
                                        keep_on_dev=False,
                                    )
                                    kls[bi] = _branch_kl_from_logits(logits_bi, dev=dev)
                                    cur[bi] = []
                                    del logits_bi
                        else:
                            keep_gpu = _gpu_has_headroom(dev)
                            for bi in range(len(cur)):
                                cur[bi] = _run_rows(
                                    mod,
                                    inst,
                                    cur[bi],
                                    b_params[bi],
                                    eval_seqs,
                                    step_idx=si,
                                    keep_on_dev=keep_gpu,
                                )
                    finally:
                        _release_if_transient_on(handle, si, mod)
            return kls

        # Pass 2: O(1)-layer streamed H_in capture, 2-pt LDLQ-shaped perturbation, and wave-split KL replay.
        idx_counter = 0
        step_pos = 0
        eval_cur = [s for s in eval_seqs]
        eval_params = [{} for _ in eval_seqs]
        cap_cur: list[Any] = [s for s in cap_seqs] if has_sep_cal else []
        cap_params: list[dict[str, Any]] = [{} for _ in cap_seqs] if has_sep_cal else []
        for step_idx in range(logit_idx + 1):
            if step_idx > max_target_step:
                break
            mod, inst = _unpack_step(steps[step_idx])
            tlist = targets_by_step.pop(step_idx, [])
            if not tlist:
                _ensure_loaded_primary(step_idx, mod)
                try:
                    with torch.no_grad():
                        eval_cur = _run_rows(
                            mod,
                            inst,
                            eval_cur,
                            eval_params,
                            eval_seqs,
                            step_idx=step_idx,
                            keep_on_dev=False,
                        )
                        if has_sep_cal and step_idx < max_target_step:
                            cap_cur = _run_rows(
                                mod,
                                inst,
                                cap_cur,
                                cap_params,
                                cap_seqs,
                                step_idx=step_idx,
                                keep_on_dev=False,
                            )
                finally:
                    _release_if_transient_primary(step_idx, mod)
                continue
            step_pos += 1
            in_eval = eval_cur
            in_cap = cap_cur if has_sep_cal else eval_cur
            p_cap_base = cap_params if has_sep_cal else eval_params
            next_eval: list[Any] = []
            _ensure_loaded_primary(step_idx, mod)
            branch_meta: list[dict[str, Any]] = []
            branch_states: list[list[Any]] = []
            direct_head_kls: list[float] | None = (
                [] if (step_idx == logit_idx and use_fast_head_kl) else None
            )
            try:
                uniq_linears = []
                seen_ids: set[int] = set()
                for _, lins, _ in tlist:
                    for lin in lins:
                        if id(lin) not in seen_ids:
                            uniq_linears.append(lin)
                            seen_ids.add(id(lin))
                cap_h_store: dict[str, Any] = {}
                with torch.no_grad():
                    for r in range(len(cap_seqs)):
                        p_r = dict(p_cap_base[r])
                        p_r.setdefault("input_ids", cap_seqs[r])
                        p_r["layer_instance"] = inst
                        p_r["capture"] = cap_h_store
                        x_c = mod.prepare_for_device(_to_cpu_state(in_cap[r]), p_r)
                        y_c = mod.forward(x_c, p_r)
                        _flush_hc_pending(p_r)
                        p_r.pop("capture", None)
                        if has_sep_cal:
                            cap_cur[r] = (
                                _to_cpu_state(y_c) if (step_idx < max_target_step) else None
                            )
                        elif step_idx < max_target_step:
                            next_eval.append(_to_cpu_state(y_c))
                        del x_c, y_c

                # Mandatory 0-perturbation control check on first target step with a resident successor.
                if not did_ctrl_check and step_idx < logit_idx and (step_idx + 1) in resident_steps:
                    with torch.no_grad():
                        ctrl_out = _run_rows(
                            mod,
                            inst,
                            in_eval,
                            [{} for _ in eval_seqs],
                            eval_seqs,
                            step_idx=step_idx,
                            keep_on_dev=False,
                        )
                        ctrl_kl = float(_eval_wave_kls(step_idx + 1, [ctrl_out], primary_dev)[0])
                        did_ctrl_check = True
                        ctrl_kl_val = ctrl_kl
                        if (not math.isfinite(ctrl_kl)) or ctrl_kl >= 1e-5:
                            import sys as _sys

                            print(
                                f"[pack-llama] warn: shaped_sens 0-perturbation control "
                                f"KL={ctrl_kl:.3e} >= 1e-5 at step {step_idx}; "
                                "disabling tail residency and falling back to streamed replay",
                                file=_sys.stderr,
                                flush=True,
                            )
                            tail_residency_enabled = False
                            tail_residency_disabled = True
                            with worker_lock:
                                handles_snap = list(worker_handles.values())
                            for h_obj in handles_snap:
                                h_res: set[int] = h_obj["resident_steps"]
                                h_steps = h_obj["steps"]
                                is_prim = h_obj is primary_handle
                                for ev_idx in sorted(h_res):
                                    if not (is_prim and ev_idx == step_idx):
                                        ev_mod, _ = _unpack_step(h_steps[ev_idx])
                                        ev_mod.unload()
                                h_res.clear()
                            ctrl_out_fb = _run_rows(
                                mod,
                                inst,
                                in_eval,
                                [{} for _ in eval_seqs],
                                eval_seqs,
                                step_idx=step_idx,
                                keep_on_dev=False,
                            )
                            ctrl_kl_val = float(
                                _eval_wave_kls(step_idx + 1, [ctrl_out_fb], primary_dev)[0]
                            )
                            del ctrl_out_fb
                        del ctrl_out

                # Factor H_in -> (L, su) per qmap via exllamav3 finalize_capture_H (matching sc_measure.py)
                quant_args = {"sigma_reg": 0.025}
                factors_by_qmap: dict[str, tuple[Any, Any]] = {}
                for qmap in list(cap_h_store):
                    h_data = cap_h_store.pop(qmap)
                    try:
                        q_fallback, _H, L_mat, su_vec, _H_diag = finalize_capture_H(
                            h_data, quant_args, False
                        )
                        if not q_fallback and L_mat is not None and su_vec is not None:
                            factors_by_qmap[str(qmap)] = (L_mat, su_vec)
                        del _H, _H_diag, h_data
                    except Exception:
                        continue
                factors: dict[int, tuple[Any, Any]] = {}
                for lin in uniq_linears:
                    k_dim = int(lin.inner.weight.shape[0])
                    qmap_val = getattr(lin, "qmap", None)
                    if (
                        qmap_val is not None
                        and k_dim % had_k == 0
                        and str(qmap_val) in factors_by_qmap
                    ):
                        L_mat, su_vec = factors_by_qmap[str(qmap_val)]
                        factors[id(lin)] = (
                            L_mat.to(lin.inner.weight.device),
                            su_vec.to(lin.inner.weight.device),
                        )
                del cap_h_store, factors_by_qmap

                # Perturb each target at 2 octaves anchored directly to hi_val (no crest/LDLQ inflation).
                keep_branch_gpu = (
                    step_idx != logit_idx and len(dev_idxs) < 2 and _gpu_has_headroom(primary_dev)
                )
                head_spec = _head_fast_spec(mod) if direct_head_kls is not None else None
                with torch.no_grad():
                    for tkey, lins, qbk in tlist:
                        idx_counter += 1
                        numel = sum(int(lin.inner.weight.numel()) for lin in lins)
                        member_specs: list[dict[str, Any]] = []
                        for mi, lin in enumerate(lins):
                            fid = id(lin)
                            seed = (idx_counter * 1009 + mi * 17) & 0x7FFFFFFF
                            sw = lin.inner.weight.detach().clone()
                            m_anchor = hi_val
                            if fid in factors:
                                L_mat, su_vec = factors[fid]
                                x_crn, dw_sq, w_sq_m, _ldlq_amp = _build_shaped_noise_crn(
                                    lin, seed, L_mat, su_vec
                                )
                                member_specs.append(
                                    {
                                        "lin": lin,
                                        "saved": sw,
                                        "seed": seed,
                                        "shaped": True,
                                        "L": L_mat,
                                        "su": su_vec,
                                        "x_crn": x_crn,
                                        "dw_sq": dw_sq,
                                        "w_sq": w_sq_m,
                                        "anchor_rfn": m_anchor,
                                    }
                                )
                            else:
                                w_sq_m = max(float(sw.float().square().sum().item()), 1e-20)
                                gen_u = torch.Generator(device=sw.device)
                                gen_u.manual_seed(seed)
                                x_u = torch.randn(
                                    sw.shape, generator=gen_u, device=sw.device, dtype=torch.float32
                                )
                                dw_sq = max(float(x_u.square().sum().item()), 1e-20)
                                member_specs.append(
                                    {
                                        "lin": lin,
                                        "saved": sw,
                                        "seed": seed,
                                        "shaped": False,
                                        "L": None,
                                        "su": None,
                                        "x_crn": x_u,
                                        "dw_sq": dw_sq,
                                        "w_sq": w_sq_m,
                                        "anchor_rfn": m_anchor,
                                    }
                                )

                        group_anchor_rfn = hi_val
                        lo_ratio = lo_val / max(hi_val, 1e-12)
                        t_levels: list[dict[str, Any]] = []
                        try:
                            for lvl_scale in (1.0, lo_ratio):
                                err_sq = 0.0
                                w_sq = 0.0
                                shaped_ok = True
                                for spec in member_specs:
                                    lin = spec["lin"]
                                    sw = spec["saved"]
                                    m_rfn = spec["anchor_rfn"] * lvl_scale
                                    if spec["shaped"]:
                                        r_act, wn = _apply_shaped_noise_crn(
                                            lin,
                                            sw,
                                            m_rfn,
                                            spec["seed"],
                                            spec["L"],
                                            spec["su"],
                                            spec["x_crn"],
                                            spec["dw_sq"],
                                            spec["w_sq"],
                                        )
                                    else:
                                        shaped_ok = False
                                        wn = math.sqrt(spec["w_sq"])
                                        sc_u = m_rfn * math.sqrt(
                                            spec["w_sq"] / max(spec["dw_sq"], 1e-20)
                                        )
                                        lin.inner.weight.copy_(
                                            (sw.float() + spec["x_crn"] * sc_u).to(sw.dtype)
                                        )
                                        r_act = float(
                                            (lin.inner.weight.float() - sw.float()).norm().item()
                                            / max(wn, 1e-20)
                                        )
                                    err_sq += (r_act * wn) ** 2
                                    w_sq += wn**2

                                if (
                                    direct_head_kls is not None
                                    and head_spec is not None
                                    and len(member_specs) == 1
                                ):
                                    _w_cur, pre_sc, sc_val = head_spec
                                    kl_direct = _branch_kl_from_hidden(
                                        in_eval,
                                        member_specs[0]["lin"].inner.weight,
                                        member_specs[0]["saved"],
                                        pre_scale=pre_sc,
                                        softcap=sc_val,
                                        dev=primary_dev,
                                    )
                                    direct_head_kls.append(kl_direct)
                                else:
                                    p_eval_rows: list[dict[str, Any]] = [{} for _ in eval_seqs]
                                    out_b = _run_rows(
                                        mod,
                                        inst,
                                        in_eval,
                                        p_eval_rows,
                                        eval_seqs,
                                        step_idx=step_idx,
                                        keep_on_dev=keep_branch_gpu,
                                    )
                                    branch_states.append(out_b)
                                t_levels.append(
                                    {
                                        "rfn": float(group_anchor_rfn * lvl_scale),
                                        "rfn_actual": math.sqrt(err_sq / max(w_sq, 1e-20)),
                                        "draw": 0,
                                        "kld": 0.0,
                                        "shaped": shaped_ok,
                                    }
                                )
                        finally:
                            for spec in member_specs:
                                spec["lin"].inner.weight.copy_(spec["saved"])
                                spec["x_crn"] = None
                                spec["saved"] = None
                            del member_specs

                        entry: dict[str, Any] = {
                            "idx": idx_counter,
                            "key": tkey,
                            "qbits_key": qbk,
                            "numel": numel,
                            "anchor_k": 3.0,
                            "anchor_rfn": float(group_anchor_rfn),
                            "crn_levels": True,
                            "shaped": all(lv["shaped"] for lv in t_levels),
                            "levels": t_levels,
                        }
                        if len(lins) > 1:
                            entry["members"] = [str(lin.key) for lin in lins]
                        results.append(entry)
                        branch_meta.append(entry)
                del factors
                if step_idx < max_target_step:
                    if has_sep_cal:
                        with torch.no_grad():
                            eval_cur = _run_rows(
                                mod,
                                inst,
                                in_eval,
                                eval_params,
                                eval_seqs,
                                step_idx=step_idx,
                                keep_on_dev=False,
                            )
                    else:
                        eval_cur = next_eval
                else:
                    eval_cur = []
                    cap_cur = []
            finally:
                _release_if_transient_primary(step_idx, mod)
            del in_eval, in_cap, next_eval

            # Replay perturbed states (split across up to 2 GPUs when available)
            if step_idx == logit_idx:
                if direct_head_kls is not None and len(direct_head_kls) == len(branch_meta) * 2:
                    for bi, kl_val in enumerate(direct_head_kls):
                        ei = bi // 2
                        li = bi % 2
                        branch_meta[ei]["levels"][li]["kld"] = float(kl_val)
                else:
                    for bi, states in enumerate(branch_states):
                        ei = bi // 2
                        li = bi % 2
                        branch_meta[ei]["levels"][li]["kld"] = _branch_kl_from_logits(
                            states, dev=primary_dev
                        )
            else:
                has_cpu_heavy_tail = any(
                    _is_cpu_heavy(_unpack_step(steps[si])[0])
                    for si in range(step_idx + 1, logit_idx + 1)
                )
                if (
                    len(dev_idxs) >= 2
                    and len(branch_states) >= 2
                    and torch.cuda.is_available()
                    and not has_cpu_heavy_tail
                ):
                    mid = len(branch_states) // 2
                    d0 = torch.device(f"cuda:{dev_idxs[0]}")
                    d1 = torch.device(f"cuda:{dev_idxs[1]}")
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        f0 = pool.submit(_eval_wave_kls, step_idx + 1, branch_states[:mid], d0)
                        f1 = pool.submit(_eval_wave_kls, step_idx + 1, branch_states[mid:], d1)
                        kls = f0.result() + f1.result()
                else:
                    kls = _eval_wave_kls(step_idx + 1, branch_states, primary_dev)
                for bi, kl_val in enumerate(kls):
                    ei = bi // 2
                    li = bi % 2
                    branch_meta[ei]["levels"][li]["kld"] = float(kl_val)
            del branch_states
            if step_pos == 1 or step_pos % 5 == 0 or step_pos == total_target_steps:
                import sys as _sys

                print(
                    f"[pack-llama] shaped_sens progress: {step_pos}/{total_target_steps} steps ({idx_counter} groups)",
                    file=_sys.stderr,
                    flush=True,
                )
    finally:
        with worker_lock:
            all_handles = list(worker_handles.values())
            worker_handles.clear()
        for h_obj in all_handles:
            h_res = h_obj["resident_steps"]
            h_steps = h_obj["steps"]
            h_stc = h_obj["stc"]
            for si in sorted(h_res):
                with suppress(Exception):
                    ev_mod, _ = _unpack_step(h_steps[si])
                    ev_mod.unload()
            h_res.clear()
            if h_stc is not None:
                with suppress(Exception):
                    h_stc.close()

    payload: dict[str, Any] = {
        "model": str(ref_dir),
        "rows": len(eval_seqs),
        "length": int(eval_seqs[0].shape[1]) if eval_seqs else 0,
        "draws": 1,
        "mode": "shaped",
        "rfn_hi": hi_val,
        "rfn_lo": lo_val,
        "control_kl": ctrl_kl_val,
        "tail_residency_disabled": tail_residency_disabled,
        "results": results,
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _is_hf_arch_unsupported_error(exc: Exception) -> bool:
    """Return True when an exception indicates HuggingFace transformers cannot load this architecture."""
    if isinstance(exc, (KeyError, ImportError, ModuleNotFoundError)):
        return True
    msg = str(exc).lower()
    markers = (
        "does not recognize",
        "model type",
        "unrecognized configuration",
        "unrecognized model",
        "autoconfig",
        "automodelforcausallm",
        "trust_remote_code",
        "could not locate decoder layer list",
        "not supported",
        "unknown model",
    )
    return any(m in msg for m in markers)


def _is_exl3_linear_like(mod: Any) -> bool:
    """Duck-type check for exllamav3 Linear (and lightweight CPU test mocks)."""
    if mod is None or hasattr(mod, "vocab_size"):
        return False
    return (
        getattr(mod, "key", None) is not None
        and hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and (hasattr(mod, "inner") or hasattr(mod, "weight"))
    )


def _get_exl3_linear_weight(lin: Any) -> Any | None:
    """Extract (in_features, out_features) weight tensor from an exllamav3 Linear or mock."""
    import torch

    w = None
    inner = getattr(lin, "inner", None)
    if inner is not None:
        if hasattr(inner, "get_weight_tensor"):
            w = inner.get_weight_tensor()
        elif torch.is_tensor(getattr(inner, "weight", None)):
            w = inner.weight
    if w is None and torch.is_tensor(getattr(lin, "weight", None)):
        w = lin.weight
    if not isinstance(w, torch.Tensor) or w.ndim != 2:
        return None
    in_f = int(lin.in_features)
    out_f = int(lin.out_features)
    if w.shape == (in_f, out_f):
        return w
    if w.shape == (out_f, in_f):
        return w.T
    return w


def _match_vector_len(vec: Any, target_len: int) -> Any:
    """Resize a 1D sensitivity vector to target_len by slicing or padding with its positive median."""
    import torch

    v = vec.detach().to(dtype=torch.float32).reshape(-1)
    n = int(v.numel())
    if n == target_len:
        return v
    if n > target_len:
        return v[:target_len]
    finite_pos = v[torch.isfinite(v) & (v > 0.0)]
    fill = float(torch.median(finite_pos).item()) if finite_pos.numel() > 0 else 1.0
    pad = torch.full((target_len - n,), fill, dtype=torch.float32, device=v.device)
    return torch.cat((v, pad), dim=0)


def _pullback_linear_diag(w: Any, g_out: Any, *, chunk_cols: int = 8192) -> Any:
    """Compute exact diagonal pullback g_in[i] = sum_j W[i, j]^2 * g_out[j] in column chunks."""
    import torch

    in_f, out_f = int(w.shape[0]), int(w.shape[1])
    g_use = _match_vector_len(g_out, out_f).to(device=w.device, dtype=torch.float32)
    g_in = torch.zeros((in_f,), dtype=torch.float32, device=w.device)
    for c0 in range(0, out_f, chunk_cols):
        c1 = min(c0 + chunk_cols, out_f)
        wc = w[:, c0:c1].float()
        g_in += (wc * wc) @ g_use[c0:c1]
        del wc
    return g_in


def _sanitize_hout_diag(diag: Any, out_features: int) -> Any:
    """Return strictly positive, finite, bounded FP32 CPU hout_diag of exact length out_features."""
    import torch

    d = _match_vector_len(diag, int(out_features)).detach().to(device="cpu", dtype=torch.float32)
    valid = torch.isfinite(d) & (d > 0.0)
    if bool(valid.any().item()):
        med = float(torch.median(d[valid]).item())
        if not math.isfinite(med) or med <= 0.0:
            med = max(float(d[valid].mean().item()), 1e-12)
        d = torch.where(valid, d, torch.full_like(d, med))
    else:
        med = 1.0
        d = torch.ones((int(out_features),), dtype=torch.float32)
    lo = max(med * 1e-3, 1e-12)
    hi = max(med * 1e3, lo * 10.0)
    return d.clamp(min=lo, max=hi).contiguous()


def _act_and_deriv_sq(u: Any, act_fn: str, act_limit: float | None = None) -> tuple[Any, Any]:
    """Return (phi(u)^2, phi'(u)^2) for common MLP/MoE activation functions."""
    import torch
    import torch.nn.functional as F

    fn = str(act_fn or "silu").lower()
    if fn in ("silu", "swiglu", "swiglu_oai", "swiglu_softcap"):
        sig = torch.sigmoid(u)
        val = u * sig
        deriv = sig * (1.0 + u * (1.0 - sig))
        return val * val, deriv * deriv
    if fn == "gelu":
        val = F.gelu(u)
        cdf = 0.5 * (1.0 + torch.erf(u * (1.0 / math.sqrt(2.0))))
        pdf = torch.exp(-0.5 * u * u) * (1.0 / math.sqrt(2.0 * math.pi))
        deriv = cdf + u * pdf
        return val * val, deriv * deriv
    if fn == "relu2":
        r = F.relu(u)
        val = r * r
        deriv = 2.0 * r
        return val * val, deriv * deriv
    if fn == "clamped_relu2":
        r = F.relu(u)
        r2 = r * r
        lim = float(act_limit) if (act_limit is not None and float(act_limit) > 0.0) else 16.0
        t = torch.tanh(r2 / lim)
        val = lim * t
        deriv = (1.0 - t * t) * (2.0 * r)
        return val * val, deriv * deriv
    r = F.relu(u)
    deriv = (u > 0.0).to(u.dtype)
    return r * r, deriv * deriv


def _collapse_state_2d(states: Sequence[Any] | None, *, max_tokens: int = 2048) -> Any | None:
    """Collapse a list of CPU hidden-state tensors (3D or 4D WideResidual) to 2D [T, D]."""
    import torch

    if not states:
        return None
    parts: list[Any] = []
    tot = 0
    for st in states:
        if not torch.is_tensor(st) or not st.is_floating_point() or st.ndim < 2:
            continue
        t = st.detach()
        if t.ndim == 4:
            # WideResidual stream layout: (bsz, seq, hc_mult, hidden) -> mean over streams
            t = t.float().mean(dim=-2)
        t2 = t.reshape(-1, t.shape[-1])
        rem = max_tokens - tot
        if rem <= 0:
            break
        if int(t2.shape[0]) > rem:
            t2 = t2[:rem]
        parts.append(t2.to(dtype=torch.float32, device="cpu"))
        tot += int(t2.shape[0])
    if not parts:
        return None
    return torch.cat(parts, dim=0)


def _norm_weight_vec(norm_mod: Any, dev: Any) -> Any | None:
    """Extract effective per-channel scale weight from an exllamav3 RMSNorm/LayerNorm."""
    import torch

    if norm_mod is None:
        return None
    w = getattr(norm_mod, "weight", None)
    if not isinstance(w, torch.Tensor):
        return None
    wf = w.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    cb = float(getattr(norm_mod, "constant_bias", 0.0) or 0.0)
    if cb != 0.0:
        wf = wf + cb
    return wf


def _apply_norm_2d(norm_mod: Any, x_2d: Any) -> tuple[Any, Any | None]:
    """Apply RMSNorm/LayerNorm to 2D [T, D] activations and return (x_norm, diag_jacobian_sq)."""
    import torch

    if norm_mod is None or x_2d is None:
        return x_2d, None
    xf = x_2d.float()
    eps = float(getattr(norm_mod, "rms_norm_eps", getattr(norm_mod, "eps", 1e-6)) or 1e-6)
    inv_rms_sq = 1.0 / (xf.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = xf * inv_rms_sq.sqrt()
    wf = _norm_weight_vec(norm_mod, xf.device)
    mean_inv_rms_sq = float(inv_rms_sq.mean().item())
    if wf is not None and wf.numel() == xf.shape[-1]:
        return x_hat * wf.unsqueeze(0), (wf * wf) * mean_inv_rms_sq
    return x_hat, torch.full(
        (xf.shape[-1],), mean_inv_rms_sq, dtype=torch.float32, device=xf.device
    )


def _compute_exact_logit_fisher_diag(
    head_mod: Any,
    in_states: Sequence[Any],
    dev: Any,
    *,
    chunk_tok: int = 64,
    chunk_vocab: int = 8192,
) -> tuple[Any, Any]:
    """Compute exact analytical logit-KL Fisher diagonal wrt final residual h_L and logits z.

    Uses chunked vocab GEMMs so large vocabularies (e.g. 262,144) stay under ~300 MB transient VRAM:
      F_h[j] = E_t[ sum_v p_{t,v} (s'_v W[j, v])^2 - (sum_v p_{t,v} s'_v W[j, v])^2 ]
    """
    import torch
    import torch.nn.functional as F

    w_head = _get_exl3_linear_weight(head_mod)
    if w_head is None:
        raise RuntimeError(f"lm_head module {getattr(head_mod, 'key', '?')} has no readable weight")
    w_head = w_head.to(device=dev)
    d_in, vocab = int(w_head.shape[0]), int(w_head.shape[1])
    pre_scale = float(getattr(head_mod, "pre_scale", 1.0) or 1.0)
    post_scale = float(getattr(head_mod, "post_scale", 1.0) or 1.0)
    softcap = float(getattr(head_mod, "softcap", 0.0) or 0.0)
    bias = getattr(getattr(head_mod, "inner", None), "bias", getattr(head_mod, "bias", None))
    bias_f = (
        bias.detach().to(device=dev, dtype=torch.float32).reshape(1, -1)
        if isinstance(bias, torch.Tensor)
        else None
    )

    g_h = torch.zeros((d_in,), dtype=torch.float32, device=dev)
    g_z = torch.zeros((vocab,), dtype=torch.float32, device=dev)
    tot_tok = 0

    for st in in_states:
        if not torch.is_tensor(st) or st.ndim < 2:
            continue
        h2 = st.detach()
        if h2.ndim == 4:
            h2 = h2.float().mean(dim=-2)
        h2 = h2.reshape(-1, h2.shape[-1])
        n_tok = int(h2.shape[0])
        for t0 in range(0, n_tok, chunk_tok):
            t1 = min(t0 + chunk_tok, n_tok)
            hc = h2[t0:t1].to(device=dev, dtype=w_head.dtype)
            if int(hc.shape[-1]) < d_in:
                hc = F.pad(hc, (0, d_in - int(hc.shape[-1])))
            elif int(hc.shape[-1]) > d_in:
                hc = hc[:, :d_in]
            zc = (hc @ w_head).float()
            if bias_f is not None and bias_f.shape[-1] == vocab:
                zc = zc + bias_f
            if pre_scale != 1.0:
                zc = zc * pre_scale
            if softcap != 0.0:
                t_sc = torch.tanh(zc / softcap)
                zc = softcap * t_sc
                s_prime = (pre_scale * post_scale) * (1.0 - t_sc * t_sc)
                del t_sc
            else:
                s_prime = None
            if post_scale != 1.0:
                zc = zc * post_scale

            pc = F.softmax(zc, dim=-1)
            g_z += (pc * (1.0 - pc)).sum(dim=0)

            tc = int(pc.shape[0])
            mu_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            m2_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            scale_eff = pre_scale * post_scale

            for v0 in range(0, vocab, chunk_vocab):
                v1 = min(v0 + chunk_vocab, vocab)
                wv = w_head[:, v0:v1].float()
                pv = pc[:, v0:v1]
                if s_prime is not None:
                    sp = s_prime[:, v0:v1]
                    w1 = pv * sp
                    w2 = w1 * sp
                else:
                    w1 = pv * scale_eff
                    w2 = pv * (scale_eff * scale_eff)
                mu_c += w1 @ wv.T
                m2_c += w2 @ (wv * wv).T
                del wv, pv, w1, w2

            fh_c = (m2_c - mu_c * mu_c).clamp(min=0.0)
            g_h += fh_c.sum(dim=0)
            tot_tok += tc
            del hc, zc, pc, mu_c, m2_c, fh_c, s_prime

    denom = float(max(tot_tok, 1))
    return (g_h / denom).detach(), (g_z / denom).detach()


def measure_hout_diag_exl3_native(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    *,
    hout_dir: Path | str | None = None,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    device: str | Any | None = None,
    model_factory: Any | None = None,
) -> list[TensorGroupSens]:
    """Compute per-output-channel hout_diag using only exllamav3 + PyTorch (zero transformers dependency).

    Streams 1 module at a time (<12 GB VRAM), computes the exact analytical logit-KL Fisher
    diagonal wrt the final residual in vocab chunks, and pulls per-channel Fisher sensitivities
    backward through every Attention, GatedDeltaNet, Mamba2, dense MLP, and MoE BlockSparseMLP
    (including MXFP4 packed weights and cold-expert median imputation). Writes `<key>.safetensors`
    containing `"hout_diag"` into `hout_dir` for `exllamav3 --out_scales yaqa`.
    """
    import torch
    from safetensors.torch import save_file

    if not input_batches:
        raise ValueError("input_batches must be non-empty")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    eval_seqs: list[Any] = []
    for b in input_batches:
        t = (
            (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long))
            .detach()
            .to(dtype=torch.long, device="cpu")
        )
        eval_seqs.append(t if t.ndim == 2 else t.unsqueeze(0))

    if model_factory is not None:
        built = model_factory(ref_dir)
        if isinstance(built, tuple) and len(built) == 2:
            cfg, model = built
        else:
            cfg, model = None, built
    else:
        from exllamav3 import Config, Model

        cfg = Config.from_directory(str(ref_dir))
        model = Model.from_config(cfg)

    steps = list(getattr(model, "fwd_modules", None) or getattr(model, "modules", []))
    if not steps:
        raise RuntimeError("exllamav3 model has no forward modules")
    logit_idx = int(getattr(model, "logit_layer_idx", len(steps) - 1))
    if logit_idx < 0 or logit_idx >= len(steps):
        logit_idx = len(steps) - 1

    def _unpack_step(step: Any) -> tuple[Any, Any]:
        if isinstance(step, tuple):
            return step[0], step[1]
        return getattr(step, "module", step), step

    def _close_stc() -> None:
        if cfg is not None and hasattr(cfg, "stc") and cfg.stc is not None:
            cfg.stc.close()

    def _clone_state(st: Any) -> Any:
        return (
            st.detach().to("cpu").clone()
            if torch.is_tensor(st)
            else _move_tensor_tree(st, "cpu", clone=True)
        )

    def _is_excluded(key: str) -> bool:
        return any(sub in key for sub in exclude_substrings)

    def _walk_linears(root: Any) -> list[Any]:
        out: list[Any] = []
        seen: set[int] = set()

        def _rec(m: Any) -> None:
            if m is None or id(m) in seen:
                return
            seen.add(id(m))
            if _is_exl3_linear_like(m):
                out.append(m)
            for ch in getattr(m, "modules", ()) or ():
                _rec(ch)
            for attr in (
                "attn",
                "mlp",
                "shared_experts",
                "qsa_indexer",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "g_proj",
                "z_proj",
                "f_proj",
                "qkv_proj",
                "qkvz_proj",
                "in_proj",
                "latent_in",
                "latent_out",
            ):
                sub = getattr(m, attr, None)
                if sub is not None and id(sub) not in seen:
                    _rec(sub)
            for list_attr in ("gates", "ups", "downs"):
                lst = getattr(m, list_attr, None)
                if isinstance(lst, (list, tuple)):
                    for item in lst:
                        if item is not None and id(item) not in seen:
                            _rec(item)

        _rec(root)
        return out

    # Pass 1: clean layer-streamed forward saving lightweight CPU inputs per step and exact logit Fisher at logit_idx.
    eval_params: list[dict[str, Any]] = [{} for _ in eval_seqs]
    cur: list[Any] = [s for s in eval_seqs]
    inputs_by_step: dict[int, list[Any]] = {}
    g_h_norm: Any | None = None
    g_lm_head: Any | None = None

    cfg_stc = getattr(cfg, "stc", None)
    with torch.no_grad():
        for step_idx in range(logit_idx + 1):
            mod, inst = _unpack_step(steps[step_idx])
            if step_idx > 0:
                inputs_by_step[step_idx] = [_clone_state(x) for x in cur]
            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                if step_idx == logit_idx:
                    g_h_norm, g_lm_head = _compute_exact_logit_fisher_diag(mod, cur, dev)
                else:
                    nxt: list[Any] = []
                    for r in range(len(cur)):
                        p_r = eval_params[r]
                        p_r.setdefault("input_ids", eval_seqs[r])
                        p_r["layer_instance"] = inst
                        if dev.type == "cuda":
                            p_r.setdefault("attn_mode", "flash_attn_nc")
                        x_in = (
                            mod.prepare_for_device(_clone_state(cur[r]), p_r)
                            if hasattr(mod, "prepare_for_device")
                            else _clone_state(cur[r]).to(dev)
                        )
                        y_out = mod.forward(x_in, p_r)
                        nxt.append(_clone_state(y_out))
                        del x_in
                    cur = nxt
            finally:
                mod.unload()
                _close_stc()
    del cur

    if g_h_norm is None:
        raise RuntimeError("failed to compute analytical logit Fisher diagonal")

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    linear_shapes: dict[str, tuple[int, int]] = {}
    recorded_keys: set[str] = set()

    def _record_linear(
        lin: Any,
        diag: Any,
        *,
        x_energy: float = 1.0,
        shared_src_path: Path | None = None,
        clean_override: Any | None = None,
    ) -> Path | None:
        import os

        key = str(getattr(lin, "key", ""))
        if not key or key in recorded_keys or _is_excluded(key):
            return None
        if getattr(lin, "qmap", None) is None and not key.endswith("lm_head"):
            return None
        out_f = int(lin.out_features)
        in_f = int(lin.in_features)
        clean = clean_override if clean_override is not None else _sanitize_hout_diag(diag, out_f)
        dst_path: Path | None = None
        if hout_root is not None:
            dst_path = hout_root / f"{key}.safetensors"
            if shared_src_path is not None and shared_src_path.is_file():
                if dst_path.exists() or dst_path.is_symlink():
                    dst_path.unlink()
                try:
                    os.link(shared_src_path, dst_path)
                except OSError:
                    save_file({"hout_diag": clean}, str(dst_path))
            else:
                save_file({"hout_diag": clean}, str(dst_path))
        raw_sens[key] = max(float(clean.sum().item()) * max(float(x_energy), 1e-12), 1e-18)
        linear_shapes[key] = (in_f, out_f)
        recorded_keys.add(key)
        return dst_path

    # Optionally record lm_head if caller did not exclude it.
    head_mod, _ = _unpack_step(steps[logit_idx])
    if g_lm_head is not None and _is_exl3_linear_like(head_mod):
        _record_linear(head_mod, g_lm_head)

    def _process_dense_mlp(mlp: Any, g_out_res: Any, x_mlp_2d: Any | None) -> Any:
        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        g_in_total = torch.zeros_like(g_out_res)
        x_e = (
            float(x_mlp_2d.square().mean().item())
            if x_mlp_2d is not None and x_mlp_2d.numel() > 0
            else 1.0
        )

        n_slices = max(len(downs), len(ups), len(gates))
        for si in range(n_slices):
            down = downs[si] if si < len(downs) else None
            up = ups[si] if si < len(ups) else None
            gate = gates[si] if si < len(gates) else None

            g_act = None
            if down is not None:
                _record_linear(down, g_out_res, x_energy=x_e)
                w_d = _get_exl3_linear_weight(down)
                if w_d is not None:
                    g_act = _pullback_linear_diag(w_d.to(dev), g_out_res)
                    del w_d
            if g_act is None:
                dim_act = (
                    int(up.out_features)
                    if up is not None
                    else (int(gate.out_features) if gate is not None else int(g_out_res.numel()))
                )
                g_act = torch.full(
                    (dim_act,), float(g_out_res.mean().item()), dtype=torch.float32, device=dev
                )

            mult_up = None
            mult_gate = None
            if x_mlp_2d is not None and x_mlp_2d.numel() > 0 and up is not None:
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(x_mlp_2d.shape[-1]):
                    u_up = x_mlp_2d @ w_u.to(dev).float()
                    if gate is not None:
                        w_g = _get_exl3_linear_weight(gate)
                        if w_g is not None and int(w_g.shape[0]) == int(x_mlp_2d.shape[-1]):
                            u_gate = x_mlp_2d @ w_g.to(dev).float()
                            val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                            mult_up = val_sq.mean(dim=0)
                            mult_gate = (deriv_sq * u_up.square()).mean(dim=0)
                            del u_gate, val_sq, deriv_sq, w_g
                    else:
                        _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                        mult_up = deriv_sq.mean(dim=0)
                        del deriv_sq
                    del u_up, w_u

            def _floor_mult(m: Any | None, target_n: int) -> Any:
                if m is None:
                    return torch.ones((target_n,), dtype=torch.float32, device=dev)
                mf = _match_vector_len(m, target_n).to(dev)
                pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                return mf.clamp(min=max(med * 0.05, 1e-6))

            if up is not None:
                g_up = _match_vector_len(g_act, int(up.out_features)).to(dev) * _floor_mult(
                    mult_up, int(up.out_features)
                )
                _record_linear(up, g_up, x_energy=x_e)
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_u.to(dev), g_up)
                    del w_u
            if gate is not None:
                g_gate = _match_vector_len(g_act, int(gate.out_features)).to(dev) * _floor_mult(
                    mult_gate, int(gate.out_features)
                )
                _record_linear(gate, g_gate, x_energy=x_e)
                w_g = _get_exl3_linear_weight(gate)
                if w_g is not None and int(w_g.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_g.to(dev), g_gate)
                    del w_g

        return g_in_total

    def _process_moe_mlp(
        mlp: Any, g_out_res: Any, x_mlp_2d: Any | None, x_alt_2d: Any | None
    ) -> Any:
        g_in_total = torch.zeros_like(g_out_res)

        # Shared experts (if present) output directly to residual.
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            g_in_total += _process_dense_mlp(shared, g_out_res, x_mlp_2d)

        x_moe = x_alt_2d if x_alt_2d is not None else x_mlp_2d
        x_e = (
            float(x_moe.square().mean().item()) if x_moe is not None and x_moe.numel() > 0 else 1.0
        )

        # Latent output projection (e.g. NemoChonk routed_expert_up_proj: [latent, hidden]).
        latent_out = getattr(mlp, "latent_out", None)
        if latent_out is not None and _is_exl3_linear_like(latent_out):
            _record_linear(latent_out, g_out_res, x_energy=x_e)
            w_lo = _get_exl3_linear_weight(latent_out)
            g_exp_out = (
                _pullback_linear_diag(w_lo.to(dev), g_out_res) if w_lo is not None else g_out_res
            )
            del w_lo
        else:
            g_exp_out = g_out_res

        # Optional latent input projection + norm for expert activation statistics.
        latent_in = getattr(mlp, "latent_in", None)
        lat_norm = getattr(mlp, "routed_latent_norm", None)
        x_exp_in = x_moe
        if x_moe is not None and latent_in is not None and _is_exl3_linear_like(latent_in):
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(x_moe.shape[-1]):
                x_exp_in = x_moe @ w_li.to(dev).float()
                x_exp_in, _ = _apply_norm_2d(lat_norm, x_exp_in)
                del w_li

        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        num_exp = max(len(downs), len(ups), len(gates))
        if num_exp == 0:
            return g_in_total

        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        has_gates = len(gates) == num_exp and all(g is not None for g in gates)

        # Route calibration tokens to identify active experts (cold experts get active median imputation).
        tokens_by_exp: dict[int, Any] = {}
        router = getattr(mlp, "routing_gate", None) or getattr(mlp, "gate", None)
        if x_moe is not None and x_moe.numel() > 0 and router is not None:
            w_r = _get_exl3_linear_weight(router)
            if (
                w_r is not None
                and int(w_r.shape[0]) == int(x_moe.shape[-1])
                and int(w_r.shape[1]) >= num_exp
            ):
                r_logits = x_moe @ w_r[:, :num_exp].to(dev).float()
                k_top = max(1, min(int(getattr(mlp, "num_experts_per_tok", 1) or 1), num_exp))
                topk_idx = torch.topk(r_logits, k=k_top, dim=-1).indices
                for e_id in range(num_exp):
                    tok_mask = (topk_idx == e_id).any(dim=-1)
                    if bool(tok_mask.any().item()):
                        tokens_by_exp[e_id] = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
                del r_logits, topk_idx, w_r

        active_mult_up: dict[int, Any] = {}
        active_mult_gate: dict[int, Any] = {}
        if x_exp_in is not None and x_exp_in.numel() > 0 and tokens_by_exp:
            for e_id, t_idxs in tokens_by_exp.items():
                up_e = ups[e_id] if e_id < len(ups) else None
                if up_e is None:
                    continue
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is None or int(w_ue.shape[0]) != int(x_exp_in.shape[-1]):
                    continue
                xe = x_exp_in.index_select(0, t_idxs)
                u_up = xe @ w_ue.to(dev).float()
                del w_ue
                if has_gates:
                    w_ge = _get_exl3_linear_weight(gates[e_id])
                    if w_ge is not None and int(w_ge.shape[0]) == int(xe.shape[-1]):
                        u_gate = xe @ w_ge.to(dev).float()
                        val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                        active_mult_up[e_id] = val_sq.mean(dim=0).detach().cpu()
                        active_mult_gate[e_id] = (
                            (deriv_sq * u_up.square()).mean(dim=0).detach().cpu()
                        )
                        del u_gate, val_sq, deriv_sq, w_ge
                else:
                    _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                    active_mult_up[e_id] = deriv_sq.mean(dim=0).detach().cpu()
                    del deriv_sq
                del u_up, xe

        med_mult_up = (
            torch.stack(list(active_mult_up.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_up
            else None
        )
        med_mult_gate = (
            torch.stack(list(active_mult_gate.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_gate
            else None
        )

        exp_in_dim = (
            int(ups[0].in_features) if ups and ups[0] is not None else int(g_out_res.numel())
        )
        g_exp_in_acc = torch.zeros((exp_in_dim,), dtype=torch.float32, device=dev)
        shared_down_cache: dict[int, tuple[Any, Path | None]] = {}

        for e_id in range(num_exp):
            down_e = downs[e_id] if e_id < len(downs) else None
            up_e = ups[e_id] if e_id < len(ups) else None
            gate_e = gates[e_id] if has_gates else None

            g_interm = None
            if down_e is not None:
                d_out = int(down_e.out_features)
                cached_down = shared_down_cache.get(d_out)
                if cached_down is None:
                    clean_down = _sanitize_hout_diag(g_exp_out, d_out)
                    master_path = _record_linear(
                        down_e, g_exp_out, x_energy=x_e, clean_override=clean_down
                    )
                    shared_down_cache[d_out] = (clean_down, master_path)
                else:
                    clean_down, master_path = cached_down
                    _record_linear(
                        down_e,
                        g_exp_out,
                        x_energy=x_e,
                        shared_src_path=master_path,
                        clean_override=clean_down,
                    )
                w_de = _get_exl3_linear_weight(down_e)
                if w_de is not None:
                    g_interm = _pullback_linear_diag(w_de.to(dev), g_exp_out)
                    del w_de
            if g_interm is None and up_e is not None:
                g_interm = torch.full(
                    (int(up_e.out_features),),
                    float(g_exp_out.mean().item()),
                    dtype=torch.float32,
                    device=dev,
                )

            if up_e is not None and g_interm is not None:
                m_u = active_mult_up[e_id].to(dev) if e_id in active_mult_up else med_mult_up
                if m_u is not None:
                    mf = _match_vector_len(m_u, int(up_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev) * mf.clamp(
                        min=max(med * 0.05, 1e-6)
                    )
                else:
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev)
                _record_linear(up_e, g_up_e, x_energy=x_e)
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is not None and int(w_ue.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ue.to(dev), g_up_e)
                    del w_ue

            if gate_e is not None and g_interm is not None:
                m_g = active_mult_gate[e_id].to(dev) if e_id in active_mult_gate else med_mult_gate
                if m_g is not None:
                    mf = _match_vector_len(m_g, int(gate_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(
                        dev
                    ) * mf.clamp(min=max(med * 0.05, 1e-6))
                else:
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(dev)
                _record_linear(gate_e, g_gate_e, x_energy=x_e)
                w_ge = _get_exl3_linear_weight(gate_e)
                if w_ge is not None and int(w_ge.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ge.to(dev), g_gate_e)
                    del w_ge

        g_exp_in_mean = g_exp_in_acc / float(max(num_exp, 1))
        if latent_in is not None and _is_exl3_linear_like(latent_in):
            w_ln = _norm_weight_vec(lat_norm, dev)
            g_lat_in = (
                g_exp_in_mean * (w_ln * w_ln)
                if (w_ln is not None and w_ln.numel() == g_exp_in_mean.numel())
                else g_exp_in_mean
            )
            _record_linear(latent_in, g_lat_in, x_energy=x_e)
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_li.to(dev), g_lat_in)
                del w_li
        elif exp_in_dim == int(g_in_total.numel()):
            g_in_total += g_exp_in_mean

        return g_in_total

    def _process_attn_or_mixer(attn: Any, g_out_res: Any, x_attn_2d: Any | None) -> Any:
        g_in_total = torch.zeros_like(g_out_res)
        x_e = (
            float(x_attn_2d.square().mean().item())
            if x_attn_2d is not None and x_attn_2d.numel() > 0
            else 1.0
        )

        o_proj = getattr(attn, "o_proj", None)
        g_inner = None
        if o_proj is not None and _is_exl3_linear_like(o_proj):
            _record_linear(o_proj, g_out_res, x_energy=x_e)
            w_o = _get_exl3_linear_weight(o_proj)
            if w_o is not None:
                g_inner = _pullback_linear_diag(w_o.to(dev), g_out_res)
                del w_o

        # Mamba2-style in_proj + o_proj mixer
        in_proj = getattr(attn, "in_proj", None)
        if in_proj is not None and _is_exl3_linear_like(in_proj) and g_inner is not None:
            out_f = int(in_proj.out_features)
            d_in_m = int(g_inner.numel())
            if out_f >= 2 * d_in_m:
                mean_g = float(g_inner.mean().item())
                tail = torch.full((out_f - 2 * d_in_m,), mean_g, dtype=torch.float32, device=dev)
                g_inproj = torch.cat((g_inner, g_inner, tail), dim=0)
            else:
                g_inproj = _match_vector_len(g_inner, out_f).to(dev)
            _record_linear(in_proj, g_inproj, x_energy=x_e)
            w_ip = _get_exl3_linear_weight(in_proj)
            if w_ip is not None and int(w_ip.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_ip.to(dev), g_inproj)
                del w_ip
            return g_in_total

        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        v_proj = getattr(attn, "v_proj", None)
        z_proj = getattr(attn, "z_proj", None)
        g_proj = getattr(attn, "g_proj", None)
        qkv_proj = getattr(attn, "qkv_proj", None)
        qkvz_proj = getattr(attn, "qkvz_proj", None)

        if g_inner is None:
            g_inner = g_out_res

        # Output gate (z_proj in GatedDeltaNet or g_proj in Attention/GDN).
        for gate_lin in (z_proj, g_proj):
            if gate_lin is not None and _is_exl3_linear_like(gate_lin):
                g_z_lin = _match_vector_len(g_inner, int(gate_lin.out_features)).to(dev)
                _record_linear(gate_lin, g_z_lin, x_energy=x_e)
                w_z = _get_exl3_linear_weight(gate_lin)
                if w_z is not None and int(w_z.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_z.to(dev), g_z_lin)
                    del w_z

        # Determine head geometry for V / Q / K projection pullbacks.
        num_q_heads = int(getattr(attn, "num_q_heads", getattr(attn, "num_v_heads", 0)) or 0)
        num_kv_heads = int(
            getattr(attn, "num_kv_heads", getattr(attn, "num_k_heads", num_q_heads)) or 0
        )
        head_dim = int(getattr(attn, "head_dim", getattr(attn, "v_head_dim", 0)) or 0)
        k_head_dim = int(getattr(attn, "k_head_dim", head_dim) or head_dim)
        if num_q_heads <= 0 or head_dim <= 0 or num_q_heads * head_dim != int(g_inner.numel()):
            num_q_heads = 1
            head_dim = int(g_inner.numel())
            num_kv_heads = 1
            k_head_dim = head_dim

        # V projection: exact GQA-grouped sum (or tiled for GDP num_householder > 1).
        g_v_vec = None
        if v_proj is not None and _is_exl3_linear_like(v_proj):
            v_out = int(v_proj.out_features)
            if v_out == int(g_inner.numel()):
                g_v_vec = g_inner
            elif (
                num_kv_heads > 0
                and num_q_heads % num_kv_heads == 0
                and num_kv_heads * head_dim == v_out
            ):
                gqa = num_q_heads // num_kv_heads
                g_v_vec = g_inner.view(num_kv_heads, gqa, head_dim).sum(dim=1).reshape(v_out)
            elif v_out % int(g_inner.numel()) == 0:
                mult = v_out // int(g_inner.numel())
                g_v_vec = (
                    g_inner.view(num_q_heads, 1, head_dim)
                    .expand(num_q_heads, mult, head_dim)
                    .reshape(v_out)
                )
            else:
                g_v_vec = _match_vector_len(g_inner, v_out).to(dev)
            _record_linear(v_proj, g_v_vec, x_energy=x_e)
            w_v = _get_exl3_linear_weight(v_proj)
            if w_v is not None and int(w_v.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_v.to(dev), g_v_vec)
                del w_v

        head_sens = g_inner.view(num_q_heads, head_dim).mean(dim=1)  # [num_q_heads]

        def _col_energy(lin: Any) -> Any | None:
            w = _get_exl3_linear_weight(lin)
            if w is None:
                return None
            if (
                x_attn_2d is not None
                and x_attn_2d.numel() > 0
                and int(w.shape[0]) == int(x_attn_2d.shape[-1])
            ):
                y = x_attn_2d @ w.to(dev).float()
                e = y.square().mean(dim=0)
                del y
            else:
                e = w.to(dev).float().square().mean(dim=0)
            del w
            med = float(torch.median(e[e > 0]).item()) if bool((e > 0).any().item()) else 1.0
            return e.clamp(min=max(med * 0.05, 1e-6))

        # Q and K projections: per-head Fisher sensitivity weighted by partner channel energy.
        q_e = _col_energy(q_proj) if (q_proj is not None and _is_exl3_linear_like(q_proj)) else None
        k_e = _col_energy(k_proj) if (k_proj is not None and _is_exl3_linear_like(k_proj)) else None

        if q_proj is not None and _is_exl3_linear_like(q_proj):
            q_out = int(q_proj.out_features)
            if q_out % num_q_heads == 0:
                q_hd = q_out // num_q_heads
                g_q = head_sens.unsqueeze(1).expand(num_q_heads, q_hd).reshape(q_out)
                if (
                    k_e is not None
                    and num_kv_heads > 0
                    and num_q_heads % num_kv_heads == 0
                    and int(k_e.numel()) == num_kv_heads * q_hd
                ):
                    gqa = num_q_heads // num_kv_heads
                    k_exp = (
                        k_e.view(num_kv_heads, 1, q_hd)
                        .expand(num_kv_heads, gqa, q_hd)
                        .reshape(q_out)
                    )
                    g_q = g_q * k_exp
            else:
                g_q = torch.full(
                    (q_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev
                )
            _record_linear(q_proj, g_q, x_energy=x_e)
            w_q = _get_exl3_linear_weight(q_proj)
            if w_q is not None and int(w_q.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_q.to(dev), g_q)
                del w_q

        if k_proj is not None and _is_exl3_linear_like(k_proj):
            k_out = int(k_proj.out_features)
            if num_kv_heads > 0 and num_q_heads % num_kv_heads == 0:
                kv_sens = head_sens.view(num_kv_heads, num_q_heads // num_kv_heads).sum(dim=1)
            else:
                kv_sens = head_sens
            if int(kv_sens.numel()) > 0 and k_out % int(kv_sens.numel()) == 0:
                k_hd = k_out // int(kv_sens.numel())
                g_k = kv_sens.unsqueeze(1).expand(int(kv_sens.numel()), k_hd).reshape(k_out)
                if (
                    q_e is not None
                    and num_kv_heads > 0
                    and num_q_heads % num_kv_heads == 0
                    and int(q_e.numel()) == num_q_heads * k_hd
                ):
                    q_grp = (
                        q_e.view(num_kv_heads, num_q_heads // num_kv_heads, k_hd)
                        .mean(dim=1)
                        .reshape(k_out)
                    )
                    g_k = g_k * q_grp
            else:
                g_k = torch.full(
                    (k_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev
                )
            _record_linear(k_proj, g_k, x_energy=x_e)
            w_k = _get_exl3_linear_weight(k_proj)
            if w_k is not None and int(w_k.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_k.to(dev), g_k)
                del w_k

        # Fused QKV / QKVZ (e.g. GatedDeltaNet)
        for fused in (qkv_proj, qkvz_proj):
            if fused is not None and _is_exl3_linear_like(fused):
                f_out = int(fused.out_features)
                k_dim = num_kv_heads * k_head_dim
                v_dim = int(g_inner.numel())
                parts_f: list[Any] = []
                if fused is qkv_proj and f_out == 2 * k_dim + v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                    ]
                elif fused is qkvz_proj and f_out == 2 * k_dim + 2 * v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                        g_inner,
                    ]
                g_f = (
                    torch.cat(parts_f, dim=0)
                    if parts_f
                    else _match_vector_len(g_inner, f_out).to(dev)
                )
                _record_linear(fused, g_f, x_energy=x_e)
                w_f = _get_exl3_linear_weight(fused)
                if w_f is not None and int(w_f.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_f.to(dev), g_f)
                    del w_f

        return g_in_total

    # Pass 2: backward layer-streamed sensitivity pullback.
    g_resid = g_h_norm.detach().cpu()

    with torch.no_grad():
        for step_idx in range(logit_idx - 1, -1, -1):
            mod, _inst = _unpack_step(steps[step_idx])
            in_states = inputs_by_step.pop(step_idx, None)
            if hasattr(mod, "vocab_size"):
                continue

            sub_linears = _walk_linears(mod)
            has_norm_weight = hasattr(mod, "rms_norm_eps") or hasattr(mod, "eps")
            if not sub_linears and not has_norm_weight:
                continue

            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                g_dev = g_resid.to(dev)
                x_step_2d = _collapse_state_2d(in_states)
                if x_step_2d is not None:
                    x_step_2d = x_step_2d.to(dev)

                # Standalone final norm (RMSNorm / LayerNorm)
                if not sub_linears and has_norm_weight:
                    _, j_norm_sq = _apply_norm_2d(mod, x_step_2d)
                    if j_norm_sq is not None and j_norm_sq.numel() == g_dev.numel():
                        g_dev = g_dev * j_norm_sq
                    elif _norm_weight_vec(mod, dev) is not None:
                        wf = _norm_weight_vec(mod, dev)
                        if wf is not None and wf.numel() == g_dev.numel():
                            g_dev = g_dev * (wf * wf)
                    g_resid = g_dev.detach().cpu()
                    continue

                g_branch = torch.zeros_like(g_dev)

                # MLP / MoE sublayer
                mlp = getattr(mod, "mlp", None)
                if mlp is not None:
                    g_mlp_out = g_dev
                    mlp_post = getattr(mod, "mlp_post_norm", None)
                    w_mp = _norm_weight_vec(mlp_post, dev)
                    if w_mp is not None and w_mp.numel() == g_mlp_out.numel():
                        g_mlp_out = g_mlp_out * (w_mp * w_mp)

                    x_mlp_2d, j_mlp_norm = _apply_norm_2d(getattr(mod, "mlp_norm", None), x_step_2d)
                    x_alt_2d = None
                    if getattr(mod, "alt_mlp_norm", None) is not None and x_step_2d is not None:
                        x_alt_2d, _ = _apply_norm_2d(mod.alt_mlp_norm, x_step_2d)

                    is_moe = (
                        int(getattr(mlp, "num_experts", 0) or 0) > 1
                        or getattr(mlp, "latent_in", None) is not None
                        or getattr(mlp, "shared_experts", None) is not None
                    )
                    if is_moe:
                        g_in_mlp = _process_moe_mlp(mlp, g_mlp_out, x_mlp_2d, x_alt_2d)
                    else:
                        g_in_mlp = _process_dense_mlp(mlp, g_mlp_out, x_mlp_2d)
                    if j_mlp_norm is not None and j_mlp_norm.numel() == g_in_mlp.numel():
                        g_in_mlp = g_in_mlp * j_mlp_norm
                    g_branch += g_in_mlp

                # Attention / Mixer sublayer
                attn = getattr(mod, "attn", None)
                if attn is not None:
                    g_attn_out = g_dev
                    attn_post = getattr(mod, "attn_post_norm", None)
                    w_ap = _norm_weight_vec(attn_post, dev)
                    if w_ap is not None and w_ap.numel() == g_attn_out.numel():
                        g_attn_out = g_attn_out * (w_ap * w_ap)

                    x_attn_2d, j_attn_norm = _apply_norm_2d(
                        getattr(mod, "attn_norm", None), x_step_2d
                    )
                    g_in_attn = _process_attn_or_mixer(attn, g_attn_out, x_attn_2d)
                    if j_attn_norm is not None and j_attn_norm.numel() == g_in_attn.numel():
                        g_in_attn = g_in_attn * j_attn_norm
                    g_branch += g_in_attn

                # Generic sweep for any remaining quantizable Linear (e.g. DSAIndexer, MLA, custom heads)
                x_e_step = (
                    float(x_step_2d.square().mean().item())
                    if x_step_2d is not None and x_step_2d.numel() > 0
                    else 1.0
                )
                for lin in sub_linears:
                    lkey = str(getattr(lin, "key", ""))
                    if not lkey or lkey in recorded_keys or _is_excluded(lkey):
                        continue
                    if getattr(lin, "qmap", None) is None:
                        continue
                    out_f = int(lin.out_features)
                    if out_f == int(g_dev.numel()):
                        g_lin = g_dev
                    else:
                        w_l = _get_exl3_linear_weight(lin)
                        if w_l is not None:
                            col_e = w_l.to(dev).float().square().mean(dim=0)
                            mean_ce = max(float(col_e.mean().item()), 1e-12)
                            g_lin = (col_e / mean_ce) * float(g_dev.mean().item())
                            del w_l
                        else:
                            g_lin = torch.full(
                                (out_f,),
                                float(g_dev.mean().item()),
                                dtype=torch.float32,
                                device=dev,
                            )
                    _record_linear(lin, g_lin, x_energy=x_e_step)

                # Propagate residual Fisher diagonal backward with bounded branch gain, preserving RMS.
                rms_before = float(g_dev.square().mean().clamp(min=1e-30).sqrt().item())
                mean_r = max(float(g_dev.mean().item()), 1e-30)
                mean_b = float(g_branch.mean().item())
                if math.isfinite(mean_b) and mean_b > 0.0:
                    scale_b = min(1.0, 0.25 * mean_r / mean_b)
                    g_dev = g_dev + scale_b * g_branch
                    rms_after = float(g_dev.square().mean().clamp(min=1e-30).sqrt().item())
                    if math.isfinite(rms_after) and rms_after > 0.0:
                        g_dev = g_dev * (rms_before / rms_after)
                g_mean_new = float(g_dev.mean().item())
                if g_mean_new > 1e6:
                    g_dev = g_dev * (1e6 / g_mean_new)
                elif 0.0 < g_mean_new < 1e-6:
                    g_dev = g_dev * (1e-6 / g_mean_new)
                g_resid = g_dev.detach().cpu()
            finally:
                mod.unload()
                _close_stc()

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    valid_bits = tuple(sorted(set(float(b) for b in allowed_bits if float(b) in VALID_EXL3_BITS)))
    if not valid_bits:
        valid_bits = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)

    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    groups: list[TensorGroupSens] = []
    for name, (in_f, out_f) in linear_shapes.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=in_f * out_f,
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups
