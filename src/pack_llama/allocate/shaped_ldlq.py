"""Probe-free LDLQ-shaped noise sensitivity estimation."""

from __future__ import annotations

import gc
import json
import math
import threading
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from .milp import (
    _move_tensor_tree,
)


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
    rfn_hi: float = 0.29,
    rfn_lo: float | None = None,
    had_k: int = 128,
    max_wave_gb: float = 6.0,
    hessians_dir: Path | str | None = None,
    robust_kl: bool = True,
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
                    y_src = y_b.detach() if keep_on_dev else y_b.detach().cpu()
                    out_b: list[Any] = []
                    pos = 0
                    for rb in row_bsz:
                        sl = y_src[pos : pos + rb]
                        out_b.append(sl if sl.is_contiguous() else sl.contiguous())
                        pos += rb
                    del y_b, y_src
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
    ) -> tuple[Any | None, float, float, float, Any]:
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
        if hessians_dir is not None:
            h_file = Path(str(hessians_dir)) / f"{getattr(lin, 'key', '')}.safetensors"
            if h_file.is_file():
                from safetensors import safe_open

                from ..ldlq.hessian import cap_hout_diag

                with safe_open(str(h_file), framework="pt", device="cpu") as f_h:
                    if "hout_diag" in set(f_h.keys()):
                        hd_t = f_h.get_tensor("hout_diag").to(device=w.device, dtype=torch.float32)
                        if hd_t.numel() == n:
                            hd_cap = cap_hout_diag(hd_t, max_ratio=16.0)
                            hd_norm = hd_cap / hd_cap.mean().clamp_min(1e-20)
                            yaqa_sv = (
                                (col_scale.square() / (hd_norm + 0.02)).clamp_min(1e-12).pow(0.25)
                            )
                            yaqa_sv /= yaqa_sv.square().mean().sqrt().clamp_min(1e-20)
                            col_scale = yaqa_sv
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
            return x, dw_sq, w_sq, ldlq_amp, col_scale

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
        return None, dw_sq, w_sq, ldlq_amp, col_scale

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
        col_scale: Any | None = None,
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
            if col_scale is None:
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

    def _row_trimmed_mean(tok_kls: list[torch.Tensor]) -> float:
        flat = torch.cat(tok_kls)
        n_tok = int(flat.numel())
        if n_tok == 0:
            return 0.0
        if robust_kl and n_tok >= 64:
            drop = max(1, n_tok // 100)
            flat = torch.sort(flat).values[: n_tok - drop]
        return float(flat.mean().item())

    def _aggregate_row_kls(row_kls: list[float]) -> float:
        n = len(row_kls)
        if n == 0:
            return 0.0
        if robust_kl and n >= 5:
            k = max(1, n // 5)
            vals = sorted(row_kls)[k : n - k]
            return sum(vals) / len(vals)
        return sum(row_kls) / n

    def _branch_kl_from_hidden(
        h_list: list[Any],
        w_q_in_out: torch.Tensor,
        w_ref_in_out: torch.Tensor,
        *,
        pre_scale: float = 1.0,
        softcap: float = 0.0,
        dev: torch.device = primary_dev,
    ) -> float:
        row_kls: list[float] = []
        chunk_tok = 256
        w_q_dev = w_q_in_out if w_q_in_out.device == dev else w_q_in_out.to(dev)
        w_r_dev = w_ref_in_out if w_ref_in_out.device == dev else w_ref_in_out.to(dev)
        d_in = int(w_q_dev.shape[0])
        for r in range(len(eval_seqs)):
            hq, ht = h_list[r], teacher_h[r]
            if not torch.is_tensor(hq) or not torch.is_tensor(ht):
                continue
            hq_f = hq.detach().reshape(-1, hq.shape[-1])
            ht_f = ht.detach().reshape(-1, ht.shape[-1])
            n_tok = min(int(hq_f.shape[0]), int(ht_f.shape[0]))
            tok_chunks: list[torch.Tensor] = []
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
                    zq, zr = zq * pre_scale, zr * pre_scale
                if softcap != 0.0:
                    zq, zr = softcap * torch.tanh(zq / softcap), softcap * torch.tanh(zr / softcap)
                log_p, log_q = F.log_softmax(zr, dim=-1), F.log_softmax(zq, dim=-1)
                tok_chunks.append((log_p.exp() * (log_p - log_q)).sum(dim=-1).cpu())
                del xq, xr, zq, zr, log_p, log_q
            if tok_chunks:
                row_kls.append(_row_trimmed_mean(tok_chunks))
        return _aggregate_row_kls(row_kls)

    def _branch_kl_from_logits(logits_list: list[Any], dev: torch.device = primary_dev) -> float:
        row_kls: list[float] = []
        chunk_tok = 128
        for r in range(len(eval_seqs)):
            ls, lt = logits_list[r], teacher_logits[r]
            if not torch.is_tensor(ls) or not torch.is_tensor(lt):
                continue
            ls_f = ls.detach().reshape(-1, ls.shape[-1])
            lt_f = lt.detach().reshape(-1, lt.shape[-1])
            n_tok = min(int(ls_f.shape[0]), int(lt_f.shape[0]))
            tok_chunks: list[torch.Tensor] = []
            for t0 in range(0, n_tok, chunk_tok):
                t1 = min(t0 + chunk_tok, n_tok)
                zq = ls_f[t0:t1].to(device=dev, dtype=torch.float32)
                zr = lt_f[t0:t1].to(device=dev, dtype=torch.float32)
                log_p, log_q = F.log_softmax(zr, dim=-1), F.log_softmax(zq, dim=-1)
                tok_chunks.append((log_p.exp() * (log_p - log_q)).sum(dim=-1).cpu())
                del zq, zr, log_p, log_q
            if tok_chunks:
                row_kls.append(_row_trimmed_mean(tok_chunks))
        return _aggregate_row_kls(row_kls)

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
        def _score_logit_kl(
            states_bi: list[Any], params_bi: list[dict[str, Any]], mod: Any, inst: Any, si: int, dev: torch.device
        ) -> float:
            fw_spec = _head_fast_spec(mod) if use_fast_head_kl else None
            if fw_spec is not None:
                w_head, pre_sc, sc_val = fw_spec
                return _branch_kl_from_hidden(
                    states_bi, w_head, w_head, pre_scale=pre_sc, softcap=sc_val, dev=dev
                )
            logits_bi = _run_rows(
                mod, inst, states_bi, params_bi, eval_seqs, step_idx=si, keep_on_dev=False
            )
            kl_v = _branch_kl_from_logits(logits_bi, dev=dev)
            del logits_bi
            return kl_v

        def _eval_wave_kls(
            start_step: int, branch_states: list[list[Any]], dev: torch.device
        ) -> list[float]:
            cur = branch_states
            b_params: list[list[dict[str, Any]]] = [[{} for _ in eval_seqs] for _ in cur]
            handle = _get_worker_handle(dev)
            h_res: set[int] = handle["resident_steps"]
            m_steps = handle["steps"]
            kls: list[float] = [0.0 for _ in cur]
            state_reserve = int(2.5 * 1024**3)
            with torch.no_grad():
                for si in range(start_step, logit_idx + 1):
                    # Fully resident tail: run branch-by-branch on GPU to eliminate D2H/H2D bounce.
                    if si < logit_idx and all(j in h_res for j in range(si, logit_idx + 1)):
                        h_mod, h_inst = _unpack_step(m_steps[logit_idx])
                        for bi in range(len(cur)):
                            b_cur, cur[bi] = cur[bi], []
                            for sj in range(si, logit_idx):
                                mod, inst = _unpack_step(m_steps[sj])
                                keep_b = _gpu_has_headroom(dev, state_reserve)
                                b_cur = _run_rows(
                                    mod, inst, b_cur, b_params[bi], eval_seqs,
                                    step_idx=sj, keep_on_dev=keep_b,
                                )
                            kls[bi] = _score_logit_kl(b_cur, b_params[bi], h_mod, h_inst, logit_idx, dev)
                            del b_cur
                        break
                    mod, inst = _unpack_step(m_steps[si])
                    _ensure_loaded_on(handle, si, mod)
                    try:
                        if si == logit_idx:
                            for bi in range(len(cur)):
                                kls[bi] = _score_logit_kl(cur[bi], b_params[bi], mod, inst, si, dev)
                                cur[bi] = []
                        else:
                            keep_gpu = _gpu_has_headroom(dev)
                            for bi in range(len(cur)):
                                cur[bi] = _run_rows(
                                    mod, inst, cur[bi], b_params[bi], eval_seqs,
                                    step_idx=si, keep_on_dev=keep_gpu,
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
                    except (RuntimeError, ValueError, TypeError, ArithmeticError):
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
                                x_crn, dw_sq, w_sq_m, ldlq_amp, col_scale = (
                                    _build_shaped_noise_crn(lin, seed, L_mat, su_vec)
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
                                        "col_scale": col_scale,
                                        "probe_rfn": m_anchor,
                                        "ldlq_amp": float(ldlq_amp),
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
                                        "col_scale": None,
                                        "probe_rfn": m_anchor,
                                        "ldlq_amp": 1.0,
                                    }
                                )

                        group_probe_rfn = hi_val
                        group_ldlq_amp = (
                            sum(float(s["ldlq_amp"]) for s in member_specs) / len(member_specs)
                            if member_specs
                            else 1.0
                        )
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
                                    m_rfn = spec["probe_rfn"] * lvl_scale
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
                                            col_scale=spec["col_scale"],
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
                                        "rfn": float(group_probe_rfn * lvl_scale),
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
                                spec["col_scale"] = None
                            del member_specs

                        entry: dict[str, Any] = {
                            "idx": idx_counter,
                            "key": tkey,
                            "qbits_key": qbk,
                            "numel": numel,
                            "anchor_k": 3.0,
                            "anchor_rfn": 0.15,
                            "ldlq_amp": float(group_ldlq_amp),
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
