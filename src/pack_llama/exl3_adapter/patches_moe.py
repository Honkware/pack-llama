"""VRAM-adaptive MoE batching and EB_Shared affinity hooks for stock exllamav3."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import lru_cache
from typing import Any

import torch

from ..ldlq.hessian import moe_eb_shared_hessian
from ..ldlq.state_pool import _cuda_free_bytes
from .contract_check import env_disabled, require_symbols

DISABLE_MOE_BATCH_ENV = "PACK_LLAMA_DISABLE_MOE_BATCH"


def _cuda_mp_count(device: Any) -> int:
    try:
        if not torch.cuda.is_available():
            return 0
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0
        props = torch.cuda.get_device_properties(dev)
        return int(getattr(props, "multi_processor_count", 0))
    except Exception:  # ignore: CPU-only or driver query fallback
        return 0


def adaptive_frac_wave(device: Any, ka: int, *, min_wave: int = 128) -> int:
    """Compute resident wave size for quantize_tiles_frac scratch buffers.

    Each tile in temp_edges uses 256 * 2048 * 2 bytes (1 MiB). Caps the wave
    at free_vram // 16 so smaller GPUs stay safe while H200/A100 saturate SMs.
    """
    mp_count = _cuda_mp_count(device)
    if mp_count <= 0:
        return int(min_wave)
    blocks_per_sm = 2 if int(ka) >= 3 else 1
    target = max(int(min_wave), blocks_per_sm * mp_count)
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(min_wave)
    vram_cap = max(int(min_wave), free // (16 * (1 << 20)))
    return int(min(target, vram_cap))


def adaptive_max_stack(
    device: Any,
    k: int = 2048,
    n: int = 1024,
    *,
    base: int = 16,
    cap: int = 64,
) -> int:
    """Select max_stack in [base, cap] keeping stacked LDLQ buffers within VRAM budget."""
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(base)
    bytes_per_matrix = max(1, int(k) * int(n) * 4 * 5)
    budget = min(2 * (1 << 30), free // 6)
    fit = budget // bytes_per_matrix
    if fit >= cap:
        return int(cap)
    stepped = (fit // 16) * 16
    return int(max(base, min(cap, stepped)))


def adaptive_batch_chunk_elems(
    device: Any,
    *,
    base: int = 32 << 20,
    cap: int = 256 << 20,
) -> int:
    """Return fp32 element budget for batched Cholesky and scale-refit chunks."""
    free = _cuda_free_bytes(device)
    if free <= 0:
        return int(base)
    return int(max(base, min(cap, free // 24)))


def _default_cuda_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


@contextmanager
def install_moe_batch_hooks(
    exl3_quant_mod: Any | None = None,
    convert_mod: Any | None = None,
    *,
    max_stack_cap: int = 64,
    max_cat_cols_cap: int = 65536,
    strict: bool = False,
) -> Iterator[dict[str, Any]]:
    """Reversibly install VRAM-adaptive MoE batching hooks into exllamav3."""
    saved: list[tuple[Any, str, Any]] = []
    stats: dict[str, Any] = {
        "frac_wave_hooked": False,
        "group_hooked": False,
        "frac_waves": {},
        "max_stacks": [],
    }
    if env_disabled(DISABLE_MOE_BATCH_ENV):
        yield stats
        return

    if strict:
        require_symbols(
            exl3_quant_mod,
            "exl3_quant_mod",
            ("get_temp_buffers_frac",),
            disable_env=DISABLE_MOE_BATCH_ENV,
        )
        require_symbols(
            convert_mod,
            "convert_mod",
            ("group_quant_linears",),
            disable_env=DISABLE_MOE_BATCH_ENV,
        )

    if exl3_quant_mod is not None and hasattr(exl3_quant_mod, "get_temp_buffers_frac"):
        orig_get_frac = exl3_quant_mod.get_temp_buffers_frac

        @lru_cache
        def _pl_get_temp_buffers_frac(device: Any, ka: int) -> tuple[torch.Tensor, torch.Tensor]:
            wave = adaptive_frac_wave(device, ka)
            stats["frac_waves"][int(ka)] = int(wave)
            edges = 65536 >> int(ka)
            temp_costs = torch.zeros((wave, 2, edges), dtype=torch.half, device=device)
            temp_edges = torch.empty((wave, 256, 2048), dtype=torch.short, device=device)
            return temp_costs, temp_edges

        saved.append((exl3_quant_mod, "get_temp_buffers_frac", orig_get_frac))
        exl3_quant_mod.get_temp_buffers_frac = _pl_get_temp_buffers_frac
        stats["frac_wave_hooked"] = True

    if convert_mod is not None and hasattr(convert_mod, "group_quant_linears"):
        orig_group = convert_mod.group_quant_linears

        def _pl_group_quant_linears(
            linears: Any,
            strategy: Any,
            capture_H: Any,
            max_cat_cols: int = 32768,
            max_stack: int = 16,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            dev = _default_cuda_device()
            if max_stack == 16 and linears:
                k_max = max(int(getattr(lin, "in_features", 2048)) for lin in linears)
                n_max = max(int(getattr(lin, "out_features", 1024)) for lin in linears)
                max_stack = adaptive_max_stack(dev, k_max, n_max, base=16, cap=max_stack_cap)
                stats["max_stacks"].append(int(max_stack))
            if max_cat_cols == 32768 and _cuda_free_bytes(dev) >= 32 * (1 << 30):
                max_cat_cols = int(max_cat_cols_cap)
            return orig_group(
                linears, strategy, capture_H, max_cat_cols, max_stack, *args, **kwargs
            )

        saved.append((convert_mod, "group_quant_linears", orig_group))
        convert_mod.group_quant_linears = _pl_group_quant_linears
        stats["group_hooked"] = True

    try:
        yield stats
    finally:
        if stats["frac_wave_hooked"]:
            with suppress(Exception):
                _pl_get_temp_buffers_frac.cache_clear()
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)
        if stats["frac_wave_hooked"] and exl3_quant_mod is not None:
            clear_fn = getattr(exl3_quant_mod, "clear_temp_buffers", None)
            if callable(clear_fn):
                with suppress(Exception):
                    clear_fn()


def build_ungated_moe_affinity_hook(
    exl3_quant_mod: Any,
    exl3_moe_aff_mod: Any,
    stats: dict[str, int],
    *,
    eb_shared_fast_fn: Any | None = None,
) -> Any:
    """Return a quantize_gate_up replacement applying EB_Shared shrinkage to routed experts."""

    def _pl_quantize_gate_up(
        module: Any,
        linears: list[Any],
        capture_H: dict[str, Any],
        store: dict[str, Any],
        quantize_fn: Any,
        device: Any,
    ) -> list[Any]:
        done: set[int] = set()
        exp_batch = int(getattr(exl3_moe_aff_mod, "EXPERT_BATCH", 16))
        no_swap = bool(getattr(exl3_quant_mod, "NO_SWAP", True))

        for m in module:
            m_key = getattr(m, "key", None)
            if m_key is None or m_key not in store.get("layers", {}):
                continue
            if not hasattr(m, "ups"):
                continue
            st = store["layers"].pop(m_key)
            if not st.get("x"):
                continue
            pending = {id(lin) for lin in linears}
            is_gated = bool(getattr(m, "gated", False)) and hasattr(m, "gates")
            if is_gated:
                experts = [
                    (e, [g, u])
                    for e, (g, u) in enumerate(zip(m.gates, m.ups, strict=True))
                    if id(g) in pending and id(u) in pending
                ]
            else:
                experts = [(e, [u]) for e, u in enumerate(m.ups) if id(u) in pending]
            if not experts:
                continue

            shared_qmap = experts[0][1][0].qmap
            shared = capture_H[shared_qmap]
            h_shared = shared["H"].to(device, torch.float32)
            if shared.get("packed") and hasattr(exl3_moe_aff_mod, "unpack"):
                h_shared = exl3_moe_aff_mod.unpack(h_shared, shared["n"])
            if not shared.get("finalized"):
                h_shared = h_shared / max(float(shared["count"]), 1.0)
            k_dim = int(h_shared.shape[0])
            eff_batch = exp_batch
            keep_h_on_dev = no_swap
            free_vram = _cuda_free_bytes(device)
            if free_vram > 0:
                h_bytes_each = max(1, k_dim * k_dim * 4)
                budget = min(512 << 20, max(64 << 20, free_vram // 8))
                fit = budget // h_bytes_each
                if fit >= exp_batch:
                    eff_batch = max(exp_batch, int(min(64, (fit // 16) * 16)))
                    keep_h_on_dev = True

            x_cat = torch.cat(st["x"]).to(device)
            s_cat = torch.cat(st["sel"]).to(device)
            w_cat = torch.cat(st["w"]).to(device)
            n_tok = int(x_cat.shape[0])
            s_2d = s_cat.view(n_tok, -1).to(torch.long)
            w_2d = w_cat.view(n_tok, -1).to(torch.float32)
            k_top = int(s_2d.shape[1]) if n_tok > 0 else 0
            max_eid = max((e_id for e_id, _ in experts), default=-1)
            has_dup_slots = False
            if n_tok > 0 and k_top > 1:
                s_row_sorted = s_2d.sort(dim=1).values
                has_dup_slots = bool((s_row_sorted[:, 1:] == s_row_sorted[:, :-1]).any().item())
            flat_s = s_2d.reshape(-1)
            flat_w = w_2d.reshape(-1)
            tok_ids = (
                torch.arange(n_tok, device=device, dtype=torch.long).repeat_interleave(k_top)
                if k_top > 0
                else torch.empty((0,), device=device, dtype=torch.long)
            )
            valid_mask = (flat_s >= 0) & (flat_s <= max_eid)
            if flat_s.numel() > 0 and not bool(valid_mask.all().item()):
                flat_s = flat_s[valid_mask]
                flat_w = flat_w[valid_mask]
                tok_ids = tok_ids[valid_mask]
            if flat_s.numel() > 0:
                order = torch.argsort(flat_s, stable=True)
                s_sorted = flat_s.index_select(0, order)
                w_sorted = flat_w.index_select(0, order)
                t_sorted = tok_ids.index_select(0, order)
                counts = torch.bincount(s_sorted, minlength=max_eid + 1).cpu().tolist()
            else:
                w_sorted = flat_w
                t_sorted = tok_ids
                counts = [0] * (max_eid + 1)
            offsets = [0] * (max_eid + 2)
            for ei in range(max_eid + 1):
                offsets[ei + 1] = offsets[ei] + counts[ei]

            for b0 in range(0, len(experts), eff_batch):
                batch = experts[b0 : b0 + eff_batch]
                local: dict[str, Any] = {}
                sub: list[Any] = []
                saved_q: list[tuple[Any, Any]] = []
                for e_id, proj_list in batch:
                    a_off, b_off = offsets[e_id], offsets[e_id + 1]
                    if a_off == b_off:
                        x_e = x_cat[:0]
                        w_e = w_sorted[:0]
                    else:
                        t_e = t_sorted[a_off:b_off]
                        w_e = w_sorted[a_off:b_off]
                        if has_dup_slots and t_e.numel() > 1:
                            uniq_t, inv_t = torch.unique_consecutive(t_e, return_inverse=True)
                            if uniq_t.numel() != t_e.numel():
                                w_acc = torch.zeros(
                                    uniq_t.numel(), dtype=w_e.dtype, device=device
                                )
                                w_acc.index_add_(0, inv_t, w_e)
                                t_e, w_e = uniq_t, w_acc
                        x_e = x_cat.index_select(0, t_e)
                    if eb_shared_fast_fn is not None:
                        h_eb = eb_shared_fast_fn(x_e, w_e, h_shared)
                    else:
                        res_eb = moe_eb_shared_hessian(x_e, w_e, h_shared)
                        h_eb = res_eb[0] if isinstance(res_eb, tuple) else res_eb
                    stats["eb_shared_hessian_calls"] += 1
                    h_eb32 = h_eb.to(device=device, dtype=torch.float32)
                    qmap = f"{shared_qmap}.aff{e_id}"
                    local[qmap] = {
                        "H": h_eb32 if keep_h_on_dev else h_eb32.cpu(),
                        "H_swap_device": device,
                        "first_key": proj_list[0].key,
                        "count": 1,
                        "finalized": False,
                        "num_total": 0,
                        "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
                        "device": device,
                    }
                    for proj in proj_list:
                        saved_q.append((proj, proj.qmap))
                        proj.qmap = qmap
                        sub.append(proj)
                    stats["ungated_moe_affinity_experts"] += 1
                try:
                    quantize_fn(sub, local)
                finally:
                    for proj, old_q in saved_q:
                        proj.qmap = old_q
                done.update(id(lin) for lin in sub)
        return [lin for lin in linears if id(lin) not in done]

    return _pl_quantize_gate_up


__all__ = [
    "DISABLE_MOE_BATCH_ENV",
    "adaptive_batch_chunk_elems",
    "adaptive_frac_wave",
    "adaptive_max_stack",
    "build_ungated_moe_affinity_hook",
    "install_moe_batch_hooks",
]
