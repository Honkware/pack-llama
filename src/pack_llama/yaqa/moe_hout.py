"""Routed MoE H_out Hessian accumulation, HF MoE discovery, and atomic safetensors I/O."""

from __future__ import annotations

import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

from .syrk import pack_sym_gpu, syrk_upper_cublas_add_


def _import_yaqa_hessians() -> Any:
    try:
        from exllamav3.util import yaqa_hessians as yh

        return yh
    except ImportError:
        try:
            from util import yaqa_hessians as yh

            return yh
        except ImportError as exc:
            raise ImportError(
                "exllamav3 yaqa_hessians module not found; ensure exllamav3 is installed or on PYTHONPATH"
            ) from exc


def is_gdn_recurrent_in_key(name: str) -> bool:
    """Return True for GDN recurrent input projections that must not get 2-sided hout.

    Matches `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, and role `gdn_in`.
    Leaves `linear_attn.out_proj` (`gdn_out`) and all other projections unguarded.
    """
    low = name.strip().lower()
    if low == "gdn_in" or ".gdn_in" in low:
        return True
    if "linear_attn." in low or "gdn" in low:
        for tok in ("in_proj_qkv", "in_proj_z"):
            if (
                low.endswith(tok)
                or f".{tok}." in low
                or low.endswith(f"{tok}.weight")
                or low.endswith(f"{tok}.safetensors")
            ):
                return True
    return False


def _is_routed_moe_expert_key(name: str) -> bool:
    """Return True for routed MoE expert gate/up/down projections handled by collect_routed_moe_hout."""
    low = name.strip().lower()
    if ".experts." not in low:
        return False
    return any(
        tok in low
        for tok in (
            ".down_proj",
            ".gate_proj",
            ".up_proj",
            ".gate_up_proj",
            ".w1",
            ".w2",
            ".w3",
        )
    )


def _extract_layer_idx_and_prefix(name: str) -> tuple[str, int] | None:
    """Extract `(key_prefix, layer_idx)` from a module/key containing `.layers.{L}.`."""
    import re

    m = re.search(r"^(.*?)\.layers\.(\d+)\.", name)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def _atomic_save_safetensors(tensors: dict[str, torch.Tensor], dst: Path) -> None:
    """Atomically write safetensors dict to `dst`."""
    from safetensors.torch import save_file

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f"{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        save_file(tensors, str(tmp))
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _replace_relative_symlink(dst: Path, target_name: str) -> None:
    """Create or replace a relative symlink `dst -> target_name`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.linktmp"
    try:
        os.symlink(target_name, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        raise


def _init_moe_accum_state(
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    expert_gateup_full_hout: bool = False,
) -> dict[str, Any]:
    """Allocate CPU FP32 accumulation state for one MoE layer's routed expert H_out."""
    full_gu = bool(expert_gateup_full_hout and intermediate_size <= 512)
    state: dict[str, Any] = {
        "num_experts": int(num_experts),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "full_gateup": full_gu,
        "down_packed": torch.zeros(
            (hidden_size * (hidden_size + 1) // 2,), dtype=torch.float32, device="cpu"
        ),
        "down_diag": torch.zeros((hidden_size,), dtype=torch.float32, device="cpu"),
        "down_tokens": 0,
        "gate_diag": torch.zeros(
            (num_experts, intermediate_size), dtype=torch.float32, device="cpu"
        ),
        "up_diag": torch.zeros((num_experts, intermediate_size), dtype=torch.float32, device="cpu"),
        "counts": torch.zeros((num_experts,), dtype=torch.long, device="cpu"),
        "gate_hout": None,
        "up_hout": None,
    }
    if full_gu:
        state["gate_hout"] = torch.zeros(
            (num_experts, intermediate_size, intermediate_size),
            dtype=torch.float32,
            device="cpu",
        )
        state["up_hout"] = torch.zeros(
            (num_experts, intermediate_size, intermediate_size),
            dtype=torch.float32,
            device="cpu",
        )
    return state


def _get_expert_matrix(
    weights: list[torch.Tensor] | torch.Tensor, expert_idx: int, *, layout: str
) -> torch.Tensor:
    """Extract expert `expert_idx` weight matrix oriented as `[hidden_size, intermediate_size]` for down or `[intermediate_size, hidden_size]` for gate/up."""
    w = weights[expert_idx]
    if w.ndim != 2:
        raise ValueError(
            f"Expected 2D expert weight matrix for expert {expert_idx}, got {tuple(w.shape)}"
        )
    return w.T if layout == "in_out" else w


def _finalize_moe_accum_state(
    out_dir: str | Path,
    layer_idx: int,
    key_prefix: str,
    state: dict[str, Any],
    *,
    shrink_tau: float = 32.0,
    save_workers: int = 4,
    feed_cold_experts: bool = True,
    cold_tau: int = 256,
    router_weight: torch.Tensor | None = None,
    rms_gamma: torch.Tensor | None = None,
    gate_weights: list[torch.Tensor] | torch.Tensor | None = None,
    up_weights: list[torch.Tensor] | torch.Tensor | None = None,
    weight_layout: str = "out_in",
) -> dict[str, Any]:
    """Finalize one MoE layer's accumulated H_out, write shared down file + symlinks + expert gate/up files."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    num_experts = int(state["num_experts"])
    m_dim = int(state["intermediate_size"])
    full_gu = bool(state["full_gateup"])

    feed_counts = [0] * num_experts
    if feed_cold_experts and router_weight is not None and cold_tau > 0:
        from ..ldlq.hessian import generate_feed_boundary_vectors

        base_counts = state["counts"]
        for e in range(num_experts):
            cur_c = int(base_counts[e].item())
            if cur_c >= int(cold_tau):
                continue
            n_need = int(cold_tau) - cur_c
            v_e = generate_feed_boundary_vectors(
                router_weight,
                rms_gamma,
                e,
                n_needed=n_need,
            )
            if v_e.numel() == 0:
                continue
            n_add = int(v_e.shape[0])
            feed_counts[e] = n_add
            ve32 = v_e.detach().to(device="cpu", dtype=torch.float32)
            if gate_weights is not None:
                wg = (
                    _get_expert_matrix(gate_weights, e, layout=weight_layout)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                pg = ve32 @ wg.T
                state["gate_diag"][e].add_(pg.square().sum(dim=0))
                if full_gu and state["gate_hout"] is not None:
                    state["gate_hout"][e].add_(pg.T @ pg)
            if up_weights is not None:
                wu = (
                    _get_expert_matrix(up_weights, e, layout=weight_layout)
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                )
                pu = ve32 @ wu.T
                state["up_diag"][e].add_(pu.square().sum(dim=0))
                if full_gu and state["up_hout"] is not None:
                    state["up_hout"][e].add_(pu.T @ pu)
            state["counts"][e] += n_add

    down_toks = max(1, int(state["down_tokens"]))
    shared_name = f"_shared_layer_{int(layer_idx)}_experts_down.safetensors"
    shared_path = out_path / shared_name
    down_packed = (state["down_packed"] / float(down_toks)).contiguous()
    down_diag = (state["down_diag"] / float(down_toks)).contiguous()
    _atomic_save_safetensors({"hout": down_packed, "hout_diag": down_diag}, shared_path)

    prefix = key_prefix.rstrip(".")
    symlinks: list[Path] = []
    for e in range(num_experts):
        link_path = (
            out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.down_proj.safetensors"
        )
        _replace_relative_symlink(link_path, shared_name)
        symlinks.append(link_path)

    counts = state["counts"].to(torch.float32)
    tot_cnt = float(counts.sum().item())
    gate_sum = state["gate_diag"]
    up_sum = state["up_diag"]
    if tot_cnt > 0.0:
        layer_mean_gate = gate_sum.sum(dim=0) / tot_cnt
        layer_mean_up = up_sum.sum(dim=0) / tot_cnt
    else:
        layer_mean_gate = torch.ones((m_dim,), dtype=torch.float32)
        layer_mean_up = torch.ones((m_dim,), dtype=torch.float32)

    g_floor = max(1e-12, float(layer_mean_gate.mean().item()) * 1e-6)
    u_floor = max(1e-12, float(layer_mean_up.mean().item()) * 1e-6)
    layer_mean_gate = layer_mean_gate.clamp(min=g_floor)
    layer_mean_up = layer_mean_up.clamp(min=u_floor)
    tau = max(0.0, float(shrink_tau))

    def _save_expert_gu(e: int) -> tuple[str, str]:
        cnt_e = float(counts[e].item())
        lam = cnt_e / (cnt_e + tau) if (cnt_e + tau) > 0.0 else 0.0
        denom = max(1.0, cnt_e)

        raw_g = (gate_sum[e] / denom) if cnt_e > 0.0 else torch.zeros_like(layer_mean_gate)
        raw_u = (up_sum[e] / denom) if cnt_e > 0.0 else torch.zeros_like(layer_mean_up)
        d_gate = (lam * raw_g + (1.0 - lam) * layer_mean_gate).clamp(min=g_floor).contiguous()
        d_up = (lam * raw_u + (1.0 - lam) * layer_mean_up).clamp(min=u_floor).contiguous()

        g_tensors: dict[str, torch.Tensor] = {"hout_diag": d_gate}
        u_tensors: dict[str, torch.Tensor] = {"hout_diag": d_up}
        if full_gu and state["gate_hout"] is not None and state["up_hout"] is not None:
            hg_raw = (
                state["gate_hout"][e] / denom
                if cnt_e > 0.0
                else torch.zeros((m_dim, m_dim), dtype=torch.float32)
            )
            hu_raw = (
                state["up_hout"][e] / denom
                if cnt_e > 0.0
                else torch.zeros((m_dim, m_dim), dtype=torch.float32)
            )
            hg = lam * hg_raw + (1.0 - lam) * torch.diag(layer_mean_gate)
            hu = lam * hu_raw + (1.0 - lam) * torch.diag(layer_mean_up)
            hg = 0.5 * (hg + hg.T)
            hu = 0.5 * (hu + hu.T)
            hg.diagonal().clamp_(min=g_floor)
            hu.diagonal().clamp_(min=u_floor)
            g_tensors["hout"] = pack_sym_gpu(hg.contiguous())
            g_tensors["hout_diag"] = hg.diagonal().contiguous()
            u_tensors["hout"] = pack_sym_gpu(hu.contiguous())
            u_tensors["hout_diag"] = hu.diagonal().contiguous()

        g_path = (
            out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.gate_proj.safetensors"
        )
        u_path = out_path / f"{prefix}.layers.{int(layer_idx)}.mlp.experts.{e}.up_proj.safetensors"
        _atomic_save_safetensors(g_tensors, g_path)
        _atomic_save_safetensors(u_tensors, u_path)
        return str(g_path), str(u_path)

    with ThreadPoolExecutor(max_workers=max(1, int(save_workers))) as pool:
        saved_gu = list(pool.map(_save_expert_gu, range(num_experts)))

    return {
        "shared_down_path": str(shared_path),
        "down_symlinks": [str(p) for p in symlinks],
        "gate_paths": [g for g, _u in saved_gu],
        "up_paths": [u for _g, u in saved_gu],
        "expert_counts": state["counts"].tolist(),
        "feed_counts": feed_counts,
        "down_tokens": int(state["down_tokens"]),
        "full_gateup": full_gu,
    }


def collect_routed_moe_hout(
    out_dir: str | Path,
    layer_idx: int,
    *,
    key_prefix: str,
    g_mlp: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
    x_mlp: torch.Tensor | None = None,
    topk_idx: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    down_weights: list[torch.Tensor] | torch.Tensor | None = None,
    gate_weights: list[torch.Tensor] | torch.Tensor | None = None,
    up_weights: list[torch.Tensor] | torch.Tensor | None = None,
    expert_gateup_full_hout: bool = False,
    shrink_tau: float = 32.0,
    accum_state: dict[str, Any] | None = None,
    finalize: bool = True,
    save_workers: int = 4,
    weight_layout: str = "out_in",
) -> dict[str, Any]:
    """Accumulate and optionally save routed MoE expert H_out for one decoder layer.

    1. Accumulates layer-level `D x D` packed upper-triangular `hout` + `hout_diag` from
       `g_mlp` into `_shared_layer_{layer_idx}_experts_down.safetensors`, and symlinks
       `<key_prefix>.layers.{layer_idx}.mlp.experts.{e}.down_proj.safetensors` to it.
    2. Pulls `g_mlp` back through `down_weights` and the exact SwiGLU derivative on routed
       tokens to compute per-expert `hout_diag` (and packed `M x M` `hout` when
       `expert_gateup_full_hout=True` and `intermediate_size <= 512`) for `gate_proj` and
       `up_proj`, shrunk toward the layer-mean diagonal so zero experts are rank-deficient.
    """
    if weight_layout not in ("out_in", "in_out"):
        raise ValueError(f"weight_layout must be 'out_in' or 'in_out', got {weight_layout!r}")
    g2 = g_mlp.detach().reshape(-1, int(g_mlp.shape[-1]))
    n_tok, hidden_size = int(g2.shape[0]), int(g2.shape[1])
    if num_experts <= 0 or intermediate_size <= 0:
        raise ValueError(
            f"num_experts ({num_experts}) and intermediate_size ({intermediate_size}) must be positive"
        )

    state = (
        accum_state
        if accum_state is not None
        else _init_moe_accum_state(
            num_experts,
            hidden_size,
            intermediate_size,
            expert_gateup_full_hout=expert_gateup_full_hout,
        )
    )
    full_gu = bool(state["full_gateup"])

    # Accumulate shared layer-level D x D H_out for all routed experts' down_proj.
    if n_tok > 0:
        dev = g2.device
        g_f32 = g2.float()
        if dev.type == "cuda":
            mat = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=dev)
            syrk_upper_cublas_add_(g_f32, mat)
            packed_delta = pack_sym_gpu(mat).cpu()
            diag_delta = mat.diagonal().contiguous().cpu()
            del mat
        else:
            mat = g_f32.T @ g_f32
            packed_delta = pack_sym_gpu(mat)
            diag_delta = mat.diagonal().contiguous()
            del mat
        state["down_packed"].add_(packed_delta)
        state["down_diag"].add_(diag_delta)
        state["down_tokens"] += n_tok

    # Compute SwiGLU pullback for routed experts' gate_proj and up_proj.
    if n_tok > 0 and down_weights is not None:
        if x_mlp is not None and topk_idx is not None:
            x2 = x_mlp.detach().reshape(-1, int(x_mlp.shape[-1]))
            if int(x2.shape[0]) != n_tok:
                raise ValueError(
                    f"x_mlp token count ({x2.shape[0]}) != g_mlp token count ({n_tok})"
                )
            compute_dev = g2.device
            tk = topk_idx.detach().reshape(n_tok, -1).to(device=compute_dev, dtype=torch.long)
            tw_dev = (
                topk_weights.detach().reshape(n_tok, -1).to(device=compute_dev, dtype=torch.float32)
                if topk_weights is not None
                else torch.ones_like(tk, dtype=torch.float32)
            )
            g_dev = g2.to(device=compute_dev, dtype=torch.float32)
            x_dev = x2.to(device=compute_dev, dtype=torch.float32)

            # Sort token-slot assignments once per layer (no per-expert torch.nonzero host syncs).
            n_slots = int(tk.shape[1])
            flat_ids = tk.reshape(-1)
            valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
            if bool(valid_mask.any().item()):
                counts_list = (
                    torch.bincount(flat_ids[valid_mask], minlength=num_experts).cpu().tolist()
                )
                active_ids = [e for e, cnt in enumerate(counts_list) if cnt > 0]
                if active_ids:
                    order = torch.argsort(flat_ids, stable=True)
                    sorted_ids = flat_ids[order]
                    active_t = torch.tensor(
                        active_ids, dtype=sorted_ids.dtype, device=sorted_ids.device
                    )
                    starts = torch.searchsorted(sorted_ids, active_t, right=False).cpu().tolist()
                    tok_order = torch.div(order, n_slots, rounding_mode="floor")
                    tw_order = tw_dev.reshape(-1).index_select(0, order)

                    use_dev_acc = compute_dev.type == "cuda"
                    if use_dev_acc:
                        acc_gate_diag = torch.zeros(
                            (num_experts, intermediate_size),
                            dtype=torch.float32,
                            device=compute_dev,
                        )
                        acc_up_diag = torch.zeros(
                            (num_experts, intermediate_size),
                            dtype=torch.float32,
                            device=compute_dev,
                        )
                        acc_gate_hout = (
                            torch.zeros(
                                (num_experts, intermediate_size, intermediate_size),
                                dtype=torch.float32,
                                device=compute_dev,
                            )
                            if (full_gu and state["gate_hout"] is not None)
                            else None
                        )
                        acc_up_hout = (
                            torch.zeros(
                                (num_experts, intermediate_size, intermediate_size),
                                dtype=torch.float32,
                                device=compute_dev,
                            )
                            if (full_gu and state["up_hout"] is not None)
                            else None
                        )
                    else:
                        acc_gate_diag = state["gate_diag"]
                        acc_up_diag = state["up_diag"]
                        acc_gate_hout = state["gate_hout"] if full_gu else None
                        acc_up_hout = state["up_hout"] if full_gu else None

                    has_gu_w = gate_weights is not None and up_weights is not None
                    for e, st in zip(active_ids, starts, strict=True):
                        n_e = counts_list[e]
                        en = st + n_e
                        t_dev = tok_order[st:en]
                        g_e = g_dev.index_select(0, t_dev)
                        r_e = tw_order[st:en].unsqueeze(-1)
                        w_down = _get_expert_matrix(down_weights, e, layout=weight_layout).to(
                            device=compute_dev, dtype=torch.float32
                        )
                        g_h = r_e * (g_e @ w_down)

                        if has_gu_w:
                            x_e = x_dev.index_select(0, t_dev)
                            w_gate = _get_expert_matrix(gate_weights, e, layout=weight_layout).to(  # type: ignore[arg-type]
                                device=compute_dev, dtype=torch.float32
                            )
                            w_up = _get_expert_matrix(up_weights, e, layout=weight_layout).to(  # type: ignore[arg-type]
                                device=compute_dev, dtype=torch.float32
                            )
                            u_e = x_e @ w_gate.T
                            v_e = x_e @ w_up.T
                            sig = torch.sigmoid(u_e)
                            silu_u = u_e * sig
                            silu_prime = sig * (1.0 + u_e * (1.0 - sig))
                            g_gate = g_h * silu_prime * v_e
                            g_up = g_h * silu_u
                        else:
                            g_gate = g_h
                            g_up = g_h

                        acc_gate_diag[e].add_(g_gate.square().sum(dim=0))
                        acc_up_diag[e].add_(g_up.square().sum(dim=0))
                        state["counts"][e] += n_e
                        if full_gu and acc_gate_hout is not None and acc_up_hout is not None:
                            acc_gate_hout[e].add_(g_gate.T @ g_gate)
                            acc_up_hout[e].add_(g_up.T @ g_up)

                    if use_dev_acc:
                        state["gate_diag"].add_(acc_gate_diag.cpu())
                        state["up_diag"].add_(acc_up_diag.cpu())
                        if (
                            full_gu
                            and acc_gate_hout is not None
                            and acc_up_hout is not None
                            and state["gate_hout"] is not None
                            and state["up_hout"] is not None
                        ):
                            state["gate_hout"].add_(acc_gate_hout.cpu())
                            state["up_hout"].add_(acc_up_hout.cpu())
        else:
            # Fallback when routing/input activations are unavailable: direct down_proj pullback.
            compute_dev = g2.device
            g_dev = g2.to(device=compute_dev, dtype=torch.float32)
            for e in range(num_experts):
                w_down = _get_expert_matrix(down_weights, e, layout=weight_layout).to(
                    device=compute_dev, dtype=torch.float32
                )
                g_h = g_dev @ w_down
                state["gate_diag"][e].add_(g_h.square().sum(dim=0).cpu())
                state["up_diag"][e].add_(g_h.square().sum(dim=0).cpu())
                state["counts"][e] += n_tok
                if full_gu and state["gate_hout"] is not None and state["up_hout"] is not None:
                    hh = (g_h.T @ g_h).cpu()
                    state["gate_hout"][e].add_(hh)
                    state["up_hout"][e].add_(hh)

    if not finalize:
        return {"state": state}

    result = _finalize_moe_accum_state(
        out_dir,
        layer_idx,
        key_prefix,
        state,
        shrink_tau=shrink_tau,
        save_workers=save_workers,
    )
    result["state"] = state
    return result


def _discover_hf_moe_blocks(
    model: Any, *, key_prefix: str | None = None
) -> list[tuple[str, int, Any]]:
    """Find MoE `mlp` blocks inside a PyTorch/HF causal LM or VLM."""
    skip_tokens = ("visual", "vision", "mtp", "audio")
    found: list[tuple[str, int, Any]] = []
    for name, mod in model.named_modules():
        if not name.endswith(".mlp"):
            continue
        low = name.lower()
        if any(tok in low for tok in skip_tokens):
            continue
        has_experts = hasattr(mod, "experts") or (
            hasattr(mod, "gates") and hasattr(mod, "ups") and hasattr(mod, "downs")
        )
        has_router = hasattr(mod, "gate") or hasattr(mod, "router") or hasattr(mod, "routing_gate")
        if not (has_experts and has_router):
            continue
        parsed = _extract_layer_idx_and_prefix(name)
        if parsed is None:
            continue
        inferred_prefix, layer_idx = parsed
        eff_prefix = key_prefix if key_prefix is not None else inferred_prefix
        found.append((eff_prefix, layer_idx, mod))
    found.sort(key=lambda item: item[1])
    return found


def _extract_wmap_tensor(hook: Any, key: str) -> torch.Tensor | None:
    """Return a non-meta detached tensor for `key` from an accelerate hook or SequentialHook."""
    if hook is None:
        return None
    hooks_to_check = [hook]
    sub_hooks = getattr(hook, "hooks", None)
    if sub_hooks:
        hooks_to_check.extend(sub_hooks)
    for h in hooks_to_check:
        wmap = getattr(h, "weights_map", None)
        if wmap is not None and key in wmap:
            resolved = wmap[key]
            if isinstance(resolved, torch.Tensor) and not getattr(resolved, "is_meta", False):
                return resolved.detach()
    return None


def _get_mod_index(root_mod: Any) -> tuple[dict[int, str], dict[str, Any]]:
    """Build and cache `(id_to_name, name_to_mod)` on `root_mod` for fast ancestor hook lookups."""
    cached = getattr(root_mod, "_yaqa_mod_index", None)
    if cached is not None:
        return cached
    id_to_name: dict[int, str] = {}
    name_to_mod: dict[str, Any] = {}
    for name, sub in root_mod.named_modules():
        id_to_name[id(sub)] = name
        name_to_mod[name] = sub
    cached = (id_to_name, name_to_mod)
    with suppress(AttributeError, TypeError):
        root_mod._yaqa_mod_index = cached
    return cached


def _resolve_param_tensor(
    mod: Any,
    param_name: str,
    *,
    parent_mod: Any = None,
    parent_prefix: str = "",
    root_mod: Any = None,
) -> torch.Tensor | None:
    """Resolve a module parameter/tensor, materializing accelerate meta tensors via `_hf_hook.weights_map`."""
    t = getattr(mod, param_name, None)
    if not isinstance(t, torch.Tensor):
        return None
    if not getattr(t, "is_meta", False):
        return t.detach()

    resolved = _extract_wmap_tensor(getattr(mod, "_hf_hook", None), param_name)
    if resolved is not None:
        return resolved

    full_key = f"{parent_prefix}.{param_name}" if parent_prefix else param_name
    if parent_mod is not None:
        resolved = _extract_wmap_tensor(getattr(parent_mod, "_hf_hook", None), full_key)
        if resolved is not None:
            return resolved

        # Walk parent_mod submodules in case an ancestor block (e.g. `experts` or `mlp`) owns the hook.
        target_rel = parent_prefix
        for rel_name, sub in parent_mod.named_modules():
            if sub is mod:
                target_rel = rel_name
                break
        for anc_name, anc_mod in parent_mod.named_modules():
            ahook = getattr(anc_mod, "_hf_hook", None)
            if ahook is None:
                continue
            if anc_name == "":
                rel_key = f"{target_rel}.{param_name}" if target_rel else param_name
            elif target_rel == anc_name:
                rel_key = param_name
            elif target_rel.startswith(anc_name + "."):
                sub_rel = target_rel[len(anc_name) + 1 :]
                rel_key = f"{sub_rel}.{param_name}" if sub_rel else param_name
            else:
                continue
            resolved = _extract_wmap_tensor(ahook, rel_key)
            if resolved is not None:
                return resolved

    if root_mod is not None:
        id_to_name, name_to_mod = _get_mod_index(root_mod)
        mod_path = id_to_name.get(id(mod))
        if mod_path is not None:
            parts = mod_path.split(".") if mod_path else []
            for cut in range(len(parts), -1, -1):
                anc_path = ".".join(parts[:cut])
                anc_mod = name_to_mod.get(anc_path)
                if anc_mod is None:
                    continue
                ahook = getattr(anc_mod, "_hf_hook", None)
                if ahook is None:
                    continue
                sub_rel = ".".join(parts[cut:])
                rel_key = f"{sub_rel}.{param_name}" if sub_rel else param_name
                resolved = _extract_wmap_tensor(ahook, rel_key)
                if resolved is not None:
                    return resolved

    raise RuntimeError(
        f"Cannot materialize meta tensor {full_key} on {type(mod).__name__}; "
        "no backing tensor found in _hf_hook.weights_map"
    )


def _extract_hf_moe_expert_tensors(
    mlp: Any,
    *,
    root_mod: Any = None,
) -> tuple[
    int,
    int,
    str,
    list[torch.Tensor] | torch.Tensor | None,
    list[torch.Tensor] | torch.Tensor | None,
    list[torch.Tensor] | torch.Tensor | None,
]:
    """Extract `(num_experts, intermediate_size, layout, down, gate, up)` from an HF or EXL3 MoE MLP."""
    if hasattr(mlp, "downs") and hasattr(mlp, "gates") and hasattr(mlp, "ups"):
        downs = list(mlp.downs)
        gates = list(mlp.gates)
        ups = list(mlp.ups)
        n_exp = len(downs)
        if n_exp == 0:
            return 0, 0, "in_out", None, None, None

        def _lin_w(m: Any) -> torch.Tensor:
            inner = getattr(m, "inner", None)
            if inner is not None and isinstance(getattr(inner, "weight", None), torch.Tensor):
                return inner.weight
            w = getattr(m, "weight", None)
            if isinstance(w, torch.Tensor):
                return w
            raise RuntimeError(f"Unsupported exllamav3 MoE linear submodule: {type(m).__name__}")

        dw = [_lin_w(m) for m in downs]
        gw = [_lin_w(m) for m in gates]
        uw = [_lin_w(m) for m in ups]
        # EXL3 Linear stores weight as [in_features, out_features] => down is [M, D].
        inter = int(dw[0].shape[0])
        return n_exp, inter, "in_out", dw, gw, uw

    experts = getattr(mlp, "experts", None)
    if isinstance(experts, torch.nn.ModuleList) and len(experts) > 0:
        n_exp = len(experts)
        dw_list: list[torch.Tensor] = []
        gw_list: list[torch.Tensor] = []
        uw_list: list[torch.Tensor] = []
        for idx, e in enumerate(experts):
            d_w = _resolve_param_tensor(
                e.down_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.down_proj",
                root_mod=root_mod,
            )
            g_w = _resolve_param_tensor(
                e.gate_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.gate_proj",
                root_mod=root_mod,
            )
            u_w = _resolve_param_tensor(
                e.up_proj,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"experts.{idx}.up_proj",
                root_mod=root_mod,
            )
            if d_w is None or g_w is None or u_w is None:
                raise RuntimeError(f"Missing MoE expert weight tensor at experts.{idx}")
            dw_list.append(d_w)
            gw_list.append(g_w)
            uw_list.append(u_w)
        inter = int(dw_list[0].shape[1])
        return n_exp, inter, "out_in", dw_list, gw_list, uw_list

    if experts is not None and hasattr(experts, "down_proj"):

        def _resolve_expert_attr(attr_name: str) -> torch.Tensor | None:
            raw = getattr(experts, attr_name, None)
            if isinstance(raw, torch.Tensor):
                return _resolve_param_tensor(
                    experts,
                    attr_name,
                    parent_mod=mlp,
                    parent_prefix="experts",
                    root_mod=root_mod,
                )
            if raw is not None and isinstance(getattr(raw, "weight", None), torch.Tensor):
                return _resolve_param_tensor(
                    raw,
                    "weight",
                    parent_mod=mlp,
                    parent_prefix=f"experts.{attr_name}",
                    root_mod=root_mod,
                )
            return None

        dp = _resolve_expert_attr("down_proj")
        if isinstance(dp, torch.Tensor) and dp.ndim == 3:
            n_exp = int(dp.shape[0])
            inter = int(dp.shape[2])
            gw_t: torch.Tensor | None = None
            uw_t: torch.Tensor | None = None
            if hasattr(experts, "gate_proj") and hasattr(experts, "up_proj"):
                gp = _resolve_expert_attr("gate_proj")
                up = _resolve_expert_attr("up_proj")
                if isinstance(gp, torch.Tensor) and isinstance(up, torch.Tensor):
                    gw_t, uw_t = gp, up
            elif hasattr(experts, "gate_up_proj"):
                gup = _resolve_expert_attr("gate_up_proj")
                if isinstance(gup, torch.Tensor) and gup.ndim == 3 and gup.shape[1] == 2 * inter:
                    gw_t = gup[:, :inter, :]
                    uw_t = gup[:, inter:, :]
            return n_exp, inter, "out_in", dp, gw_t, uw_t

    return 0, 0, "out_in", None, None, None


def _compute_moe_routing(
    mlp: Any,
    x_mlp: torch.Tensor,
    num_experts: int,
    *,
    default_top_k: int = 8,
    root_mod: Any = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute `(topk_idx, topk_weights)` from an MoE module's router on `x_mlp`."""
    router: Any = None
    router_attr = ""
    for r_attr in ("gate", "router", "routing_gate"):
        cand = getattr(mlp, r_attr, None)
        if cand is not None:
            router = cand
            router_attr = r_attr
            break
    if router is None:
        return None
    x2 = x_mlp.detach().reshape(-1, int(x_mlp.shape[-1]))
    w_r: torch.Tensor | None = None
    b_r: torch.Tensor | None = None
    if isinstance(router, torch.nn.Linear):
        w_r = _resolve_param_tensor(
            router, "weight", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
        )
        b_r = _resolve_param_tensor(
            router, "bias", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
        )
        if w_r is None:
            return None
        compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
        logits = torch.nn.functional.linear(
            x2.to(device=compute_dev, dtype=torch.float32),
            w_r.to(device=compute_dev, dtype=torch.float32),
            b_r.to(device=compute_dev, dtype=torch.float32) if b_r is not None else None,
        )
    else:
        inner = getattr(router, "inner", None)
        if inner is not None and isinstance(getattr(inner, "weight", None), torch.Tensor):
            w_r = _resolve_param_tensor(
                inner,
                "weight",
                parent_mod=mlp,
                parent_prefix=f"{router_attr}.inner",
                root_mod=root_mod,
            )
            b_raw = _resolve_param_tensor(
                inner,
                "bias",
                parent_mod=mlp,
                parent_prefix=f"{router_attr}.inner",
                root_mod=root_mod,
            )
            if w_r is None:
                return None
            compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
            logits = x2.to(device=compute_dev, dtype=torch.float32) @ w_r.to(
                device=compute_dev, dtype=torch.float32
            )
            if b_raw is not None:
                logits = logits + b_raw.to(device=compute_dev, dtype=torch.float32)
        elif isinstance(getattr(router, "weight", None), torch.Tensor):
            w_r = _resolve_param_tensor(
                router, "weight", parent_mod=mlp, parent_prefix=router_attr, root_mod=root_mod
            )
            if w_r is None:
                return None
            compute_dev = x2.device if x2.device.type == "cuda" else w_r.device
            logits = torch.nn.functional.linear(
                x2.to(device=compute_dev, dtype=torch.float32),
                w_r.to(device=compute_dev, dtype=torch.float32),
            )
        else:
            return None

    if logits.shape[-1] < num_experts:
        return None
    logits = logits[:, :num_experts]
    top_k_attr = getattr(mlp, "top_k", None) or getattr(mlp, "num_experts_per_tok", None)
    k_top = max(1, min(int(top_k_attr or default_top_k), num_experts))
    probs = torch.softmax(logits, dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=k_top, dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return topk_idx, topk_w


def _extract_moe_router_and_norm(
    mlp_mod: Any,
    *,
    root_mod: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extract optional router weight ``[E, D]`` and input RMSNorm gamma ``[D]`` for FEED."""
    router_w: torch.Tensor | None = None
    gate = getattr(mlp_mod, "gate", None)
    if gate is None:
        gate = getattr(mlp_mod, "router", None)
    if gate is not None:
        router_w = _resolve_param_tensor(gate, "weight", root_mod=root_mod)
    rms_g: torch.Tensor | None = None
    for norm_attr in ("post_attention_layernorm", "input_layernorm", "norm"):
        nm = getattr(mlp_mod, norm_attr, None)
        if nm is not None:
            rms_g = _resolve_param_tensor(nm, "weight", root_mod=root_mod)
            if rms_g is not None:
                break
    return router_w, rms_g
