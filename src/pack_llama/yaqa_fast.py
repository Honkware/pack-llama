"""Fast 1-pass host-RAM d-buffered YAQA Hessian collector and linear Hessian blender.

Eliminates the 9-chunk (~7x wasted forward/backward) bottleneck in stock EXL3
`util/yaqa_hessians.py` on high-RAM multi-GPU nodes by:
1. Buffering BF16 output gradients `d` in host RAM for `flush_rows` rows at a time
   (13.6 GiB/row for 30B vs 178 GiB full FP32 Hout = 13x smaller).
2. Flushing `d^T @ d` on all GPUs in parallel using a single reusable FP32 scratch
   buffer per GPU (~1.6 GB), packing the upper triangle on device, and accumulating
   into packed FP32 upper-triangular host buffers (89 GiB total for 30B).
3. Providing `mix_hessians()` to linearly combine two unweighted YAQA Hessian
   directories (`w_a * H_a + w_b * H_b`) in seconds instead of re-running backward.

Outputs are 100% schema-compatible with `exllamav3/convert.py -hess` (`hout` packed
upper triangle + `hout_diag`, divided by total tokens).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


def pack_sym_gpu(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric `(n, n)` FP32 tensor into 1D row-major upper triangle."""
    n = mat.shape[0]
    if _HAS_TRITON and mat.is_cuda:
        from pack_llama.fast_2sided import _pack_sym_kernel

        with torch.cuda.device(mat.device):
            out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
            grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
            _pack_sym_kernel[grid](mat.contiguous(), out, n=n, BLOCK=32)
        return out
    # Pure PyTorch row-chunked fallback
    out = torch.empty((n * (n + 1) // 2,), dtype=torch.float32, device=mat.device)
    offset = 0
    row_block = 512
    for i0 in range(0, n, row_block):
        i1 = min(n, i0 + row_block)
        m = i1 - i0
        cnt = m * n - (i0 + i1 - 1) * m // 2
        cols_width = n - i0
        mask = torch.ones((m, cols_width), dtype=torch.bool, device=mat.device).triu_()
        out[offset : offset + cnt] = mat[i0:i1, i0:n][mask]
        offset += cnt
    return out


def syrk_upper_cublas_add_(
    d_f32: torch.Tensor, mat: torch.Tensor, *, block_cols: int = 2560
) -> None:
    """Accumulate upper-triangular blocks of `d_f32.T @ d_f32` into `mat` using cuBLAS TF32.

    Computes only upper-triangular column blocks `j >= i` (~44% fewer FLOPs than full
    `mat.addmm_(d_f32.T, d_f32)` while keeping 100% cuBLAS Tensor Core utilization).
    """
    n = d_f32.shape[1]
    if n <= block_cols:
        mat.addmm_(d_f32.T, d_f32)
        return
    for i0 in range(0, n, block_cols):
        i1 = min(n, i0 + block_cols)
        di_t = d_f32[:, i0:i1].T
        mat[i0:i1, i0:n].addmm_(di_t, d_f32[:, i0:n])


def mix_hessians(
    dir_a: str | Path,
    weight_a: float,
    dir_b: str | Path,
    weight_b: float,
    out_dir: str | Path,
    *,
    workers: int = 8,
) -> int:
    """Linearly combine two unweighted YAQA Hessian directories: `w_a * A + w_b * B`.

    Both directories must contain matching `<key>.safetensors` files with `hout`
    (packed or dense) and optional `hout_diag`. Runs in parallel across CPU workers.
    """
    from safetensors.torch import load_file, save_file

    pa = Path(dir_a)
    pb = Path(dir_b)
    po = Path(out_dir)
    po.mkdir(parents=True, exist_ok=True)

    files_a = sorted(pa.glob("*.safetensors"))
    if not files_a:
        raise FileNotFoundError(f"No .safetensors files found in {pa}")

    def _blend_one(fa: Path) -> str:
        fb = pb / fa.name
        if not fb.is_file():
            raise FileNotFoundError(f"Missing matching Hessian file in dir_b: {fb}")
        ta = load_file(str(fa), device="cpu")
        tb = load_file(str(fb), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        for k in ta:
            if k in tb:
                out_tensors[k] = (
                    ta[k].float() * float(weight_a) + tb[k].float() * float(weight_b)
                ).contiguous()
            else:
                out_tensors[k] = ta[k]
        tmp = po / f"{fa.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        dst = po / fa.name
        save_file(out_tensors, str(tmp))
        os.replace(tmp, dst)
        return fa.name

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        done = list(pool.map(_blend_one, files_a))
    return len(done)


def _detect_available_ram_bytes() -> int:
    """Detect available host RAM in bytes from /proc/meminfo or sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError as exc:
            print(f"[yaqa_fast] /proc/meminfo read failed: {exc}", file=sys.stderr)
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError) as exc:
        print(f"[yaqa_fast] sysconf RAM query failed: {exc}", file=sys.stderr)
    return 64 * 1024**3


def plan_yaqa_ram_batches(
    target_dims: list[tuple[str, int]],
    *,
    seq_len: int,
    avail_ram_bytes: int,
    requested_flush_rows: int = 16,
    min_flush_rows: int = 2,
    ram_utilization: float = 0.65,
) -> tuple[list[list[str]], int]:
    """Plan 1-pass or multi-pass YAQA target batches fitting host RAM."""
    req_flush = max(1, int(requested_flush_rows))
    if not target_dims:
        return [], req_flush

    eff_seq = max(1, int(seq_len))
    budget = max(2 * 1024**3, int(avail_ram_bytes * ram_utilization))

    def _acc_bytes(n: int) -> int:
        return (n * (n + 1) // 2 + n) * 4

    def _grad_bytes(n: int) -> int:
        return n * eff_seq * 2

    tot_acc = sum(_acc_bytes(int(n)) for _, n in target_dims)
    tot_grad = sum(_grad_bytes(int(n)) for _, n in target_dims)

    lo_flush = min(max(1, int(min_flush_rows)), req_flush)
    for f in range(req_flush, lo_flush - 1, -1):
        if tot_acc + f * tot_grad <= budget:
            return [[name for name, _ in target_dims]], f

    eff_flush = lo_flush
    batches: list[list[str]] = []
    cur_names: list[str] = []
    cur_bytes = 0
    for name, n_raw in target_dims:
        n = int(n_raw)
        cost = _acc_bytes(n) + eff_flush * _grad_bytes(n)
        if cur_names and cur_bytes + cost > budget:
            batches.append(cur_names)
            cur_names = []
            cur_bytes = 0
        cur_names.append(name)
        cur_bytes += cost
    if cur_names:
        batches.append(cur_names)
    return batches, eff_flush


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
        from .hessian import generate_feed_boundary_vectors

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
            tk = topk_idx.detach().reshape(n_tok, -1).to(dtype=torch.long)
            tw = (
                topk_weights.detach().reshape(n_tok, -1).to(dtype=torch.float32)
                if topk_weights is not None
                else torch.ones_like(tk, dtype=torch.float32)
            )
            compute_dev = g2.device
            g_dev = g2.to(device=compute_dev, dtype=torch.float32)
            x_dev = x2.to(device=compute_dev, dtype=torch.float32)
            tk_cpu = tk.cpu()
            tw_dev = tw.to(device=compute_dev, dtype=torch.float32)

            for e in range(num_experts):
                tok_idx, slot_idx = torch.nonzero(tk_cpu == e, as_tuple=True)
                n_e = int(tok_idx.numel())
                if n_e == 0:
                    continue
                t_dev = tok_idx.to(device=compute_dev)
                s_dev = slot_idx.to(device=compute_dev)
                g_e = g_dev.index_select(0, t_dev)
                r_e = tw_dev[t_dev, s_dev].unsqueeze(-1)
                w_down = _get_expert_matrix(down_weights, e, layout=weight_layout).to(
                    device=compute_dev, dtype=torch.float32
                )
                g_h = r_e * (g_e @ w_down)

                if gate_weights is not None and up_weights is not None:
                    x_e = x_dev.index_select(0, t_dev)
                    w_gate = _get_expert_matrix(gate_weights, e, layout=weight_layout).to(
                        device=compute_dev, dtype=torch.float32
                    )
                    w_up = _get_expert_matrix(up_weights, e, layout=weight_layout).to(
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

                state["gate_diag"][e].add_(g_gate.square().sum(dim=0).cpu())
                state["up_diag"][e].add_(g_up.square().sum(dim=0).cpu())
                state["counts"][e] += n_e
                if full_gu and state["gate_hout"] is not None and state["up_hout"] is not None:
                    state["gate_hout"][e].add_((g_gate.T @ g_gate).cpu())
                    state["up_hout"][e].add_((g_up.T @ g_up).cpu())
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


_PARTIAL_CKPT_VERSION = 1


def _yaqa_partial_ckpt_path(out_path: Path, pass_idx: int) -> Path:
    """Return the per-pass partial checkpoint path inside `out_path`."""
    return out_path / f"_yaqa_partial_pass{int(pass_idx)}.pt"


def _hash_cal_rows(cal_rows: list[torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest of calibration row shapes, dtypes, and token IDs."""
    h = hashlib.sha256()
    h.update(f"count={len(cal_rows)}|".encode("ascii"))
    for row in cal_rows:
        t = row.detach().cpu().contiguous()
        h.update(f"{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
        if t.numel() > 0:
            try:
                raw = t.view(torch.uint8).numpy().tobytes()
            except Exception:
                raw = bytes(t.reshape(-1).view(torch.uint8).tolist())
            h.update(raw)
        h.update(b";")
    return h.hexdigest()


def _hash_targets(target_dims: dict[str, int]) -> str:
    """Compute a deterministic SHA-256 digest of sorted `(key, out_features)` targets."""
    h = hashlib.sha256()
    for key in sorted(target_dims.keys()):
        h.update(f"{key}:{int(target_dims[key])}\n".encode())
    return h.hexdigest()


def _hash_moe_blocks(moe_blocks: list[tuple[str, int, Any]]) -> str:
    """Compute a deterministic SHA-256 digest of active MoE `(prefix, layer_idx)` blocks."""
    if not moe_blocks:
        return ""
    h = hashlib.sha256()
    for pref, l_idx, _mod in sorted(moe_blocks, key=lambda item: (int(item[1]), str(item[0]))):
        h.update(f"{pref}:{int(l_idx)}\n".encode())
    return h.hexdigest()


def _build_partial_ckpt_meta(
    *,
    model_dir: str | Path,
    rows: int,
    seqlen: int,
    cal_hash: str,
    samples: int,
    temperature: float,
    seed: int,
    tf32: bool,
    targets_hash: str,
    moe_layers_hash: str,
    expert_gateup_full_hout: bool,
    pass_index: int,
    total_passes: int,
) -> dict[str, Any]:
    """Build the validation metadata dictionary stored alongside a partial checkpoint."""
    try:
        resolved_model_dir = str(Path(model_dir).resolve())
    except OSError:
        resolved_model_dir = str(model_dir)
    return {
        "version": _PARTIAL_CKPT_VERSION,
        "model_dir": resolved_model_dir,
        "rows": int(rows),
        "seqlen": int(seqlen),
        "cal_hash": str(cal_hash),
        "samples": int(samples),
        "temperature": float(temperature),
        "seed": int(seed),
        "tf32": bool(tf32),
        "targets_hash": str(targets_hash),
        "moe_layers_hash": str(moe_layers_hash),
        "expert_gateup_full_hout": bool(expert_gateup_full_hout),
        "pass_index": int(pass_index),
        "total_passes": int(total_passes),
    }


def _cleanup_partial_ckpt(ckpt_path: Path) -> None:
    """Best-effort removal of a partial checkpoint file."""
    try:
        if ckpt_path.exists():
            ckpt_path.unlink()
    except OSError as exc:
        print(
            f" -- [yaqa_fast] Warning: failed to remove partial checkpoint {ckpt_path}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_tensor(
    t: Any,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    nonneg: bool = False,
) -> bool:
    if not (isinstance(t, torch.Tensor) and t.dtype == dtype and tuple(t.shape) == shape):
        return False
    return bool((t >= 0).all().item()) if nonneg else bool(torch.isfinite(t).all().item())


def _should_save_partial_ckpt(
    rows_done: int,
    total_rows: int,
    last_ckpt_rows: int,
    elapsed_since_ckpt_s: float,
    *,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
) -> bool:
    """Decide whether to write `_yaqa_partial_pass{N}.pt` after a flush."""
    if rows_done >= total_rows:
        return False
    if total_rows <= 16:
        return True
    if rows_done - last_ckpt_rows >= max(1, int(ckpt_every_rows)):
        return True
    return elapsed_since_ckpt_s >= max(0.0, float(ckpt_min_interval_s))


def _save_partial_ckpt(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Atomically write a per-flush partial checkpoint via temp file, fsync, and os.replace."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.parent / f"{ckpt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ckpt_path)
        return True
    except BaseException as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            print(
                f" -- [yaqa_fast] Warning: failed to save partial checkpoint {ckpt_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        raise


def _validate_moe_accum_payload(
    moe_raw: Any,
    *,
    expected_moe_layers: set[int],
    expert_gateup_full_hout: bool,
) -> dict[int, tuple[str, dict[str, Any]]] | None:
    """Validate deserialized `moe_accum` payload before resuming."""
    if not isinstance(moe_raw, dict):
        return None
    validated: dict[int, tuple[str, dict[str, Any]]] = {}
    for l_idx_raw, entry in moe_raw.items():
        if not _is_strict_int(l_idx_raw) or l_idx_raw not in expected_moe_layers:
            return None
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return None
        pref, state = entry
        if not isinstance(pref, str) or not isinstance(state, dict):
            return None
        try:
            n_exp = int(state["num_experts"])
            hidden = int(state["hidden_size"])
            inter = int(state["intermediate_size"])
            full_gu = bool(state["full_gateup"])
            down_tokens = int(state["down_tokens"])
        except (KeyError, TypeError, ValueError):
            return None
        if n_exp <= 0 or hidden <= 0 or inter <= 0 or down_tokens < 0:
            return None
        if full_gu != bool(expert_gateup_full_hout and inter <= 512):
            return None
        specs = (
            ("down_packed", torch.float32, (hidden * (hidden + 1) // 2,), False),
            ("down_diag", torch.float32, (hidden,), False),
            ("gate_diag", torch.float32, (n_exp, inter), False),
            ("up_diag", torch.float32, (n_exp, inter), False),
            ("counts", torch.long, (n_exp,), True),
        )
        if not all(_is_valid_tensor(state.get(k), dt, shp, nonneg=nn) for k, dt, shp, nn in specs):
            return None
        gh, uh = state.get("gate_hout"), state.get("up_hout")
        if full_gu:
            if not all(
                _is_valid_tensor(mat, torch.float32, (n_exp, inter, inter)) for mat in (gh, uh)
            ):
                return None
        elif gh is not None or uh is not None:
            return None
        validated[l_idx_raw] = (pref, state)
    return validated


def _load_partial_ckpt(
    ckpt_path: Path,
    expected_meta: dict[str, Any],
    expected_dims: dict[str, int],
    *,
    expected_moe_layers: set[int] | None = None,
) -> dict[str, Any] | None:
    """Load and validate a partial checkpoint, discarding corrupted or mismatched files with a warning."""
    if not ckpt_path.is_file():
        return None

    def _discard(reason: str) -> None:
        print(
            f" -- [yaqa_fast] Warning: ignoring partial checkpoint {ckpt_path.name} ({reason}); "
            "starting pass from row 0",
            file=sys.stderr,
            flush=True,
        )
        _cleanup_partial_ckpt(ckpt_path)

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        _discard(f"load error: {type(exc).__name__}: {exc}")
        return None

    if not isinstance(payload, dict):
        _discard("payload is not a dict")
        return None
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        _discard("missing metadata dict")
        return None

    for field, exp_val in expected_meta.items():
        if field not in meta or meta[field] != exp_val:
            _discard(f"mismatch on {field}: ckpt={meta.get(field)!r} expected={exp_val!r}")
            return None

    completed_rows = meta.get("completed_rows")
    if (
        not _is_strict_int(completed_rows)
        or not isinstance(completed_rows, int)
        or completed_rows <= 0
        or completed_rows >= int(expected_meta["rows"])
    ):
        _discard(f"invalid completed_rows={completed_rows!r} for rows={expected_meta['rows']!r}")
        return None

    hp, hd, tc = payload.get("hout_packed"), payload.get("hout_diag"), payload.get("tok_counts")
    if not (isinstance(hp, dict) and isinstance(hd, dict) and isinstance(tc, dict)):
        _discard("missing accumulator dicts")
        return None

    exp_keys = set(expected_dims.keys())
    if set(hp.keys()) != exp_keys or set(hd.keys()) != exp_keys or set(tc.keys()) != exp_keys:
        _discard("accumulator key set mismatch")
        return None

    for key, n in expected_dims.items():
        if not _is_valid_tensor(hp[key], torch.float32, (n * (n + 1) // 2,)):
            _discard(f"invalid hout_packed tensor for {key}")
            return None
        if not _is_valid_tensor(hd[key], torch.float32, (n,)):
            _discard(f"invalid hout_diag tensor for {key}")
            return None
        if not _is_strict_int(tc[key]) or tc[key] < 0:
            _discard(f"invalid tok_counts value for {key}: {tc[key]!r}")
            return None

    result: dict[str, Any] = {
        "meta": meta,
        "completed_rows": completed_rows,
        "hout_packed": hp,
        "hout_diag": hd,
        "tok_counts": tc,
        "moe_accum": None,
    }
    if expected_moe_layers:
        if payload.get("moe_accum") is None:
            _discard("missing moe_accum payload for active MoE layers")
            return None
        moe_valid = _validate_moe_accum_payload(
            payload["moe_accum"],
            expected_moe_layers=expected_moe_layers,
            expert_gateup_full_hout=bool(expected_meta["expert_gateup_full_hout"]),
        )
        if moe_valid is None:
            _discard("invalid moe_accum payload")
            return None
        result["moe_accum"] = moe_valid
    return result


def _load_cal_token_weights_and_multimodal(
    cal_data: str | Path | None,
    cal_rows: list[torch.Tensor],
    *,
    image_token_id: int | None = None,
    alpha_vis: float = 0.10,
    multimodal_batches: Any = None,
    processor: Any = None,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    """Load optional per-token weights from cal.safetensors and/or multimodal sidecar.

    Reads:
    1. Optional ``token_weights`` tensor inside ``cal_data`` (when ``.safetensors``).
    2. Optional sidecar JSON at ``<cal_path>.multimodal.json`` (or stem + ``.multimodal.json``)
       with ``image_token_id``, ``alpha_vis``, ``visual_masks`` / ``rows``.
    3. Optional ``image_token_id`` token matching on ``cal_rows``.
    4. Optional ``multimodal_batches`` (with optional ``processor``).

    Returns ``(row_weights_list_or_None, meta_dict)``.
    """
    n_rows = len(cal_rows)
    if n_rows == 0:
        return None, {}

    row_lens = [int(r.numel()) for r in cal_rows]
    weights: list[torch.Tensor] = [torch.ones((ln,), dtype=torch.float32) for ln in row_lens]
    any_modified = False
    meta: dict[str, Any] = {
        "has_token_weights": False,
        "sidecar_path": None,
        "visual_tokens": 0,
        "alpha_vis": float(alpha_vis),
    }

    eff_alpha = float(alpha_vis)
    eff_img_tok_id = image_token_id

    if cal_data is not None:
        cp = Path(cal_data)
        if cp.is_file() and cp.suffix == ".safetensors":
            try:
                from safetensors import safe_open

                with safe_open(str(cp), framework="pt", device="cpu") as f:
                    if "token_weights" in set(f.keys()):
                        tw_raw = f.get_tensor("token_weights").detach().to(torch.float32)
                        if tw_raw.ndim == 2:
                            for i in range(min(n_rows, int(tw_raw.shape[0]))):
                                ln = row_lens[i]
                                sl = tw_raw[i, :ln].clamp(min=0.0)
                                weights[i][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
                        elif tw_raw.ndim == 1 and n_rows == 1:
                            sl = tw_raw[: row_lens[0]].clamp(min=0.0)
                            weights[0][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
            except Exception as exc:
                # Dummy/non-safetensors files in offline unit tests fall back cleanly.
                if exc.__class__.__name__ != "SafetensorError" and not isinstance(
                    exc, (OSError, ValueError, RuntimeError, KeyError, TypeError)
                ):
                    raise

        sidecar_candidates = [
            Path(f"{cp}.multimodal.json"),
            cp.with_suffix(".multimodal.json"),
        ]
        sidecar_path = next((p for p in sidecar_candidates if p.is_file()), None)
        if sidecar_path is not None:
            meta["sidecar_path"] = str(sidecar_path)
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "alpha_vis" in data and data["alpha_vis"] is not None:
                    eff_alpha = float(data["alpha_vis"])
                    meta["alpha_vis"] = eff_alpha
                if eff_img_tok_id is None and data.get("image_token_id") is not None:
                    eff_img_tok_id = int(data["image_token_id"])
                vm_list = data.get("visual_masks")
                if isinstance(vm_list, list):
                    for i in range(min(n_rows, len(vm_list))):
                        entry = vm_list[i]
                        if not entry:
                            continue
                        ln = row_lens[i]
                        mask = torch.zeros((ln,), dtype=torch.bool)
                        if isinstance(entry, list) and entry and isinstance(entry[0], list):
                            for span in entry:
                                if len(span) == 2:
                                    s0 = max(0, int(span[0]))
                                    s1 = min(ln, int(span[1]))
                                    if s1 > s0:
                                        mask[s0:s1] = True
                        else:
                            mv = torch.as_tensor(entry, dtype=torch.bool).reshape(-1)[:ln]
                            mask[: mv.numel()] = mv
                        if bool(mask.any()):
                            weights[i] = torch.where(mask, weights[i] * eff_alpha, weights[i])
                            meta["visual_tokens"] += int(mask.sum().item())
                            any_modified = True
                rows_info = data.get("rows")
                if isinstance(rows_info, list):
                    for i in range(min(n_rows, len(rows_info))):
                        ri = rows_info[i]
                        if not isinstance(ri, dict):
                            continue
                        ln = row_lens[i]
                        if ri.get("token_weights") is not None:
                            rw = torch.as_tensor(ri["token_weights"], dtype=torch.float32).reshape(
                                -1
                            )[:ln]
                            weights[i][: rw.numel()].copy_(rw.clamp(min=0.0))
                            any_modified = True
                            meta["has_token_weights"] = True
                        if ri.get("visual_mask") is not None:
                            mv = torch.as_tensor(ri["visual_mask"], dtype=torch.bool).reshape(-1)[
                                :ln
                            ]
                            if bool(mv.any()):
                                weights[i][: mv.numel()] = torch.where(
                                    mv,
                                    weights[i][: mv.numel()] * eff_alpha,
                                    weights[i][: mv.numel()],
                                )
                                meta["visual_tokens"] += int(mv.sum().item())
                                any_modified = True

    if eff_img_tok_id is not None:
        tid = int(eff_img_tok_id)
        for i, row in enumerate(cal_rows):
            flat = row.reshape(-1)
            vis = flat == tid
            if bool(vis.any()):
                weights[i] = torch.where(vis, weights[i] * eff_alpha, weights[i])
                meta["visual_tokens"] += int(vis.sum().item())
                any_modified = True

    if multimodal_batches is not None:
        mm_seq = list(multimodal_batches)
        for i in range(min(n_rows, len(mm_seq))):
            raw = mm_seq[i]
            if processor is not None and not isinstance(raw, dict) and callable(processor):
                raw = processor(raw, return_tensors="pt")
            if isinstance(raw, dict):
                ln = row_lens[i]
                for vm_key in ("visual_mask", "image_mask", "vision_mask"):
                    if vm_key in raw and raw[vm_key] is not None:
                        mv = torch.as_tensor(raw[vm_key], dtype=torch.bool).reshape(-1)[:ln]
                        if bool(mv.any()):
                            weights[i][: mv.numel()] = torch.where(
                                mv, weights[i][: mv.numel()] * eff_alpha, weights[i][: mv.numel()]
                            )
                            meta["visual_tokens"] += int(mv.sum().item())
                            any_modified = True
                        break

    if not any_modified:
        return None, {}
    return weights, meta


def _apply_row_token_weight_scale(
    grad_2d: torch.Tensor,
    row_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Scale 2D token vectors ``[T, D]`` by ``sqrt(w_t)`` so ``g.T @ g`` scales linearly by ``w_t``."""
    if row_weight is None:
        return grad_2d
    n_tok = int(grad_2d.shape[0])
    w = row_weight.detach().to(device=grad_2d.device, dtype=torch.float32).reshape(-1)
    if w.numel() == 0:
        return grad_2d
    if w.numel() != n_tok:
        if w.numel() > n_tok:
            w = w[:n_tok]
        else:
            pad = torch.ones((n_tok - w.numel(),), device=w.device, dtype=w.dtype)
            w = torch.cat([w, pad], dim=0)
    scale = torch.sqrt(w.clamp(min=0.0)).to(dtype=grad_2d.dtype).unsqueeze(-1)
    return grad_2d * scale


def _fallback_slice_8k_rows(
    cal_rows: list[torch.Tensor],
    row_weights: list[torch.Tensor] | None = None,
    *,
    split_threshold: int = 4096,
    start_idx: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, int]:
    """Slice rows longer than ``split_threshold`` into 50% 2K (2048) / 50% 4K (4096) chunks."""
    out_rows: list[torch.Tensor] = list(cal_rows[:start_idx])
    out_w: list[torch.Tensor] | None = (
        list(row_weights[:start_idx]) if row_weights is not None else None
    )
    long_seen = 0
    for idx in range(start_idx, len(cal_rows)):
        row = cal_rows[idx]
        rw = row_weights[idx] if (row_weights is not None and idx < len(row_weights)) else None
        seq_len = int(row.shape[-1])
        if seq_len <= int(split_threshold):
            out_rows.append(row)
            if out_w is not None and rw is not None:
                out_w.append(rw)
            continue
        # Alternate 2048 and 4096 across long rows for deterministic 50% 2K / 50% 4K split.
        chunk_len = 2048 if (long_seen % 2 == 0) else 4096
        long_seen += 1
        for s0 in range(0, seq_len, chunk_len):
            s1 = min(seq_len, s0 + chunk_len)
            if s1 - s0 < 16 and s0 > 0:
                continue
            out_rows.append(row[..., s0:s1].contiguous())
            if out_w is not None and rw is not None:
                out_w.append(rw[s0:s1].contiguous())
    return out_rows, out_w, long_seen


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
) -> int:
    """Collect full FP32 unweighted `Hout` for decoder layers, auto-batching by host RAM.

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
    pass_batches, eff_flush_rows = plan_yaqa_ram_batches(
        [(name, int(mod.out_features)) for name, (_k, mod) in pending_targets.items()],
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
            by_dev: dict[int, list[tuple[str, str, torch.nn.Module]]] = {d: [] for d in devices}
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

            hout_packed: dict[str, torch.Tensor] = {}
            hout_diag: dict[str, torch.Tensor] = {}
            tok_counts: dict[str, int] = {}
            d_buffers: dict[str, list[torch.Tensor]] = {}
            out_dims: dict[str, int] = {}

            for _name, (key, mod) in batch_targets.items():
                n = int(mod.out_features)
                out_dims[key] = n
                hout_packed[key] = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32)
                hout_diag[key] = torch.zeros((n,), dtype=torch.float32)
                tok_counts[key] = 0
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
            if resume:
                loaded_ckpt = _load_partial_ckpt(
                    ckpt_path,
                    ckpt_meta,
                    out_dims,
                    expected_moe_layers={int(l_idx) for _p, l_idx, _m in active_moe_blocks},
                )
                if loaded_ckpt is not None:
                    start_row = int(loaded_ckpt["completed_rows"])
                    for key in out_dims:
                        hout_packed[key].copy_(loaded_ckpt["hout_packed"][key])
                        hout_diag[key].copy_(loaded_ckpt["hout_diag"][key])
                        tok_counts[key] = int(loaded_ckpt["tok_counts"][key])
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

            # Belt-and-suspenders dedup guard so gradient checkpointing recomputation never double-counts.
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
            ):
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
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
                            g2 = g2.to(torch.bfloat16)
                            if g2.is_cuda:
                                dev_idx = g2.device.index
                                cstream = d2h_streams.get(dev_idx)
                                if cstream is not None:
                                    cstream.wait_stream(torch.cuda.current_stream(g2.device))
                                    with torch.cuda.stream(cstream):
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
                        rw_snap = _cur_row_w[0]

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
                            if rw_snap is not None:
                                g2 = _apply_row_token_weight_scale(g2.float(), rw_snap)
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
            ) -> None:
                if dev_idx < 0:
                    items = _by_dev.get(dev_idx, [])
                    for _name, key, _mod in items:
                        bufs = _d_buffers[key]
                        if not bufs:
                            continue
                        n = _out_dims[key]
                        mat = torch.zeros((n, n), dtype=torch.float32)
                        n_tok = 0
                        for buf in bufs:
                            sub = buf.float()
                            n_tok += int(sub.shape[0])
                            mat.addmm_(sub.T, sub)
                        bufs.clear()
                        _hout_packed[key].add_(pack_sym_gpu(mat))
                        _hout_diag[key].add_(mat.diagonal().contiguous())
                        _tok_counts[key] += n_tok
                    return
                dev = torch.device(f"cuda:{dev_idx}")
                torch.cuda.set_device(dev)
                d2h_streams[dev_idx].synchronize()
                items = _by_dev.get(dev_idx, [])
                if not items:
                    return
                max_n = max(_out_dims[key] for _, key, _ in items)
                scratch = torch.empty((max_n, max_n), dtype=torch.float32, device=dev)
                for _name, key, _mod in items:
                    bufs = _d_buffers[key]
                    if not bufs:
                        continue
                    n = _out_dims[key]
                    mat = scratch[:n, :n]
                    mat.zero_()
                    n_tok = 0
                    for buf in bufs:
                        sub = buf.to(dev, dtype=torch.bfloat16, non_blocking=True).float()
                        n_tok += int(sub.shape[0])
                        syrk_upper_cublas_add_(sub, mat)
                        del sub
                    # Ensure async H2D copies from pinned host buffers complete before freeing bufs.
                    torch.cuda.current_stream(dev).synchronize()
                    bufs.clear()
                    packed_delta = pack_sym_gpu(mat).cpu()
                    diag_delta = mat.diagonal().contiguous().cpu()
                    _hout_packed[key].add_(packed_delta)
                    _hout_diag[key].add_(diag_delta)
                    _tok_counts[key] += n_tok
                    del packed_delta, diag_delta
                del scratch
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
                                grad_flat[t0_idx:t1_idx] = probs_c.to(logits.dtype)
                                del probs_c, toks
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
                            }
                            if active_moe_blocks:
                                ckpt_payload["moe_accum"] = moe_accum
                            if _save_partial_ckpt(ckpt_path, ckpt_payload):
                                last_ckpt_rows = rows_done
                                last_ckpt_t = now_mono
                                print(
                                    f" -- [yaqa_fast] Saved partial checkpoint "
                                    f"{ckpt_path.name} at row {rows_done}/{total_rows}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    r += 1
            finally:
                cur_row_w[0] = None
                for h in hooks:
                    h.remove()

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
            ) -> str:
                cnt = max(1, _tok_counts[key])
                tensors = {
                    "hout": (_hout_packed[key] / float(cnt)).contiguous(),
                    "hout_diag": (_hout_diag[key] / float(cnt)).contiguous(),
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
            del hout_packed, hout_diag, d_buffers, tok_counts, out_dims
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
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="RAM-safe YAQA Hessian collector & linear blender")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="RAM-auto-batched host d-buffered Hout collection")
    p_col.add_argument("-m", "--model-dir", required=True)
    p_col.add_argument("-c", "--cal-data", required=True)
    p_col.add_argument("-o", "--out-dir", required=True)
    p_col.add_argument("-d", "--devices", default="0,1,2,3")
    p_col.add_argument("-rv", "--reserve-vram", default="auto")
    p_col.add_argument("-r", "--rows", type=int, default=128)
    p_col.add_argument("-cc", "--cols", type=int, default=2048)
    p_col.add_argument("--flush-rows", type=int, default=16)
    p_col.add_argument("--ckpt-every-rows", type=int, default=32)
    p_col.add_argument("--ckpt-min-interval-s", type=float, default=300.0)
    p_col.add_argument("--max-ram-gb", type=float, default=None)
    p_col.add_argument("--no-resume", action="store_true", default=False)
    p_col.add_argument("-n", "--samples", type=int, default=1)
    p_col.add_argument("-t", "--temperature", type=float, default=1.0)
    p_col.add_argument("--seed", type=int, default=0)
    p_col.add_argument("--tf32", action="store_true", default=True)
    p_col.add_argument("--no-grad-ckpt", action="store_true", default=False)
    p_col.add_argument("--logit-chunk-tokens", type=int, default=256)
    p_col.add_argument("--include-gdn-in-hout", action="store_true", default=False)
    p_col.add_argument("--collect-moe-experts", action="store_true", default=False)
    p_col.add_argument("--expert-gateup-full-hout", action="store_true", default=False)
    p_col.add_argument("--expert-shrink-tau", type=float, default=32.0)
    p_col.add_argument("--model-key-prefix", default=None)
    p_col.add_argument("--backend", choices=("auto", "hf", "exl3"), default="auto")

    p_mix = sub.add_parser("mix", help="Linearly blend two unweighted YAQA Hessian directories")
    p_mix.add_argument("--a", required=True)
    p_mix.add_argument("--wa", type=float, default=0.85)
    p_mix.add_argument("--b", required=True)
    p_mix.add_argument("--wb", type=float, default=0.15)
    p_mix.add_argument("-o", "--out-dir", required=True)
    p_mix.add_argument("--workers", type=int, default=8)

    args = parser.parse_args()
    if args.cmd == "collect":
        devs = [int(x) for x in args.devices.split(",")]
        rv_str = str(args.reserve_vram).strip().lower()
        rvs = None if rv_str in ("", "auto") else [float(x) for x in rv_str.split(",")]
        collect_yaqa_1pass(
            args.model_dir,
            args.cal_data,
            args.out_dir,
            devices=devs,
            reserve_vram=rvs,
            rows=args.rows,
            cols=args.cols,
            flush_rows=args.flush_rows,
            ckpt_every_rows=int(args.ckpt_every_rows),
            ckpt_min_interval_s=float(args.ckpt_min_interval_s),
            samples=args.samples,
            temperature=args.temperature,
            seed=args.seed,
            tf32=args.tf32,
            grad_ckpt=not bool(args.no_grad_ckpt),
            logit_chunk_tokens=int(args.logit_chunk_tokens),
            max_ram_gb=args.max_ram_gb,
            resume=not bool(args.no_resume),
            skip_gdn_in_hout=not bool(args.include_gdn_in_hout),
            collect_moe_experts=bool(args.collect_moe_experts),
            expert_gateup_full_hout=bool(args.expert_gateup_full_hout),
            expert_shrink_tau=float(args.expert_shrink_tau),
            model_key_prefix=args.model_key_prefix,
            backend=str(args.backend),
        )
    elif args.cmd == "mix":
        n = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(
            f" -- [yaqa_fast] Blended {n} Hessian files into {args.out_dir}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    _cli()
