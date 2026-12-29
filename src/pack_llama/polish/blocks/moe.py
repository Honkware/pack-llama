"""Zero-sync grouped EXL3 MoE autograd, batched trellis reconstruction, and stacked svh modules."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..autograd import (
    _HAS_EXLLAMAV3_EXT,
    _fwht_128,
    exllamav3_ext,
)
from .hyper_residual import Qwen4DenseMLP
from .triton_kernels import _HAS_TRITON, triton_grouped_mm

_HAS_RECONSTRUCT_HAD_BATCH = bool(
    _HAS_EXLLAMAV3_EXT and hasattr(exllamav3_ext, "reconstruct_had_batch")
)
_GROUPED_MM_PROBE_CACHE: dict[tuple[int, torch.dtype], bool] = {}
_GROUPED_W_BUF_CACHE: dict[tuple[int, int, int, int], torch.Tensor] = {}
_GROUPED_W_SUB_BUF_CACHE: dict[tuple[int, int, int, int, int], torch.Tensor] = {}


def _probe_torch_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    """Probe once per (device, dtype) whether torch._grouped_mm runs accurately."""
    if device.type != "cuda" or not hasattr(torch, "_grouped_mm"):
        return False
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, dtype)
    cached = _GROUPED_MM_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        a = torch.randn((4, 128), device=device, dtype=dtype) * 0.1
        b = torch.randn((2, 128, 128), device=device, dtype=dtype) * 0.1
        offs = torch.tensor([2, 4], device=device, dtype=torch.int32)
        got = torch._grouped_mm(a, b, offs=offs)
        ref = torch.cat((a[:2] @ b[0], a[2:4] @ b[1]), dim=0)
        ok = bool(
            got.shape == ref.shape
            and torch.allclose(got.float(), ref.float(), atol=5e-2, rtol=5e-2)
        )
    except Exception:
        ok = False
    _GROUPED_MM_PROBE_CACHE[key] = ok
    return ok


def grouped_mm_dispatch(
    a_2d: torch.Tensor,
    b_3d: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Dispatch grouped GEMM: torch._grouped_mm -> Triton -> PyTorch CPU/fallback loop."""
    if a_2d.ndim != 2 or b_3d.ndim != 3:
        raise ValueError(f"Expected a_2d [M, K] and b_3d [E, K, N], got {a_2d.shape}, {b_3d.shape}")
    m_dim, _k_dim = int(a_2d.shape[0]), int(a_2d.shape[1])
    e_dim, _, n_dim = int(b_3d.shape[0]), int(b_3d.shape[1]), int(b_3d.shape[2])
    if m_dim == 0 or e_dim == 0:
        return a_2d.new_zeros((m_dim, n_dim))

    if (
        a_2d.is_cuda
        and a_2d.dtype == b_3d.dtype
        and _probe_torch_grouped_mm(a_2d.device, a_2d.dtype)
    ):
        offs_i32 = offs.to(device=a_2d.device, dtype=torch.int32).contiguous()
        return torch._grouped_mm(a_2d, b_3d, offs=offs_i32)

    if a_2d.is_cuda and _HAS_TRITON and a_2d.dtype in (torch.float16, torch.bfloat16):
        return triton_grouped_mm(a_2d, b_3d, offs)

    ends = offs.detach().cpu().tolist()
    b_in = b_3d if b_3d.dtype == a_2d.dtype else b_3d.to(a_2d.dtype)
    chunks: list[torch.Tensor] = []
    start = 0
    for e_idx, end_raw in enumerate(ends):
        end = int(end_raw)
        if end > start:
            chunks.append(a_2d[start:end] @ b_in[e_idx])
        start = end
    if not chunks:
        return a_2d.new_zeros((m_dim, n_dim))
    if len(chunks) == 1 and chunks[0].shape[0] == m_dim:
        return chunks[0]
    return torch.cat(chunks, dim=0)


def _get_grouped_w_buf(
    device: torch.device,
    num_experts: int,
    k_dim: int,
    n_dim: int,
) -> torch.Tensor:
    """Shared [E, K, N] FP16 scratch buffer reused across MoE layers."""
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, int(num_experts), int(k_dim), int(n_dim))
    buf = _GROUPED_W_BUF_CACHE.get(key)
    if buf is None or buf.device != device:
        buf = torch.empty((num_experts, k_dim, n_dim), dtype=torch.float16, device=device)
        _GROUPED_W_BUF_CACHE[key] = buf
    return buf


def _get_grouped_w_sub_buf(
    device: torch.device,
    min_experts: int,
    k_dim: int,
    n_dim: int,
) -> torch.Tensor:
    """Reusable [B_max, K, N] FP16 scratch buffer shared across bitrate groups."""
    dev_idx = device.index if device.index is not None else 0
    tid = threading.get_ident()
    stream_id = (
        int(torch.cuda.current_stream(device).cuda_stream)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0
    )
    key = (dev_idx, tid, stream_id, int(k_dim), int(n_dim))
    buf = _GROUPED_W_SUB_BUF_CACHE.get(key)
    if buf is None or buf.device != device or buf.shape[0] < int(min_experts):
        buf = torch.empty((int(min_experts), k_dim, n_dim), dtype=torch.float16, device=device)
        _GROUPED_W_SUB_BUF_CACHE[key] = buf
    return buf


@dataclass(slots=True)
class _BitrateGroup:
    k_bits: float
    mcg: bool
    mul1: bool
    expert_ids: torch.Tensor
    packed_ptrs: torch.Tensor
    suh_ptrs: torch.Tensor
    ones_n_ptrs: torch.Tensor
    is_identity: bool


@dataclass(slots=True)
class _GroupedProjectionMeta:
    num_experts: int
    k_dim: int
    n_dim: int
    use_ext: bool
    is_rotated: bool
    groups: list[_BitrateGroup]
    trellis_refs: list[torch.Tensor]
    ones_n_buf: torch.Tensor | None
    w_unit_3d: torch.Tensor | None


def _build_svh_row_ptrs(
    svh_f16: torch.Tensor, expert_ids: torch.Tensor, n_dim: int
) -> torch.Tensor:
    base_ptr = int(svh_f16.data_ptr())
    row_bytes = int(n_dim) * 2
    if expert_ids.device.type == "cpu":
        ptrs = base_ptr + expert_ids.to(torch.int64) * row_bytes
        return ptrs.to(device=svh_f16.device, dtype=torch.int64).contiguous()
    return (base_ptr + expert_ids.to(torch.int64) * row_bytes).contiguous()


def _reconstruct_grouped_weights(
    meta: _GroupedProjectionMeta,
    svh_f16: torch.Tensor,
    *,
    use_unit_svh: bool,
    ext_mod: Any = None,
) -> torch.Tensor:
    """Reconstruct [E, K, N] FP16 weights via reconstruct_had_batch grouped by (k_bits, mcg, mul1)."""
    ext = ext_mod if ext_mod is not None else exllamav3_ext
    if ext is None or not hasattr(ext, "reconstruct_had_batch"):
        raise RuntimeError("exllamav3_ext.reconstruct_had_batch is not available")
    w_buf = _get_grouped_w_buf(svh_f16.device, meta.num_experts, meta.k_dim, meta.n_dim)
    if len(meta.groups) == 1 and meta.groups[0].is_identity:
        grp = meta.groups[0]
        svh_ptrs = (
            grp.ones_n_ptrs
            if use_unit_svh
            else _build_svh_row_ptrs(svh_f16, grp.expert_ids, meta.n_dim)
        )
        ext.reconstruct_had_batch(
            w_buf,
            grp.packed_ptrs,
            grp.suh_ptrs,
            svh_ptrs,
            float(grp.k_bits),
            bool(grp.mcg),
            bool(grp.mul1),
        )
        return w_buf

    max_b_g = max((int(grp.expert_ids.numel()) for grp in meta.groups), default=0)
    if max_b_g <= 0:
        return w_buf
    w_sub_buf = _get_grouped_w_sub_buf(svh_f16.device, max_b_g, meta.k_dim, meta.n_dim)

    for grp in meta.groups:
        b_g = int(grp.expert_ids.numel())
        if b_g == 0:
            continue
        w_sub = w_sub_buf[:b_g]
        svh_ptrs = (
            grp.ones_n_ptrs
            if use_unit_svh
            else _build_svh_row_ptrs(svh_f16, grp.expert_ids, meta.n_dim)
        )
        ext.reconstruct_had_batch(
            w_sub,
            grp.packed_ptrs,
            grp.suh_ptrs,
            svh_ptrs,
            float(grp.k_bits),
            bool(grp.mcg),
            bool(grp.mul1),
        )
        w_buf.index_copy_(0, grp.expert_ids, w_sub)
    return w_buf


class EXL3GroupedLinearAutograd(torch.autograd.Function):
    """Zero-sync grouped EXL3 linear with stacked [E, N] trainable svh and frozen suh."""

    @staticmethod
    def forward(
        ctx: Any,
        x_sorted: torch.Tensor,
        sorted_e: torch.Tensor,
        offs: torch.Tensor,
        suh_f16: torch.Tensor,
        svh: torch.Tensor,
        meta: _GroupedProjectionMeta,
    ) -> torch.Tensor:
        svh_f16 = svh.detach().contiguous().half()
        if meta.use_ext:
            w_full = _reconstruct_grouped_weights(meta, svh_f16, use_unit_svh=False)
            x_in = x_sorted.detach().to(torch.float16).contiguous()
            y_out = grouped_mm_dispatch(x_in, w_full, offs).to(x_sorted.dtype)
            w_had_saved: torch.Tensor | None = None
        else:
            assert meta.w_unit_3d is not None
            if meta.is_rotated:
                w_rot = meta.w_unit_3d.to(torch.float32)
                w_had_t = torch.stack(
                    [_fwht_128(_fwht_128(w_rot[e]).T).T for e in range(meta.num_experts)],
                    dim=0,
                )
            else:
                w_had_t = meta.w_unit_3d.to(torch.float32)
            w_full = (suh_f16.to(torch.float32).unsqueeze(-1) * w_had_t) * svh_f16.to(
                torch.float32
            ).unsqueeze(1)
            y_out = grouped_mm_dispatch(x_sorted.detach().to(torch.float32), w_full, offs).to(
                x_sorted.dtype
            )
            w_had_saved = w_had_t

        ctx.save_for_backward(x_sorted, sorted_e, offs, suh_f16, svh_f16)
        ctx.meta = meta
        ctx.w_had_saved = w_had_saved
        ctx.svh_dtype = svh.dtype
        return y_out

    @staticmethod
    def backward(ctx: Any, dy_sorted: torch.Tensor):
        x_sorted, sorted_e, offs, suh_f16, svh_f16 = ctx.saved_tensors
        meta: _GroupedProjectionMeta = ctx.meta
        need_dx = bool(ctx.needs_input_grad[0])
        need_svh = bool(ctx.needs_input_grad[4])
        if not (need_dx or need_svh):
            return (None, None, None, None, None, None)

        e_cnt = meta.num_experts
        n_dim = meta.n_dim
        dev = x_sorted.device
        idx_e = sorted_e.to(device=dev, dtype=torch.long)

        if meta.use_ext:
            # Fuse frozen suh directly into reconstruct_had_batch by passing unit svh.
            # Keep w_suh in its reconstructed FP16 dtype to avoid an [E, K, N] bank copy.
            w_suh = _reconstruct_grouped_weights(meta, svh_f16, use_unit_svh=True)
            work_dt = w_suh.dtype
            w_work = w_suh
            dsvh_out: torch.Tensor | None = None
            if need_svh:
                u_sorted = grouped_mm_dispatch(x_sorted.detach().to(work_dt), w_work, offs)
                dsvh_acc = torch.zeros((e_cnt, n_dim), dtype=torch.float32, device=dev)
                if u_sorted.shape[0] > 0:
                    dsvh_acc.index_add_(0, idx_e, dy_sorted.detach().float() * u_sorted.float())
                dsvh_out = dsvh_acc.to(ctx.svh_dtype)
            dx_out: torch.Tensor | None = None
            if need_dx:
                if dy_sorted.shape[0] == 0:
                    dx_out = torch.zeros_like(x_sorted)
                else:
                    svh_row = svh_f16.float().index_select(0, idx_e)
                    dy_s = (dy_sorted.detach().float() * svh_row).to(work_dt)
                    dx_out = grouped_mm_dispatch(dy_s, w_work.transpose(1, 2), offs).to(
                        x_sorted.dtype
                    )
            return (dx_out, None, None, None, dsvh_out, None)

        w_had_t = ctx.w_had_saved
        assert w_had_t is not None
        w_suh_32 = suh_f16.to(torch.float32).unsqueeze(-1) * w_had_t
        dsvh_out = None
        if need_svh:
            u_sorted = grouped_mm_dispatch(x_sorted.detach().to(torch.float32), w_suh_32, offs)
            dsvh_acc = torch.zeros((e_cnt, n_dim), dtype=torch.float32, device=dev)
            if u_sorted.shape[0] > 0:
                dsvh_acc.index_add_(0, idx_e, dy_sorted.detach().float() * u_sorted.float())
            dsvh_out = dsvh_acc.to(ctx.svh_dtype)
        dx_out = None
        if need_dx:
            if dy_sorted.shape[0] == 0:
                dx_out = torch.zeros_like(x_sorted)
            else:
                svh_row = svh_f16.to(torch.float32).index_select(0, idx_e)
                dy_s = dy_sorted.detach().float() * svh_row
                dx_out = grouped_mm_dispatch(dy_s, w_suh_32.transpose(1, 2), offs).to(
                    x_sorted.dtype
                )
        return (dx_out, None, None, None, dsvh_out, None)


class EXL3GroupedProjection(nn.Module):
    """Stacked [E, N] trainable svh projection backed by EXL3GroupedLinearAutograd."""

    def __init__(
        self,
        trellis_list: Sequence[torch.Tensor],
        svh_list: Sequence[torch.Tensor],
        suh_list: Sequence[torch.Tensor],
        k_bits_list: Sequence[float] | None = None,
        mcg_list: Sequence[bool] | None = None,
        mul1_list: Sequence[bool] | None = None,
        *,
        is_rotated: bool = True,
        row_keys: Sequence[str] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        num_experts = len(trellis_list)
        if num_experts == 0 or len(svh_list) != num_experts or len(suh_list) != num_experts:
            raise ValueError("trellis_list, svh_list, and suh_list must have equal non-zero length")
        target_dev = torch.device(device) if device is not None else trellis_list[0].device

        is_packed = all(t.ndim == 3 and t.dtype == torch.int16 for t in trellis_list)
        k_dim = int(trellis_list[0].shape[0]) * 16 if is_packed else int(trellis_list[0].shape[0])
        n_dim = int(trellis_list[0].shape[1]) * 16 if is_packed else int(trellis_list[0].shape[1])
        use_ext = bool(is_packed and _HAS_RECONSTRUCT_HAD_BATCH and target_dev.type == "cuda")

        svh_stack = torch.stack(
            [s.detach().to(device=target_dev, dtype=torch.float32) for s in svh_list], dim=0
        )
        suh_stack = torch.stack(
            [s.detach().to(device=target_dev, dtype=torch.float16) for s in suh_list], dim=0
        )
        self.svh_base: torch.Tensor
        self.suh_f16: torch.Tensor
        self.register_buffer("svh_base", svh_stack.clone(), persistent=False)
        self.svh_delta = nn.Parameter(torch.zeros_like(self.svh_base))
        self.register_buffer("suh_f16", suh_stack.contiguous(), persistent=False)
        self.row_keys: tuple[str, ...] | None = tuple(row_keys) if row_keys is not None else None

        trellis_refs: list[torch.Tensor] = [
            t.detach().to(device=target_dev).contiguous() for t in trellis_list
        ]
        groups: list[_BitrateGroup] = []
        ones_n_buf: torch.Tensor | None = None
        w_unit_3d: torch.Tensor | None = None

        if is_packed:
            ones_n_buf = torch.ones((n_dim,), dtype=torch.float16, device=target_dev)
            ones_ptr = int(ones_n_buf.data_ptr())
            buckets: dict[tuple[float, bool, bool], list[int]] = {}
            for e_idx, t_ref in enumerate(trellis_refs):
                kb = (
                    float(k_bits_list[e_idx])
                    if k_bits_list is not None
                    else float(t_ref.shape[2]) / 16.0
                )
                mcg = bool(mcg_list[e_idx]) if mcg_list is not None else False
                mul1 = bool(mul1_list[e_idx]) if mul1_list is not None else True
                buckets.setdefault((kb, mcg, mul1), []).append(e_idx)

            for (kb, mcg, mul1), e_ids in buckets.items():
                e_tensor = torch.tensor(e_ids, dtype=torch.long, device=target_dev)
                packed_ptrs = torch.tensor(
                    [int(trellis_refs[i].data_ptr()) for i in e_ids],
                    dtype=torch.int64,
                    device=target_dev,
                )
                suh_base_ptr = int(self.suh_f16.data_ptr())
                suh_row_bytes = k_dim * 2
                suh_ptrs = torch.tensor(
                    [suh_base_ptr + i * suh_row_bytes for i in e_ids],
                    dtype=torch.int64,
                    device=target_dev,
                )
                ones_ptrs = torch.full(
                    (len(e_ids),), ones_ptr, dtype=torch.int64, device=target_dev
                )
                is_id = len(buckets) == 1 and e_ids == list(range(num_experts))
                groups.append(
                    _BitrateGroup(
                        k_bits=kb,
                        mcg=mcg,
                        mul1=mul1,
                        expert_ids=e_tensor,
                        packed_ptrs=packed_ptrs,
                        suh_ptrs=suh_ptrs,
                        ones_n_ptrs=ones_ptrs,
                        is_identity=is_id,
                    )
                )
        else:
            w_unit_3d = torch.stack([t.to(torch.float32) for t in trellis_refs], dim=0)

        self._meta = _GroupedProjectionMeta(
            num_experts=num_experts,
            k_dim=k_dim,
            n_dim=n_dim,
            use_ext=use_ext,
            is_rotated=bool(is_rotated),
            groups=groups,
            trellis_refs=trellis_refs,
            ones_n_buf=ones_n_buf,
            w_unit_3d=w_unit_3d,
        )

    def effective_svh(self) -> torch.Tensor:
        return self.svh_base * (1.0 + self.svh_delta)

    def forward(
        self,
        x_sorted: torch.Tensor,
        sorted_e: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        return EXL3GroupedLinearAutograd.apply(
            x_sorted,
            sorted_e,
            offs,
            self.suh_f16,
            self.effective_svh(),
            self._meta,
        )


class Qwen4GroupedMoEExperts(nn.Module):
    """Zero-sync grouped SwiGLU MoE expert bank backed by EXL3GroupedProjection."""

    def __init__(
        self,
        gate_proj: EXL3GroupedProjection,
        up_proj: EXL3GroupedProjection,
        down_proj: EXL3GroupedProjection,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(
        self,
        x_sorted: torch.Tensor,
        sorted_e: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        gate = self.gate_proj(x_sorted, sorted_e, offs)
        up = self.up_proj(x_sorted, sorted_e, offs)
        act = F.silu(gate.float()).to(x_sorted.dtype) * up
        return self.down_proj(act, sorted_e, offs)


class Qwen4MoEMLP(nn.Module):  # generic sparse MoE block
    """Sparse active-expert BlockSparseMLP with frozen FP32 router and gated shared expert."""

    def __init__(
        self,
        router_w: torch.Tensor,
        top_k: int,
        experts: Sequence[Qwen4DenseMLP] = (),
        *,
        shared_expert: Qwen4DenseMLP | None = None,
        shared_expert_gate_w: torch.Tensor | None = None,
        grouped_experts: Qwen4GroupedMoEExperts | None = None,
    ) -> None:
        super().__init__()
        self.router_w: torch.Tensor
        self.register_buffer("router_w", router_w.detach().float().clone(), persistent=False)
        self.top_k = int(top_k)
        self.experts = nn.ModuleList(experts)
        self.grouped_experts = grouped_experts
        self.shared_expert = shared_expert
        if shared_expert_gate_w is not None:
            self.register_buffer(
                "shared_expert_gate_w",
                shared_expert_gate_w.detach().float().clone(),
                persistent=False,
            )
        else:
            self.shared_expert_gate_w: torch.Tensor | None = None
        self.last_active_experts: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        x_flat = x.reshape(-1, hidden)
        num_tok = x_flat.shape[0]
        num_experts = (
            int(self.grouped_experts.gate_proj._meta.num_experts)
            if self.grouped_experts is not None
            else len(self.experts)
        )

        k_eff = min(self.top_k, num_experts)
        logits = F.linear(x_flat.float(), self.router_w.float())
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=k_eff, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # Single GPU sort + single bincount replaces 256x torch.where syncs per layer.
        flat_e = topk_idx.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e.index_select(0, order)
        counts_t = torch.bincount(sorted_e, minlength=num_experts)
        tok_order = order // k_eff
        x_sorted = x_flat.index_select(0, tok_order)

        if self.grouped_experts is not None:
            # Zero-sync path: keep offs on device and avoid .tolist().
            offs = torch.cumsum(counts_t, dim=0, dtype=torch.int32)
            y_all = self.grouped_experts(x_sorted, sorted_e, offs).float()
            self.last_active_experts = num_experts
            w_sorted = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
            out = torch.zeros((num_tok, hidden), dtype=torch.float32, device=x.device).index_add(
                0, tok_order, y_all * w_sorted
            )
        else:
            counts = counts_t.tolist()
            y_chunks: list[torch.Tensor] = []
            active_count = 0
            offset = 0
            for e_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                active_count += 1
                x_e = x_sorted.narrow(0, offset, cnt)
                y_chunks.append(self.experts[e_id](x_e).float())
                offset += cnt
            self.last_active_experts = active_count

            if y_chunks:
                y_all = torch.cat(y_chunks, dim=0)
                w_sorted = topk_w.reshape(-1).index_select(0, order).unsqueeze(-1)
                out = torch.zeros(
                    (num_tok, hidden), dtype=torch.float32, device=x.device
                ).index_add(0, tok_order, y_all * w_sorted)
            else:
                out = torch.zeros((num_tok, hidden), dtype=torch.float32, device=x.device)

        if self.shared_expert is not None:
            sh = self.shared_expert(x_flat).float()
            if self.shared_expert_gate_w is not None:
                gate = torch.sigmoid(F.linear(x_flat.float(), self.shared_expert_gate_w.float()))
                sh = sh * gate
            out = out + sh

        return out.reshape(orig_shape).to(x.dtype)
