"""Token-tiled 3-GEMM Skewed-FKL lm_head and zero-sync hgemm_ex hooks with PyTorch fallbacks."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch

from .loss_stream import align_token_weights_for_batch, build_onq_weights


def _load_fast_ops() -> Any | None:
    """Lazily import Tier-1 `pack_llama.ldlq.fast_ops` when available."""
    try:
        return importlib.import_module("pack_llama.ldlq.fast_ops")
    except ImportError:
        return None


def get_tiled_fkl_kernel() -> Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None:
    """Return Tier-1 CUDA `tiled_skewed_fkl_lm_head` hook if exported, else None."""
    mod = _load_fast_ops()
    fn = getattr(mod, "tiled_skewed_fkl_lm_head", None) if mod is not None else None
    return fn if callable(fn) else None


def get_hgemm_ex_kernel() -> Callable[..., torch.Tensor] | None:
    """Return Tier-1 zero-sync `hgemm_ex` hook if exported, else None."""
    mod = _load_fast_ops()
    fn = getattr(mod, "hgemm_ex", None) if mod is not None else None
    return fn if callable(fn) else None


def get_prepare_fp16_async_kernel() -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """Return Tier-1 zero-sync `prepare_fp16_pow2_scale_async` hook if exported, else None."""
    mod = _load_fast_ops()
    fn = getattr(mod, "prepare_fp16_pow2_scale_async", None) if mod is not None else None
    return fn if callable(fn) else None


def compute_token_tile_size(
    vocab: int,
    *,
    token_tile: int = 512,
    max_vram_gib: float = 0.85,
) -> int:
    """Clamp token tile size so two [T_tile, V] FP32 logit buffers stay within `max_vram_gib`."""
    req = max(1, int(token_tile))
    v = max(1, int(vocab))
    budget_bytes = max(32 * 1024 * 1024, int(float(max_vram_gib) * (1024**3)))
    # Two FP32 logit tiles (student + teacher) plus softcap/prob scratch (~3x single tile).
    bytes_per_tok = 12 * v
    max_t = max(16, budget_bytes // max(1, bytes_per_tok))
    return max(1, min(req, int(max_t)))


def zero_sync_matmul_fp32(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    trans_b: bool = False,
    out: torch.Tensor | None = None,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Compute a @ b (or a @ b.T) in FP32 via zero-sync `hgemm_ex` when available, else PyTorch."""
    if use_cuda_kernel and a.is_cuda and b.is_cuda and b.dtype in (torch.float16, torch.bfloat16):
        hgemm_fn = get_hgemm_ex_kernel()
        prep_fn = get_prepare_fp16_async_kernel()
        if hgemm_fn is not None:
            if b.dtype == torch.float16 and prep_fn is not None:
                a_f16, scale_dev = prep_fn(a)
                return hgemm_fn(
                    a_f16,
                    b,
                    out,
                    trans_a=False,
                    trans_b=trans_b,
                    alpha_dev=scale_dev,
                    beta=0.0,
                )
            a_cast = a if a.dtype == b.dtype else a.to(b.dtype)
            return hgemm_fn(
                a_cast,
                b,
                out,
                trans_a=False,
                trans_b=trans_b,
                alpha=1.0,
                beta=0.0,
            )

    if a.is_cuda and b.dtype in (torch.float16, torch.bfloat16):
        a_tc = a if a.dtype == b.dtype else a.to(b.dtype)
        res = (a_tc @ (b.T if trans_b else b)).to(torch.float32)
        if out is not None and out.shape == res.shape and out.dtype == torch.float32:
            out.copy_(res)
            return out
        return res

    a32 = a if a.dtype == torch.float32 else a.to(torch.float32)
    b32 = b if b.dtype == torch.float32 else b.to(torch.float32)
    res = a32 @ (b32.T if trans_b else b32)
    if out is not None and out.shape == res.shape and out.dtype == torch.float32:
        out.copy_(res)
        return out
    return res


def _apply_logit_scaling(
    z_raw: torch.Tensor,
    *,
    out_mult: float,
    softcap: float,
    inv_t: float,
    need_jac: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    z = z_raw * out_mult if out_mult != 1.0 else z_raw
    jac: torch.Tensor | None = None
    if softcap > 0.0:
        t_val = torch.tanh(z / softcap)
        z = softcap * t_val
        if need_jac:
            jac = (1.0 - t_val * t_val) * (out_mult * inv_t)
    if inv_t != 1.0:
        z = z * inv_t
    return z, jac


def _tile_skewed_fkl_core(
    z_s: torch.Tensor,
    z_t: torch.Tensor,
    *,
    alpha: float,
    conf_gamma: float,
    jac_s: torch.Tensor | None,
    base_jac: float,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute per-token Skewed-FKL, confidence factor, and d(d_tok)/dz_raw on a single token tile."""
    eps = 1e-12
    log_q = torch.log_softmax(z_s, dim=-1)
    log_p = torch.log_softmax(z_t, dim=-1)
    p = torch.exp(log_p)

    if conf_gamma > 0.0:
        p_max = p.max(dim=-1).values
        c_tok = 1.0 + float(conf_gamma) * p_max
    else:
        c_tok = torch.ones((z_s.shape[0],), dtype=torch.float32, device=z_s.device)

    if alpha > 0.0:
        q = torch.exp(log_q)
        mix = (alpha * p + (1.0 - alpha) * q).clamp(min=eps)
        d_tok = (p * (log_p - torch.log(mix))).sum(dim=-1).clamp(min=0.0)
        if not need_grad:
            return d_tok, c_tok, None
        # Exact derivative: dD_alpha/dz_s = q * sum_j(r_j) - r, r_j = (1-a) * p_j * q_j / mix_j
        r = ((1.0 - alpha) * p * q) / mix
        s_r = r.sum(dim=-1, keepdim=True)
        g_z = q * s_r - r
    else:
        d_tok = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
        if not need_grad:
            return d_tok, c_tok, None
        q = torch.exp(log_q)
        g_z = q - p

    if jac_s is not None:
        g_z = g_z * jac_s
    elif base_jac != 1.0:
        g_z = g_z * base_jac
    return d_tok, c_tok, g_z


def run_token_tiled_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    token_tile: int = 512,
    max_vram_gib: float = 0.85,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    off_scale: float = 1.0,
    onq_weights: torch.Tensor | None = None,
    need_grad: bool = True,
    return_per_token: bool = False,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Token-tiled 3-GEMM Skewed-FKL lm_head (<0.9 GiB VRAM) with Tier-1 CUDA hook + PyTorch fallback."""
    if use_cuda_kernel and h_student.is_cuda:
        cuda_fn = get_tiled_fkl_kernel()
        if cuda_fn is not None:
            return cuda_fn(
                h_student,
                h_teacher,
                lm_head_weight,
                token_weights=token_weights,
                alpha=alpha,
                temperature=temperature,
                token_tile=token_tile,
                max_vram_gib=max_vram_gib,
                output_multiplier=output_multiplier,
                final_logit_softcapping=final_logit_softcapping,
                huber_delta=huber_delta,
                conf_gamma=conf_gamma,
                off_scale=off_scale,
                onq_weights=onq_weights,
                need_grad=need_grad,
                return_per_token=return_per_token,
            )

    d_model = int(h_student.shape[-1])
    hs = h_student.detach().reshape(-1, d_model)
    ht = h_teacher.detach().reshape(-1, d_model)
    if hs.shape != ht.shape:
        raise ValueError(f"h_student shape {tuple(hs.shape)} != h_teacher shape {tuple(ht.shape)}")

    w = lm_head_weight.detach().to(device=hs.device)
    if w.ndim != 2:
        raise ValueError(f"lm_head_weight must be 2D, got shape {tuple(w.shape)}")
    if w.shape[1] == d_model:
        w_transposed = False
    elif w.shape[0] == d_model:
        w_transposed = True
    else:
        raise ValueError(
            f"lm_head_weight shape {tuple(w.shape)} incompatible with hidden dim {d_model}"
        )

    n_tok = int(hs.shape[0])
    vocab = int(w.shape[1] if w_transposed else w.shape[0])
    if n_tok == 0:
        empty_tok = torch.empty((0,), dtype=torch.float32, device=hs.device)
        zero_loss = torch.zeros((), dtype=torch.float32, device=hs.device)
        zero_grad = (
            torch.zeros((0, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
        )
        return (empty_tok if return_per_token else zero_loss), zero_grad

    inv_t = 1.0 / max(float(temperature), 1e-6)
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    h_delta = float(huber_delta)
    c_gamma = max(0.0, float(conf_gamma))
    a = max(0.0, min(1.0 - 1e-7, float(alpha)))
    base_jac = out_mult * inv_t
    eff_off_scale = float(off_scale)

    t_step = compute_token_tile_size(vocab, token_tile=token_tile, max_vram_gib=max_vram_gib)

    wt_full: torch.Tensor | None = None
    off_denom = float(max(1, n_tok))
    if token_weights is not None:
        wt_full = token_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        off_denom = float(wt_full.sum().item())
    onq_full: torch.Tensor | None = (
        onq_weights.to(device=hs.device, dtype=torch.float32).reshape(-1)
        if onq_weights is not None
        else None
    )

    d_tok_out = (
        torch.empty((n_tok,), dtype=torch.float32, device=hs.device) if return_per_token else None
    )
    grad_h = torch.empty((n_tok, d_model), dtype=torch.float32, device=hs.device) if need_grad else None
    total_loss = torch.zeros((), dtype=torch.float32, device=hs.device)

    for t0 in range(0, n_tok, t_step):
        t1 = min(n_tok, t0 + t_step)
        hs_t = hs[t0:t1]
        ht_t = ht[t0:t1]

        # GEMM 1 & 2: full-vocab logits on the token tile [T_t, V].
        z_s_raw = zero_sync_matmul_fp32(
            hs_t, w, trans_b=not w_transposed, use_cuda_kernel=use_cuda_kernel
        )
        z_t_raw = zero_sync_matmul_fp32(
            ht_t, w, trans_b=not w_transposed, use_cuda_kernel=use_cuda_kernel
        )
        z_s, jac_s = _apply_logit_scaling(
            z_s_raw, out_mult=out_mult, softcap=softcap, inv_t=inv_t, need_jac=need_grad
        )
        z_t, _ = _apply_logit_scaling(
            z_t_raw, out_mult=out_mult, softcap=softcap, inv_t=inv_t, need_jac=False
        )
        del z_s_raw, z_t_raw

        d_tile, c_tile, g_z = _tile_skewed_fkl_core(
            z_s,
            z_t,
            alpha=a,
            conf_gamma=c_gamma,
            jac_s=jac_s,
            base_jac=base_jac,
            need_grad=need_grad,
        )
        del z_s, z_t, jac_s

        if return_per_token and d_tok_out is not None:
            d_tok_out[t0:t1] = d_tile
            continue

        w_tok = wt_full[t0:t1] * c_tile if wt_full is not None else c_tile
        if off_denom > 1e-12 and eff_off_scale != 0.0:
            scale_c = eff_off_scale / off_denom
            if h_delta > 0.0:
                loss_tile = scale_c * w_tok * h_delta * torch.log1p(d_tile / h_delta)
                tok_mult = scale_c * (w_tok / (1.0 + d_tile / h_delta))
            else:
                loss_tile = scale_c * w_tok * d_tile
                tok_mult = scale_c * w_tok
        else:
            loss_tile = torch.zeros_like(d_tile)
            tok_mult = torch.zeros_like(d_tile)

        if onq_full is not None:
            onq_t = onq_full[t0:t1]
            loss_tile = loss_tile + onq_t * d_tile
            tok_mult = tok_mult + onq_t

        total_loss = total_loss + loss_tile.sum()
        if need_grad and grad_h is not None and g_z is not None:
            # GEMM 3: backproject dL/dz_raw [T_t, V] -> dL/dh [T_t, D].
            g_z_scaled = g_z * tok_mult.unsqueeze(-1)
            grad_h[t0:t1] = zero_sync_matmul_fp32(
                g_z_scaled, w, trans_b=w_transposed, use_cuda_kernel=use_cuda_kernel
            )
            del g_z_scaled, g_z

    if return_per_token and d_tok_out is not None:
        return d_tok_out, None
    return total_loss, grad_h


class _TokenTiledSkewedFKLFn(torch.autograd.Function):
    """Differentiable token-tiled 3-GEMM Skewed-FKL with optional token weights and fused OnQ."""

    @staticmethod
    def forward(
        ctx: Any,
        h_student: torch.Tensor,
        h_teacher: torch.Tensor,
        lm_head_weight: torch.Tensor,
        token_weights: torch.Tensor | None,
        alpha: float = 0.1,
        temperature: float = 1.0,
        token_tile: int = 512,
        max_vram_gib: float = 0.85,
        output_multiplier: float = 1.0,
        final_logit_softcapping: float = 0.0,
        huber_delta: float = 0.0,
        conf_gamma: float = 0.0,
        onq_frac: float = 0.0,
        onq_weights: torch.Tensor | None = None,
        use_cuda_kernel: bool = True,
    ) -> torch.Tensor:
        orig_shape = h_student.shape
        d_model = int(orig_shape[-1])
        n_tok = int(h_student.numel() // max(1, d_model))
        wt = (
            align_token_weights_for_batch(token_weights, n_tok, h_student.device)
            if token_weights is not None
            else None
        )
        eff_onq_frac = max(0.0, min(1.0, float(onq_frac)))
        eff_onq_w: torch.Tensor | None = onq_weights
        if eff_onq_w is None and eff_onq_frac > 0.0:
            eff_onq_w = build_onq_weights(n_tok, eff_onq_frac, h_student.device, token_weights=wt)
        off_scale = (1.0 - eff_onq_frac) if eff_onq_frac > 0.0 else 1.0

        loss, grad_h = run_token_tiled_skewed_fkl(
            h_student,
            h_teacher,
            lm_head_weight,
            token_weights=wt,
            alpha=alpha,
            temperature=temperature,
            token_tile=token_tile,
            max_vram_gib=max_vram_gib,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            off_scale=off_scale,
            onq_weights=eff_onq_w,
            need_grad=True,
            return_per_token=False,
            use_cuda_kernel=use_cuda_kernel,
        )
        assert grad_h is not None
        ctx.save_for_backward(grad_h.reshape(orig_shape).to(h_student.dtype))
        return loss

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        return (
            grad_h * grad_out.to(grad_h.dtype),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def token_tiled_skewed_fkl(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    token_tile: int = 512,
    max_vram_gib: float = 0.85,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    onq_frac: float = 0.0,
    onq_weights: torch.Tensor | None = None,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Autograd-ready token-tiled 3-GEMM Skewed-FKL loss (<0.9 GiB VRAM at 8K context)."""
    return _TokenTiledSkewedFKLFn.apply(
        h_student,
        h_teacher,
        lm_head_weight,
        token_weights,
        alpha,
        temperature,
        token_tile,
        max_vram_gib,
        output_multiplier,
        final_logit_softcapping,
        huber_delta,
        conf_gamma,
        onq_frac,
        onq_weights,
        use_cuda_kernel,
    )


def student_head_tiled_skewed_fkl_backward(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    student_lm_head: torch.nn.Module,
    teacher_lm_head_weight: torch.Tensor,
    *,
    loss_scale: float = 1.0,
    token_weights: torch.Tensor | None = None,
    alpha: float = 0.1,
    temperature: float = 1.0,
    token_tile: int = 512,
    max_vram_gib: float = 0.85,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    huber_delta: float = 0.0,
    conf_gamma: float = 0.0,
    onq_frac: float = 0.0,
    onq_weights: torch.Tensor | None = None,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token-tiled Skewed-FKL differentiating through a quantized `student_lm_head` in <0.9 GiB VRAM.

    Accumulates scaled gradients directly into `student_lm_head` parameters tile-by-tile and returns
    `(unscaled_loss, scaled_grad_h)` so the caller can invoke `h_student.backward(scaled_grad_h)`.
    """
    orig_shape = h_student.shape
    d_model = int(orig_shape[-1])
    hs_det = h_student.detach().reshape(-1, d_model)
    ht_det = h_teacher.detach().reshape(-1, d_model)
    n_tok = int(hs_det.shape[0])
    w_t = teacher_lm_head_weight.detach().to(device=hs_det.device)
    w_transposed = w_t.shape[0] == d_model and w_t.shape[1] != d_model
    vocab = int(w_t.shape[1] if w_transposed else w_t.shape[0])

    if n_tok == 0:
        return (
            torch.zeros((), dtype=torch.float32, device=hs_det.device),
            torch.zeros_like(h_student),
        )

    wt = (
        align_token_weights_for_batch(token_weights, n_tok, hs_det.device)
        if token_weights is not None
        else None
    )
    eff_onq_frac = max(0.0, min(1.0, float(onq_frac)))
    eff_onq_w: torch.Tensor | None = onq_weights
    if eff_onq_w is None and eff_onq_frac > 0.0:
        eff_onq_w = build_onq_weights(n_tok, eff_onq_frac, hs_det.device, token_weights=wt)
    eff_off_scale = (1.0 - eff_onq_frac) if eff_onq_frac > 0.0 else 1.0
    off_denom = float(wt.sum().item()) if wt is not None else float(max(1, n_tok))

    inv_t = 1.0 / max(float(temperature), 1e-6)
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    h_delta = float(huber_delta)
    c_gamma = max(0.0, float(conf_gamma))
    a = max(0.0, min(1.0 - 1e-7, float(alpha)))
    base_jac = out_mult * inv_t

    # Use half tile size when differentiating through student_lm_head to keep autograd peak <0.9 GiB.
    t_step = max(16, compute_token_tile_size(vocab, token_tile=token_tile, max_vram_gib=max_vram_gib) // 2)
    grad_h = torch.zeros((n_tok, d_model), dtype=torch.float32, device=hs_det.device)
    total_loss = torch.zeros((), dtype=torch.float32, device=hs_det.device)
    head_params = [p for p in student_lm_head.parameters() if p.requires_grad]

    for t0 in range(0, n_tok, t_step):
        t1 = min(n_tok, t0 + t_step)
        with torch.no_grad():
            z_t_raw = zero_sync_matmul_fp32(
                ht_det[t0:t1], w_t, trans_b=not w_transposed, use_cuda_kernel=use_cuda_kernel
            )
            z_t, _ = _apply_logit_scaling(
                z_t_raw, out_mult=out_mult, softcap=softcap, inv_t=inv_t, need_jac=False
            )
            del z_t_raw

        hs_leaf = hs_det[t0:t1].clone().detach().requires_grad_(True)
        z_s_raw = student_lm_head(hs_leaf)
        if z_s_raw.shape[-1] != z_t.shape[-1]:
            # EXL3 pads lm_head.out_features to a 128-multiple; slice before grad so dummy rows stay inert.
            v_eff = min(int(z_s_raw.shape[-1]), int(z_t.shape[-1]))
            z_s_raw = z_s_raw[..., :v_eff]
            z_t = z_t[..., :v_eff]
        with torch.no_grad():
            z_s_f32 = z_s_raw.detach().to(torch.float32)
            z_s, jac_s = _apply_logit_scaling(
                z_s_f32, out_mult=out_mult, softcap=softcap, inv_t=inv_t, need_jac=True
            )
            d_tile, c_tile, g_z = _tile_skewed_fkl_core(
                z_s,
                z_t,
                alpha=a,
                conf_gamma=c_gamma,
                jac_s=jac_s,
                base_jac=base_jac,
                need_grad=True,
            )
            w_tok = wt[t0:t1] * c_tile if wt is not None else c_tile
            if off_denom > 1e-12 and eff_off_scale != 0.0:
                scale_c = eff_off_scale / off_denom
                if h_delta > 0.0:
                    loss_tile = scale_c * w_tok * h_delta * torch.log1p(d_tile / h_delta)
                    tok_mult = scale_c * (w_tok / (1.0 + d_tile / h_delta))
                else:
                    loss_tile = scale_c * w_tok * d_tile
                    tok_mult = scale_c * w_tok
            else:
                loss_tile = torch.zeros_like(d_tile)
                tok_mult = torch.zeros_like(d_tile)
            if eff_onq_w is not None:
                onq_t = eff_onq_w[t0:t1]
                loss_tile = loss_tile + onq_t * d_tile
                tok_mult = tok_mult + onq_t
            total_loss = total_loss + loss_tile.sum()
            assert g_z is not None
            g_z_in = (g_z * tok_mult.unsqueeze(-1) * float(loss_scale)).to(z_s_raw.dtype)
            del z_s_f32, z_s, z_t, jac_s, g_z

        grads = torch.autograd.grad(
            z_s_raw,
            [hs_leaf, *head_params],
            grad_outputs=g_z_in,
            allow_unused=True,
        )
        if grads[0] is not None:
            grad_h[t0:t1] = grads[0].detach().to(torch.float32)
        for p, gp in zip(head_params, grads[1:], strict=True):
            if gp is not None:
                if p.grad is None:
                    p.grad = gp.detach().clone()
                else:
                    p.grad.add_(gp.detach())
        del z_s_raw, g_z_in, grads, hs_leaf

    return total_loss, grad_h.reshape(orig_shape).to(h_student.dtype)


@torch.no_grad()
def eval_student_head_kl_per_token(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    student_lm_head: torch.nn.Module,
    teacher_lm_head_weight: torch.Tensor,
    *,
    token_tile: int = 512,
    max_vram_gib: float = 0.85,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """Exact per-token forward KL evaluating `student_lm_head(h_student)` vs `teacher_lm_head_weight`."""
    d_model = int(h_student.shape[-1])
    hs = h_student.detach().reshape(-1, d_model)
    ht = h_teacher.detach().reshape(-1, d_model)
    n_tok = int(hs.shape[0])
    w_t = teacher_lm_head_weight.detach().to(device=hs.device)
    w_transposed = w_t.shape[0] == d_model and w_t.shape[1] != d_model
    vocab = int(w_t.shape[1] if w_transposed else w_t.shape[0])
    if n_tok == 0:
        return torch.empty((0,), dtype=torch.float32, device=hs.device)

    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    t_step = compute_token_tile_size(vocab, token_tile=token_tile, max_vram_gib=max_vram_gib)
    d_out = torch.empty((n_tok,), dtype=torch.float32, device=hs.device)

    from ..core.pool import reference_precision

    with reference_precision():
        for t0 in range(0, n_tok, t_step):
            t1 = min(n_tok, t0 + t_step)
            z_s_raw = student_lm_head(hs[t0:t1]).to(torch.float32)
            z_t_raw = zero_sync_matmul_fp32(
                ht[t0:t1], w_t, trans_b=not w_transposed, use_cuda_kernel=use_cuda_kernel
            )
            if z_s_raw.shape[-1] != z_t_raw.shape[-1]:
                v_eff = min(int(z_s_raw.shape[-1]), int(z_t_raw.shape[-1]))
                z_s_raw = z_s_raw[..., :v_eff]
                z_t_raw = z_t_raw[..., :v_eff]
            z_s, _ = _apply_logit_scaling(
                z_s_raw, out_mult=out_mult, softcap=softcap, inv_t=1.0, need_jac=False
            )
            z_t, _ = _apply_logit_scaling(
                z_t_raw, out_mult=out_mult, softcap=softcap, inv_t=1.0, need_jac=False
            )
            d_tile, _, _ = _tile_skewed_fkl_core(
                z_s,
                z_t,
                alpha=0.0,
                conf_gamma=0.0,
                jac_s=None,
                base_jac=out_mult,
                need_grad=False,
            )
            d_out[t0:t1] = d_tile
    return d_out


__all__ = [
    "compute_token_tile_size",
    "eval_student_head_kl_per_token",
    "get_hgemm_ex_kernel",
    "get_prepare_fp16_async_kernel",
    "get_tiled_fkl_kernel",
    "run_token_tiled_skewed_fkl",
    "student_head_tiled_skewed_fkl_backward",
    "token_tiled_skewed_fkl",
    "zero_sync_matmul_fp32",
]
