"""Pure-Python zero-compile Triton kernels and capability probes for Stage-5 polish."""

from __future__ import annotations

import importlib.util

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def polish_acceleration_status() -> dict[str, bool]:
    """Probe available CUDA, Triton, grouped-GEMM, and FLA autograd accelerators."""
    has_ext = False
    has_recon_batch = False
    has_hgemm_recon = False
    if importlib.util.find_spec("exllamav3_ext") is not None:
        try:
            import exllamav3_ext

            has_ext = hasattr(exllamav3_ext, "reconstruct_had_slice")
            has_recon_batch = hasattr(exllamav3_ext, "reconstruct_had_batch")
            has_hgemm_recon = hasattr(exllamav3_ext, "hgemm_recon")
        except Exception:
            has_ext = False
            has_recon_batch = False
            has_hgemm_recon = False

    has_fla = False
    if importlib.util.find_spec("fla") is not None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

            has_fla = True
        except Exception:
            has_fla = False

    return {
        "exllamav3_ext": has_ext,
        "reconstruct_had_batch": has_recon_batch,
        "hgemm_recon": has_hgemm_recon,
        "torch_grouped_mm": hasattr(torch, "_grouped_mm"),
        "triton": _HAS_TRITON,
        "fla_autograd": has_fla,
    }


if _HAS_TRITON:

    @triton.jit
    def _grouped_mm_kernel(
        a_ptr,
        b_ptr,
        offs_ptr,
        c_ptr,
        M,
        K,
        N,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_e = tl.program_id(0)
        pid_n = tl.program_id(1)

        prev_idx = tl.maximum(pid_e - 1, 0)
        row_start = tl.where(pid_e > 0, tl.load(offs_ptr + prev_idx), 0)
        row_end = tl.load(offs_ptr + pid_e)
        row_count = row_end - row_start
        if row_count <= 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        offs_k_init = tl.arange(0, BLOCK_K)
        n_tiles = (row_count + BLOCK_M - 1) // BLOCK_M
        b_base = b_ptr + pid_e * stride_be

        for mt in range(0, n_tiles):
            offs_m = row_start + mt * BLOCK_M + tl.arange(0, BLOCK_M)
            m_mask = (offs_m < row_end) & (offs_m < M)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

            k0 = 0
            while k0 < K:
                offs_k = k0 + offs_k_init
                k_mask = offs_k < K
                a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
                b_ptrs = b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
                a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                b_tile = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(a_tile, b_tile, acc)
                k0 += BLOCK_K

            c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
            tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    def triton_grouped_mm(
        a_2d: torch.Tensor,
        b_3d: torch.Tensor,
        offs: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Zero-sync grouped GEMM: a_2d [M, K] x b_3d [E, K, N] with cumulative int32 offs [E]."""
        if a_2d.ndim != 2 or b_3d.ndim != 3:
            raise ValueError(
                f"Expected a_2d [M, K] and b_3d [E, K, N], got {a_2d.shape}, {b_3d.shape}"
            )
        m_dim, k_dim = int(a_2d.shape[0]), int(a_2d.shape[1])
        e_dim, bk_dim, n_dim = int(b_3d.shape[0]), int(b_3d.shape[1]), int(b_3d.shape[2])
        if bk_dim != k_dim:
            raise ValueError(f"Inner dim mismatch: a_2d K={k_dim} vs b_3d K={bk_dim}")
        eff_dt = out_dtype or a_2d.dtype
        out = torch.empty((m_dim, n_dim), dtype=eff_dt, device=a_2d.device)
        if m_dim == 0 or e_dim == 0 or n_dim == 0 or k_dim == 0:
            if m_dim > 0 and n_dim > 0:
                out.zero_()
            return out

        a_in = a_2d if a_2d.is_contiguous() else a_2d.contiguous()
        b_in = b_3d if b_3d.dtype == a_in.dtype else b_3d.to(a_in.dtype)
        offs_in = offs.to(device=a_in.device, dtype=torch.int32).contiguous()

        block_m = 64
        block_n = 64
        block_k = 32
        grid = (e_dim, triton.cdiv(n_dim, block_n))
        _grouped_mm_kernel[grid](
            a_in,
            b_in,
            offs_in,
            out,
            m_dim,
            k_dim,
            n_dim,
            a_in.stride(0),
            a_in.stride(1),
            b_in.stride(0),
            b_in.stride(1),
            b_in.stride(2),
            out.stride(0),
            out.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=2,
        )
        return out

    @triton.jit
    def _skewed_fkl_pass2_kernel(
        ls_ptr,
        lt_ptr,
        lse_s_ptr,
        lse_t_ptr,
        jac_ptr,
        qj_ptr,
        qjr_ptr,
        d_tok_ptr,
        wdq_ptr,
        n_tok,
        c_dim,
        stride_ls_t,
        stride_ls_c,
        stride_lt_t,
        stride_lt_c,
        stride_j_t,
        stride_j_c,
        stride_qj_t,
        stride_qj_c,
        stride_qjr_t,
        stride_qjr_c,
        alpha,
        base_jac,
        eps,
        HAS_JAC: tl.constexpr,
        HAS_ALPHA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_tok:
            return
        lse_s = tl.load(lse_s_ptr + row).to(tl.float32)
        lse_t = tl.load(lse_t_ptr + row).to(tl.float32)
        d_acc = 0.0
        wdq_acc = 0.0

        c0 = 0
        while c0 < c_dim:
            offs_c = c0 + tl.arange(0, BLOCK_C)
            mask = offs_c < c_dim
            ls = tl.load(
                ls_ptr + row * stride_ls_t + offs_c * stride_ls_c, mask=mask, other=0.0
            ).to(tl.float32)
            lt = tl.load(
                lt_ptr + row * stride_lt_t + offs_c * stride_lt_c, mask=mask, other=0.0
            ).to(tl.float32)
            log_q = ls - lse_s
            log_p = lt - lse_t
            q = tl.exp(log_q)
            p = tl.exp(log_p)
            if HAS_JAC:
                jac = tl.load(
                    jac_ptr + row * stride_j_t + offs_c * stride_j_c, mask=mask, other=0.0
                ).to(tl.float32)
            else:
                jac = base_jac
            qj = q * jac

            if HAS_ALPHA:
                mix = tl.maximum(alpha * p + (1.0 - alpha) * q, eps)
                d_val = p * (log_p - tl.log(mix))
                r = (1.0 - alpha) * (p / mix)
                wdq_val = r * q
                qjr = qj * r
            else:
                d_val = p * (log_p - log_q)
                wdq_val = p
                qjr = p * jac

            d_acc += tl.sum(tl.where(mask, d_val, 0.0), axis=0)
            wdq_acc += tl.sum(tl.where(mask, wdq_val, 0.0), axis=0)
            tl.store(
                qj_ptr + row * stride_qj_t + offs_c * stride_qj_c,
                qj.to(qj_ptr.dtype.element_ty),
                mask=mask,
            )
            tl.store(
                qjr_ptr + row * stride_qjr_t + offs_c * stride_qjr_c,
                qjr.to(qjr_ptr.dtype.element_ty),
                mask=mask,
            )
            c0 += BLOCK_C

        tl.store(d_tok_ptr + row, d_acc)
        tl.store(wdq_ptr + row, wdq_acc)

    def triton_skewed_fkl_chunk_pass2(
        ls_c: torch.Tensor,
        lt_c: torch.Tensor,
        lse_s: torch.Tensor,
        lse_t: torch.Tensor,
        jac_s: torch.Tensor | None,
        alpha: float,
        base_jac: float,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused Pass-2 elementwise kernel for ChunkedSkewedFKL returning (qj, qjr, d_tok_c, wdq_c)."""
        n_tok, c_dim = int(ls_c.shape[0]), int(ls_c.shape[1])
        ls_in = ls_c.contiguous()
        lt_in = lt_c.contiguous()
        lse_s_in = lse_s.contiguous()
        lse_t_in = lse_t.contiguous()
        has_jac = jac_s is not None
        jac_in = jac_s.contiguous() if jac_s is not None else ls_in

        qj_out = torch.empty((n_tok, c_dim), dtype=out_dtype, device=ls_in.device)
        qjr_out = torch.empty((n_tok, c_dim), dtype=out_dtype, device=ls_in.device)
        d_tok_c = torch.empty((n_tok,), dtype=torch.float32, device=ls_in.device)
        wdq_c = torch.empty((n_tok,), dtype=torch.float32, device=ls_in.device)

        if n_tok > 0 and c_dim > 0:
            _skewed_fkl_pass2_kernel[(n_tok,)](
                ls_in,
                lt_in,
                lse_s_in,
                lse_t_in,
                jac_in,
                qj_out,
                qjr_out,
                d_tok_c,
                wdq_c,
                n_tok,
                c_dim,
                ls_in.stride(0),
                ls_in.stride(1),
                lt_in.stride(0),
                lt_in.stride(1),
                jac_in.stride(0),
                jac_in.stride(1),
                qj_out.stride(0),
                qj_out.stride(1),
                qjr_out.stride(0),
                qjr_out.stride(1),
                float(alpha),
                float(base_jac),
                float(eps),
                HAS_JAC=has_jac,
                HAS_ALPHA=(float(alpha) > 0.0),
                BLOCK_C=1024,
                num_warps=4,
            )
        else:
            d_tok_c.zero_()
            wdq_c.zero_()
        return qj_out, qjr_out, d_tok_c, wdq_c

else:

    def triton_grouped_mm(
        a_2d: torch.Tensor,
        b_3d: torch.Tensor,
        offs: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        _ = a_2d, b_3d, offs, out_dtype
        raise RuntimeError("Triton is not installed")

    def triton_skewed_fkl_chunk_pass2(
        ls_c: torch.Tensor,
        lt_c: torch.Tensor,
        lse_s: torch.Tensor,
        lse_t: torch.Tensor,
        jac_s: torch.Tensor | None,
        alpha: float,
        base_jac: float,
        eps: float,
        *,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _ = ls_c, lt_c, lse_s, lse_t, jac_s, alpha, base_jac, eps, out_dtype
        raise RuntimeError("Triton is not installed")
