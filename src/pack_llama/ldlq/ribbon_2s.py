"""Zero-sync Triton staircase ribbon-buffered 2-sided LDLQ solver."""

from __future__ import annotations

import os
from typing import Any

import torch

from .push_2d import _ldlq_2hess_2d_push
from .unrotate import _antidiag_gather_perm, _antidiag_scatter_de, _quantize_tiles_into


def _is_diagonal_lout(L_out: torch.Tensor) -> bool:
    """Return True iff every off-diagonal element of 2D `L_out` is identically zero."""
    if L_out.ndim != 2 or L_out.shape[0] != L_out.shape[1]:
        return False
    if L_out.numel() == 0:
        return True
    if not bool(L_out.any().item()):
        return True
    return bool((L_out.count_nonzero() == L_out.diagonal().count_nonzero()).item())


def _ldlq_1sided_diag_lout(
    weight: torch.Tensor,
    Lk: torch.Tensor,
    quant_args: dict[str, Any],
    pb: Any,
    *,
    quant_mod: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact row-by-row 1-sided LDLQ fast-path when `L_out` is strictly diagonal (`Ln == I`).

    Skips `G = E @ L_out'` and `G_rib` completely and quantizes all `tiles_n` columns
    per tile row in a single wide batch while propagating `L_in` feedback identically.
    """
    device = Lk.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16

    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
    E = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    F_row = torch.zeros((16, size_n), dtype=torch.float32, device=device)
    row_sum = torch.empty((16, size_n), dtype=torch.float32, device=device)
    tiles_perm_buf = torch.empty((tiles_n, 256), dtype=torch.float32, device=device)
    qw_unperm_buf = torch.empty((tiles_n, 256), dtype=weight.dtype, device=device)

    perm = quant_mod.tensor_core_perm(device).contiguous()
    perm_i = quant_mod.tensor_core_perm_i(device).contiguous()

    for step_idx, a in enumerate(range(tiles_k - 1, -1, -1)):
        r0, r1 = a * 16, (a + 1) * 16
        w_row = weight[r0:r1, :]
        if a < tiles_k - 1:
            torch.mm(Lk[r1:, r0:r1].T, E[r1:, :], out=F_row)
            torch.add(w_row, F_row, out=row_sum)
            row_tiles = row_sum.view(16, tiles_n, 16).permute(1, 0, 2).reshape(tiles_n, 256)
        else:
            row_tiles = w_row.view(16, tiles_n, 16).permute(1, 0, 2).reshape(tiles_n, 256)

        torch.index_select(row_tiles, 1, perm, out=tiles_perm_buf)
        quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles_perm_buf, quant_args)
        torch.index_select(quant_w.contiguous(), 1, perm_i, out=qw_unperm_buf)
        qw_2d = qw_unperm_buf.view(tiles_n, 16, 16).permute(1, 0, 2).reshape(16, size_n)
        weight_q[r0:r1, :] = qw_2d
        encoded[a, :] = quant_i
        if a > 0:
            torch.sub(w_row, qw_2d, out=E[r0:r1, :])

        if pb and step_idx % 4 == 0:
            pb.update(min(tiles_k, step_idx))

    return weight_q, encoded


def ribbon_ldlq_2hess(
    weight: torch.Tensor,
    L_in: torch.Tensor,
    L_out: torch.Tensor,
    quant_args: dict[str, Any],
    pb: Any = None,
    *,
    quant_mod: Any,
    ribbon_width: int = 16,
    use_diag_fastpath: bool = True,
    use_triton_antidiag: bool = True,
    use_2d_push: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ribbon-buffered 2-factor LDLQ matching stock EXL3 `ldlq_2hess` bit-for-bit.

    Separates `G = E @ L_out'` and `F = L_in'^T @ G` across ribbons of `M` anti-diagonals
    so outer updates run as BLAS-3 GEMMs (`O(K N^2 + K^2 N)`) and intra-ribbon feedback
    stays L2-resident with zero `.item()` host syncs. When `L_out` is strictly diagonal,
    automatically dispatches to the exact row-by-row 1-sided fast-path.
    Uses the zero-sync Triton staircase path by default. Opt in to the 2D super-tile
    `B x B` anti-diagonal `S = A + C` push path with `PACK_LLAMA_ENABLE_2D_PUSH=1` or
    `use_2d_push=True`.
    """
    size_k, size_n = weight.shape
    assert size_k % 16 == 0 and size_n % 16 == 0
    tiles_k, tiles_n = size_k // 16, size_n // 16

    devices = quant_args["devices"]
    use_cuda = L_in.device.type == "cuda"
    stream_ctx: Any
    if use_cuda:
        for d in devices:
            torch.cuda.synchronize(d)
        stream_dev = L_in.device.index if L_in.device.index is not None else devices[0]
        stream_ctx = torch.cuda.stream(quant_mod.get_quant_stream(stream_dev))
    else:
        from contextlib import nullcontext

        stream_ctx = nullcontext()

    enable_2d = (
        (
            os.environ.get("PACK_LLAMA_ENABLE_2D_PUSH") == "1"
            and os.environ.get("PACK_LLAMA_NO_2D_PUSH") != "1"
        )
        if use_2d_push is None
        else bool(use_2d_push)
    )

    with stream_ctx:
        device = L_in.device
        weight = weight.to(device).contiguous()
        M = max(1, min(int(ribbon_width), tiles_k, tiles_n))

        # In-place diagonal save/restore avoids cloning full (K, K) and (N, N) factor matrices.
        diag_k = L_in.diagonal().clone()
        L_in.diagonal().fill_(1.0)
        diag_n: torch.Tensor | None = None
        same_factor = L_out is L_in
        try:
            if use_diag_fastpath and _is_diagonal_lout(L_out):
                weight_q, encoded = _ldlq_1sided_diag_lout(
                    weight, L_in, quant_args, pb, quant_mod=quant_mod
                )
            else:
                if not same_factor:
                    diag_n = L_out.diagonal().clone()
                    L_out.diagonal().fill_(1.0)
                if enable_2d:
                    weight_q, encoded = _ldlq_2hess_2d_push(
                        weight,
                        L_in,
                        L_out,
                        quant_args,
                        pb,
                        quant_mod=quant_mod,
                        super_tile_b=M,
                    )
                else:
                    Lk = L_in
                    Ln = L_out
                    G = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
                    weight_q = torch.zeros_like(weight)
                    E_rib = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
                    F_ext = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
                    G_rib = torch.zeros((tiles_k, M, 16, 16), dtype=torch.float32, device=device)
                    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)

                    t_max = min(tiles_k, tiles_n)
                    tiles_perm_buf = torch.empty((t_max, 256), dtype=torch.float32, device=device)
                    tiles_tmp_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
                    fb_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
                    dE_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
                    qw_tmp_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
                    quant_w_buf = torch.empty((t_max, 256), dtype=torch.float32, device=device)
                    quant_i_buf = torch.empty((t_max, 256), dtype=torch.short, device=device)
                    upd_flat = torch.empty((t_max * 256 * M,), dtype=torch.float32, device=device)

                    perm = quant_mod.tensor_core_perm(device).contiguous()
                    perm_i = quant_mod.tensor_core_perm_i(device).contiguous()

                    Lk_band = torch.zeros((tiles_k, M, 16, 16), dtype=torch.float32, device=device)
                    Ln_band = torch.zeros((tiles_n, M, 16, 16), dtype=torch.float32, device=device)
                    Lk4 = Lk.view(tiles_k, 16, tiles_k, 16)
                    Ln4 = Ln.view(tiles_n, 16, tiles_n, 16)
                    for r in range(M):
                        idx_k = torch.arange(tiles_k - r, device=device)
                        Lk_band[idx_k, r] = Lk4[idx_k + r, :, idx_k, :].transpose(-1, -2)
                        idx_n = torch.arange(r, tiles_n, device=device)
                        Ln_band[idx_n, r] = Ln4[idx_n, :, idx_n - r, :]

                    ar_tk = torch.arange(tiles_k, device=device)
                    ar_m = torch.arange(M, device=device)
                    steps = tiles_k + tiles_n - 1
                    step_idx = 0

                    for s_hi in range(steps - 1, -1, -M):
                        s_lo = max(0, s_hi - M + 1)

                        if s_hi < steps - 1:
                            c_min_all = max(0, s_lo - (tiles_k - 1))
                            c_max_all = min(tiles_n - 1, s_hi)
                            for c0 in range(c_min_all, c_max_all + 1, M):
                                c1 = min(c_max_all + 1, c0 + M)
                                a0 = max(0, s_lo - (c1 - 1))
                                a1 = min(tiles_k, s_hi - c0 + 1)
                                if a0 < a1:
                                    r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                                    torch.mm(
                                        Lk[r0:, r0:r1].T, G[r0:, k0:k1], out=F_ext[r0:r1, k0:k1]
                                    )

                        G_rib.zero_()
                        for u, s in enumerate(range(s_hi, s_lo - 1, -1)):
                            a_min = max(0, s - (tiles_n - 1))
                            a_max = min(tiles_k - 1, s)
                            a = ar_tk[a_min : a_max + 1]
                            c = s - a
                            T = a_max - a_min + 1

                            if u > 0:
                                cnt = u + 1
                                r_vec = ar_m[:cnt]
                                a_grid = (a.unsqueeze(1) + r_vec.unsqueeze(0)).clamp(
                                    max=tiles_k - 1
                                )
                                u_grid = (u - r_vec).unsqueeze(0).expand(T, cnt)
                                L_win = (
                                    Lk_band[a_min : a_max + 1, :cnt]
                                    .permute(0, 2, 1, 3)
                                    .reshape(T, 16, 16 * cnt)
                                )
                                G_win = G_rib[a_grid, u_grid].reshape(T, 16 * cnt, 16)
                                fb_rib: torch.Tensor | None = torch.bmm(
                                    L_win, G_win, out=fb_buf[:T]
                                )
                            else:
                                fb_rib = None

                            tiles_perm = _antidiag_gather_perm(
                                weight,
                                F_ext,
                                fb_rib,
                                perm,
                                a,
                                c,
                                a_min,
                                s,
                                T,
                                tiles_perm_buf,
                                tiles_tmp_buf,
                                use_triton=use_triton_antidiag,
                            )
                            quant_w, quant_i = _quantize_tiles_into(
                                tiles_perm, quant_args, quant_w_buf, quant_i_buf, quant_mod
                            )

                            rem = s - s_lo
                            dE = _antidiag_scatter_de(
                                weight,
                                weight_q,
                                E_rib,
                                encoded,
                                quant_w,
                                quant_i,
                                perm_i,
                                a,
                                c,
                                a_min,
                                s,
                                T,
                                dE_buf,
                                qw_tmp_buf,
                                write_de_buf=rem > 0,
                                use_triton=use_triton_antidiag,
                            )

                            if rem > 0:
                                w_len = rem + 1
                                Ln_win = (
                                    Ln_band[c, :w_len]
                                    .permute(0, 2, 1, 3)
                                    .reshape(T, 16, 16 * w_len)
                                )
                                upd_out = upd_flat[: T * 256 * w_len].view(T, 16, 16 * w_len)
                                torch.bmm(dE, Ln_win, out=upd_out)
                                G_rib[a_min : a_max + 1, u : u + w_len].add_(
                                    upd_out.view(T, 16, w_len, 16).permute(0, 2, 1, 3)
                                )

                            if pb and step_idx % 4 == 0:
                                pb.update(min(tiles_k, step_idx * tiles_k // steps))
                            step_idx += 1

                        if s_lo > 0:
                            a_min_all = max(0, s_lo - (tiles_n - 1))
                            a_max_all = min(tiles_k - 1, s_hi)
                            for a0 in range(a_min_all, a_max_all + 1, M):
                                a1 = min(a_max_all + 1, a0 + M)
                                c0 = max(0, s_lo - (a1 - 1))
                                c1 = min(tiles_n, s_hi - a0 + 1)
                                if c0 < c1:
                                    r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                                    G[r0:r1, :k1].addmm_(E_rib[r0:r1, k0:k1], Ln[k0:k1, :k1])
                                    E_rib[r0:r1, k0:k1].zero_()
        finally:
            L_in.diagonal().copy_(diag_k)
            if diag_n is not None:
                L_out.diagonal().copy_(diag_n)

        if use_cuda:
            for d in devices:
                torch.cuda.synchronize(d)

    return weight_q, encoded


ldlq_2hess_fast = ribbon_ldlq_2hess

__all__ = ["ldlq_2hess_fast", "ribbon_ldlq_2hess"]
