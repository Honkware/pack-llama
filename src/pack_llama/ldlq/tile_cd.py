"""Parallel Post-Refit Global Tile Coordinate-Descent (`tile_cd_requant`).

Performs 2 cuBLAS GEMMs (`G = H_in @ E @ H_out`) + 1 curvature-weighted Viterbi wave
(`quantize_tiles_weighted`) on the top-10% error tiles with exact monotone quadratic
acceptance (`< 0.5 s/layer` on A100/H100).
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from .viterbi_ext import quantize_tiles_weighted

ENV_TILE_CD = "PACK_LLAMA_TILE_CD"


def _tile_cd_enabled() -> bool:
    raw = os.environ.get(ENV_TILE_CD)
    if raw is None:
        return True
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _apply_h_mat(
    x: torch.Tensor, h_in: torch.Tensor | None, h_out: torch.Tensor | None
) -> torch.Tensor:
    """Compute `H_in @ X @ H_out` supporting dense 2D, 1D diagonal, or None (identity)."""
    y = x
    if h_in is not None:
        y = (h_in @ y) if h_in.ndim == 2 else (h_in.unsqueeze(1) * y)
    if h_out is not None:
        y = (y @ h_out) if h_out.ndim == 2 else (y * h_out.unsqueeze(0))
    return y


def _extract_diag(h: torch.Tensor | None, size: int, device: torch.device) -> torch.Tensor:
    if h is None:
        return torch.ones((size,), dtype=torch.float32, device=device)
    if h.ndim == 2:
        return h.diagonal().to(device=device, dtype=torch.float32).clamp(min=1e-8)
    return h.reshape(-1).to(device=device, dtype=torch.float32).clamp(min=1e-8)


@torch.no_grad()
def tile_cd_requant(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    encoded: torch.Tensor,
    K: int,
    *,
    h_in: torch.Tensor | None = None,
    h_out: torch.Tensor | None = None,
    top_frac: float = 0.10,
    step_size: float = 1.0,
    accept_tol: float = 1e-12,
    mcg: bool = False,
    mul1: bool = True,
    perm: torch.Tensor | None = None,
    perm_i: torch.Tensor | None = None,
    use_wava: bool = True,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run one parallel post-refit global tile coordinate-descent requantization wave.

    Args:
        weight: Original `[K_dim, N_dim]` float32 weight matrix (multiples of 16).
        weight_q: Current quantized `[K_dim, N_dim]` float32 weight matrix.
        encoded: Current `[tiles_k, tiles_n, 256]` int16 EXL3 trellis indices.
        K: Integer bitrate in `1..8`.
        h_in: Optional input Hessian `[K_dim, K_dim]` or diagonal `[K_dim]`.
        h_out: Optional output Hessian `[N_dim, N_dim]` or diagonal `[N_dim]`.
        top_frac: Fraction of highest-error tiles to requantize (default `0.10`).
        step_size: Newton step multiplier (`0 < step_size <= 1.0`).
        accept_tol: Minimum strict quadratic objective decrease required to accept a tile.
        mcg: Use MCG codebook when `mul1=False`.
        mul1: Use stock `mul1` codebook.
        perm: Optional `[256]` int64 tile-element permutation (`tensor_core_perm`).
        perm_i: Optional `[256]` int64 inverse permutation (`tensor_core_perm_i`).
        use_wava: Enable WAVA 1-pass closed-ring early-accept inside Viterbi.
        force_fallback: Force PyTorch fallback for Viterbi.

    Returns:
        `(weight_q_new, encoded_new, stats)` with monotone global quadratic objective
        `tr((W_q_new - W)^T H_in (W_q_new - W) H_out) <= tr((W_q - W)^T H_in (W_q - W) H_out)`.
    """
    if not _tile_cd_enabled():
        return weight_q, encoded, {"disabled": True, "selected_tiles": 0, "accepted_tiles": 0}

    size_k, size_n = int(weight.shape[0]), int(weight.shape[1])
    if size_k % 16 != 0 or size_n % 16 != 0:
        raise ValueError(f"weight dims must be multiples of 16, got {(size_k, size_n)}")
    tiles_k, tiles_n = size_k // 16, size_n // 16
    total_tiles = tiles_k * tiles_n
    if total_tiles == 0 or top_frac <= 0.0:
        return weight_q, encoded, {"selected_tiles": 0, "accepted_tiles": 0}

    dev = weight.device
    w_f32 = weight.to(device=dev, dtype=torch.float32)
    wq_f32 = weight_q.to(device=dev, dtype=torch.float32)
    hin_f32 = h_in.to(device=dev, dtype=torch.float32) if h_in is not None else None
    hout_f32 = h_out.to(device=dev, dtype=torch.float32) if h_out is not None else None

    # 2 cuBLAS GEMMs: G = H_in @ E @ H_out where E = W_q - W.
    err = wq_f32 - w_f32
    grad = _apply_h_mat(err, hin_f32, hout_f32)
    obj_before = float((err * grad).sum().item())

    # Per-tile curvature error score [tiles_k, tiles_n].
    tile_err = (err * grad).view(tiles_k, 16, tiles_n, 16).sum(dim=(1, 3)).reshape(-1)
    k_sel = max(1, min(total_tiles, int(math.ceil(float(top_frac) * total_tiles))))
    _, top_idx = torch.topk(tile_err, k=k_sel, largest=True, sorted=False)

    tile_a = top_idx // tiles_n
    tile_c = top_idx % tiles_n

    d_in = _extract_diag(hin_f32, size_k, dev).view(tiles_k, 16)
    d_out = _extract_diag(hout_f32, size_n, dev).view(tiles_n, 16)

    wq_tiles = wq_f32.view(tiles_k, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(total_tiles, 16, 16)
    g_tiles = grad.view(tiles_k, 16, tiles_n, 16).permute(0, 2, 1, 3).reshape(total_tiles, 16, 16)

    sel_wq = wq_tiles[top_idx]  # [k_sel, 16, 16]
    sel_g = g_tiles[top_idx]  # [k_sel, 16, 16]
    sel_din = d_in[tile_a]  # [k_sel, 16]
    sel_dout = d_out[tile_c]  # [k_sel, 16]
    sel_denom = (sel_din.unsqueeze(2) * sel_dout.unsqueeze(1)).clamp(min=1e-8)

    # Diagonal-Hessian Newton target & sqrt(d_in * d_out) curvature weights.
    target_2d = sel_wq - float(step_size) * (sel_g / sel_denom)
    curv_2d = torch.sqrt(sel_denom)

    target_flat = target_2d.reshape(k_sel, 256)
    curv_flat = curv_2d.reshape(k_sel, 256)
    if perm is not None:
        p = perm.to(device=dev, dtype=torch.long)
        target_in = torch.index_select(target_flat, 1, p)
        curv_in = torch.index_select(curv_flat, 1, p)
    else:
        target_in = target_flat
        curv_in = curv_flat

    # 1 curvature-weighted Viterbi wave on selected tiles.
    cand_w_perm, cand_idx = quantize_tiles_weighted(
        target_in,
        K,
        tile_weights=curv_in,
        mcg=mcg,
        mul1=mul1,
        use_wava=use_wava,
        force_fallback=force_fallback,
    )
    if perm_i is not None:
        pi = perm_i.to(device=dev, dtype=torch.long)
        cand_w_2d = torch.index_select(cand_w_perm, 1, pi).reshape(k_sel, 16, 16)
    else:
        cand_w_2d = cand_w_perm.reshape(k_sel, 16, 16)

    # Exact per-tile quadratic delta: 2 <dW, G_tile> + <dW, H_in_blk @ dW @ H_out_blk>.
    dw = cand_w_2d - sel_wq  # [k_sel, 16, 16]
    lin_term = 2.0 * (dw * sel_g).sum(dim=(1, 2))
    if hin_f32 is not None and hin_f32.ndim == 2:
        hin_blks = hin_f32.view(tiles_k, 16, tiles_k, 16)[
            torch.arange(tiles_k, device=dev), :, torch.arange(tiles_k, device=dev), :
        ]
        tmp = torch.bmm(hin_blks[tile_a], dw)
    else:
        tmp = sel_din.unsqueeze(2) * dw
    if hout_f32 is not None and hout_f32.ndim == 2:
        hout_blks = hout_f32.view(tiles_n, 16, tiles_n, 16)[
            torch.arange(tiles_n, device=dev), :, torch.arange(tiles_n, device=dev), :
        ]
        quad_mat = torch.bmm(tmp, hout_blks[tile_c])
    else:
        quad_mat = tmp * sel_dout.unsqueeze(1)
    quad_term = (dw * quad_mat).sum(dim=(1, 2))
    delta_j = lin_term + quad_term

    accept_mask = delta_j < -float(accept_tol)
    accepted_cnt = int(accept_mask.sum().item())
    if accepted_cnt == 0:
        return (
            weight_q,
            encoded,
            {
                "selected_tiles": k_sel,
                "accepted_tiles": 0,
                "obj_before": obj_before,
                "obj_after": obj_before,
                "global_accepted": True,
            },
        )

    wq_new = wq_f32.clone()
    enc_new = encoded.clone()
    acc_pos = torch.nonzero(accept_mask, as_tuple=False).reshape(-1)
    acc_a = tile_a[acc_pos]
    acc_c = tile_c[acc_pos]
    wq_view = wq_new.view(tiles_k, 16, tiles_n, 16)
    for i in range(accepted_cnt):
        a_i = int(acc_a[i].item())
        c_i = int(acc_c[i].item())
        pos_i = int(acc_pos[i].item())
        wq_view[a_i, :, c_i, :] = cand_w_2d[pos_i]
        enc_new[a_i, c_i] = cand_idx[pos_i]

    # Global monotone guard (protects against off-diagonal cross-tile interference).
    err_new = wq_new - w_f32
    grad_new = _apply_h_mat(err_new, hin_f32, hout_f32)
    obj_after = float((err_new * grad_new).sum().item())
    if obj_after > obj_before:
        return (
            weight_q,
            encoded,
            {
                "selected_tiles": k_sel,
                "accepted_tiles": 0,
                "obj_before": obj_before,
                "obj_after": obj_before,
                "global_accepted": False,
            },
        )

    return (
        wq_new.to(dtype=weight_q.dtype),
        enc_new,
        {
            "selected_tiles": k_sel,
            "accepted_tiles": accepted_cnt,
            "obj_before": obj_before,
            "obj_after": obj_after,
            "global_accepted": True,
        },
    )


__all__ = [
    "ENV_TILE_CD",
    "tile_cd_requant",
]
