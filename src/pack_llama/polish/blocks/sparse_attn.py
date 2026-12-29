"""Differentiable Query-Sparse Attention (QSA) and lightweight indexer blocks."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear_attn import _apply_partial_rope, _rms_norm_fp32


class Qwen4QSAIndexerLite(nn.Module):
    """No-grad QSA block-selection mask generator matching exllamav3 modules/qsa_indexer.py."""

    def __init__(
        self,
        n_heads: int,
        head_dim: int,
        token_budget: int,
        compress_ratio: int,
        rms_eps: float,
        index_qk_proj: nn.Module,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.token_budget = int(token_budget)
        self.compress_ratio = int(compress_ratio)
        self.block_topk = max(1, self.token_budget // max(1, self.compress_ratio))
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.rms_eps = float(rms_eps)
        self.index_qk_proj = index_qk_proj
        self.q_norm_w: torch.Tensor
        self.k_norm_w: torch.Tensor
        self.register_buffer("q_norm_w", q_norm_w.detach().float().clone(), persistent=False)
        self.register_buffer("k_norm_w", k_norm_w.detach().float().clone(), persistent=False)

    @property
    def sparse_threshold(self) -> int:
        return int(self.token_budget) + max(0, int(self.compress_ratio) - 1)

    @torch.no_grad()
    def compute_token_mask(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Compute causal sparse attention boolean mask [B, 1, S, S] (True = may attend)."""
        bsz, seq_len, _ = x.shape
        cr = self.compress_ratio
        dk = self.head_dim
        qk = self.index_qk_proj(x.detach())
        q_raw, k_raw = qk.split([self.n_heads * dk, dk], dim=-1)
        q_idx = _rms_norm_fp32(
            q_raw.reshape(bsz, seq_len, self.n_heads, dk),
            self.q_norm_w,
            self.rms_eps,
            constant_bias=1.0,
        )
        q_idx = _apply_partial_rope(q_idx, cos, sin)

        nb = seq_len // cr
        abs_pos = torch.arange(seq_len, device=x.device)
        kv_pos = torch.arange(seq_len, device=x.device)
        nb_q = (abs_pos + 1) // cr
        mask = (kv_pos.unsqueeze(0) >= nb_q.unsqueeze(1) * cr) & (
            kv_pos.unsqueeze(0) <= abs_pos.unsqueeze(1)
        )
        mask = mask.unsqueeze(0).expand(bsz, -1, -1).contiguous()

        if nb > 0:
            pooled = k_raw[:, : nb * cr].view(bsz, nb, cr, dk).float().mean(dim=2)
            pooled = _rms_norm_fp32(pooled, self.k_norm_w, self.rms_eps, constant_bias=1.0)
            starts = torch.arange(0, nb * cr, cr, device=x.device)
            pooled = _apply_partial_rope(pooled, cos[starts], sin[starts])
            scores = torch.einsum("bshd,bnd->bshn", q_idx.float(), pooled.float())
            scores = F.relu(scores).sum(dim=2) * self.scale
            block_j = torch.arange(nb, device=x.device)
            scores = scores.masked_fill(block_j.unsqueeze(0) >= nb_q.unsqueeze(1), float("-inf"))
            k_sel = min(self.block_topk, nb)
            sel = scores.topk(k_sel, dim=-1).indices
            block_mask = torch.zeros((bsz, seq_len, nb), dtype=torch.bool, device=x.device)
            block_mask.scatter_(-1, sel, True)
            token_sel = block_mask.repeat_interleave(cr, dim=-1)
            if token_sel.shape[-1] < seq_len:
                token_sel = F.pad(token_sel, (0, seq_len - token_sel.shape[-1]))
            else:
                token_sel = token_sel[..., :seq_len]
            mask = mask | (token_sel & (kv_pos.view(1, 1, -1) <= abs_pos.view(1, -1, 1)))
        return mask.unsqueeze(1)


class Qwen4QSAAttentionLayer(nn.Module):
    """Differentiable QSA full-attention layer with per-head interleaved Q/G gating."""

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        q_proj: nn.Module,
        k_proj: nn.Module,
        v_proj: nn.Module,
        o_proj: nn.Module,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        *,
        qsa_indexer: Qwen4QSAIndexerLite | None = None,
        sparse_threshold: int = 2051,
    ) -> None:
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rms_eps = float(rms_eps)
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm_w = nn.Parameter(q_norm_w.detach().float().reshape(-1).clone())
        self.k_norm_w = nn.Parameter(k_norm_w.detach().float().reshape(-1).clone())
        self.qsa_indexer = qsa_indexer
        self.sparse_threshold = int(sparse_threshold)
        self.last_used_sparse = False

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qg = self.q_proj(x)
        q_raw, g_raw = torch.chunk(
            qg.view(bsz, seq_len, self.num_q_heads, 2 * self.head_dim), 2, dim=-1
        )
        k_raw = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = _rms_norm_fp32(q_raw, self.q_norm_w, self.rms_eps, constant_bias=1.0)
        k = _rms_norm_fp32(k_raw, self.k_norm_w, self.rms_eps, constant_bias=1.0)
        if cos is not None and sin is not None:
            q = _apply_partial_rope(q, cos, sin)
            k = _apply_partial_rope(k, cos, sin)

        qt = q.transpose(1, 2)  # [B, Hq, S, Dh]
        kt = k.transpose(1, 2)  # [B, Hkv, S, Dh]
        vt = v.float().transpose(1, 2)  # [B, Hkv, S, Dh]

        if self.num_kv_heads != self.num_q_heads:
            rep = self.num_q_heads // self.num_kv_heads
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)

        use_sparse = (
            self.qsa_indexer is not None
            and cos is not None
            and sin is not None
            and seq_len > self.sparse_threshold
        )
        self.last_used_sparse = bool(use_sparse)
        if use_sparse and self.qsa_indexer is not None and cos is not None and sin is not None:
            attn_mask = self.qsa_indexer.compute_token_mask(x, cos, sin)
            o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_mask, is_causal=False)
        else:
            o = F.scaled_dot_product_attention(qt, kt, vt, is_causal=True)

        o = o.transpose(1, 2).reshape(bsz, seq_len, self.num_q_heads * self.head_dim)
        o = o * torch.sigmoid(g_raw.float().reshape(bsz, seq_len, self.num_q_heads * self.head_dim))
        return self.o_proj(o.to(x.dtype))
