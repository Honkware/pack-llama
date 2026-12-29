"""Pure-PyTorch differentiable Qwen4Exp MTP model for D=3 HSM distillation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Qwen4ExpMTPConfig:
    """Configuration for the Qwen4Exp single-block hyper-connection MTP draft head."""

    hidden_size: int = 2048
    hc_mult: int = 4
    hc_rank: int = 64
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    stream_tap: bool = True
    max_position_embeddings: int = 4096

    @classmethod
    def from_model_config(cls, config_source: Path | str | dict[str, Any]) -> Qwen4ExpMTPConfig:
        """Build Qwen4ExpMTPConfig from a HF config dict, config.json path, or model directory."""
        if isinstance(config_source, dict):
            raw = config_source
        else:
            p = Path(config_source)
            cfg_path = p / "config.json" if p.is_dir() else p
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        hidden = int(tc.get("hidden_size", 2048))
        hc_mult = int(tc.get("hc_count", tc.get("hc_mult", 4)))
        hc_rank = int(tc.get("hc_lowrank", tc.get("hc_rank", tc.get("input_mix_rank", 64))))
        num_q = int(tc.get("num_attention_heads", 16))
        num_kv = int(tc.get("num_key_value_heads", 2))
        head_dim = int(tc.get("head_dim", hidden // max(1, num_q)))

        rope_params = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if tc.get("rotary_dim") is not None:
            rotary_dim = int(tc["rotary_dim"])
        elif rope_params.get("rotary_dim") is not None:
            rotary_dim = int(rope_params["rotary_dim"])
        else:
            prf = float(
                tc.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 1.0))
            )
            rotary_dim = int(round(head_dim * prf))
        rotary_dim = max(0, min(head_dim, (rotary_dim // 2) * 2))

        rope_theta = float(tc.get("rope_theta", rope_params.get("rope_theta", 10_000_000.0)))
        rms_eps = float(tc.get("rms_norm_eps", 1e-6))
        num_experts = int(tc.get("num_experts", tc.get("num_local_experts", 256)))
        top_k = int(tc.get("num_experts_per_tok", 8))
        moe_interm = int(tc.get("moe_intermediate_size", tc.get("intermediate_size", 512)))
        shared_interm = int(tc.get("shared_expert_intermediate_size", moe_interm))

        return cls(
            hidden_size=hidden,
            hc_mult=hc_mult,
            hc_rank=hc_rank,
            num_attention_heads=num_q,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            rms_norm_eps=rms_eps,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_interm,
            shared_expert_intermediate_size=shared_interm,
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            stream_tap=bool(tc.get("mtp_stream_tap", True)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 4096)),
        )


def _fp16_clamp_ste(x: torch.Tensor) -> torch.Tensor:
    """Clamp to FP16 finite range with straight-through estimator for gradients."""
    clamped = x.clamp(-65504.0, 65504.0)
    return x + (clamped.to(torch.float16).to(x.dtype) - x).detach()


def _gemma_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dims: int | tuple[int, ...] = -1,
) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=dims, keepdim=True)
    return xf * torch.rsqrt(var + eps) * (1.0 + weight.float())


def _apply_partial_neox_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply partial NeoX RoPE on the first cos.shape[-1] dims of x (B, S, H, Dh)."""
    r = cos.shape[-1]
    if r == 0:
        return x
    x_rope = x[..., :r]
    x_pass = x[..., r:]
    half = r // 2
    rot = torch.cat((-x_rope[..., half:], x_rope[..., :half]), dim=-1)
    x_rot = x_rope * cos + rot * sin
    if x_pass.shape[-1] == 0:
        return x_rot
    return torch.cat((x_rot, x_pass), dim=-1)


def _build_rope_cos_sin(
    seq_len: int,
    rotary_dim: int,
    rope_theta: float,
    device: torch.device,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if rotary_dim == 0:
        empty = torch.empty((1, seq_len, 1, 0), dtype=torch.float32, device=device)
        return empty, empty
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, rotary_dim, 2, device=device, dtype=torch.float32) / rotary_dim)
    )
    if position_ids is None:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0)
    else:
        pos = position_ids.to(device=device, dtype=torch.float32)
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().unsqueeze(2), emb.sin().unsqueeze(2)


class Qwen4GatedResidual(nn.Module):
    """Differentiable reference matching exllamav3 GatedResidual._mix_ref."""

    def __init__(
        self,
        hc_mult: int,
        hidden_size: int,
        rank: int,
        rms_norm_eps: float,
        *,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.rank = rank
        self.rms_eps = rms_norm_eps
        self.use_combine = use_combine
        flat_dim = hc_mult * hidden_size

        self.hc_norm: Any = nn.Module()
        self.hc_norm.weight = nn.Parameter(torch.zeros(flat_dim))
        self.input_mix_weight_down = nn.Linear(flat_dim, rank, bias=False)
        self.input_mix_weight_up = nn.Linear(rank, flat_dim, bias=False)
        self.block_inject_weight: nn.Linear | None
        if use_combine:
            self.block_inject_weight = nn.Linear(flat_dim, hc_mult, bias=False)
        else:
            self.block_inject_weight = None

    def mix(self, streams: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Compute (post_gate (B, S, H) or None, mixed (B, S, D)) in FP32."""
        x = streams.float()
        norm_w = (1.0 + self.hc_norm.weight.float()).view(self.hc_mult, self.hidden_size)
        x_hat = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.rms_eps) * norm_w
        flat = x_hat.flatten(-2)
        t = F.silu(F.linear(flat, self.input_mix_weight_down.weight.float()) / float(self.hc_mult))
        g_mix = torch.sigmoid(F.linear(t, self.input_mix_weight_up.weight.float())).unflatten(
            -1, (self.hc_mult, self.hidden_size)
        )
        mixed = (g_mix * x_hat).mean(dim=-2)
        post = None
        if self.use_combine and self.block_inject_weight is not None:
            post = 2.0 * torch.sigmoid(
                F.linear(flat, self.block_inject_weight.weight.float()) / float(self.hc_mult)
            )
        return post, mixed

    def apply(  # type: ignore[override]
        self,
        streams: torch.Tensor,
        y: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        return streams.float() + post.unsqueeze(-1) * y.float().unsqueeze(-2)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        _, mixed = self.mix(streams)
        return mixed


class Qwen4FrozenIndexer(nn.Module):
    """Frozen placeholder holding QSA indexer weights for lossless checkpoint round-trip."""

    def __init__(self, cfg: Qwen4ExpMTPConfig) -> None:
        super().__init__()
        out_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
        self.index_qk_proj = nn.Linear(cfg.hidden_size, out_dim, bias=False)
        self.q_layernorm = nn.Module()
        self.q_layernorm.weight = nn.Parameter(torch.zeros(cfg.indexer_head_dim))
        self.k_layernorm = nn.Module()
        self.k_layernorm.weight = nn.Parameter(torch.zeros(cfg.indexer_head_dim))
        for p in self.parameters():
            p.requires_grad_(False)


class Qwen4QSAAttention(nn.Module):
    """Dense causal GQA attention with interleaved Q/G, QK RMSNorm (1+w), and partial NeoX RoPE."""

    def __init__(self, cfg: Qwen4ExpMTPConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.rotary_dim = cfg.rotary_dim
        self.rope_theta = cfg.rope_theta
        self.rms_eps = cfg.rms_norm_eps
        self.gqa_groups = max(1, self.num_q_heads // max(1, self.num_kv_heads))

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_q_heads * 2 * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, cfg.hidden_size, bias=False)

        self.q_norm: Any = nn.Module()
        self.q_norm.weight = nn.Parameter(torch.zeros(self.head_dim))
        self.k_norm: Any = nn.Module()
        self.k_norm.weight = nn.Parameter(torch.zeros(self.head_dim))

        # Frozen at init weights; dense causal SDPA is exact for S <= 2051.
        self.indexer = Qwen4FrozenIndexer(cfg)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if seq_len > 2051:
            raise ValueError(
                f"Qwen4QSAAttention dense causal fallback supports seq_len <= 2051, got {seq_len}"
            )

        qg = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q, g = torch.chunk(qg.view(bsz, seq_len, self.num_q_heads, 2 * self.head_dim), 2, dim=-1)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = _gemma_rms_norm(q, self.q_norm.weight, self.rms_eps, dims=-1)
        k = _gemma_rms_norm(k, self.k_norm.weight, self.rms_eps, dims=-1)

        cos, sin = _build_rope_cos_sin(
            seq_len,
            self.rotary_dim,
            self.rope_theta,
            q.device,
            position_ids=position_ids,
        )
        q = _apply_partial_neox_rope(q, cos, sin)
        k = _apply_partial_neox_rope(k, cos, sin)

        # Transpose to (B, H, S, Dh) for SDPA.
        q_sdpa = q.transpose(1, 2)
        k_sdpa = k.transpose(1, 2)
        v_sdpa = v.transpose(1, 2)
        if self.gqa_groups > 1:
            k_sdpa = k_sdpa.repeat_interleave(self.gqa_groups, dim=1)
            v_sdpa = v_sdpa.repeat_interleave(self.gqa_groups, dim=1)

        o = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa.to(q_sdpa.dtype),
            is_causal=True,
            scale=1.0 / math.sqrt(float(self.head_dim)),
        )
        o = o.transpose(1, 2).reshape(bsz, seq_len, self.num_q_heads * self.head_dim)
        gate = torch.sigmoid(g.reshape(bsz, seq_len, self.num_q_heads * self.head_dim).float())
        o_gated = (o.float() * gate).to(self.o_proj.weight.dtype)
        return self.o_proj(o_gated).float()


class Qwen4SharedMLP(nn.Module):
    """Dense SwiGLU shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        act = F.silu(self.gate_proj(x).float()) * self.up_proj(x).float()
        return self.down_proj(act.to(self.down_proj.weight.dtype)).float()


class Qwen4BlockSparseMLP(nn.Module):
    """FP32 router softmax -> top-k renormalized routed SwiGLU + sigmoid-gated shared MLP."""

    def __init__(self, cfg: Qwen4ExpMTPConfig) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.moe_interm = cfg.moe_intermediate_size
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok

        self.gate = nn.Linear(cfg.hidden_size, self.num_experts, bias=False)
        self.shared_expert_gate = nn.Linear(cfg.hidden_size, 1, bias=False)
        self.shared_expert = Qwen4SharedMLP(cfg.hidden_size, cfg.shared_expert_intermediate_size)

        # Stacked expert weights for efficient differentiable dispatch.
        self.expert_gate_weight = nn.Parameter(
            torch.empty(self.num_experts, self.moe_interm, cfg.hidden_size)
        )
        self.expert_up_weight = nn.Parameter(
            torch.empty(self.num_experts, self.moe_interm, cfg.hidden_size)
        )
        self.expert_down_weight = nn.Parameter(
            torch.empty(self.num_experts, cfg.hidden_size, self.moe_interm)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(float(max(1, self.hidden_size)))
        nn.init.uniform_(self.expert_gate_weight, -bound, bound)
        nn.init.uniform_(self.expert_up_weight, -bound, bound)
        bound_d = 1.0 / math.sqrt(float(max(1, self.moe_interm)))
        nn.init.uniform_(self.expert_down_weight, -bound_d, bound_d)

    def _forward_experts_grouped(
        self,
        x_flat: torch.Tensor,
        sorted_t: torch.Tensor,
        sorted_e: torch.Tensor,
        sorted_w: torch.Tensor,
    ) -> torch.Tensor:
        n_tok, dim = x_flat.shape
        grouped_mm_fn = getattr(F, "grouped_mm", None)
        mm_dtype = x_flat.dtype
        if (
            grouped_mm_fn is not None
            and (
                (x_flat.is_cuda and mm_dtype in (torch.bfloat16, torch.float16))
                or (not x_flat.is_cuda and mm_dtype in (torch.float32, torch.bfloat16))
            )
            and dim % 8 == 0
            and self.moe_interm % 8 == 0
        ):
            counts = torch.bincount(sorted_e, minlength=self.num_experts)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32).contiguous()
            x_sorted = x_flat.index_select(0, sorted_t).contiguous()
            wg = self.expert_gate_weight.to(mm_dtype).transpose(1, 2)
            wu = self.expert_up_weight.to(mm_dtype).transpose(1, 2)
            wd = self.expert_down_weight.to(mm_dtype).transpose(1, 2)
            g_out = grouped_mm_fn(x_sorted, wg, offs=offs)
            u_out = grouped_mm_fn(x_sorted, wu, offs=offs)
            act = F.silu(g_out) * u_out
            y_sorted = grouped_mm_fn(act, wd, offs=offs)
            routed_out = torch.zeros((n_tok, dim), dtype=torch.float32, device=x_flat.device)
            routed_out.index_add_(0, sorted_t, y_sorted.float() * sorted_w.unsqueeze(-1))
            return routed_out

        # Fallback loop preserving compute dtype (no forced FP32 weight casts).
        routed_out = torch.zeros((n_tok, dim), dtype=torch.float32, device=x_flat.device)
        unique_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
        counts_list = counts.tolist()
        unique_list = unique_e.tolist()
        offset = 0
        for e_id, cnt in zip(unique_list, counts_list, strict=True):
            t_idx = sorted_t[offset : offset + cnt]
            w_val = sorted_w[offset : offset + cnt].unsqueeze(-1)
            offset += cnt
            xe = x_flat.index_select(0, t_idx)
            wg_e = self.expert_gate_weight[e_id].to(xe.dtype)
            wu_e = self.expert_up_weight[e_id].to(xe.dtype)
            wd_e = self.expert_down_weight[e_id].to(xe.dtype)
            act = F.silu(F.linear(xe, wg_e)) * F.linear(xe, wu_e)
            ye = F.linear(act, wd_e)
            routed_out.index_add_(0, t_idx, ye.float() * w_val)
        return routed_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tok = x_flat.shape[0]

        # FP32 router softmax over all experts -> top-k -> renormalize.
        logits = F.linear(x_flat.float(), self.gate.weight.float())
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=min(self.top_k, self.num_experts), dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Match autocast compute dtype when active on CUDA to keep expert GEMMs on Tensor Cores.
        if x_flat.is_cuda and torch.is_autocast_enabled():
            mm_dtype = torch.get_autocast_gpu_dtype()
            x_routed = x_flat.to(mm_dtype)
        else:
            x_routed = x_flat

        flat_experts = topk_idx.reshape(-1)
        flat_weights = topk_w.reshape(-1)
        flat_tok = (
            torch.arange(n_tok, device=x.device)
            .unsqueeze(1)
            .expand(-1, topk_idx.shape[1])
            .reshape(-1)
        )
        order = torch.argsort(flat_experts)
        sorted_e = flat_experts[order]
        sorted_t = flat_tok[order]
        sorted_w = flat_weights[order]

        routed_out = self._forward_experts_grouped(x_routed, sorted_t, sorted_e, sorted_w)

        # Shared expert with FP32 sigmoid gate.
        shared_gate = torch.sigmoid(
            F.linear(x_flat.float(), self.shared_expert_gate.weight.float())
        )
        shared_out = self.shared_expert(x_flat.to(self.shared_expert.gate_proj.weight.dtype))
        out = routed_out + shared_gate * shared_out
        return out.view(bsz, seq_len, dim)


class Qwen4ExpMTPBlock(nn.Module):
    """Single Qwen4Exp decoder block with GatedResidual sites, QSA attention, and MoE."""

    def __init__(self, cfg: Qwen4ExpMTPConfig) -> None:
        super().__init__()
        self.attn_hyper_connection = Qwen4GatedResidual(
            cfg.hc_mult, cfg.hidden_size, cfg.hc_rank, cfg.rms_norm_eps, use_combine=True
        )
        self.mlp_hyper_connection = Qwen4GatedResidual(
            cfg.hc_mult, cfg.hidden_size, cfg.hc_rank, cfg.rms_norm_eps, use_combine=True
        )
        self.self_attn = Qwen4QSAAttention(cfg)
        self.mlp = Qwen4BlockSparseMLP(cfg)

    def forward(
        self,
        streams: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        post_a, mixed_a = self.attn_hyper_connection.mix(streams)
        assert post_a is not None
        attn_out = self.self_attn(
            mixed_a.to(self.self_attn.q_proj.weight.dtype),
            position_ids=position_ids,
        )
        streams = self.attn_hyper_connection.apply(streams, attn_out, post_a)

        post_m, mixed_m = self.mlp_hyper_connection.mix(streams)
        assert post_m is not None
        mlp_out = self.mlp(mixed_m.to(self.mlp.gate.weight.dtype))
        streams = self.mlp_hyper_connection.apply(streams, mlp_out, post_m)
        return streams


class Qwen4ExpMTPModel(nn.Module):
    """Differentiable Qwen4Exp MTP model supporting single-step and D=3 HSM rollout."""

    def __init__(self, cfg: Qwen4ExpMTPConfig) -> None:
        super().__init__()
        self.config = cfg
        flat_dim = cfg.hc_mult * cfg.hidden_size

        self.pre_fc_norm_hidden: Any = nn.Module()
        self.pre_fc_norm_hidden.weight = nn.Parameter(torch.zeros(flat_dim))
        self.pre_fc_norm_embedding: Any = nn.Module()
        self.pre_fc_norm_embedding.weight = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.fc_hidden = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.fc_embedding = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

        self.layers = nn.ModuleList([Qwen4ExpMTPBlock(cfg)])
        self.hyper_connection_mixer = Qwen4GatedResidual(
            cfg.hc_mult, cfg.hidden_size, cfg.hc_rank, cfg.rms_norm_eps, use_combine=False
        )

    def combine_inputs(self, hidden_stack: torch.Tensor, token_emb: torch.Tensor) -> torch.Tensor:
        """Combine (B, S, H*D) or (B, S, H, D) stream stack with (B, S, D) token embeddings."""
        bsz, seq_len = token_emb.shape[:2]
        h_dim = self.config.hidden_size
        h_mult = self.config.hc_mult

        stack = hidden_stack.float().view(bsz, seq_len, h_mult, h_dim)
        norm_w = (1.0 + self.pre_fc_norm_hidden.weight.float()).view(h_mult, h_dim)
        # GemmaRMSNorm over the full flattened hc_mult * hidden_size width: dim=(-2, -1).
        rms_inv = torch.rsqrt(
            stack.pow(2).mean(dim=(-2, -1), keepdim=True) + self.config.rms_norm_eps
        )
        normed_stack = stack * rms_inv * norm_w
        h_proj = self.fc_hidden(normed_stack.to(self.fc_hidden.weight.dtype)).float()

        e_norm = _gemma_rms_norm(
            token_emb,
            self.pre_fc_norm_embedding.weight,
            self.config.rms_norm_eps,
            dims=-1,
        )
        e_proj = self.fc_embedding(e_norm.to(self.fc_embedding.weight.dtype)).float()

        if self.config.stream_tap:
            return h_proj + e_proj.unsqueeze(-2)
        return (h_proj.mean(dim=-2) + e_proj).unsqueeze(-2).expand(-1, -1, h_mult, -1)

    def forward_stack(
        self,
        hidden_stack: torch.Tensor,
        token_emb: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one MTP step.

        Returns:
            stack_out: uncollapsed flattened stream stack (B, S, H*D) in FP32.
            collapsed: collapsed hidden state (B, S, D) in FP32 for lm_head.
        """
        streams = self.combine_inputs(hidden_stack, token_emb)
        streams = self.layers[0](streams, position_ids=position_ids)
        collapsed = self.hyper_connection_mixer(streams)
        stack_out = streams.flatten(-2)
        return stack_out, collapsed

    def forward(
        self,
        hidden_stack: torch.Tensor,
        token_emb: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_stack(hidden_stack, token_emb, position_ids=position_ids)

    def forward_hsm_depths(
        self,
        target_hc_stack: torch.Tensor,
        token_emb: torch.Tensor,
        *,
        depths: int = 3,
        p_mix: float = 0.5,
        position_ids: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        use_checkpoint: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Run D-step Hidden-State Mixing (HSM) rollout with right-shifted self-feedback.

        At step d=0, target_hc_stack feeds the draft block directly.
        At step d+1, the previous step's uncollapsed stack is right-shifted [0, h_0..S-2],
        passed through an FP16 clamp STE, and randomly mixed per token with
        target_hc_stack using Bernoulli(p_mix) (probability of keeping the predicted stack).

        Returns a list of (stack_out, collapsed) tuples of length ``depths``.
        """
        if depths < 1:
            raise ValueError(f"depths must be >= 1, got {depths}")
        outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        cur_stack = target_hc_stack.float()

        for d in range(depths):
            if d > 0:
                zeros = torch.zeros_like(cur_stack[:, :1, :])
                shifted_pred = torch.cat((zeros, cur_stack[:, :-1, :]), dim=1)
                shifted_pred = _fp16_clamp_ste(shifted_pred)
                if p_mix >= 1.0:
                    cur_stack = shifted_pred
                elif p_mix <= 0.0:
                    cur_stack = target_hc_stack.float()
                else:
                    bsz, seq_len, _ = cur_stack.shape
                    if generator is not None:
                        mask = (
                            torch.rand(
                                (bsz, seq_len, 1),
                                generator=generator,
                                device=cur_stack.device,
                                dtype=torch.float32,
                            )
                            < float(p_mix)
                        ).to(torch.float32)
                    else:
                        mask = (
                            torch.rand(
                                (bsz, seq_len, 1), device=cur_stack.device, dtype=torch.float32
                            )
                            < float(p_mix)
                        ).to(torch.float32)
                    cur_stack = mask * shifted_pred + (1.0 - mask) * target_hc_stack.float()

            if use_checkpoint and torch.is_grad_enabled():
                stack_out, collapsed = torch.utils.checkpoint.checkpoint(
                    self.forward_stack,
                    cur_stack,
                    token_emb,
                    position_ids,
                    use_reentrant=False,
                )
            else:
                stack_out, collapsed = self.forward_stack(
                    cur_stack, token_emb, position_ids=position_ids
                )
            outputs.append((stack_out, collapsed))
            cur_stack = stack_out

        return outputs

    def load_from_mtp_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> tuple[list[str], list[str]]:
        """Load weights from a checkpoint dict containing ``mtp.*`` keys.

        Supports both per-expert keys (``experts.{e}.{gate,up,down}_proj.weight``)
        and fused HF keys (``experts.gate_up_proj``, ``experts.down_proj``).
        """
        own = dict(self.named_parameters())
        loaded_keys: set[str] = set()
        used_src: set[str] = set()

        def _assign(dst_name: str, tensor: torch.Tensor, src_key: str) -> None:
            param = own[dst_name]
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"shape mismatch for {dst_name} from {src_key}: "
                    f"got {tuple(tensor.shape)}, expected {tuple(param.shape)}"
                )
            with torch.no_grad():
                param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded_keys.add(dst_name)
            used_src.add(src_key)

        for src_key, tensor in state_dict.items():
            if not src_key.startswith("mtp."):
                continue
            rel = src_key[len("mtp.") :]
            if rel in own:
                _assign(rel, tensor, src_key)

        # Handle per-expert weights.
        mlp: Any = self.layers[0].mlp
        prefix = "mtp.layers.0.mlp.experts."
        has_per_expert = False
        with torch.no_grad():
            for e_idx in range(self.config.num_experts):
                gk = f"{prefix}{e_idx}.gate_proj.weight"
                uk = f"{prefix}{e_idx}.up_proj.weight"
                dk = f"{prefix}{e_idx}.down_proj.weight"
                if gk in state_dict:
                    mlp.expert_gate_weight[e_idx].copy_(
                        state_dict[gk].to(
                            device=mlp.expert_gate_weight.device, dtype=mlp.expert_gate_weight.dtype
                        )
                    )
                    used_src.add(gk)
                    has_per_expert = True
                if uk in state_dict:
                    mlp.expert_up_weight[e_idx].copy_(
                        state_dict[uk].to(
                            device=mlp.expert_up_weight.device, dtype=mlp.expert_up_weight.dtype
                        )
                    )
                    used_src.add(uk)
                    has_per_expert = True
                if dk in state_dict:
                    mlp.expert_down_weight[e_idx].copy_(
                        state_dict[dk].to(
                            device=mlp.expert_down_weight.device, dtype=mlp.expert_down_weight.dtype
                        )
                    )
                    used_src.add(dk)
                    has_per_expert = True

        if has_per_expert:
            loaded_keys.update(
                {
                    "layers.0.mlp.expert_gate_weight",
                    "layers.0.mlp.expert_up_weight",
                    "layers.0.mlp.expert_down_weight",
                }
            )
        else:
            # Handle fused HF expert tensors: experts.gate_up_proj and experts.down_proj.
            gu_key = f"{prefix}gate_up_proj"
            dn_key = f"{prefix}down_proj"
            with torch.no_grad():
                if gu_key in state_dict:
                    gu = state_dict[gu_key]
                    if gu.ndim == 3 and gu.shape[0] == self.config.num_experts:
                        if gu.shape[1] == 2 * self.config.moe_intermediate_size:
                            g_t, u_t = torch.chunk(gu, 2, dim=1)
                        elif gu.shape[2] == 2 * self.config.moe_intermediate_size:
                            g_t, u_t = torch.chunk(gu, 2, dim=2)
                            g_t = g_t.transpose(1, 2)
                            u_t = u_t.transpose(1, 2)
                        else:
                            raise ValueError(
                                f"unexpected fused gate_up_proj shape: {tuple(gu.shape)}"
                            )
                        mlp.expert_gate_weight.copy_(
                            g_t.to(
                                device=mlp.expert_gate_weight.device,
                                dtype=mlp.expert_gate_weight.dtype,
                            )
                        )
                        mlp.expert_up_weight.copy_(
                            u_t.to(
                                device=mlp.expert_up_weight.device, dtype=mlp.expert_up_weight.dtype
                            )
                        )
                        loaded_keys.update(
                            {"layers.0.mlp.expert_gate_weight", "layers.0.mlp.expert_up_weight"}
                        )
                        used_src.add(gu_key)
                if dn_key in state_dict:
                    dn = state_dict[dn_key]
                    if dn.ndim == 3 and dn.shape[0] == self.config.num_experts:
                        if dn.shape[1] == self.config.hidden_size:
                            d_t = dn
                        elif dn.shape[2] == self.config.hidden_size:
                            d_t = dn.transpose(1, 2)
                        else:
                            raise ValueError(f"unexpected fused down_proj shape: {tuple(dn.shape)}")
                        mlp.expert_down_weight.copy_(
                            d_t.to(
                                device=mlp.expert_down_weight.device,
                                dtype=mlp.expert_down_weight.dtype,
                            )
                        )
                        loaded_keys.add("layers.0.mlp.expert_down_weight")
                        used_src.add(dn_key)

        missing = sorted(k for k in own if k not in loaded_keys)
        unexpected = sorted(k for k in state_dict if k.startswith("mtp.") and k not in used_src)
        return missing, unexpected

    def export_mtp_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Export exact ``mtp.*`` checkpoint keys (unfused per-expert format)."""
        out: dict[str, torch.Tensor] = {}
        expert_params = {
            "layers.0.mlp.expert_gate_weight",
            "layers.0.mlp.expert_up_weight",
            "layers.0.mlp.expert_down_weight",
        }
        for name, param in self.named_parameters():
            if name in expert_params:
                continue
            out[f"mtp.{name}"] = param.detach().to(device="cpu", dtype=dtype).contiguous()

        mlp: Any = self.layers[0].mlp
        for e_idx in range(self.config.num_experts):
            out[f"mtp.layers.0.mlp.experts.{e_idx}.gate_proj.weight"] = (
                mlp.expert_gate_weight[e_idx].detach().to(device="cpu", dtype=dtype).contiguous()
            )
            out[f"mtp.layers.0.mlp.experts.{e_idx}.up_proj.weight"] = (
                mlp.expert_up_weight[e_idx].detach().to(device="cpu", dtype=dtype).contiguous()
            )
            out[f"mtp.layers.0.mlp.experts.{e_idx}.down_proj.weight"] = (
                mlp.expert_down_weight[e_idx].detach().to(device="cpu", dtype=dtype).contiguous()
            )
        return out


__all__ = [
    "Qwen4BlockSparseMLP",
    "Qwen4ExpMTPBlock",
    "Qwen4ExpMTPConfig",
    "Qwen4ExpMTPModel",
    "Qwen4FrozenIndexer",
    "Qwen4GatedResidual",
    "Qwen4QSAAttention",
    "Qwen4SharedMLP",
]
