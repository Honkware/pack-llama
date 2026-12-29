"""Native compressed-EXL3 differentiable polish for Qwen4 / Qwen4Exp hybrid MoE models.

Supports 4-stream GatedResidual hyper-connections, GatedDeltaNet (GDN) linear attention,
QSA sparse full-attention with interleaved Q/G gating, CPU-resident PLE n-gram embeddings,
sparse active-expert MoE dispatch with compressed EXL3 projections, split 2-GPU placement,
exact full-vocab chunked skewed-FKL optimization, and mandatory dual rollback gates:
1. Step-0 parity gate comparing the differentiable runner against exllamav3 Model forward.
2. Post-polish engine gate validating held-out KLD on actual exllamav3 Model forward before
   keeping patched safetensors shard bytes.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from ..contract import load_shard_map, patch_tensors_in_place_batched
from ..specs import POLISH_AUTO_MAX_BPW, POLISH_HARD_DISABLE_BPW
from .autograd import (
    _HAS_EXLLAMAV3_EXT,
    EXL3BilateralAutograd,
    chunked_skewed_fkl,
    should_run_polish,
    ste_fp16,
)
from .moe_grouped import (
    _HAS_RECONSTRUCT_HAD_BATCH,
    EXL3GroupedProjection,
    Qwen4GroupedMoEExperts,
)
from .stream import (
    align_token_weights_for_batch,
    cap_batches_for_oom,
    check_onq_rollback_gate,
    greedy_loop_rate_from_hidden,
    load_cal_token_weights,
    onq_loss_from_hidden,
    resolve_auto_polish_row_weights,
    resolve_onq_fraction,
    resolve_teacher_cache_path,
    weighted_chunked_skewed_fkl,
)

# Check optional autograd-capable FLA package once (note: exllamav3.vendor.fla is forward-only).
try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_autograd_gdn,
    )

    _HAS_FLA_AUTOGRAD = True
except ImportError:
    _fla_autograd_gdn = None
    _HAS_FLA_AUTOGRAD = False


@dataclass(frozen=True, slots=True)
class Qwen4PolishConfig:
    """Parsed architecture parameters for Qwen4 / Qwen4Exp polish."""

    arch: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    rms_norm_eps: float
    hc_mult: int
    layer_types: tuple[str, ...]
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    rope_theta: float
    partial_rotary_factor: float
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    linear_conv_kernel_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    output_gate_type: str
    use_moe: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    intermediate_size: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    eos_token_id: int
    output_multiplier: float = 1.0
    final_logit_softcapping: float = 0.0

    @property
    def rotary_dim(self) -> int:
        raw = int(round(self.head_dim * self.partial_rotary_factor))
        return max(2, min(self.head_dim, (raw // 2) * 2))

    @property
    def sparse_threshold(self) -> int:
        return int(self.indexer_budget) + max(0, int(self.indexer_compress_ratio) - 1)


def is_qwen4_architecture(model_dir: Path | str) -> bool:
    """Return True if model_dir/config.json describes a Qwen4* or Qwen4Exp* architecture."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    archs = raw.get("architectures") or []
    for a in archs:
        s = str(a)
        if s.startswith("Qwen4") or s.startswith("Qwen4Exp"):
            return True
    mtype = str(raw.get("model_type", "")).lower()
    return mtype in {"qwen4", "qwen4_moe", "qwen4_exp"}


def parse_qwen4_config(cfg_raw: dict[str, Any]) -> Qwen4PolishConfig:
    """Parse flat or nested text_config Qwen4 / Qwen4Exp config JSON into Qwen4PolishConfig."""
    raw_sub = cfg_raw.get("text_config")
    sub: dict[str, Any] = raw_sub if isinstance(raw_sub, dict) else {}

    def _get(key: str, default: Any = None) -> Any:
        if key in sub:
            return sub[key]
        if key in cfg_raw:
            return cfg_raw[key]
        return default

    archs = cfg_raw.get("architectures") or []
    arch = str(archs[0]) if archs else str(cfg_raw.get("model_type", "Qwen4"))
    hidden_size = int(_get("hidden_size", 2048))
    num_layers = int(_get("num_hidden_layers", 40))
    num_q_heads = int(_get("num_attention_heads", 16))
    num_kv_heads = int(_get("num_key_value_heads", num_q_heads))
    head_dim = int(_get("head_dim") or (hidden_size // max(1, num_q_heads)))
    full_attn_interval = int(_get("full_attention_interval", 4))

    raw_lt = _get("layer_types")
    if isinstance(raw_lt, list) and len(raw_lt) == num_layers:
        layer_types = tuple(
            "full_attention" if str(t) == "indexed_attention" else str(t) for t in raw_lt
        )
    else:
        layer_types = tuple(
            "full_attention" if (i + 1) % full_attn_interval == 0 else "linear_attention"
            for i in range(num_layers)
        )

    rope_params = _get("rope_parameters")
    if isinstance(rope_params, dict):
        rope_theta = float(rope_params.get("rope_theta", _get("rope_theta", 10_000_000.0)))
        partial_rot = float(
            rope_params.get("partial_rotary_factor", _get("partial_rotary_factor", 1.0))
        )
    else:
        rope_theta = float(_get("rope_theta", 10_000_000.0))
        partial_rot = float(_get("partial_rotary_factor", 1.0))

    num_experts = int(_get("num_experts", _get("num_local_experts", 1)))
    use_moe = num_experts > 1 or ("moe" in arch.lower()) or ("exp" in arch.lower())
    default_idx_heads = 4 if use_moe else 16
    ple_ids_raw = _get("ple_layer_ids") or []
    ple_layer_ids = tuple(int(x) for x in ple_ids_raw) if use_moe else ()
    eos_raw = _get("eos_token_id", 151645)
    eos_token_id = int(eos_raw[0]) if isinstance(eos_raw, list) and eos_raw else int(eos_raw)

    return Qwen4PolishConfig(
        arch=arch,
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=int(_get("vocab_size", 151936)),
        rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
        hc_mult=int(_get("hc_count", 4)),
        layer_types=layer_types,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rot,
        indexer_n_heads=int(_get("indexer_n_heads", default_idx_heads)),
        indexer_kv_heads=int(_get("indexer_kv_heads", 1)),
        indexer_head_dim=int(_get("indexer_head_dim", 256)),
        indexer_budget=int(_get("indexer_budget", 2048)),
        indexer_compress_ratio=int(_get("indexer_compress_ratio", 4)),
        linear_conv_kernel_dim=int(_get("linear_conv_kernel_dim", 4)),
        linear_num_key_heads=int(_get("linear_num_key_heads", 16)),
        linear_num_value_heads=int(_get("linear_num_value_heads", 32)),
        linear_key_head_dim=int(_get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(_get("linear_value_head_dim", 128)),
        output_gate_type=str(_get("output_gate_type", "silu")),
        use_moe=use_moe,
        num_experts=num_experts,
        num_experts_per_tok=int(_get("num_experts_per_tok", 8)),
        moe_intermediate_size=int(_get("moe_intermediate_size", 512)),
        shared_expert_intermediate_size=int(_get("shared_expert_intermediate_size", 512)),
        intermediate_size=int(_get("intermediate_size", 4096)),
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=int(_get("ple_embed_dim", hidden_size)),
        ple_conv_kernel_size=int(_get("ple_conv_kernel_size", 4)),
        ngram_size=int(_get("ngram_size", 3)),
        heads_per_ngram=int(_get("heads_per_ngram", 8)),
        eos_token_id=eos_token_id,
        output_multiplier=float(_get("output_multiplier", 1.0)),
        final_logit_softcapping=float(_get("final_logit_softcapping", 0.0)),
    )


def _rms_norm_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    constant_bias: float = 1.0,
) -> torch.Tensor:
    """FP32 RMSNorm matching exllamav3 RMSNorm.forward_torch with constant_bias."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    w = weight.float()
    if constant_bias != 0.0:
        w = w + constant_bias
    return y * w


def _gated_rms_norm_fp32(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    gate_activation: str = "silu",
    constant_bias: float = 0.0,
) -> torch.Tensor:
    """FP32 GatedRMSNorm matching exllamav3 GatedRMSNorm (silu or sigmoid gate)."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    w = weight.float() + constant_bias if constant_bias != 0.0 else weight.float()
    gf = gate.float()
    act = torch.sigmoid(gf) if gate_activation == "sigmoid" else F.silu(gf)
    return normed * w * act


def _build_rope_tables(
    seq_len: int,
    rotary_dim: int,
    theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build NeoX partial rotary cos/sin tables [seq_len, rotary_dim] in FP32."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(half))
    )
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _apply_partial_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Partial NeoX rotary matching exllamav3/modules/qsa_indexer.py:_rope."""
    r = min(int(cos.shape[-1]), int(x.shape[-1]))
    r = (r // 2) * 2
    if r <= 0:
        return x
    c = cos[..., :r].to(device=x.device, dtype=x.dtype)
    s = sin[..., :r].to(device=x.device, dtype=x.dtype)
    if c.ndim == 2 and x.ndim == 4:
        # x is [B, S, H, D], cos/sin is [S, r].
        c = c.unsqueeze(0).unsqueeze(2)
        s = s.unsqueeze(0).unsqueeze(2)
    elif c.ndim == 2 and x.ndim == 3:
        # x is [B, S, D], cos/sin is [S, r].
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    else:
        while c.ndim < x.ndim:
            c = c.unsqueeze(0)
            s = s.unsqueeze(0)
    x_rope = x[..., :r]
    x_pass = x[..., r:]
    h = r // 2
    rot = torch.cat((-x_rope[..., h:], x_rope[..., :h]), dim=-1)
    out = x_rope * c + rot * s
    if x_pass.shape[-1] == 0:
        return out
    return torch.cat((out, x_pass), dim=-1)


def _l2norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _chunk_gated_delta_rule_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable chunked WY gated delta rule matching exllamav3 torch_recurrent_gated_delta_rule.

    Inputs:
        q, k: [B, T, H, K]
        v: [B, T, HV, V] (HV divisible by H)
        g: [B, T, HV] log-space decay (typically <= 0)
        beta: [B, T, HV] post-sigmoid update rate
    Returns:
        (o [B, T, HV, V], final_state [B, HV, K, V]) in float32.
    """
    bsz, seq_len, num_hk, k_dim = q.shape
    num_hv = v.shape[2]
    v_dim = v.shape[3]
    if num_hv % num_hk != 0:
        raise ValueError(f"num_v_heads ({num_hv}) must be divisible by num_k_heads ({num_hk})")
    eff_scale = (k_dim**-0.5) if scale is None else float(scale)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()

    if use_qk_l2norm:
        qf = _l2norm_fp32(qf)
        kf = _l2norm_fp32(kf)

    if num_hv != num_hk:
        rep = num_hv // num_hk
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    cs = max(1, min(int(chunk_size), seq_len))
    pad = (cs - (seq_len % cs)) % cs
    if pad > 0:
        qf = F.pad(qf, (0, 0, 0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, 0, 0, pad))
        gf = F.pad(gf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, 0, 0, pad))

    t_pad = seq_len + pad
    num_chunks = t_pad // cs

    # Reshape to [B, HV, NC, C, D]
    qc = qf.permute(0, 2, 1, 3).reshape(bsz, num_hv, num_chunks, cs, k_dim)
    kc = kf.permute(0, 2, 1, 3).reshape(bsz, num_hv, num_chunks, cs, k_dim)
    vc = vf.permute(0, 2, 1, 3).reshape(bsz, num_hv, num_chunks, cs, v_dim)
    gc = gf.permute(0, 2, 1).reshape(bsz, num_hv, num_chunks, cs)
    bc = bf.permute(0, 2, 1).reshape(bsz, num_hv, num_chunks, cs)

    g_cum = torch.cumsum(gc, dim=-1)  # [B, HV, NC, C]
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, HV, NC, C, C]
    idx = torch.arange(cs, device=q.device)
    strict_lower = idx.unsqueeze(1) > idx.unsqueeze(0)
    causal = idx.unsqueeze(1) >= idx.unsqueeze(0)

    # Numerically stable decay factor exp(G_i - G_j) for i >= j.
    g_diff_masked = g_diff.masked_fill(~causal, -1e9).clamp(max=20.0)
    decay_mat = torch.exp(g_diff_masked) * causal.to(torch.float32)

    kkt = torch.matmul(kc, kc.transpose(-1, -2))  # [B, HV, NC, C, C]
    a_off = (bc.unsqueeze(-1) * decay_mat * kkt) * strict_lower.to(torch.float32)
    eye = torch.eye(cs, device=q.device, dtype=torch.float32)
    a_mat = eye + a_off

    rhs_w = kc * (bc * torch.exp(g_cum.clamp(max=20.0))).unsqueeze(-1)
    rhs_u = vc * bc.unsqueeze(-1)
    w_all = torch.linalg.solve_triangular(a_mat, rhs_w, upper=False, unitriangular=True)
    u_all = torch.linalg.solve_triangular(a_mat, rhs_u, upper=False, unitriangular=True)

    qkt = torch.matmul(qc, kc.transpose(-1, -2))
    attn_intra = decay_mat * qkt
    g_end = g_cum[..., -1]  # [B, HV, NC]
    exp_g_cum = torch.exp(g_cum.clamp(max=20.0))  # [B, HV, NC, C]
    exp_g_rem = torch.exp((g_end.unsqueeze(-1) - g_cum).clamp(max=20.0))
    k_dec = kc * exp_g_rem.unsqueeze(-1)  # [B, HV, NC, C, K]

    state = (
        torch.zeros((bsz, num_hv, k_dim, v_dim), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.float()
    )
    outs: list[torch.Tensor] = []
    for c_idx in range(num_chunks):
        w_i = w_all[:, :, c_idx]  # [B, HV, C, K]
        u_i = u_all[:, :, c_idx]  # [B, HV, C, V]
        v_new = u_i - torch.matmul(w_i, state)  # [B, HV, C, V]
        q_dec = qc[:, :, c_idx] * exp_g_cum[:, :, c_idx].unsqueeze(-1)
        o_inter = torch.matmul(q_dec, state)
        o_intra = torch.matmul(attn_intra[:, :, c_idx], v_new)
        outs.append((o_inter + o_intra) * eff_scale)

        g_last = torch.exp(g_end[:, :, c_idx].clamp(max=20.0)).unsqueeze(-1).unsqueeze(-1)
        state = state * g_last + torch.matmul(k_dec[:, :, c_idx].transpose(-1, -2), v_new)

    out = torch.stack(outs, dim=2).reshape(bsz, num_hv, t_pad, v_dim)
    out = out[:, :, :seq_len, :].permute(0, 2, 1, 3).contiguous()
    return out, state


def chunk_gated_delta_rule_differentiable(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run autograd-capable GDN chunk kernel if installed on CUDA, else pure-PyTorch WY chunking."""
    if _HAS_FLA_AUTOGRAD and _fla_autograd_gdn is not None and q.is_cuda:
        o, s = _fla_autograd_gdn(
            q,
            k,
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
        )
        return o, s
    if not torch.is_grad_enabled() and q.is_cuda:
        try:
            from exllamav3.vendor.fla import chunk_gated_delta_rule as _vendor_gdn
        except ImportError:
            _vendor_gdn = None
        if _vendor_gdn is not None:
            o, s = _vendor_gdn(
                q.to(torch.bfloat16),
                k.to(torch.bfloat16),
                v.to(torch.bfloat16),
                g=g.float(),
                beta=beta.to(torch.bfloat16),
                scale=scale,
                initial_state=initial_state.float() if initial_state is not None else None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm,
                chunk_size=64,
            )
            return o.float(), s
    return _chunk_gated_delta_rule_pytorch(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=initial_state,
        use_qk_l2norm=use_qk_l2norm,
        chunk_size=chunk_size,
    )


class _FrozenCastLinear(nn.Module):
    """Frozen FP16/BF16 linear projection that casts inputs cleanly for FP32 residual streams."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.weight: torch.Tensor
        self.register_buffer("weight", weight.detach().clone(), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone(), persistent=False)
        else:
            self.bias: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(
            x.to(self.weight.dtype),
            self.weight,
            self.bias.to(self.weight.dtype) if self.bias is not None else None,
        )
        return y.to(x.dtype)


class _Qwen4FallbackCompressedLinear(nn.Module):
    """Minimal EXL3BilateralAutograd wrapper used when Qwen4 polish runs standalone."""

    def __init__(
        self,
        w_or_trellis: torch.Tensor,
        svh_init: torch.Tensor,
        suh_init: torch.Tensor | None = None,
        bias_init: torch.Tensor | None = None,
        *,
        k_bits: float = 0.0,
        mcg: bool = False,
        mul1: bool = True,
        slice_cols: int = 2048,
        train_suh: bool = False,
        train_bias: bool = False,
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.trellis: torch.Tensor
        self.svh_base: torch.Tensor
        self.suh_base: torch.Tensor
        is_packed = w_or_trellis.ndim == 3 and w_or_trellis.dtype == torch.int16
        store_t = w_or_trellis.detach() if is_packed else w_or_trellis.detach().to(torch.float32)
        self.register_buffer("trellis", store_t, persistent=False)
        self.register_buffer(
            "svh_base", svh_init.detach().to(torch.float32).clone(), persistent=False
        )
        self.svh_delta = nn.Parameter(torch.zeros_like(self.svh_base))
        in_features = int(w_or_trellis.shape[0]) * 16 if is_packed else int(w_or_trellis.shape[0])
        if suh_init is not None:
            self.register_buffer(
                "suh_base", suh_init.detach().to(torch.float32).clone(), persistent=False
            )
            self.suh_delta: nn.Parameter | None = (
                nn.Parameter(torch.zeros_like(self.suh_base)) if train_suh else None
            )
        else:
            self.register_buffer(
                "suh_base", torch.ones((in_features,), dtype=torch.float32), persistent=False
            )
            self.suh_delta = None
        if bias_init is not None:
            if train_bias:
                self.bias: nn.Parameter | torch.Tensor | None = nn.Parameter(
                    bias_init.detach().to(torch.float32).clone()
                )
            else:
                self.register_buffer("bias", bias_init.detach().to(torch.float16), persistent=False)
        else:
            self.bias = None
        self.k_bits = (
            float(k_bits) if k_bits else (float(w_or_trellis.shape[2]) / 16.0 if is_packed else 0.0)
        )
        self.mcg = bool(mcg)
        self.mul1 = bool(mul1)
        self.slice_cols = int(slice_cols)
        self._meta = SimpleNamespace(mcg=self.mcg, mul1=self.mul1)

    def effective_svh(self) -> torch.Tensor:
        return self.svh_base * (1.0 + self.svh_delta)

    def effective_suh(self) -> torch.Tensor:
        if self.suh_delta is None:
            return self.suh_base
        return self.suh_base * (1.0 + self.suh_delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        su_eff = self.effective_suh()
        su = ste_fp16(su_eff) if self.suh_delta is not None else su_eff
        sv = ste_fp16(self.effective_svh())
        b = ste_fp16(self.bias) if isinstance(self.bias, nn.Parameter) else self.bias
        return EXL3BilateralAutograd.apply(
            x,
            su,
            sv,
            self.trellis,
            b,
            self.slice_cols,
            self.k_bits,
            self._meta,
        )


class Qwen4GatedResidual(nn.Module):
    """Exact differentiable 4-stream GatedResidual matching exllamav3 hyperconnections.py."""

    def __init__(
        self,
        hc_mult: int,
        hidden_size: int,
        rms_eps: float,
        norm_w: torch.Tensor,
        down_w: torch.Tensor,
        up_w: torch.Tensor,
        inject_w: torch.Tensor | None = None,
        *,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.hc_mult = int(hc_mult)
        self.hidden_size = int(hidden_size)
        self.rms_eps = float(rms_eps)
        self.use_combine = bool(use_combine and inject_w is not None)
        self.norm_w = nn.Parameter(
            norm_w.detach().float().reshape(self.hc_mult, self.hidden_size).clone()
        )
        # HC projections are strictly frozen during Qwen4 polish.
        self.down_w: torch.Tensor
        self.up_w: torch.Tensor
        self.register_buffer("down_w", down_w.detach().float().clone(), persistent=False)
        self.register_buffer("up_w", up_w.detach().float().clone(), persistent=False)
        if self.use_combine and inject_w is not None:
            self.register_buffer("inject_w", inject_w.detach().float().clone(), persistent=False)
        else:
            self.inject_w: torch.Tensor | None = None

    def mix(self, streams: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        x = streams.float()
        normed = _rms_norm_fp32(x, self.norm_w, self.rms_eps, constant_bias=1.0)
        flat = normed.flatten(-2)
        h_scale = float(self.hc_mult)
        t = F.silu(F.linear(flat, self.down_w.float()) / h_scale)
        w = torch.sigmoid(F.linear(t, self.up_w.float()))
        mixed = (w.unflatten(-1, (self.hc_mult, self.hidden_size)) * normed).mean(dim=-2)
        post: torch.Tensor | None = None
        if self.use_combine and self.inject_w is not None:
            post = 2.0 * torch.sigmoid(F.linear(flat, self.inject_w.float()) / h_scale)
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


class Qwen4PLELayer(nn.Module):
    """Differentiable PLE gate + dilated short conv matching exllamav3 modules/ple.py."""

    def __init__(
        self,
        hc_mult: int,
        hidden_size: int,
        rms_eps: float,
        conv_dilation: int,
        key_proj: nn.Module,
        value_proj: nn.Module,
        norm_key_w: torch.Tensor,
        norm_query_w: torch.Tensor,
        norm_conv_w: torch.Tensor,
        conv_w: torch.Tensor,
        *,
        ple_embedding_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.hc_mult = int(hc_mult)
        self.hidden_size = int(hidden_size)
        self.rms_eps = float(rms_eps)
        self.conv_dilation = int(conv_dilation)
        self.gate_scale = 1.0 / math.sqrt(float(self.hidden_size))
        self.key_proj = key_proj
        self.value_proj = value_proj
        self.norm_key_w = nn.Parameter(
            norm_key_w.detach().float().reshape(self.hc_mult, self.hidden_size).clone()
        )
        self.norm_query_w = nn.Parameter(
            norm_query_w.detach().float().reshape(self.hc_mult, self.hidden_size).clone()
        )
        self.norm_conv_w = nn.Parameter(
            norm_conv_w.detach().float().reshape(self.hc_mult, self.hidden_size).clone()
        )
        cw = conv_w.detach().float()
        if cw.ndim == 2:
            cw = cw.unsqueeze(1)
        self.conv_w: torch.Tensor
        self.register_buffer("conv_w", cw.contiguous(), persistent=False)
        self.conv_kernel_size = int(cw.shape[-1])
        self.conv_state_len = max(self.conv_kernel_size - 1, 0) * self.conv_dilation
        self._ple_embedding_fn = ple_embedding_fn

    def _short_conv(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, _seq, ch = x.shape
        xt = x.transpose(1, 2).float()
        if conv_state is None:
            cs = xt.new_zeros((bsz, ch, self.conv_state_len))
        else:
            cs = conv_state.to(device=xt.device, dtype=xt.dtype)
        xt_pad = torch.cat((cs, xt), dim=-1)
        y = F.conv1d(xt_pad, self.conv_w.float(), groups=ch, dilation=self.conv_dilation)
        return F.silu(y).transpose(1, 2), xt_pad

    def forward_streams(
        self,
        streams: torch.Tensor,
        emb: torch.Tensor,
        *,
        conv_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq = streams.shape[:2]
        h_cnt, d_sz = self.hc_mult, self.hidden_size
        emb_dev = emb.to(device=streams.device, dtype=streams.dtype)
        key = self.key_proj(emb_dev).view(bsz, seq, h_cnt, d_sz)
        value = self.value_proj(emb_dev)
        key_n = _rms_norm_fp32(key, self.norm_key_w, self.rms_eps, constant_bias=1.0)
        query_n = _rms_norm_fp32(
            streams.float(), self.norm_query_w, self.rms_eps, constant_bias=1.0
        )
        gate = (query_n * key_n).sum(dim=-1)
        g_scaled = gate * self.gate_scale
        ss = torch.sign(g_scaled) * torch.sqrt(g_scaled.abs().clamp(min=1e-6))
        gated = torch.sigmoid(ss).unsqueeze(-1) * value.float().unsqueeze(2)
        if self.conv_kernel_size <= 0:
            return streams.float() + gated, gated.new_empty((bsz, h_cnt * d_sz, 0))
        normed = _rms_norm_fp32(gated, self.norm_conv_w, self.rms_eps, constant_bias=1.0).flatten(
            -2
        )
        conv_out, conv_stream = self._short_conv(normed, conv_state=conv_state)
        delta = gated + conv_out.view(bsz, seq, h_cnt, d_sz)
        return streams.float() + delta, conv_stream

    def forward(
        self,
        streams: torch.Tensor,
        token_history: torch.Tensor | None = None,
        *,
        emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if emb is None:
            if self._ple_embedding_fn is None or token_history is None:
                raise ValueError(
                    "Qwen4PLELayer requires either emb or (token_history + ple_embedding_fn)"
                )
            with torch.no_grad():
                emb = self._ple_embedding_fn(token_history)
        out, _ = self.forward_streams(streams, emb)
        return out


class Qwen4GDNLayer(nn.Module):
    """Differentiable GatedDeltaNet block matching exllamav3 gated_delta_net.py."""

    def __init__(
        self,
        num_k_heads: int,
        num_v_heads: int,
        k_head_dim: int,
        v_head_dim: int,
        rms_eps: float,
        in_proj_qkv: nn.Module,
        in_proj_z: nn.Module,
        in_proj_b: nn.Module,
        in_proj_a: nn.Module,
        out_proj: nn.Module,
        conv1d_w: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        conv1d_bias: torch.Tensor | None = None,
        gate_activation: str = "silu",
        beta_scale: float = 1.0,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.k_head_dim = int(k_head_dim)
        self.v_head_dim = int(v_head_dim)
        self.k_dim = self.num_k_heads * self.k_head_dim
        self.v_dim = self.num_v_heads * self.v_head_dim
        self.rms_eps = float(rms_eps)
        self.gate_activation = str(gate_activation)
        self.beta_scale = float(beta_scale)
        self.chunk_size = int(chunk_size)

        self.in_proj_qkv = in_proj_qkv
        self.in_proj_z = in_proj_z
        self.in_proj_b = in_proj_b
        self.in_proj_a = in_proj_a
        self.out_proj = out_proj

        cw = conv1d_w.detach().float()
        if cw.ndim == 2:
            cw = cw.unsqueeze(1)
        self.conv1d_w: torch.Tensor
        self.a_log: torch.Tensor
        self.dt_bias: torch.Tensor
        self.register_buffer("conv1d_w", cw.contiguous(), persistent=False)
        if conv1d_bias is not None:
            self.register_buffer(
                "conv1d_bias", conv1d_bias.detach().float().clone(), persistent=False
            )
        else:
            self.conv1d_bias: torch.Tensor | None = None
        self.register_buffer("a_log", a_log.detach().float().reshape(-1).clone(), persistent=False)
        self.register_buffer(
            "dt_bias", dt_bias.detach().float().reshape(-1).clone(), persistent=False
        )
        self.norm_w = nn.Parameter(norm_w.detach().float().reshape(-1).clone())

    def forward(
        self,
        x: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = cos, sin
        bsz, seq_len, _ = x.shape
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).view(bsz, seq_len, self.num_v_heads, self.v_head_dim)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        beta = torch.sigmoid(b.float()) * self.beta_scale
        g = -F.softplus(a.float() + self.dt_bias.float()) * torch.exp(self.a_log.float())

        conv_k = int(self.conv1d_w.shape[-1])
        qkv_t = F.pad(qkv.float().transpose(1, 2), (conv_k - 1, 0))
        qkv_c = F.silu(
            F.conv1d(
                qkv_t,
                self.conv1d_w.float(),
                self.conv1d_bias.float() if self.conv1d_bias is not None else None,
                groups=int(qkv_t.shape[1]),
            )
        ).transpose(1, 2)

        q, k, v = torch.split(qkv_c, [self.k_dim, self.k_dim, self.v_dim], dim=-1)
        q = q.view(bsz, seq_len, self.num_k_heads, self.k_head_dim)
        k = k.view(bsz, seq_len, self.num_k_heads, self.k_head_dim)
        v = v.view(bsz, seq_len, self.num_v_heads, self.v_head_dim)

        out, _ = chunk_gated_delta_rule_differentiable(
            q,
            k,
            v,
            g,
            beta,
            use_qk_l2norm=True,
            chunk_size=self.chunk_size,
        )
        out = _gated_rms_norm_fp32(
            out,
            z,
            self.norm_w,
            self.rms_eps,
            gate_activation=self.gate_activation,
            constant_bias=0.0,
        )
        return self.out_proj(out.reshape(bsz, seq_len, self.v_dim).to(x.dtype))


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


class Qwen4DenseMLP(nn.Module):
    """SwiGLU MLP used for Qwen4 dense blocks and MoE shared experts."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x).float()).to(x.dtype) * self.up_proj(x))


class Qwen4MoEMLP(nn.Module):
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


class Qwen4DecoderBlock(nn.Module):
    """Single Qwen4 decoder block with 4-stream GatedResidual hyper-connections."""

    def __init__(
        self,
        attn_hc: Qwen4GatedResidual,
        attn: nn.Module,
        mlp_hc: Qwen4GatedResidual,
        mlp: nn.Module,
        *,
        ple: Qwen4PLELayer | None = None,
    ) -> None:
        super().__init__()
        self.ple = ple
        self.attn_hc = attn_hc
        self.attn = attn
        self.mlp_hc = mlp_hc
        self.mlp = mlp

    def forward(
        self,
        streams: torch.Tensor,
        *,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        token_history: torch.Tensor | None = None,
        ple_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            streams = self.ple(streams, token_history=token_history, emb=ple_emb)
        post_a, mixed_a = self.attn_hc.mix(streams)
        y_a = self.attn(mixed_a.to(streams.dtype), cos=cos, sin=sin)
        streams = self.attn_hc.apply(streams, y_a, post_a) if post_a is not None else streams + y_a
        post_m, mixed_m = self.mlp_hc.mix(streams)
        y_m = self.mlp(mixed_m.to(streams.dtype))
        streams = self.mlp_hc.apply(streams, y_m, post_m) if post_m is not None else streams + y_m
        return streams


def _assign_layer_devices(
    num_layers: int,
    primary_device: torch.device,
    *,
    multi_gpu: bool = True,
) -> tuple[list[torch.device], torch.device]:
    """Split Qwen4 layers 0..half-1 on cuda:0 and half..N-1 + mixer/head on cuda:1 when >=2 GPUs."""
    if multi_gpu and primary_device.type == "cuda" and torch.cuda.device_count() >= 2:
        d0 = torch.device("cuda:0")
        d1 = torch.device("cuda:1")
        split = num_layers // 2
        return [d0 if i < split else d1 for i in range(num_layers)], d1
    return [primary_device for _ in range(num_layers)], primary_device


def evaluate_step0_parity(
    h_student_0: torch.Tensor,
    h_exl3: torch.Tensor,
    *,
    max_rel_err: float = 0.25,
    min_cos_sim: float = 0.98,
) -> tuple[bool, float]:
    """Step-0 dual parity gate (relative L2 error and cosine similarity) vs exllamav3 Model."""
    hs = h_student_0.detach().float().cpu()
    he = h_exl3.detach().float().cpu()
    if hs.shape != he.shape:
        return False, float("inf")
    denom = float(he.norm().item())
    if denom <= 0.0 or not math.isfinite(denom):
        return False, float("inf")
    rel_err = float((hs - he).norm().item() / denom)
    cos_sim = float(F.cosine_similarity(hs.reshape(-1), he.reshape(-1), dim=0).item())
    ok = (
        math.isfinite(rel_err)
        and math.isfinite(cos_sim)
        and rel_err <= float(max_rel_err)
        and cos_sim >= float(min_cos_sim)
    )
    return ok, rel_err


def evaluate_engine_gate(
    before_kl: float,
    before_p99: float,
    after_kl: float,
    after_p99: float,
    *,
    min_improve_ratio: float = 0.998,
    max_p99_ratio: float = 1.02,
) -> tuple[bool, str]:
    """Mandatory post-polish exllamav3 engine acceptance gate."""
    for name, val in (
        ("before_kl", before_kl),
        ("before_p99", before_p99),
        ("after_kl", after_kl),
        ("after_p99", after_p99),
    ):
        if not math.isfinite(val):
            return False, f"rejected: non-finite {name}={val}"
    kl_limit = before_kl * float(min_improve_ratio)
    p99_limit = before_p99 * float(max_p99_ratio)
    if after_kl >= kl_limit:
        return (
            False,
            f"rejected: engine after_kl={after_kl:.6g} >= {kl_limit:.6g} (before={before_kl:.6g})",
        )
    if after_p99 > p99_limit:
        return (
            False,
            f"rejected: engine after_p99={after_p99:.6g} > {p99_limit:.6g} (before={before_p99:.6g})",
        )
    return (
        True,
        f"accepted: engine kl {before_kl:.6g} -> {after_kl:.6g}, p99 {before_p99:.6g} -> {after_p99:.6g}",
    )


def _load_teacher_cache_any(
    cache_path: Path,
    n_train: int,
    n_val: int,
    *,
    allow_prefix: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor | None] | None:
    """Load cached pre-head teacher hidden states from .safetensors or .pt."""
    if not cache_path.is_file():
        return None
    if cache_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(cache_path), device="cpu")
        tr = [data[f"tr_{i}"] for i in range(n_train) if f"tr_{i}" in data]
        va = [data[f"va_{i}"] for i in range(n_val) if f"va_{i}" in data]
        tr_ok = (0 < len(tr) <= n_train) if allow_prefix else (len(tr) == n_train)
        if not tr_ok or len(va) != n_val:
            return None
        return tr, va, data.get("lm_head")
    payload = torch.load(str(cache_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        return None
    tr_raw = payload.get("teacher_train")
    if tr_raw is None:
        tr_raw = payload.get("train")
    va_raw = payload.get("teacher_val")
    if va_raw is None:
        va_raw = payload.get("val")
    if isinstance(tr_raw, torch.Tensor):
        tr_list = [tr_raw[i : i + 1] for i in range(min(n_train, tr_raw.shape[0]))]
    elif isinstance(tr_raw, list):
        tr_list = list(tr_raw[:n_train])
    else:
        tr_list = []
    if isinstance(va_raw, torch.Tensor):
        va_list = [va_raw[i : i + 1] for i in range(min(n_val, va_raw.shape[0]))]
    elif isinstance(va_raw, list):
        va_list = list(va_raw[:n_val])
    else:
        va_list = []
    tr_ok = (0 < len(tr_list) <= n_train) if allow_prefix else (len(tr_list) == n_train)
    if not tr_ok or len(va_list) != n_val:
        return None
    lm_head = payload.get("lm_head")
    return tr_list, va_list, lm_head if isinstance(lm_head, torch.Tensor) else None


def _backup_shard_tensors(
    root: Path,
    shard_map: dict[str, str],
    keys: Sequence[str],
) -> dict[str, dict[str, torch.Tensor]]:
    """Read exact original tensors grouped by relative shard path for lossless rollback."""
    from safetensors import safe_open

    by_shard: dict[str, list[str]] = {}
    for key in keys:
        rel = shard_map.get(key)
        if rel is not None:
            by_shard.setdefault(rel, []).append(key)
    backup: dict[str, dict[str, torch.Tensor]] = {}
    for rel, shard_keys in by_shard.items():
        with safe_open(str(root / rel), framework="pt", device="cpu") as sf:
            backup[rel] = {k: sf.get_tensor(k).clone() for k in shard_keys}
    return backup


def _restore_shard_tensors(
    root: Path,
    backup: dict[str, dict[str, torch.Tensor]],
) -> None:
    header_cache: dict[Any, Any] = {}
    for rel, orig_map in backup.items():
        if orig_map:
            patch_tensors_in_place_batched(root / rel, orig_map, header_cache=header_cache)


def _snap_fp16_local(
    param: torch.Tensor,
    grad: torch.Tensor | None,
    *,
    midpoint_band: float = 0.5,
) -> torch.Tensor:
    """Round FP32 tensor to FP16, flipping near-midpoint entries along the descent direction."""
    x = param.detach().to(torch.float32)
    y0_16 = x.to(torch.float16)
    if grad is None or midpoint_band <= 0.0:
        return y0_16
    g = grad.detach().to(device=x.device, dtype=torch.float32)
    y0 = y0_16.to(torch.float32)
    target_16 = torch.where(
        g > 0.0,
        torch.full_like(y0_16, float("-inf")),
        torch.full_like(y0_16, float("inf")),
    )
    y_alt_16 = torch.nextafter(y0_16, target_16)
    y_alt = y_alt_16.to(torch.float32)
    mid = 0.5 * (y0 + y_alt)
    ulp = (y_alt - y0).abs()
    valid = torch.isfinite(x) & torch.isfinite(g) & (g != 0.0) & torch.isfinite(y_alt) & (ulp > 0.0)
    near_mid = valid & ((x - mid).abs() <= (0.5 * float(midpoint_band) * ulp))
    return torch.where(near_mid, y_alt_16, y0_16)


def _chunked_kl_tokens(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked forward KL per token [n_tok] in FP32."""
    hs = h_student.detach().reshape(-1, h_student.shape[-1]).to(torch.float32)
    ht = h_teacher.detach().reshape(-1, h_teacher.shape[-1]).to(torch.float32)
    w = lm_head_weight.detach().to(device=hs.device)
    d_model = hs.shape[-1]
    transposed = w.shape[1] != d_model
    n_tok = hs.shape[0]
    vocab = w.shape[1] if transposed else w.shape[0]
    csize = max(1, int(chunk_size))

    def _logits(h_mat: torch.Tensor, wc: torch.Tensor) -> torch.Tensor:
        z = (h_mat @ wc.T) * float(output_multiplier)
        if final_logit_softcapping > 0.0:
            z = float(final_logit_softcapping) * torch.tanh(z / float(final_logit_softcapping))
        return z

    lse_s = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    lse_t = torch.full((n_tok,), float("-inf"), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        lse_s = torch.logaddexp(lse_s, torch.logsumexp(_logits(hs, wc), dim=-1))
        lse_t = torch.logaddexp(lse_t, torch.logsumexp(_logits(ht, wc), dim=-1))

    kl = torch.zeros((n_tok,), dtype=torch.float32, device=hs.device)
    for c0 in range(0, vocab, csize):
        c1 = min(vocab, c0 + csize)
        wc = (w[:, c0:c1].T if transposed else w[c0:c1]).to(torch.float32)
        log_q = _logits(hs, wc) - lse_s.unsqueeze(-1)
        log_p = _logits(ht, wc) - lse_t.unsqueeze(-1)
        kl = kl + (torch.exp(log_p) * (log_p - log_q)).sum(dim=-1)
    return kl.clamp(min=0.0)


def _stats_from_kls(vec: torch.Tensor) -> dict[str, float]:
    v = vec.detach().reshape(-1).to(torch.float32)
    return {
        "mean": float(v.mean().item()),
        "med": float(v.median().item()),
        "p99": float(torch.quantile(v, 0.99).item()) if v.numel() > 1 else float(v.max().item()),
    }


def _collect_exl3_pre_head_hiddens(
    model_dir: Path,
    batches: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor | None]:
    """Run actual exllamav3 Model forward up to final mixer (pre-lm_head) on CPU/GPU."""
    from exllamav3 import Config, Model

    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    if torch.cuda.device_count() >= 2:
        model.load()
    else:
        model.load(device=device)
    hiddens: list[torch.Tensor] = []
    lm_head_w: torch.Tensor | None = None
    try:
        with torch.inference_mode():
            for batch in batches:
                ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(
                    dtype=torch.long, device="cpu"
                )
                h = model.forward(ids, params={"skip_lm_head": True})
                hiddens.append(h.detach().float().cpu())
            for mod in reversed(model.modules):
                if getattr(mod, "key", "") == "lm_head":
                    inner = getattr(mod, "inner", mod)
                    w = getattr(inner, "weight", None)
                    if isinstance(w, torch.Tensor):
                        lm_head_w = w.detach().to(torch.float16).cpu()
                    break
    finally:
        with suppress(RuntimeError, AttributeError):
            model.unload()
        with suppress(RuntimeError, AttributeError):
            cfg.stc.close()
    return hiddens, lm_head_w


def _load_cpu_ple_embeddings(
    model_dir: Path,
    cfg: Qwen4PolishConfig,
    *,
    device: torch.device | str | None = None,
) -> tuple[dict[int, Callable[[torch.Tensor], torch.Tensor]], Callable[[], None]]:
    """Load exllamav3 PLE n-gram embedding tables (host/disk-streamed; dequant on target device)."""
    if not cfg.ple_layer_ids:

        def _empty_cleanup() -> None:
            return None

        return {}, _empty_cleanup
    from exllamav3 import Config, Model

    embed_dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    ex_cfg = Config.from_directory(str(model_dir))
    ex_model = Model.from_config(ex_cfg)
    loaded_embs: list[Any] = []
    ple_map: dict[int, Callable[[torch.Tensor], torch.Tensor]] = {}
    try:
        for mod in ex_model.modules:
            ple_emb = getattr(mod, "ple_embedding", None)
            if ple_emb is None:
                continue
            raw_idx = int(getattr(mod, "layer_idx", 0))
            layer_idx = -raw_idx - 1 if raw_idx < 0 else raw_idx
            # Packed table stays on disk/host RAM; only looked-up rows copy to embed_dev for ngram_dequant.
            ex_cfg.stc.begin_deferred_load()
            ple_emb.load(embed_dev)
            ex_cfg.stc.end_deferred_load()
            loaded_embs.append(ple_emb)

            def _make_lookup(pe: Any = ple_emb) -> Callable[[torch.Tensor], torch.Tensor]:
                def _lookup(token_history: torch.Tensor) -> torch.Tensor:
                    with torch.no_grad():
                        return pe.forward(token_history.to("cpu"), {})

                return _lookup

            ple_map[layer_idx] = _make_lookup(ple_emb)
    except Exception:
        for pe in loaded_embs:
            with suppress(RuntimeError, AttributeError):
                pe.unload()
        with suppress(RuntimeError, AttributeError):
            ex_cfg.stc.close()
        raise

    def _cleanup() -> None:
        for pe in loaded_embs:
            with suppress(RuntimeError, AttributeError):
                pe.unload()
        with suppress(RuntimeError, AttributeError):
            ex_cfg.stc.close()

    return ple_map, _cleanup


def _build_qwen4_runner_from_shards(
    root: Path,
    cfg: Qwen4PolishConfig,
    shard_map: dict[str, str],
    primary_device: torch.device,
    *,
    compressed_linear_cls: type[nn.Module],
    slice_cols: int = 2048,
    multi_gpu: bool = True,
    ple_embeddings: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    use_grouped_moe: bool | None = None,
) -> tuple[
    nn.Embedding,
    nn.ModuleList,
    Qwen4GatedResidual,
    torch.Tensor,
    list[tuple[str, nn.Parameter, Callable[[], torch.Tensor], torch.dtype, bool, str]],
    list[torch.device],
    torch.device,
    int,
]:
    """Load native compressed-EXL3 Qwen4 runner directly from safetensors shards (no HF BF16)."""
    from safetensors import safe_open

    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _get_tensor(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_cache:
            with safe_open(str(root / rel), framework="pt", device="cpu") as sf:
                shard_cache[rel] = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
        return shard_cache[rel].get(key)

    def _find_prefix() -> str:
        if "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight" in shard_map:
            return "model.language_model"
        return "model"

    def _param_export(
        param: nn.Parameter,
        orig_shape: tuple[int, ...] | None = None,
    ) -> Callable[[], torch.Tensor]:
        def _export() -> torch.Tensor:
            if orig_shape is not None and tuple(param.shape) != orig_shape:
                return param.reshape(orig_shape)
            return param

        return _export

    prefix = _find_prefix()
    layer_devs, head_dev = _assign_layer_devices(
        cfg.num_layers, primary_device, multi_gpu=multi_gpu
    )
    # Trainable entries: (ckpt_key, param, export_fn, orig_dtype, is_rel_svh, group_tag)
    trainable: list[
        tuple[str, nn.Parameter, Callable[[], torch.Tensor], torch.dtype, bool, str]
    ] = []
    used_compressed = 0

    def _wrap_linear(
        key_prefix: str,
        target_dev: torch.device,
        *,
        group_tag: str = "dense",
    ) -> nn.Module:
        nonlocal used_compressed
        trellis = _get_tensor(f"{key_prefix}.trellis")
        suh = _get_tensor(f"{key_prefix}.suh")
        svh = _get_tensor(f"{key_prefix}.svh")
        if trellis is not None and suh is not None and svh is not None:
            k_bits = float(trellis.shape[2]) / 16.0
            mcg = f"{key_prefix}.mcg" in shard_map
            mul1 = (f"{key_prefix}.mul1" in shard_map) or (not mcg)
            bias_t = _get_tensor(f"{key_prefix}.bias")
            can_comp = _HAS_EXLLAMAV3_EXT and target_dev.type == "cuda"
            if can_comp:
                mod: Any = compressed_linear_cls(
                    trellis.to(target_dev),
                    svh.to(target_dev),
                    suh.to(target_dev),
                    bias_t.to(target_dev) if bias_t is not None else None,
                    k_bits=k_bits,
                    mcg=mcg,
                    mul1=mul1,
                    slice_cols=slice_cols,
                    train_suh=False,
                    train_bias=False,
                ).to(target_dev)
                used_compressed += 1
                trainable.append(
                    (
                        f"{key_prefix}.svh",
                        mod.svh_delta,
                        mod.effective_svh,
                        svh.dtype,
                        True,
                        group_tag,
                    )
                )
                return mod
        w = _get_tensor(f"{key_prefix}.weight")
        if w is None:
            raise KeyError(f"Missing EXL3 or dense weight for {key_prefix}")
        b = _get_tensor(f"{key_prefix}.bias")
        return _FrozenCastLinear(
            w.to(device=target_dev, dtype=torch.float16),
            b.to(device=target_dev, dtype=torch.float16) if b is not None else None,
        ).to(target_dev)

    emb_w = _get_tensor(f"{prefix}.embed_tokens.weight")
    if emb_w is None:
        raise KeyError(f"Missing embedding weight {prefix}.embed_tokens.weight")
    embed = nn.Embedding.from_pretrained(emb_w.to(torch.float16), freeze=True).to(layer_devs[0])

    blocks = nn.ModuleList()
    ple_map = ple_embeddings or {}
    for li in range(cfg.num_layers):
        l_dev = layer_devs[li]
        l_key = f"{prefix}.layers.{li}"
        ple_mod: Qwen4PLELayer | None = None
        if (li + 1) in cfg.ple_layer_ids:
            pk = f"{l_key}.ple"
            nk_w = _get_tensor(f"{pk}.norm_key.weight")
            nq_w = _get_tensor(f"{pk}.norm_query.weight")
            nc_w = _get_tensor(f"{pk}.norm_conv.weight")
            cw = _get_tensor(f"{pk}.conv1d.weight")
            if cw is None:
                cw = _get_tensor(f"{pk}.short_conv.weight")
            if nk_w is not None and nq_w is not None and nc_w is not None and cw is not None:
                ple_mod = Qwen4PLELayer(
                    hc_mult=cfg.hc_mult,
                    hidden_size=cfg.hidden_size,
                    rms_eps=cfg.rms_norm_eps,
                    conv_dilation=cfg.ngram_size,
                    key_proj=_wrap_linear(f"{pk}.key_proj", l_dev, group_tag="dense"),
                    value_proj=_wrap_linear(f"{pk}.value_proj", l_dev, group_tag="dense"),
                    norm_key_w=nk_w.to(l_dev),
                    norm_query_w=nq_w.to(l_dev),
                    norm_conv_w=nc_w.to(l_dev),
                    conv_w=cw.to(l_dev),
                    ple_embedding_fn=ple_map.get(li),
                ).to(l_dev)
                for n_name, p_norm in (
                    ("norm_key", ple_mod.norm_key_w),
                    ("norm_query", ple_mod.norm_query_w),
                    ("norm_conv", ple_mod.norm_conv_w),
                ):
                    nk_key = f"{pk}.{n_name}.weight"
                    t_orig = _get_tensor(nk_key)
                    orig_dt = t_orig.dtype if t_orig is not None else torch.bfloat16
                    trainable.append(
                        (
                            nk_key,
                            p_norm,
                            _param_export(
                                p_norm, tuple(t_orig.shape) if t_orig is not None else None
                            ),
                            orig_dt,
                            False,
                            "norm",
                        )
                    )

        def _make_hc(
            site_key: str, use_combine: bool = True, _d: torch.device = l_dev
        ) -> Qwen4GatedResidual:
            nw = _get_tensor(f"{site_key}.hc_norm.weight")
            dw = _get_tensor(f"{site_key}.input_mix_weight_down.weight")
            uw = _get_tensor(f"{site_key}.input_mix_weight_up.weight")
            iw = _get_tensor(f"{site_key}.block_inject_weight.weight") if use_combine else None
            if nw is None or dw is None or uw is None:
                raise KeyError(f"Missing GatedResidual tensors under {site_key}")
            hc = Qwen4GatedResidual(
                hc_mult=cfg.hc_mult,
                hidden_size=cfg.hidden_size,
                rms_eps=cfg.rms_norm_eps,
                norm_w=nw.to(_d),
                down_w=dw.to(_d),
                up_w=uw.to(_d),
                inject_w=iw.to(_d) if iw is not None else None,
                use_combine=use_combine,
            ).to(_d)
            trainable.append(
                (
                    f"{site_key}.hc_norm.weight",
                    hc.norm_w,
                    _param_export(hc.norm_w, tuple(nw.shape)),
                    nw.dtype,
                    False,
                    "norm",
                )
            )
            return hc

        attn_hc = _make_hc(f"{l_key}.attn_hyper_connection", use_combine=True)
        mlp_hc = _make_hc(f"{l_key}.mlp_hyper_connection", use_combine=True)

        if cfg.layer_types[li] == "linear_attention":
            ak = f"{l_key}.linear_attn"
            cw_t = _get_tensor(f"{ak}.conv1d.weight")
            cb_t = _get_tensor(f"{ak}.conv1d.bias")
            al_t = _get_tensor(f"{ak}.A_log")
            db_t = _get_tensor(f"{ak}.dt_bias")
            nw_t = _get_tensor(f"{ak}.norm.weight")
            if cw_t is None or al_t is None or db_t is None or nw_t is None:
                raise KeyError(f"Missing GDN tensors under {ak}")
            attn_mod: nn.Module = Qwen4GDNLayer(
                num_k_heads=cfg.linear_num_key_heads,
                num_v_heads=cfg.linear_num_value_heads,
                k_head_dim=cfg.linear_key_head_dim,
                v_head_dim=cfg.linear_value_head_dim,
                rms_eps=cfg.rms_norm_eps,
                in_proj_qkv=_wrap_linear(f"{ak}.in_proj_qkv", l_dev, group_tag="dense"),
                in_proj_z=_wrap_linear(f"{ak}.in_proj_z", l_dev, group_tag="dense"),
                in_proj_b=_wrap_linear(f"{ak}.in_proj_b", l_dev, group_tag="dense"),
                in_proj_a=_wrap_linear(f"{ak}.in_proj_a", l_dev, group_tag="dense"),
                out_proj=_wrap_linear(f"{ak}.out_proj", l_dev, group_tag="dense"),
                conv1d_w=cw_t.to(l_dev),
                conv1d_bias=cb_t.to(l_dev) if cb_t is not None else None,
                a_log=al_t.to(l_dev),
                dt_bias=db_t.to(l_dev),
                norm_w=nw_t.to(l_dev),
                gate_activation=cfg.output_gate_type,
            ).to(l_dev)
            assert isinstance(attn_mod, Qwen4GDNLayer)
            trainable.append(
                (
                    f"{ak}.norm.weight",
                    attn_mod.norm_w,
                    _param_export(attn_mod.norm_w, tuple(nw_t.shape)),
                    nw_t.dtype,
                    False,
                    "norm",
                )
            )
        else:
            ak = f"{l_key}.self_attn"
            qn_t = _get_tensor(f"{ak}.q_norm.weight")
            kn_t = _get_tensor(f"{ak}.k_norm.weight")
            if qn_t is None or kn_t is None:
                raise KeyError(f"Missing QSA attention norm tensors under {ak}")
            indexer: Qwen4QSAIndexerLite | None = None
            idx_k = f"{ak}.indexer"
            iqn_t = _get_tensor(f"{idx_k}.q_layernorm.weight")
            ikn_t = _get_tensor(f"{idx_k}.k_layernorm.weight")
            if iqn_t is not None and ikn_t is not None:
                idx_proj = _wrap_linear(f"{idx_k}.index_qk_proj", l_dev, group_tag="dense")
                indexer = Qwen4QSAIndexerLite(
                    n_heads=cfg.indexer_n_heads,
                    head_dim=cfg.indexer_head_dim,
                    token_budget=cfg.indexer_budget,
                    compress_ratio=cfg.indexer_compress_ratio,
                    rms_eps=cfg.rms_norm_eps,
                    index_qk_proj=idx_proj,
                    q_norm_w=iqn_t.to(l_dev),
                    k_norm_w=ikn_t.to(l_dev),
                ).to(l_dev)
            attn_mod = Qwen4QSAAttentionLayer(
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                rms_eps=cfg.rms_norm_eps,
                q_proj=_wrap_linear(f"{ak}.q_proj", l_dev, group_tag="dense"),
                k_proj=_wrap_linear(f"{ak}.k_proj", l_dev, group_tag="dense"),
                v_proj=_wrap_linear(f"{ak}.v_proj", l_dev, group_tag="dense"),
                o_proj=_wrap_linear(f"{ak}.o_proj", l_dev, group_tag="dense"),
                q_norm_w=qn_t.to(l_dev),
                k_norm_w=kn_t.to(l_dev),
                qsa_indexer=indexer,
                sparse_threshold=cfg.sparse_threshold,
            ).to(l_dev)
            trainable.append(
                (
                    f"{ak}.q_norm.weight",
                    attn_mod.q_norm_w,
                    _param_export(attn_mod.q_norm_w, tuple(qn_t.shape)),
                    qn_t.dtype,
                    False,
                    "norm",
                )
            )
            trainable.append(
                (
                    f"{ak}.k_norm.weight",
                    attn_mod.k_norm_w,
                    _param_export(attn_mod.k_norm_w, tuple(kn_t.shape)),
                    kn_t.dtype,
                    False,
                    "norm",
                )
            )

        mk = f"{l_key}.mlp"
        if cfg.use_moe:
            router_w = _get_tensor(f"{mk}.gate.weight")
            if router_w is None:
                raise KeyError(f"Missing MoE router weight {mk}.gate.weight")

            def _can_group_experts(
                _mk: str = mk, _l_dev: torch.device = l_dev
            ) -> tuple[bool, bool]:
                """Return (eligible, is_packed_exl3)."""
                if use_grouped_moe is False or cfg.num_experts <= 0:
                    return False, False
                all_packed = True
                all_dense = True
                for e_idx in range(cfg.num_experts):
                    for p_name in ("gate_proj", "up_proj", "down_proj"):
                        kp = f"{_mk}.experts.{e_idx}.{p_name}"
                        if f"{kp}.bias" in shard_map:
                            return False, False
                        has_p = (
                            f"{kp}.trellis" in shard_map
                            and f"{kp}.suh" in shard_map
                            and f"{kp}.svh" in shard_map
                        )
                        has_d = f"{kp}.weight" in shard_map
                        all_packed = all_packed and has_p
                        all_dense = all_dense and has_d
                if all_packed:
                    auto_ok = _HAS_RECONSTRUCT_HAD_BATCH and _l_dev.type == "cuda"
                    if not (auto_ok or use_grouped_moe is True):
                        return False, False
                    t0 = _get_tensor(f"{_mk}.experts.0.gate_proj.trellis")
                    t1 = _get_tensor(f"{_mk}.experts.0.down_proj.trellis")
                    if t0 is None or t1 is None:
                        return False, False
                    shapes_ok = (
                        t0.shape[0] * 16 % 128 == 0
                        and t0.shape[1] * 16 % 128 == 0
                        and t1.shape[0] * 16 % 128 == 0
                        and t1.shape[1] * 16 % 128 == 0
                    )
                    return shapes_ok, True
                if use_grouped_moe is True and all_dense:
                    return True, False
                return False, False

            can_group, grp_is_packed = _can_group_experts()
            experts: list[Qwen4DenseMLP] = []
            grouped_mod: Qwen4GroupedMoEExperts | None = None
            if can_group:
                grp_projs: dict[str, EXL3GroupedProjection] = {}
                for p_name in ("gate_proj", "up_proj", "down_proj"):
                    if grp_is_packed:
                        t_list: list[torch.Tensor] = []
                        svh_list: list[torch.Tensor] = []
                        suh_list: list[torch.Tensor] = []
                        kb_list: list[float] = []
                        mcg_list: list[bool] = []
                        mul1_list: list[bool] = []
                        row_keys: list[str] = []
                        orig_dt = torch.float16
                        for e_idx in range(cfg.num_experts):
                            kp = f"{mk}.experts.{e_idx}.{p_name}"
                            tr = _get_tensor(f"{kp}.trellis")
                            su = _get_tensor(f"{kp}.suh")
                            sv = _get_tensor(f"{kp}.svh")
                            assert tr is not None and su is not None and sv is not None
                            if e_idx == 0:
                                orig_dt = sv.dtype
                            t_list.append(tr)
                            suh_list.append(su)
                            svh_list.append(sv)
                            kb_list.append(float(tr.shape[2]) / 16.0)
                            mcg_flag = f"{kp}.mcg" in shard_map
                            mcg_list.append(mcg_flag)
                            mul1_list.append((f"{kp}.mul1" in shard_map) or (not mcg_flag))
                            row_keys.append(f"{kp}.svh")
                        g_proj = EXL3GroupedProjection(
                            t_list,
                            svh_list,
                            suh_list,
                            k_bits_list=kb_list,
                            mcg_list=mcg_list,
                            mul1_list=mul1_list,
                            is_rotated=True,
                            row_keys=row_keys,
                            device=l_dev,
                        )
                        used_compressed += cfg.num_experts
                        stack_key = f"{mk}.experts.{p_name}.svh_grouped"
                        exp_fn = g_proj.effective_svh
                        exp_fn_wrapped: Callable[[], torch.Tensor]

                        def _make_grouped_export(
                            _fn: Callable[[], torch.Tensor] = exp_fn,
                            _rk: tuple[str, ...] = tuple(row_keys),
                        ) -> Callable[[], torch.Tensor]:
                            def _export() -> torch.Tensor:
                                return _fn()

                            _export._row_keys = _rk  # type: ignore[attr-defined]
                            return _export

                        exp_fn_wrapped = _make_grouped_export()
                        trainable.append(
                            (stack_key, g_proj.svh_delta, exp_fn_wrapped, orig_dt, True, "expert")
                        )
                    else:
                        w_list: list[torch.Tensor] = []
                        svh_list = []
                        suh_list = []
                        for e_idx in range(cfg.num_experts):
                            kp = f"{mk}.experts.{e_idx}.{p_name}"
                            w_t = _get_tensor(f"{kp}.weight")
                            assert w_t is not None
                            w_kn = w_t.to(torch.float32).T.contiguous()
                            w_list.append(w_kn)
                            suh_list.append(torch.ones((w_kn.shape[0],), dtype=torch.float32))
                            svh_list.append(torch.ones((w_kn.shape[1],), dtype=torch.float32))
                        g_proj = EXL3GroupedProjection(
                            w_list,
                            svh_list,
                            suh_list,
                            is_rotated=False,
                            device=l_dev,
                        )
                    grp_projs[p_name] = g_proj
                grouped_mod = Qwen4GroupedMoEExperts(
                    gate_proj=grp_projs["gate_proj"],
                    up_proj=grp_projs["up_proj"],
                    down_proj=grp_projs["down_proj"],
                )
            else:
                for e_idx in range(cfg.num_experts):
                    ek = f"{mk}.experts.{e_idx}"
                    experts.append(
                        Qwen4DenseMLP(
                            gate_proj=_wrap_linear(f"{ek}.gate_proj", l_dev, group_tag="expert"),
                            up_proj=_wrap_linear(f"{ek}.up_proj", l_dev, group_tag="expert"),
                            down_proj=_wrap_linear(f"{ek}.down_proj", l_dev, group_tag="expert"),
                        )
                    )
            shared_mlp: Qwen4DenseMLP | None = None
            sh_gate_w: torch.Tensor | None = None
            if (
                f"{mk}.shared_expert.gate_proj.trellis" in shard_map
                or f"{mk}.shared_expert.gate_proj.weight" in shard_map
            ):
                sk = f"{mk}.shared_expert"
                shared_mlp = Qwen4DenseMLP(
                    gate_proj=_wrap_linear(f"{sk}.gate_proj", l_dev, group_tag="dense"),
                    up_proj=_wrap_linear(f"{sk}.up_proj", l_dev, group_tag="dense"),
                    down_proj=_wrap_linear(f"{sk}.down_proj", l_dev, group_tag="dense"),
                )
                sh_gate_w = _get_tensor(f"{mk}.shared_expert_gate.weight")
            mlp_mod: nn.Module = Qwen4MoEMLP(
                router_w=router_w.to(l_dev),
                top_k=cfg.num_experts_per_tok,
                experts=experts,
                shared_expert=shared_mlp,
                shared_expert_gate_w=sh_gate_w.to(l_dev) if sh_gate_w is not None else None,
                grouped_experts=grouped_mod,
            ).to(l_dev)
        else:
            mlp_mod = Qwen4DenseMLP(
                gate_proj=_wrap_linear(f"{mk}.gate_proj", l_dev, group_tag="dense"),
                up_proj=_wrap_linear(f"{mk}.up_proj", l_dev, group_tag="dense"),
                down_proj=_wrap_linear(f"{mk}.down_proj", l_dev, group_tag="dense"),
            ).to(l_dev)

        blocks.append(
            Qwen4DecoderBlock(
                attn_hc=attn_hc,
                attn=attn_mod,
                mlp_hc=mlp_hc,
                mlp=mlp_mod,
                ple=ple_mod,
            )
        )

    final_key = f"{prefix}.hyper_connection_mixer"
    fnw = _get_tensor(f"{final_key}.hc_norm.weight")
    fdw = _get_tensor(f"{final_key}.input_mix_weight_down.weight")
    fuw = _get_tensor(f"{final_key}.input_mix_weight_up.weight")
    if fnw is None or fdw is None or fuw is None:
        raise KeyError(f"Missing final hyper_connection_mixer tensors under {final_key}")
    final_mixer = Qwen4GatedResidual(
        hc_mult=cfg.hc_mult,
        hidden_size=cfg.hidden_size,
        rms_eps=cfg.rms_norm_eps,
        norm_w=fnw.to(head_dev),
        down_w=fdw.to(head_dev),
        up_w=fuw.to(head_dev),
        inject_w=None,
        use_combine=False,
    ).to(head_dev)
    trainable.append(
        (
            f"{final_key}.hc_norm.weight",
            final_mixer.norm_w,
            _param_export(final_mixer.norm_w, tuple(fnw.shape)),
            fnw.dtype,
            False,
            "norm",
        )
    )

    lm_head_w = _get_tensor("lm_head.weight")
    if lm_head_w is None:
        lm_head_w = emb_w
    lm_head_w = lm_head_w.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    shard_cache.clear()
    gc.collect()
    return embed, blocks, final_mixer, lm_head_w, trainable, layer_devs, head_dev, used_compressed


def _resolve_qwen4_runtime_batching(
    dev: torch.device,
    grad_accum: int,
    micro_batch_size: int | None,
    checkpoint_stride: int | None,
    use_checkpoint: bool,
    *,
    free_vram_gib: float | None = None,
) -> tuple[int, int]:
    """Choose lossless microbatch size and checkpoint stride from available VRAM."""
    accum = max(1, int(grad_accum))
    free_gib = 0.0
    if free_vram_gib is not None:
        free_gib = float(free_vram_gib)
    elif dev.type == "cuda" and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            free_gib = float(free_bytes) / float(1024**3)
        except RuntimeError:
            free_gib = 0.0

    if micro_batch_size is not None:
        mbs = max(1, min(accum, int(micro_batch_size)))
    elif dev.type == "cuda" or free_vram_gib is not None:
        if free_gib >= 38.0:
            mbs = min(accum, 4)
        elif free_gib >= 20.0:
            mbs = min(accum, 2)
        else:
            mbs = 1
    else:
        mbs = 1

    if not use_checkpoint:
        stride = 0
    elif checkpoint_stride is not None:
        stride = max(1, int(checkpoint_stride))
    elif mbs == 1 and free_gib >= 24.0:
        stride = 2
    else:
        stride = 1
    return mbs, stride


def run_qwen4_exl3_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    steps: int = 24,
    dense_lr: float = 1.2e-3,
    expert_lr: float = 4.0e-4,
    norm_lr: float = 3.0e-4,
    warmup_steps: int = 4,
    grad_accum: int = 4,
    anchor_wd: float = 1e-3,
    eval_every: int = 8,
    val_eval_limit: int = 8,
    alpha: float = 0.1,
    chunk_size: int = 8192,
    shuffle_seed: int = 2026,
    force: bool = False,
    ulp_snap: bool = True,
    slice_cols: int = 2048,
    teacher_cache_path: Path | str | None = None,
    device: str | torch.device | None = None,
    multi_gpu: bool = True,
    output_multiplier: float | None = None,
    final_logit_softcapping: float | None = None,
    parity_max_rel_err: float = 0.25,
    parity_min_cos_sim: float = 0.98,
    engine_min_improve_ratio: float = 0.998,
    engine_max_p99_ratio: float = 1.02,
    compressed_linear_cls: type[nn.Module] | None = None,
    collect_teacher_fn: Callable[
        [Path, Sequence[torch.Tensor], Sequence[torch.Tensor], torch.device],
        tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float],
    ]
    | None = None,
    exl3_hidden_fn: Callable[
        [Path, Sequence[torch.Tensor], torch.device], tuple[list[torch.Tensor], torch.Tensor | None]
    ]
    | None = None,
    ple_embeddings: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None,
    use_checkpoint: bool = True,
    micro_batch_size: int | None = None,
    checkpoint_stride: int | None = None,
    use_grouped_moe: bool | None = None,
    token_weights: list[torch.Tensor] | None = None,
    cal_data_path: Path | str | None = None,
    row_pool_labels: Sequence[str] | None = None,
    auto_polish_mix: bool = True,
    polish_onpolicy_frac: float | None = None,
    disable_onq: bool = False,
) -> dict[str, Any]:
    """Native compressed-EXL3 differentiable polish for Qwen4 / Qwen4Exp checkpoints."""
    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"skipped: polish disabled for bpw={bits:.2f} "
                f"(auto_max={POLISH_AUTO_MAX_BPW:g}, hard_disable={POLISH_HARD_DISABLE_BPW:g})"
            ),
        }
    if not train_batches or not val_batches:
        return {"applied": False, "accepted": False, "reason": "skipped: empty batches"}

    root = Path(out_dir)
    ref_path = Path(ref_dir)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = parse_qwen4_config(cfg_raw)
    shard_map = load_shard_map(root)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    eff_out_mult = cfg.output_multiplier if output_multiplier is None else float(output_multiplier)
    eff_softcap = (
        cfg.final_logit_softcapping
        if final_logit_softcapping is None
        else float(final_logit_softcapping)
    )
    onq_frac = resolve_onq_fraction(bits, polish_onpolicy_frac, disable_onq=disable_onq)
    eff_token_weights = token_weights
    if eff_token_weights is None and cal_data_path is not None:
        eff_token_weights = load_cal_token_weights(cal_data_path, len(train_batches))

    # 1. Load or compute teacher pre-head hidden states (<4 GB VRAM, PLE on CPU RAM).
    teacher_train: list[torch.Tensor] | None = None
    teacher_val: list[torch.Tensor] | None = None
    teacher_lm_head: torch.Tensor | None = None
    resolved_cache = resolve_teacher_cache_path(root, teacher_cache_path)
    if resolved_cache is not None and resolved_cache.is_file():
        loaded = _load_teacher_cache_any(
            resolved_cache, len(train_batches), len(val_batches), allow_prefix=True
        )
        if loaded is not None:
            teacher_train, teacher_val, teacher_lm_head = loaded
            if len(teacher_train) < len(train_batches):
                train_batches = list(train_batches[: len(teacher_train)])
                if eff_token_weights is not None:
                    eff_token_weights = list(eff_token_weights[: len(teacher_train)])
                print(
                    f"[qwen4-polish] loaded budgeted teacher cache: "
                    f"train={len(teacher_train)}, val={len(teacher_val)}",
                    flush=True,
                )

    if teacher_train is None or teacher_val is None:
        if collect_teacher_fn is None:
            return {
                "applied": False,
                "accepted": False,
                "reason": "qwen4_teacher_cache_missing: supply teacher_cache_path or collect_teacher_fn",
            }
        teacher_train, teacher_val, teacher_lm_head, s_mult, s_cap = collect_teacher_fn(
            ref_path, train_batches, val_batches, dev
        )
        if output_multiplier is None:
            eff_out_mult = s_mult
        if final_logit_softcapping is None:
            eff_softcap = s_cap

    # 2. Build native compressed-EXL3 Qwen4 runner (NO HF BF16 model loaded).
    def _noop_cleanup() -> None:
        return None

    ple_cleanup: Callable[[], None] = _noop_cleanup
    eff_ple_embeddings = ple_embeddings
    if cfg.ple_layer_ids and eff_ple_embeddings is None:
        eff_ple_embeddings, ple_cleanup = _load_cpu_ple_embeddings(root, cfg, device=dev)
    lin_cls = compressed_linear_cls or _Qwen4FallbackCompressedLinear
    try:
        (
            embed,
            blocks,
            final_mixer,
            lm_head_w,
            trainable,
            layer_devs,
            head_dev,
            used_compressed,
        ) = _build_qwen4_runner_from_shards(
            root,
            cfg,
            shard_map,
            dev,
            compressed_linear_cls=lin_cls,
            slice_cols=slice_cols,
            multi_gpu=multi_gpu,
            ple_embeddings=eff_ple_embeddings,
            use_grouped_moe=use_grouped_moe,
        )
    except Exception:
        ple_cleanup()
        raise
    if teacher_lm_head is not None and "lm_head.weight" not in shard_map:
        lm_head_w = teacher_lm_head.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    rope_cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(seq_len: int, r_dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (seq_len, r_dev)
        if key not in rope_cache:
            rope_cache[key] = _build_rope_tables(seq_len, cfg.rotary_dim, cfg.rope_theta, r_dev)
        return rope_cache[key]

    def _build_ple_hist(ids_cpu: torch.Tensor) -> torch.Tensor:
        ctx = max(0, cfg.ngram_size - 1)
        pad = torch.full((ids_cpu.shape[0], ctx), cfg.eos_token_id, dtype=torch.long, device="cpu")
        return torch.cat((pad, ids_cpu), dim=1)

    def _forward_pre_head(
        batch: torch.Tensor,
        *,
        use_ckpt: bool,
        ckpt_stride: int = 1,
        precomputed_ple: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(
            device=layer_devs[0], dtype=torch.long
        )
        x = embed(ids).float()
        streams = x.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
        seq_len = int(ids.shape[1])

        ple_hist: torch.Tensor | None = None
        if cfg.ple_layer_ids and precomputed_ple is None:
            ple_hist = _build_ple_hist(ids.detach().cpu())

        for li, blk in enumerate(blocks):
            l_dev = layer_devs[li]
            if streams.device != l_dev:
                streams = streams.to(l_dev)
            cos, sin = _get_rope(seq_len, l_dev)
            ple_emb_li: torch.Tensor | None = None
            if blk.ple is not None:
                if precomputed_ple is not None and li in precomputed_ple:
                    ple_emb_li = precomputed_ple[li]
                elif (
                    ple_hist is not None
                    and isinstance(blk.ple, Qwen4PLELayer)
                    and blk.ple._ple_embedding_fn is not None
                ):
                    with torch.no_grad():
                        ple_emb_li = blk.ple._ple_embedding_fn(ple_hist)
            do_ckpt = bool(
                use_ckpt
                and ckpt_stride >= 1
                and (li % ckpt_stride == 0)
                and torch.is_grad_enabled()
                and streams.requires_grad
            )
            if do_ckpt:

                def _run_blk(
                    s_in: torch.Tensor,
                    _blk: nn.Module = blk,
                    _cos: torch.Tensor = cos,
                    _sin: torch.Tensor = sin,
                    _ple_emb: torch.Tensor | None = ple_emb_li,
                ) -> torch.Tensor:
                    return _blk(s_in, cos=_cos, sin=_sin, token_history=None, ple_emb=_ple_emb)

                streams = torch_checkpoint(_run_blk, streams, use_reentrant=False)
            else:
                streams = blk(
                    streams,
                    cos=cos,
                    sin=sin,
                    token_history=None if ple_emb_li is not None else ple_hist,
                    ple_emb=ple_emb_li,
                )

        if streams.device != head_dev:
            streams = streams.to(head_dev)
        return final_mixer(streams)

    # 3. Mandatory Step-0 parity gate against actual exllamav3 Model forward.
    exl3_hidden_runner = exl3_hidden_fn or _collect_exl3_pre_head_hiddens
    before_exl3_h, exl3_lm_head = exl3_hidden_runner(root, val_batches, head_dev)
    if exl3_lm_head is not None and "lm_head.weight" not in shard_map:
        lm_head_w = exl3_lm_head.detach().to(device=head_dev, dtype=torch.float16).contiguous()

    with torch.no_grad():
        h_student_0 = _forward_pre_head(val_batches[0], use_ckpt=False)
    parity_cos_sim = float(
        F.cosine_similarity(
            h_student_0.detach().float().cpu().reshape(-1),
            before_exl3_h[0].detach().float().cpu().reshape(-1),
            dim=0,
        ).item()
    )
    parity_ok, parity_rel_err = evaluate_step0_parity(
        h_student_0,
        before_exl3_h[0],
        max_rel_err=parity_max_rel_err,
        min_cos_sim=parity_min_cos_sim,
    )
    if not parity_ok:
        ple_cleanup()
        gc.collect()
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"step0_parity_failed: rel_err={parity_rel_err:.6g} "
                f"(max={parity_max_rel_err:.6g}), cos_sim={parity_cos_sim:.6g} "
                f"(min={parity_min_cos_sim:.6g})"
            ),
            "step0_rel_err": parity_rel_err,
            "step0_cos_sim": parity_cos_sim,
            "used_compressed": used_compressed,
        }

    # Compute baseline exllamav3 engine KLD before any shard edits.
    before_eng_kls: list[torch.Tensor] = []
    with torch.no_grad():
        for idx, h_e in enumerate(before_exl3_h):
            h_t = teacher_val[idx].to(head_dev)
            before_eng_kls.append(
                _chunked_kl_tokens(
                    h_e.to(head_dev),
                    h_t,
                    lm_head_w,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                ).cpu()
            )
    before_engine_kld = _stats_from_kls(torch.cat(before_eng_kls, dim=0))
    loop_rate_before = (
        greedy_loop_rate_from_hidden(before_exl3_h, lm_head_w, chunk_size=chunk_size)
        if onq_frac > 0.0
        else 0.0
    )
    loop_rate_after = loop_rate_before

    eval_val_count = (
        min(len(val_batches), int(val_eval_limit)) if int(val_eval_limit) > 0 else len(val_batches)
    )
    eval_val_batches = val_batches[:eval_val_count]

    val_ple_cache: list[dict[int, torch.Tensor]] = []
    if cfg.ple_layer_ids:
        with torch.no_grad():
            for batch in eval_val_batches:
                ids_cpu = (
                    (batch if batch.ndim == 2 else batch.unsqueeze(0))
                    .detach()
                    .to(device="cpu", dtype=torch.long)
                )
                ple_hist = _build_ple_hist(ids_cpu)
                entry: dict[int, torch.Tensor] = {}
                for li, blk in enumerate(blocks):
                    if isinstance(blk.ple, Qwen4PLELayer) and blk.ple._ple_embedding_fn is not None:
                        entry[li] = blk.ple._ple_embedding_fn(ple_hist).detach().cpu()
                val_ple_cache.append(entry)

    def _eval_runner_kld() -> dict[str, float]:
        kls: list[torch.Tensor] = []
        with torch.no_grad():
            for idx, batch in enumerate(eval_val_batches):
                ple_entry = val_ple_cache[idx] if idx < len(val_ple_cache) else None
                h_s = _forward_pre_head(batch, use_ckpt=False, precomputed_ple=ple_entry)
                h_t = teacher_val[idx].to(head_dev)
                kls.append(
                    _chunked_kl_tokens(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    ).cpu()
                )
        return _stats_from_kls(torch.cat(kls, dim=0))

    before_kld = _eval_runner_kld()
    best_kld = dict(before_kld)
    originals = {k: p.detach().clone() for k, p, *_ in trainable}
    best_state = {k: p.detach().clone() for k, p, *_ in trainable}

    # Optional automatic pool KL scan & Group-DRO row weighting via solve_polish_cal_mix.
    auto_polish_mix_weights: dict[str, float] | None = None
    row_weights: torch.Tensor | None = None
    if auto_polish_mix and row_pool_labels is not None and len(row_pool_labels) > 0:
        eff_labels = [str(lbl) for lbl in row_pool_labels[: len(train_batches)]]
        if len(eff_labels) == len(train_batches):
            scan_limit = min(len(train_batches), 64)
            scan_step = max(1, len(train_batches) // scan_limit)
            scan_indices = list(range(0, len(train_batches), scan_step))[:scan_limit]
            pool_kl_sums: dict[str, float] = {}
            pool_kl_cnts: dict[str, int] = {}
            with torch.no_grad():
                for s_idx in scan_indices:
                    h_s = _forward_pre_head(train_batches[s_idx], use_ckpt=False)
                    h_t = teacher_train[s_idx].to(head_dev)
                    tok_kl = _chunked_kl_tokens(
                        h_s,
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    )
                    lbl = eff_labels[s_idx]
                    pool_kl_sums[lbl] = pool_kl_sums.get(lbl, 0.0) + float(tok_kl.mean().item())
                    pool_kl_cnts[lbl] = pool_kl_cnts.get(lbl, 0) + 1
            pool_kl_gaps = {
                lbl: pool_kl_sums[lbl] / float(pool_kl_cnts[lbl]) for lbl in pool_kl_sums
            }
            row_weights, auto_polish_mix_weights = resolve_auto_polish_row_weights(
                pool_kl_gaps, eff_labels
            )
            print(
                f"[qwen4-polish] auto_polish_mix weights={auto_polish_mix_weights}",
                flush=True,
            )

    # 4. Split AdamW param groups: dense svh, routed expert svh, norms (routers & HC projections frozen).
    dense_params = [p for _, p, _, _, is_rel, g in trainable if is_rel and g == "dense"]
    expert_params = [p for _, p, _, _, is_rel, g in trainable if is_rel and g == "expert"]
    norm_params = [p for _, p, _, _, is_rel, g in trainable if (not is_rel) and g == "norm"]

    param_groups: list[dict[str, Any]] = []
    if dense_params:
        param_groups.append({"params": dense_params, "lr": float(dense_lr)})
    if expert_params:
        param_groups.append({"params": expert_params, "lr": float(expert_lr)})
    if norm_params:
        param_groups.append({"params": norm_params, "lr": float(norm_lr)})
    if not param_groups:
        val_ple_cache.clear()
        ple_cleanup()
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: no trainable Qwen4 svh or norm parameters found",
            "step0_rel_err": parity_rel_err,
        }

    t_start = time.monotonic()
    total_steps = max(1, int(steps))
    accum = max(1, int(grad_accum))
    ev_every = max(1, int(eval_every))
    log_every = max(1, min(8, total_steps))
    cur_mbs, cur_stride = _resolve_qwen4_runtime_batching(
        dev, accum, micro_batch_size, checkpoint_stride, use_checkpoint
    )
    used_grouped_moe = any(
        getattr(getattr(blk, "mlp", None), "grouped_experts", None) is not None for blk in blocks
    )
    print(
        f"[qwen4-polish] start arch={cfg.arch} params={len(trainable)} "
        f"compressed={used_compressed} steps={total_steps} accum={accum} "
        f"mbs={cur_mbs} ckpt_stride={cur_stride} fla={int(_HAS_FLA_AUTOGRAD)} "
        f"grouped_moe={int(used_grouped_moe)} "
        f"val={eval_val_count}/{len(val_batches)} step0_rel={parity_rel_err:.4f} step0_cos={parity_cos_sim:.5f} "
        f"before_eng={before_engine_kld['mean']:.5f} (p99={before_engine_kld['p99']:.5f}) "
        f"before_run={before_kld['mean']:.5f}",
        flush=True,
    )

    all_cuda = dev.type == "cuda" and all(p.is_cuda for _, p, *_ in trainable)
    if all_cuda:
        try:
            opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, fused=True)
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, foreach=None)
    else:
        opt = torch.optim.AdamW(param_groups, eps=1e-6, weight_decay=0.0, foreach=None)
    wu = max(0, min(int(warmup_steps), total_steps - 1))

    def _lr_lambda(s: int) -> float:
        if wu > 0 and s < wu:
            return float(s + 1) / float(wu)
        prog = float(s - wu) / float(max(1, total_steps - wu))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    n_train = len(train_batches)
    g_shuf = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
    train_order = torch.randperm(n_train, generator=g_shuf).tolist()
    cursor = 0
    losses: list[float] = []
    # Keep EMA grads on each parameter's own device to avoid 30k+ blocking D2H copies per step.
    ema_grads: dict[str, torch.Tensor] = {}
    ema_start = max(0, total_steps - 8)
    ema_decay = 0.8

    for step in range(total_steps):
        step_indices = [train_order[(cursor + j) % n_train] for j in range(accum)]
        while True:
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            # Group equal-seqlen samples greedily into chunks of up to cur_mbs rows.
            mb_groups: list[list[int]] = []
            by_len: dict[int, list[int]] = {}
            for i in step_indices:
                slen = int(train_batches[i].shape[-1])
                bucket = by_len.get(slen)
                if bucket is None or len(bucket) >= cur_mbs:
                    bucket = [i]
                    by_len[slen] = bucket
                    mb_groups.append(bucket)
                else:
                    bucket.append(i)
            try:
                for mb_ids in mb_groups:
                    k = len(mb_ids)
                    if k == 1:
                        x_mb = train_batches[mb_ids[0]]
                        ht_mb = teacher_train[mb_ids[0]].to(head_dev)
                        tw_mb = (
                            eff_token_weights[mb_ids[0]]
                            if (
                                eff_token_weights is not None and mb_ids[0] < len(eff_token_weights)
                            )
                            else None
                        )
                    else:
                        x_mb = torch.cat(
                            [
                                b if b.ndim == 2 else b.unsqueeze(0)
                                for b in (train_batches[i] for i in mb_ids)
                            ],
                            dim=0,
                        )
                        ht_mb = torch.cat(
                            [
                                t if t.ndim == 3 else t.unsqueeze(0)
                                for t in (teacher_train[i] for i in mb_ids)
                            ],
                            dim=0,
                        ).to(head_dev)
                        tw_parts: list[torch.Tensor] = []
                        has_any_tw = False
                        for i in mb_ids:
                            row_len = int(train_batches[i].shape[-1])
                            if eff_token_weights is not None and i < len(eff_token_weights):
                                has_any_tw = True
                                w_row = align_token_weights_for_batch(
                                    eff_token_weights[i], row_len, torch.device("cpu")
                                )
                                assert w_row is not None
                                tw_parts.append(w_row)
                            else:
                                tw_parts.append(torch.ones((row_len,), dtype=torch.float32))
                        tw_mb = torch.cat(tw_parts, dim=0) if has_any_tw else None
                    h_s = _forward_pre_head(
                        x_mb,
                        use_ckpt=use_checkpoint,
                        ckpt_stride=cur_stride,
                    )
                    if tw_mb is not None:
                        off_loss = weighted_chunked_skewed_fkl(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            tw_mb,
                            alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                    else:
                        off_loss = chunked_skewed_fkl(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                    if onq_frac > 0.0:
                        onq_loss = onq_loss_from_hidden(
                            h_s,
                            ht_mb,
                            lm_head_w,
                            onq_frac=onq_frac,
                            skew_alpha=alpha,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                        kl_loss = (1.0 - onq_frac) * off_loss + onq_frac * onq_loss
                    else:
                        kl_loss = off_loss
                    row_w = (
                        sum(float(row_weights[i].item()) for i in mb_ids) / float(max(1, k))
                        if row_weights is not None
                        else 1.0
                    )
                    weight = (float(k) / float(accum)) * row_w
                    (kl_loss * weight).backward()
                    step_loss += float(kl_loss.detach().item()) * weight
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if cur_mbs > 1 or cur_stride > 1:
                    if cur_mbs > 1:
                        cur_mbs = max(1, cur_mbs // 2)
                    else:
                        cur_stride = 1
                    print(
                        f"[qwen4-polish] OOM at step={step + 1}; retrying with "
                        f"mbs={cur_mbs} ckpt_stride={cur_stride}",
                        flush=True,
                    )
                    continue
                capped_b, capped_tw, capped_th, n_cap = cap_batches_for_oom(
                    train_batches,
                    max_seq_len=4096,
                    token_weights=eff_token_weights,
                    teacher_hiddens=teacher_train,
                )
                if n_cap > 0:
                    train_batches = capped_b
                    eff_token_weights = capped_tw
                    if capped_th is not None:
                        teacher_train = capped_th
                    continue
                raise
        cursor += accum

        if anchor_wd > 0.0:
            with torch.no_grad():
                by_dev: dict[
                    torch.device, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]
                ] = {}
                for key, p, *_ in trainable:
                    if p.grad is None:
                        continue
                    g_l, p_l, o_l = by_dev.setdefault(p.device, ([], [], []))
                    g_l.append(p.grad)
                    p_l.append(p.detach())
                    o_l.append(originals[key])
                for g_l, p_l, o_l in by_dev.values():
                    diff_l = torch._foreach_sub(p_l, o_l)
                    torch._foreach_add_(g_l, diff_l, alpha=float(anchor_wd))

        if ulp_snap and step >= ema_start:
            with torch.no_grad():
                upd_by_dev: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
                for key, p, _, dt, is_rel, _ in trainable:
                    if is_rel and dt == torch.float16 and p.grad is not None:
                        g_cur = p.grad.detach()
                        if key in ema_grads:
                            e_l, g_l_upd = upd_by_dev.setdefault(p.device, ([], []))
                            e_l.append(ema_grads[key])
                            g_l_upd.append(g_cur.to(ema_grads[key].dtype))
                        else:
                            ema_grads[key] = g_cur.float().clone()
                for e_l, g_l_upd in upd_by_dev.values():
                    torch._foreach_mul_(e_l, ema_decay)
                    torch._foreach_add_(e_l, g_l_upd, alpha=1.0 - ema_decay)

        torch.nn.utils.clip_grad_norm_([p for _, p, *_ in trainable], max_norm=1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

        is_eval = ((step + 1) % ev_every == 0) or (step + 1 == total_steps)
        if is_eval or (step == 0) or ((step + 1) % log_every == 0):
            elapsed = time.monotonic() - t_start
            eta = (elapsed / float(step + 1)) * float(total_steps - step - 1)
            msg = (
                f"[qwen4-polish] step={step + 1}/{total_steps} loss={step_loss:.5f} "
                f"lr={sched.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s eta={eta:.1f}s"
            )
            if is_eval:
                cand_kld = _eval_runner_kld()
                improved = (
                    math.isfinite(cand_kld["mean"])
                    and cand_kld["mean"] < best_kld["mean"]
                    and cand_kld["p99"] <= before_kld["p99"] * engine_max_p99_ratio
                )
                if improved:
                    best_kld = dict(cand_kld)
                    best_state = {k: p.detach().clone() for k, p, *_ in trainable}
                msg += (
                    f" | val_mean={cand_kld['mean']:.5f} val_med={cand_kld['med']:.5f} "
                    f"val_p99={cand_kld['p99']:.5f} best={best_kld['mean']:.5f}"
                    f"{' *' if improved else ''}"
                )
            print(msg, flush=True)

    val_ple_cache.clear()

    with torch.no_grad():
        for key, p, *_ in trainable:
            p.copy_(best_state[key])

    # Optional gradient-guided FP16 ULP snapping for relative svh scales.
    export_updates: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for key, _p, export_fn, dt, is_rel, _ in trainable:
            row_keys = getattr(export_fn, "_row_keys", None)
            if row_keys is not None:
                eff_t = export_fn().detach().float()
                g_snap = (
                    ema_grads.get(key) if (ulp_snap and is_rel and dt == torch.float16) else None
                )
                snapped = (
                    _snap_fp16_local(eff_t, g_snap.to(eff_t.device), midpoint_band=0.5).to(dt).cpu()
                    if g_snap is not None
                    else eff_t.to(dt).cpu()
                )
                for e_idx, ek in enumerate(row_keys):
                    if ek in shard_map:
                        export_updates[ek] = snapped[e_idx].contiguous()
                continue
            if key not in shard_map:
                continue
            eff_t = export_fn().detach().float()
            g_snap = ema_grads.get(key) if (ulp_snap and is_rel and dt == torch.float16) else None
            if g_snap is not None:
                cand16 = _snap_fp16_local(eff_t, g_snap.to(eff_t.device), midpoint_band=0.5)
                export_updates[key] = cand16.to(dt).cpu()
            else:
                export_updates[key] = eff_t.to(dt).cpu()

    # 5. Mandatory post-polish actual exllamav3 engine acceptance gate with exact byte rollback.
    backup = _backup_shard_tensors(root, shard_map, list(export_updates.keys()))
    header_cache: dict[Any, Any] = {}
    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for key, val_t in export_updates.items():
        rel = shard_map[key]
        by_shard.setdefault(rel, {})[key] = val_t
    for rel, updates in by_shard.items():
        patch_tensors_in_place_batched(root / rel, updates, header_cache=header_cache)

    try:
        after_exl3_h, _ = exl3_hidden_runner(root, val_batches, head_dev)
        after_eng_kls: list[torch.Tensor] = []
        with torch.no_grad():
            for idx, h_e in enumerate(after_exl3_h):
                h_t = teacher_val[idx].to(head_dev)
                after_eng_kls.append(
                    _chunked_kl_tokens(
                        h_e.to(head_dev),
                        h_t,
                        lm_head_w,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    ).cpu()
                )
        after_engine_kld = _stats_from_kls(torch.cat(after_eng_kls, dim=0))
        accepted, reason = evaluate_engine_gate(
            before_engine_kld["mean"],
            before_engine_kld["p99"],
            after_engine_kld["mean"],
            after_engine_kld["p99"],
            min_improve_ratio=engine_min_improve_ratio,
            max_p99_ratio=engine_max_p99_ratio,
        )
        onq_gate_ok = True
        if onq_frac > 0.0:
            loop_rate_after = greedy_loop_rate_from_hidden(
                after_exl3_h, lm_head_w, chunk_size=chunk_size
            )
            if accepted:
                onq_gate_ok, onq_reason = check_onq_rollback_gate(
                    val_kld_before=before_engine_kld["mean"],
                    val_kld_after=after_engine_kld["mean"],
                    loop_rate_before=loop_rate_before,
                    loop_rate_after=loop_rate_after,
                )
                if not onq_gate_ok:
                    accepted = False
                    reason = onq_reason
    except Exception as exc:
        ple_cleanup()
        _restore_shard_tensors(root, backup)
        raise RuntimeError(
            f"Post-polish engine gate failed; restored original shards: {exc}"
        ) from exc

    if not accepted:
        _restore_shard_tensors(root, backup)

    print(
        f"[qwen4-polish] gate accepted={accepted} reason={reason} "
        f"before_eng={before_engine_kld['mean']:.5f} (p99={before_engine_kld['p99']:.5f}) "
        f"after_eng={after_engine_kld['mean']:.5f} (p99={after_engine_kld['p99']:.5f}) "
        f"patched={len(export_updates) if accepted else 0} "
        f"elapsed={time.monotonic() - t_start:.1f}s",
        flush=True,
    )
    ple_cleanup()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "arch": cfg.arch,
        "num_params": len(trainable),
        "used_compressed": used_compressed,
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "step0_rel_err": parity_rel_err,
        "before_kld": before_kld,
        "after_kld": best_kld,
        "before_engine_kld": before_engine_kld,
        "after_engine_kld": after_engine_kld,
        "patched_keys": len(export_updates) if accepted else 0,
        "rolled_back": not accepted,
        "onq_frac": onq_frac,
        "onq_gate_ok": onq_gate_ok,
        "loop_rate_before": loop_rate_before,
        "loop_rate_after": loop_rate_after,
        "auto_polish_mix_weights": auto_polish_mix_weights,
        "used_token_weights": eff_token_weights is not None,
    }
