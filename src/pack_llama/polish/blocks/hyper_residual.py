"""Trait-composed residual, PLE, dense SwiGLU MLP, fallback linear, and decoder block."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..autograd import EXL3BilateralAutograd, ste_fp16
from .linear_attn import _rms_norm_fp32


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


class _FallbackCompressedLinear(nn.Module):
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


class GatedResidualConnection(nn.Module):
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


class PerLayerEmbeddingBlock(nn.Module):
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
                    "PerLayerEmbeddingBlock requires either emb or (token_history + ple_embedding_fn)"
                )
            with torch.no_grad():
                emb = self._ple_embedding_fn(token_history)
        out, _ = self.forward_streams(streams, emb)
        return out


class DenseSwiGLUMLP(nn.Module):
    """SwiGLU MLP used for Qwen4 dense blocks and MoE shared experts."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x).float()).to(x.dtype) * self.up_proj(x))


class TraitDecoderBlock(nn.Module):
    """Single Qwen4 decoder block with 4-stream GatedResidual hyper-connections."""

    def __init__(
        self,
        attn_hc: GatedResidualConnection,
        attn: nn.Module,
        mlp_hc: GatedResidualConnection,
        mlp: nn.Module,
        *,
        ple: PerLayerEmbeddingBlock | None = None,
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
