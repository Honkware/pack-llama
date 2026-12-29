"""Differentiable RMSNorm, partial RoPE, and chunked Gated DeltaNet layer blocks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn
except Exception:  # ignore: optional flash-linear-attention backend
    _fla_chunk_gdn = None
_fla_autograd_gdn = _fla_chunk_gdn
_HAS_FLA_AUTOGRAD = _fla_autograd_gdn is not None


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


class GatedDeltaNetLayer(nn.Module):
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
