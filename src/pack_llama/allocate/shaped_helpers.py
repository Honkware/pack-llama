"""EXL3-native module inspection, norm/activation pullback, and logit Fisher diagonal helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def _is_hf_arch_unsupported_error(exc: Exception) -> bool:
    """Return True when an exception indicates HuggingFace transformers cannot load this architecture."""
    if isinstance(exc, (KeyError, ImportError, ModuleNotFoundError)):
        return True
    msg = str(exc).lower()
    markers = (
        "does not recognize",
        "model type",
        "unrecognized configuration",
        "unrecognized model",
        "autoconfig",
        "automodelforcausallm",
        "trust_remote_code",
        "could not locate decoder layer list",
        "not supported",
        "unknown model",
    )
    return any(m in msg for m in markers)


def _is_exl3_linear_like(mod: Any) -> bool:
    """Duck-type check for exllamav3 Linear (and lightweight CPU test mocks)."""
    if mod is None or hasattr(mod, "vocab_size"):
        return False
    return (
        getattr(mod, "key", None) is not None
        and hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and (hasattr(mod, "inner") or hasattr(mod, "weight"))
    )


def _get_exl3_linear_weight(lin: Any) -> Any | None:
    """Extract (in_features, out_features) weight tensor from an exllamav3 Linear or mock."""
    import torch

    w = None
    inner = getattr(lin, "inner", None)
    if inner is not None:
        if hasattr(inner, "get_weight_tensor"):
            w = inner.get_weight_tensor()
        elif torch.is_tensor(getattr(inner, "weight", None)):
            w = inner.weight
    if w is None and torch.is_tensor(getattr(lin, "weight", None)):
        w = lin.weight
    if not isinstance(w, torch.Tensor) or w.ndim != 2:
        return None
    in_f = int(lin.in_features)
    out_f = int(lin.out_features)
    if w.shape == (in_f, out_f):
        return w
    if w.shape == (out_f, in_f):
        return w.T
    return w


def _match_vector_len(vec: Any, target_len: int) -> Any:
    """Resize a 1D sensitivity vector to target_len by slicing or padding with its positive median."""
    import torch

    v = vec.detach().to(dtype=torch.float32).reshape(-1)
    n = int(v.numel())
    if n == target_len:
        return v
    if n > target_len:
        return v[:target_len]
    finite_pos = v[torch.isfinite(v) & (v > 0.0)]
    fill = float(torch.median(finite_pos).item()) if finite_pos.numel() > 0 else 1.0
    pad = torch.full((target_len - n,), fill, dtype=torch.float32, device=v.device)
    return torch.cat((v, pad), dim=0)


def _pullback_linear_diag(w: Any, g_out: Any, *, chunk_cols: int = 8192) -> Any:
    """Compute exact diagonal pullback g_in[i] = sum_j W[i, j]^2 * g_out[j] in column chunks."""
    import torch

    in_f, out_f = int(w.shape[0]), int(w.shape[1])
    g_use = _match_vector_len(g_out, out_f).to(device=w.device, dtype=torch.float32)
    g_in = torch.zeros((in_f,), dtype=torch.float32, device=w.device)
    for c0 in range(0, out_f, chunk_cols):
        c1 = min(c0 + chunk_cols, out_f)
        wc = w[:, c0:c1].float()
        g_in += (wc * wc) @ g_use[c0:c1]
        del wc
    return g_in


def _sanitize_hout_diag(diag: Any, out_features: int) -> Any:
    """Return strictly positive, finite, bounded FP32 CPU hout_diag of exact length out_features."""
    import torch

    d = _match_vector_len(diag, int(out_features)).detach().to(device="cpu", dtype=torch.float32)
    valid = torch.isfinite(d) & (d > 0.0)
    if bool(valid.any().item()):
        med = float(torch.median(d[valid]).item())
        if not math.isfinite(med) or med <= 0.0:
            med = max(float(d[valid].mean().item()), 1e-12)
        d = torch.where(valid, d, torch.full_like(d, med))
    else:
        med = 1.0
        d = torch.ones((int(out_features),), dtype=torch.float32)
    lo = max(med * 1e-3, 1e-12)
    hi = max(med * 1e3, lo * 10.0)
    return d.clamp(min=lo, max=hi).contiguous()


def _act_and_deriv_sq(u: Any, act_fn: str, act_limit: float | None = None) -> tuple[Any, Any]:
    """Return (phi(u)^2, phi'(u)^2) for common MLP/MoE activation functions."""
    import torch
    import torch.nn.functional as F

    fn = str(act_fn or "silu").lower()
    if fn in ("silu", "swiglu", "swiglu_oai", "swiglu_softcap"):
        sig = torch.sigmoid(u)
        val = u * sig
        deriv = sig * (1.0 + u * (1.0 - sig))
        return val * val, deriv * deriv
    if fn == "gelu":
        val = F.gelu(u)
        cdf = 0.5 * (1.0 + torch.erf(u * (1.0 / math.sqrt(2.0))))
        pdf = torch.exp(-0.5 * u * u) * (1.0 / math.sqrt(2.0 * math.pi))
        deriv = cdf + u * pdf
        return val * val, deriv * deriv
    if fn == "relu2":
        r = F.relu(u)
        val = r * r
        deriv = 2.0 * r
        return val * val, deriv * deriv
    if fn == "clamped_relu2":
        r = F.relu(u)
        r2 = r * r
        lim = float(act_limit) if (act_limit is not None and float(act_limit) > 0.0) else 16.0
        t = torch.tanh(r2 / lim)
        val = lim * t
        deriv = (1.0 - t * t) * (2.0 * r)
        return val * val, deriv * deriv
    r = F.relu(u)
    deriv = (u > 0.0).to(u.dtype)
    return r * r, deriv * deriv


def _collapse_state_2d(states: Sequence[Any] | None, *, max_tokens: int = 2048) -> Any | None:
    """Collapse a list of CPU hidden-state tensors (3D or 4D WideResidual) to 2D [T, D]."""
    import torch

    if not states:
        return None
    parts: list[Any] = []
    tot = 0
    for st in states:
        if not torch.is_tensor(st) or not st.is_floating_point() or st.ndim < 2:
            continue
        t = st.detach()
        if t.ndim == 4:
            # WideResidual stream layout: (bsz, seq, hc_mult, hidden) -> mean over streams
            t = t.float().mean(dim=-2)
        t2 = t.reshape(-1, t.shape[-1])
        rem = max_tokens - tot
        if rem <= 0:
            break
        if int(t2.shape[0]) > rem:
            t2 = t2[:rem]
        parts.append(t2.to(dtype=torch.float32, device="cpu"))
        tot += int(t2.shape[0])
    if not parts:
        return None
    return torch.cat(parts, dim=0)


def _norm_weight_vec(norm_mod: Any, dev: Any) -> Any | None:
    """Extract effective per-channel scale weight from an exllamav3 RMSNorm/LayerNorm."""
    import torch

    if norm_mod is None:
        return None
    w = getattr(norm_mod, "weight", None)
    if not isinstance(w, torch.Tensor):
        return None
    wf = w.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    cb = float(getattr(norm_mod, "constant_bias", 0.0) or 0.0)
    if cb != 0.0:
        wf = wf + cb
    return wf


def _apply_norm_2d(norm_mod: Any, x_2d: Any) -> tuple[Any, Any | None]:
    """Apply RMSNorm/LayerNorm to 2D [T, D] activations and return (x_norm, diag_jacobian_sq)."""
    import torch

    if norm_mod is None or x_2d is None:
        return x_2d, None
    xf = x_2d.float()
    eps = float(getattr(norm_mod, "rms_norm_eps", getattr(norm_mod, "eps", 1e-6)) or 1e-6)
    inv_rms_sq = 1.0 / (xf.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = xf * inv_rms_sq.sqrt()
    wf = _norm_weight_vec(norm_mod, xf.device)
    mean_inv_rms_sq = float(inv_rms_sq.mean().item())
    if wf is not None and wf.numel() == xf.shape[-1]:
        return x_hat * wf.unsqueeze(0), (wf * wf) * mean_inv_rms_sq
    return x_hat, torch.full(
        (xf.shape[-1],), mean_inv_rms_sq, dtype=torch.float32, device=xf.device
    )


def _compute_exact_logit_fisher_diag(
    head_mod: Any,
    in_states: Sequence[Any],
    dev: Any,
    *,
    chunk_tok: int = 64,
    chunk_vocab: int = 8192,
) -> tuple[Any, Any]:
    """Compute exact analytical logit-KL Fisher diagonal wrt final residual h_L and logits z.

    Uses chunked vocab GEMMs so large vocabularies (e.g. 262,144) stay under ~300 MB transient VRAM:
      F_h[j] = E_t[ sum_v p_{t,v} (s'_v W[j, v])^2 - (sum_v p_{t,v} s'_v W[j, v])^2 ]
    """
    import torch
    import torch.nn.functional as F

    w_head = _get_exl3_linear_weight(head_mod)
    if w_head is None:
        raise RuntimeError(f"lm_head module {getattr(head_mod, 'key', '?')} has no readable weight")
    w_head = w_head.to(device=dev)
    d_in, vocab = int(w_head.shape[0]), int(w_head.shape[1])
    pre_scale = float(getattr(head_mod, "pre_scale", 1.0) or 1.0)
    post_scale = float(getattr(head_mod, "post_scale", 1.0) or 1.0)
    softcap = float(getattr(head_mod, "softcap", 0.0) or 0.0)
    bias = getattr(getattr(head_mod, "inner", None), "bias", getattr(head_mod, "bias", None))
    bias_f = (
        bias.detach().to(device=dev, dtype=torch.float32).reshape(1, -1)
        if isinstance(bias, torch.Tensor)
        else None
    )

    g_h = torch.zeros((d_in,), dtype=torch.float32, device=dev)
    g_z = torch.zeros((vocab,), dtype=torch.float32, device=dev)
    tot_tok = 0

    for st in in_states:
        if not torch.is_tensor(st) or st.ndim < 2:
            continue
        h2 = st.detach()
        if h2.ndim == 4:
            h2 = h2.float().mean(dim=-2)
        h2 = h2.reshape(-1, h2.shape[-1])
        n_tok = int(h2.shape[0])
        for t0 in range(0, n_tok, chunk_tok):
            t1 = min(t0 + chunk_tok, n_tok)
            hc = h2[t0:t1].to(device=dev, dtype=w_head.dtype)
            if int(hc.shape[-1]) < d_in:
                hc = F.pad(hc, (0, d_in - int(hc.shape[-1])))
            elif int(hc.shape[-1]) > d_in:
                hc = hc[:, :d_in]
            zc = (hc @ w_head).float()
            if bias_f is not None and bias_f.shape[-1] == vocab:
                zc = zc + bias_f
            if pre_scale != 1.0:
                zc = zc * pre_scale
            if softcap != 0.0:
                t_sc = torch.tanh(zc / softcap)
                zc = softcap * t_sc
                s_prime = (pre_scale * post_scale) * (1.0 - t_sc * t_sc)
                del t_sc
            else:
                s_prime = None
            if post_scale != 1.0:
                zc = zc * post_scale

            pc = F.softmax(zc, dim=-1)
            g_z += (pc * (1.0 - pc)).sum(dim=0)

            tc = int(pc.shape[0])
            mu_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            m2_c = torch.zeros((tc, d_in), dtype=torch.float32, device=dev)
            scale_eff = pre_scale * post_scale

            for v0 in range(0, vocab, chunk_vocab):
                v1 = min(v0 + chunk_vocab, vocab)
                wv = w_head[:, v0:v1].float()
                pv = pc[:, v0:v1]
                if s_prime is not None:
                    sp = s_prime[:, v0:v1]
                    w1 = pv * sp
                    w2 = w1 * sp
                else:
                    w1 = pv * scale_eff
                    w2 = pv * (scale_eff * scale_eff)
                mu_c += w1 @ wv.T
                m2_c += w2 @ (wv * wv).T
                del wv, pv, w1, w2

            fh_c = (m2_c - mu_c * mu_c).clamp(min=0.0)
            g_h += fh_c.sum(dim=0)
            tot_tok += tc
            del hc, zc, pc, mu_c, m2_c, fh_c, s_prime

    denom = float(max(tot_tok, 1))
    return (g_h / denom).detach(), (g_z / denom).detach()
