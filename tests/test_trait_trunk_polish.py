"""Unit tests for Qwen4/Qwen4Exp compressed-EXL3 polish, specs thresholds, and dual safety gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from pack_llama.core.specs import (
    POLISH_AUTO_MAX_BPW,
    POLISH_HARD_DISABLE_BPW,
    resolve_polish_auto_action,
)
from pack_llama.polish import (
    DenseSwiGLUMLP,
    GatedDeltaNetLayer,
    GatedResidualConnection,
    MoEMLPBlock,
    PerLayerEmbeddingBlock,
    QuerySparseAttentionLayer,
    SparseIndexerLite,
    _check_gdn_long_context_batches,
    _CompressedEXL3Linear,
    _is_gdn_dense_architecture,
    _load_teacher_cache,
    _save_teacher_cache,
    chunk_gated_delta_rule_differentiable,
    evaluate_engine_gate,
    evaluate_step0_parity,
    is_trait_trunk_architecture,
    parse_trait_trunk_config,
    resolve_teacher_cache_path,
    run_exl3_torch_polish,
    run_trait_trunk_polish,
)
from pack_llama.polish.blocks.linear_attn import _build_rope_tables
from pack_llama.polish.teacher_cache import PolishOutOfMemoryError


def _sequential_gdn_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token gated delta rule oracle matching exllamav3 gated_delta_rule.py."""
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    bsz, seq_len, hk, kd = qf.shape
    hv = vf.shape[2]
    vd = vf.shape[3]
    if hv != hk:
        rep = hv // hk
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)
    scale = kd**-0.5
    state = torch.zeros((bsz, hv, kd, vd), dtype=torch.float32, device=q.device)
    outs: list[torch.Tensor] = []
    for t in range(seq_len):
        gt = gf[:, t].exp().unsqueeze(-1)
        bt = bf[:, t].unsqueeze(-1)
        kt = kf[:, t]
        qt = qf[:, t]
        vt = vf[:, t]
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        v_adj = vt - kv_mem * gt
        upd = kt.unsqueeze(-1) * (v_adj * bt).unsqueeze(-2)
        state = state * gt.unsqueeze(-1) + upd
        outs.append((state * qt.unsqueeze(-1)).sum(dim=-2) * scale)
    return torch.stack(outs, dim=1), state


def _write_tiny_qwen4_ckpt(root: Path, *, seed: int = 7) -> dict[str, Any]:
    """Create a tiny 2-layer (1 GDN + 1 QSA) Qwen4 MoE safetensors checkpoint for CPU tests."""
    torch.manual_seed(seed)
    root.mkdir(parents=True, exist_ok=True)
    d = 16
    vocab = 32
    hc = 4
    rank = 8
    hq, hkv, dh = 2, 1, 8
    hk_gdn, hv_gdn, dk_gdn, dv_gdn = 2, 4, 4, 4
    conv_k = 3
    n_exp, top_k, i_exp = 4, 2, 8

    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": d,
            "num_hidden_layers": 2,
            "vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "hc_count": hc,
            "layer_types": ["linear_attention", "indexed_attention"],
            "head_dim": dh,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 4,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "linear_conv_kernel_dim": conv_k,
            "linear_num_key_heads": hk_gdn,
            "linear_num_value_heads": hv_gdn,
            "linear_key_head_dim": dk_gdn,
            "linear_value_head_dim": dv_gdn,
            "output_gate_type": "silu",
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": i_exp,
            "shared_expert_intermediate_size": i_exp,
            "ple_layer_ids": [],
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    p = "model.language_model"
    tensors: dict[str, torch.Tensor] = {
        f"{p}.embed_tokens.weight": torch.randn((vocab, d), dtype=torch.float16) * 0.1,
        "lm_head.weight": torch.randn((vocab, d), dtype=torch.float16) * 0.1,
    }

    def _add_hc(key: str, use_combine: bool) -> None:
        tensors[f"{key}.hc_norm.weight"] = torch.zeros((hc, d), dtype=torch.bfloat16)
        tensors[f"{key}.input_mix_weight_down.weight"] = (
            torch.randn((rank, hc * d), dtype=torch.float16) * 0.05
        )
        tensors[f"{key}.input_mix_weight_up.weight"] = (
            torch.randn((hc * d, rank), dtype=torch.float16) * 0.05
        )
        if use_combine:
            tensors[f"{key}.block_inject_weight.weight"] = (
                torch.randn((hc, hc * d), dtype=torch.float16) * 0.05
            )

    def _add_lin(key: str, in_d: int, out_d: int) -> None:
        tensors[f"{key}.weight"] = torch.randn((out_d, in_d), dtype=torch.float16) * 0.05

    for li, lt in enumerate(["linear_attention", "indexed_attention"]):
        lk = f"{p}.layers.{li}"
        _add_hc(f"{lk}.attn_hyper_connection", True)
        _add_hc(f"{lk}.mlp_hyper_connection", True)
        if lt == "linear_attention":
            ak = f"{lk}.linear_attn"
            qkv_d = 2 * hk_gdn * dk_gdn + hv_gdn * dv_gdn
            _add_lin(f"{ak}.in_proj_qkv", d, qkv_d)
            _add_lin(f"{ak}.in_proj_z", d, hv_gdn * dv_gdn)
            _add_lin(f"{ak}.in_proj_b", d, hv_gdn)
            _add_lin(f"{ak}.in_proj_a", d, hv_gdn)
            _add_lin(f"{ak}.out_proj", hv_gdn * dv_gdn, d)
            tensors[f"{ak}.conv1d.weight"] = (
                torch.randn((qkv_d, 1, conv_k), dtype=torch.float16) * 0.1
            )
            tensors[f"{ak}.A_log"] = torch.full((hv_gdn,), -1.0, dtype=torch.float32)
            tensors[f"{ak}.dt_bias"] = torch.zeros((hv_gdn,), dtype=torch.bfloat16)
            tensors[f"{ak}.norm.weight"] = torch.ones((dv_gdn,), dtype=torch.bfloat16)
        else:
            ak = f"{lk}.self_attn"
            _add_lin(f"{ak}.q_proj", d, hq * 2 * dh)
            _add_lin(f"{ak}.k_proj", d, hkv * dh)
            _add_lin(f"{ak}.v_proj", d, hkv * dh)
            _add_lin(f"{ak}.o_proj", hq * dh, d)
            tensors[f"{ak}.q_norm.weight"] = torch.zeros((dh,), dtype=torch.bfloat16)
            tensors[f"{ak}.k_norm.weight"] = torch.zeros((dh,), dtype=torch.bfloat16)
            idx_k = f"{ak}.indexer"
            _add_lin(f"{idx_k}.index_qk_proj", d, (2 + 1) * 4)
            tensors[f"{idx_k}.q_layernorm.weight"] = torch.zeros((4,), dtype=torch.bfloat16)
            tensors[f"{idx_k}.k_layernorm.weight"] = torch.zeros((4,), dtype=torch.bfloat16)

        mk = f"{lk}.mlp"
        tensors[f"{mk}.gate.weight"] = torch.randn((n_exp, d), dtype=torch.float16) * 0.1
        tensors[f"{mk}.shared_expert_gate.weight"] = torch.randn((1, d), dtype=torch.float16) * 0.1
        for e in range(n_exp):
            _add_lin(f"{mk}.experts.{e}.gate_proj", d, i_exp)
            _add_lin(f"{mk}.experts.{e}.up_proj", d, i_exp)
            _add_lin(f"{mk}.experts.{e}.down_proj", i_exp, d)
        _add_lin(f"{mk}.shared_expert.gate_proj", d, i_exp)
        _add_lin(f"{mk}.shared_expert.up_proj", d, i_exp)
        _add_lin(f"{mk}.shared_expert.down_proj", i_exp, d)

    _add_hc(f"{p}.hyper_connection_mixer", False)
    save_file(tensors, str(root / "model.safetensors"))
    return cfg


def test_specs_polish_thresholds_and_compressed_exl3_fits() -> None:
    assert POLISH_AUTO_MAX_BPW == 4.2
    assert POLISH_HARD_DISABLE_BPW == 4.6
    assert resolve_polish_auto_action(4.2, gpu_only_fits=True, stage5_mode="full") == (
        "full",
        "auto_stage5_le_4.2bpw",
    )
    assert resolve_polish_auto_action(
        4.0, gpu_only_fits=False, compressed_exl3_fits=True, stage5_mode="fast"
    ) == (
        "fast",
        "auto_stage5_le_4.2bpw",
    )
    assert resolve_polish_auto_action(
        4.0, gpu_only_fits=False, compressed_exl3_fits=False, stage5_mode="fast"
    ) == (
        "ridge",
        "auto_ridge_vram_fallback",
    )
    assert resolve_polish_auto_action(4.4, gpu_only_fits=True, stage5_mode="full") == (
        "ridge",
        "auto_ridge_lt_4.6bpw",
    )
    assert resolve_polish_auto_action(4.6, gpu_only_fits=True, stage5_mode="full") == (
        "off",
        "auto_off_ge_4.6bpw",
    )


def test_is_qwen4_architecture_and_parse_config(tmp_path: Path) -> None:
    q4 = tmp_path / "q4"
    q4.mkdir()
    (q4 / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 4,
                    "layer_types": [
                        "linear_attention",
                        "linear_attention",
                        "linear_attention",
                        "indexed_attention",
                    ],
                    "num_experts": 256,
                    "ple_layer_ids": [2],
                    "indexer_budget": 2048,
                    "indexer_compress_ratio": 4,
                },
            }
        ),
        encoding="utf-8",
    )
    assert is_trait_trunk_architecture(q4) is True
    cfg = parse_trait_trunk_config(json.loads((q4 / "config.json").read_text(encoding="utf-8")))
    assert cfg.layer_types[-1] == "full_attention"
    assert cfg.sparse_threshold == 2051
    assert cfg.ple_layer_ids == (2,)
    assert cfg.use_moe is True

    other = tmp_path / "llama"
    other.mkdir()
    (other / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama"}),
        encoding="utf-8",
    )
    assert is_trait_trunk_architecture(other) is False


def test_qwen4_compressed_linear_svh_relative_ste_and_frozen_suh() -> None:
    torch.manual_seed(0)
    w_rot = torch.randn((128, 128), dtype=torch.float32) * 0.05
    suh = torch.ones((128,), dtype=torch.float32)
    svh = torch.linspace(0.5, 1.5, 128, dtype=torch.float32)
    layer = _CompressedEXL3Linear(w_rot, svh, suh, train_suh=False, train_bias=False)
    x = torch.randn((2, 4, 128), dtype=torch.float32, requires_grad=True)
    y = layer(x)
    loss = y.pow(2).mean()
    loss.backward()
    assert layer.suh_delta is None
    assert layer.svh_delta.grad is not None
    assert torch.isfinite(layer.svh_delta.grad).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_qwen4_gated_residual_exact_math() -> None:
    torch.manual_seed(1)
    h, d, r = 4, 8, 6
    norm_w = torch.randn((h, d)) * 0.1
    down_w = torch.randn((r, h * d)) * 0.1
    up_w = torch.randn((h * d, r)) * 0.1
    inject_w = torch.randn((h, h * d)) * 0.1
    hc = GatedResidualConnection(h, d, 1e-6, norm_w, down_w, up_w, inject_w, use_combine=True)
    streams = torch.randn((2, 5, h, d), requires_grad=True)

    # Exact reference from exllamav3 hyperconnections.py:670-682, 920-935.
    x = streams.float()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + norm_w)
    flat = normed.flatten(-2)
    t = F.silu(F.linear(flat, down_w) / float(h))
    w = torch.sigmoid(F.linear(t, up_w))
    ref_mixed = (w.unflatten(-1, (h, d)) * normed).mean(dim=-2)
    ref_post = 2.0 * torch.sigmoid(F.linear(flat, inject_w) / float(h))

    post, mixed = hc.mix(streams)
    assert post is not None
    assert torch.allclose(mixed, ref_mixed, atol=1e-5)
    assert torch.allclose(post, ref_post, atol=1e-5)

    y_sub = torch.randn((2, 5, d))
    out = hc.apply(streams, y_sub, post)
    ref_out = x + ref_post.unsqueeze(-1) * y_sub.unsqueeze(-2)
    assert torch.allclose(out, ref_out, atol=1e-5)

    out.pow(2).sum().backward()
    assert hc.norm_w.grad is not None and torch.isfinite(hc.norm_w.grad).all()
    assert not hc.down_w.requires_grad
    assert not hc.up_w.requires_grad
    assert hc.inject_w is not None and not hc.inject_w.requires_grad


def test_qwen4_ple_layer_signed_sqrt_and_dilated_conv() -> None:
    torch.manual_seed(2)
    h, d, ple_d, k_sz, dil = 4, 8, 12, 4, 3
    key_proj = nn.Linear(ple_d, h * d, bias=False)
    val_proj = nn.Linear(ple_d, d, bias=False)
    ple = PerLayerEmbeddingBlock(
        h,
        d,
        1e-6,
        dil,
        key_proj,
        val_proj,
        torch.zeros((h, d)),
        torch.zeros((h, d)),
        torch.zeros((h, d)),
        torch.randn((h * d, 1, k_sz)) * 0.05,
    )
    streams = torch.randn((1, 10, h, d), requires_grad=True)
    emb = torch.randn((1, 10, ple_d))
    out, conv_stream = ple.forward_streams(streams, emb)
    assert out.shape == streams.shape
    assert conv_stream.shape == (1, h * d, (k_sz - 1) * dil + 10)
    out.sum().backward()
    assert key_proj.weight.grad is not None and torch.isfinite(key_proj.weight.grad).all()
    assert val_proj.weight.grad is not None and torch.isfinite(val_proj.weight.grad).all()
    assert ple.norm_conv_w.grad is not None


def test_qwen4_gdn_chunk_matches_recurrent_oracle_and_backward() -> None:
    torch.manual_seed(3)
    bsz, seq_len, hk, hv, kd, vd = 2, 19, 2, 4, 8, 6
    q = torch.randn((bsz, seq_len, hk, kd), requires_grad=True)
    k = torch.randn((bsz, seq_len, hk, kd), requires_grad=True)
    v = torch.randn((bsz, seq_len, hv, vd), requires_grad=True)
    g = -F.softplus(torch.randn((bsz, seq_len, hv))) * 0.5
    g.requires_grad_(True)
    beta = torch.sigmoid(torch.randn((bsz, seq_len, hv))).requires_grad_(True)

    o_chunk, s_chunk = chunk_gated_delta_rule_differentiable(q, k, v, g, beta, chunk_size=8)
    o_ref, s_ref = _sequential_gdn_oracle(
        q.detach(), k.detach(), v.detach(), g.detach(), beta.detach()
    )
    assert torch.allclose(o_chunk, o_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_chunk, s_ref, atol=1e-4, rtol=1e-4)

    o_chunk.pow(2).sum().backward()
    for t in (q, k, v, g, beta):
        assert t.grad is not None and torch.isfinite(t.grad).all()

    d = 16
    gdn = GatedDeltaNetLayer(
        hk,
        hv,
        kd,
        vd,
        1e-6,
        nn.Linear(d, 2 * hk * kd + hv * vd, bias=False),
        nn.Linear(d, hv * vd, bias=False),
        nn.Linear(d, hv, bias=False),
        nn.Linear(d, hv, bias=False),
        nn.Linear(hv * vd, d, bias=False),
        torch.randn((2 * hk * kd + hv * vd, 1, 3)) * 0.05,
        torch.full((hv,), -1.0),
        torch.zeros((hv,)),
        torch.ones((vd,)),
        chunk_size=8,
    )
    x = torch.randn((1, 12, d), requires_grad=True)
    y = gdn(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()
    assert gdn.norm_w.grad is not None and torch.isfinite(gdn.norm_w.grad).all()


def test_qwen4_qsa_attention_dense_and_sparse_mask() -> None:
    torch.manual_seed(4)
    d, hq, hkv, dh = 16, 4, 2, 8
    idx_proj = nn.Linear(d, (2 + 1) * 4, bias=False)
    indexer = SparseIndexerLite(
        n_heads=2,
        head_dim=4,
        token_budget=8,
        compress_ratio=2,
        rms_eps=1e-6,
        index_qk_proj=idx_proj,
        q_norm_w=torch.zeros((4,)),
        k_norm_w=torch.zeros((4,)),
    )
    attn = QuerySparseAttentionLayer(
        hq,
        hkv,
        dh,
        1e-6,
        nn.Linear(d, hq * 2 * dh, bias=False),
        nn.Linear(d, hkv * dh, bias=False),
        nn.Linear(d, hkv * dh, bias=False),
        nn.Linear(hq * dh, d, bias=False),
        torch.zeros((dh,)),
        torch.zeros((dh,)),
        qsa_indexer=indexer,
        sparse_threshold=indexer.sparse_threshold,
    )
    cos_s, sin_s = _build_rope_tables(6, dh, 10000.0, torch.device("cpu"))
    x_short = torch.randn((1, 6, d), requires_grad=True)
    y_short = attn(x_short, cos=cos_s, sin=sin_s)
    assert attn.last_used_sparse is False
    y_short.pow(2).mean().backward()
    assert attn.q_norm_w.grad is not None

    cos_l, sin_l = _build_rope_tables(12, dh, 10000.0, torch.device("cpu"))
    x_long = torch.randn((1, 12, d), requires_grad=True)
    mask = indexer.compute_token_mask(x_long, cos_l, sin_l)
    assert mask.shape == (1, 1, 12, 12)
    assert mask.dtype == torch.bool
    # Strictly causal: upper triangle must be False.
    assert not mask[0, 0].triu(diagonal=1).any()
    y_long = attn(x_long, cos=cos_l, sin=sin_l)
    assert attn.last_used_sparse is True
    assert y_long.shape == x_long.shape
    y_long.pow(2).mean().backward()
    assert idx_proj.weight.grad is None


def test_qwen4_moe_sparse_active_expert_dispatch() -> None:
    torch.manual_seed(5)
    d, i_exp, n_exp = 8, 6, 4
    # Force every token to pick experts 0 and 2 ONLY.
    router_w = torch.zeros((n_exp, d))
    router_w[0, :] = 10.0
    router_w[2, :] = 9.0
    router_w[1, :] = -10.0
    router_w[3, :] = -10.0
    calls = [0] * n_exp

    class _CountingLinear(nn.Linear):
        def __init__(self, e_id: int, in_f: int, out_f: int) -> None:
            super().__init__(in_f, out_f, bias=False)
            self._e_id = e_id

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            calls[self._e_id] += 1
            return super().forward(inp)

    experts = [
        DenseSwiGLUMLP(
            _CountingLinear(e, d, i_exp),
            nn.Linear(d, i_exp, bias=False),
            nn.Linear(i_exp, d, bias=False),
        )
        for e in range(n_exp)
    ]
    shared = DenseSwiGLUMLP(
        nn.Linear(d, i_exp, bias=False),
        nn.Linear(d, i_exp, bias=False),
        nn.Linear(i_exp, d, bias=False),
    )
    moe = MoEMLPBlock(
        router_w=router_w,
        top_k=2,
        experts=experts,
        shared_expert=shared,
        shared_expert_gate_w=torch.randn((1, d)),
    )
    x = (torch.rand((2, 3, d)) + 0.2).requires_grad_(True)
    y = moe(x)
    assert moe.last_active_experts == 2
    assert calls[0] == 1 and calls[2] == 1
    assert calls[1] == 0 and calls[3] == 0

    # Verify exact numerical parity vs sequential per-expert loop.
    x_flat = x.detach().reshape(-1, d)
    logits = F.linear(x_flat, router_w)
    probs = torch.softmax(logits, dim=-1)
    tw, ti = torch.topk(probs, k=2, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    ref = torch.zeros_like(x_flat)
    for t in range(x_flat.shape[0]):
        for s in range(2):
            eid = int(ti[t, s].item())
            ref[t] = ref[t] + tw[t, s] * experts[eid](x_flat[t : t + 1]).squeeze(0)
    sh_ref = shared(x_flat) * torch.sigmoid(F.linear(x_flat, moe.shared_expert_gate_w))
    ref = (ref + sh_ref).reshape_as(y)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)

    y.pow(2).sum().backward()
    assert experts[0].gate_proj.weight.grad is not None
    assert experts[1].gate_proj.weight.grad is None
    assert experts[3].gate_proj.weight.grad is None


def test_qwen4_dual_safety_gates_accept_abort_and_rollback(tmp_path: Path) -> None:
    ok_p, rel = evaluate_step0_parity(torch.tensor([1.0, 2.0]), torch.tensor([1.001, 2.0]))
    assert ok_p is True and rel < 1e-2
    bad_rel, _ = evaluate_step0_parity(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 2.0]))
    assert bad_rel is False
    bad_cos, _ = evaluate_step0_parity(
        torch.tensor([1.0, 0.0]),
        torch.tensor([0.97, 0.24]),
        max_rel_err=0.5,
        min_cos_sim=0.98,
    )
    assert bad_cos is False

    acc, _ = evaluate_engine_gate(1.0, 2.0, 0.997, 2.03)
    assert acc is True
    rej_kl, _ = evaluate_engine_gate(1.0, 2.0, 0.9985, 2.0)
    assert rej_kl is False
    rej_p99, _ = evaluate_engine_gate(1.0, 2.0, 0.95, 2.05)
    assert rej_p99 is False

    ckpt = tmp_path / "qwen4_ckpt"
    _write_tiny_qwen4_ckpt(ckpt)
    shard_path = ckpt / "model.safetensors"
    orig_bytes = shard_path.read_bytes()

    cache_path = tmp_path / "qwen4_teacher_pre_head.safetensors"
    train_b = [torch.randint(0, 32, (1, 6))]
    val_b = [torch.randint(0, 32, (1, 6))]
    _save_teacher_cache(
        cache_path,
        torch.randn((32, 16), dtype=torch.float16),
        [torch.randn((1, 6, 16), dtype=torch.float16)],
        [torch.randn((1, 6, 16), dtype=torch.float16)],
    )
    assert resolve_teacher_cache_path(ckpt) == cache_path
    assert _load_teacher_cache(cache_path, 1, 1) is not None

    from pack_llama.polish.blocks.trunk_builder import _load_teacher_cache_any

    pt_cache = tmp_path / "teacher_tensor.pt"
    torch.save(
        {
            "teacher_train": torch.randn((2, 6, 16), dtype=torch.float16),
            "teacher_val": torch.randn((1, 6, 16), dtype=torch.float16),
            "lm_head": torch.randn((32, 16), dtype=torch.float16),
        },
        str(pt_cache),
    )
    loaded_pt = _load_teacher_cache_any(pt_cache, 2, 1)
    assert loaded_pt is not None and len(loaded_pt[0]) == 2 and len(loaded_pt[1]) == 1

    # Budgeted prefix-cache loading: 4-train/2-val cache rejected when exact, accepted when allow_prefix=True.
    prefix_cache = tmp_path / "teacher_prefix.safetensors"
    _save_teacher_cache(
        prefix_cache,
        torch.randn((32, 16), dtype=torch.float16),
        [torch.randn((1, 6, 16), dtype=torch.float16) for _ in range(4)],
        [torch.randn((1, 6, 16), dtype=torch.float16) for _ in range(2)],
    )
    assert _load_teacher_cache_any(prefix_cache, 8, 2, allow_prefix=False) is None
    loaded_pref = _load_teacher_cache_any(prefix_cache, 8, 2, allow_prefix=True)
    assert loaded_pref is not None and len(loaded_pref[0]) == 4 and len(loaded_pref[1]) == 2
    assert _load_teacher_cache_any(prefix_cache, 8, 3, allow_prefix=True) is None

    # 1. Step-0 parity failure aborts cleanly without touching shard bytes.
    res_abort = run_trait_trunk_polish(
        ckpt,
        ckpt,
        bits=3.5,
        train_batches=train_b,
        val_batches=val_b,
        steps=2,
        grad_accum=1,
        teacher_cache_path=cache_path,
        device="cpu",
        multi_gpu=False,
        exl3_hidden_fn=lambda _d, _b, _dev: ([torch.full((1, 6, 16), 99.0)], None),
    )
    assert res_abort["applied"] is False
    assert "step0_parity_failed" in res_abort["reason"]
    assert shard_path.read_bytes() == orig_bytes

    # 2. Post-polish engine gate rejection restores exact original bytes.
    t_val_vec = torch.randn((1, 6, 16))
    _save_teacher_cache(
        cache_path,
        torch.randn((32, 16), dtype=torch.float16),
        [torch.randn((1, 6, 16), dtype=torch.float16)],
        [t_val_vec.to(torch.float16)],
    )
    call_count = {"n": 0}

    # Grab exact runner output on val_b[0] by doing a quick parity-free capture via exception hook.
    def _mock_engine_reject(
        _d: Path, _b: Any, _dev: torch.device
    ) -> tuple[list[torch.Tensor], None]:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return [t_val_vec.clone()], None
        return [t_val_vec + 10.0], None

    res_reject = run_trait_trunk_polish(
        ckpt,
        ckpt,
        bits=3.5,
        train_batches=train_b,
        val_batches=val_b,
        steps=2,
        grad_accum=1,
        teacher_cache_path=cache_path,
        device="cpu",
        multi_gpu=False,
        parity_max_rel_err=100.0,
        parity_min_cos_sim=-1.0,
        exl3_hidden_fn=_mock_engine_reject,
    )
    assert res_reject["applied"] is True
    assert res_reject["accepted"] is False
    assert res_reject["rolled_back"] is True
    assert shard_path.read_bytes() == orig_bytes

    # 3. Post-polish engine gate acceptance persists updated shard bytes.
    call_count_acc = {"n": 0}

    def _mock_engine_accept(
        _d: Path, _b: Any, _dev: torch.device
    ) -> tuple[list[torch.Tensor], None]:
        call_count_acc["n"] += 1
        if call_count_acc["n"] == 1:
            return [t_val_vec + 2.0], None
        return [t_val_vec.clone()], None

    res_accept = run_trait_trunk_polish(
        ckpt,
        ckpt,
        bits=3.5,
        train_batches=train_b,
        val_batches=val_b,
        steps=2,
        grad_accum=1,
        teacher_cache_path=cache_path,
        device="cpu",
        multi_gpu=False,
        parity_max_rel_err=100.0,
        parity_min_cos_sim=-1.0,
        exl3_hidden_fn=_mock_engine_accept,
    )
    assert res_accept["applied"] is True
    assert res_accept["accepted"] is True
    assert res_accept["rolled_back"] is False
    assert res_accept["patched_keys"] > 0

    # 4. Stage 5 dispatcher routes Qwen4* checkpoints directly to run_trait_trunk_polish.
    import pack_llama.polish.blocks as q4_mod

    dispatched: dict[str, Any] = {}
    orig_fn = q4_mod.run_trait_trunk_polish

    def _spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        dispatched["called"] = True
        dispatched["teacher_cache_path"] = kwargs.get("teacher_cache_path")
        return {"applied": False, "accepted": False, "reason": "spy"}

    q4_mod.run_trait_trunk_polish = _spy  # type: ignore[assignment]
    try:
        res_disp = run_exl3_torch_polish(
            ckpt,
            ckpt,
            bits=3.5,
            train_batches=train_b,
            val_batches=val_b,
            steps=1,
            grad_accum=1,
            teacher_cache_path=cache_path,
            device="cpu",
        )
    finally:
        q4_mod.run_trait_trunk_polish = orig_fn  # type: ignore[assignment]
    assert dispatched.get("called") is True
    assert dispatched.get("teacher_cache_path") == cache_path
    assert res_disp["reason"] == "spy"


def test_trait_teacher_cache_oom_is_tagged_and_raised(tmp_path: Path) -> None:
    ckpt = tmp_path / "qwen4_ckpt"
    _write_tiny_qwen4_ckpt(ckpt)
    rows = [torch.randint(0, 32, (1, 6))]

    def _collect(*_a: Any) -> Any:
        raise torch.cuda.OutOfMemoryError("simulated")

    with pytest.raises(PolishOutOfMemoryError) as err:
        run_trait_trunk_polish(
            ckpt,
            ckpt,
            bits=3.5,
            train_batches=rows,
            val_batches=rows,
            device="cpu",
            collect_teacher_fn=_collect,
        )
    assert (err.value.phase, err.value.teacher_mode) == ("teacher_cache", "streamed")


def test_trait_oom_ladder_is_logged_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import pack_llama.polish.blocks.trunk_polish as tp_mod

    ckpt = tmp_path / "qwen4_ckpt"
    _write_tiny_qwen4_ckpt(ckpt)
    cache_path = tmp_path / "teacher.safetensors"
    train_b = [torch.randint(0, 32, (1, 6)) for _ in range(2)]
    val_b = [torch.randint(0, 32, (1, 6))]
    h_val = torch.randn((1, 6, 16))
    _save_teacher_cache(
        cache_path,
        torch.randn((32, 16), dtype=torch.float16),
        [torch.randn((1, 6, 16), dtype=torch.float16) for _ in train_b],
        [h_val.to(torch.float16)],
    )
    calls = {"n": 0}
    real_loss = tp_mod.chunked_skewed_fkl
    real_cap = tp_mod.cap_batches_for_oom

    def _loss(*a: Any, **kw: Any) -> torch.Tensor:
        calls["n"] += 1
        if calls["n"] <= 3:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real_loss(*a, **kw)

    monkeypatch.setattr(tp_mod, "chunked_skewed_fkl", _loss)
    monkeypatch.setattr(
        tp_mod, "cap_batches_for_oom", lambda b, **kw: real_cap(b, **{**kw, "max_seq_len": 4})
    )
    res = run_trait_trunk_polish(
        ckpt,
        ckpt,
        bits=3.5,
        train_batches=train_b,
        val_batches=val_b,
        steps=1,
        grad_accum=2,
        micro_batch_size=2,
        checkpoint_stride=2,
        teacher_cache_path=cache_path,
        device="cpu",
        multi_gpu=False,
        parity_max_rel_err=100.0,
        parity_min_cos_sim=-1.0,
        exl3_hidden_fn=lambda _d, _b, _dev: ([h_val.clone()], None),
        disable_onq=True,
    )
    prefix = "[pack-llama] stage5 OOM ladder: "
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(prefix)]
    assert lines == [
        f"{prefix}step=1 mbs 2->1 (ckpt_stride=2 mbs=1 lm_head=cpu max_row_len=6)",
        f"{prefix}step=1 ckpt_stride 2->1 (ckpt_stride=1 mbs=1 lm_head=cpu max_row_len=6)",
        f"{prefix}step=1 row cap 4096 on 2 rows (ckpt_stride=1 mbs=1 lm_head=cpu max_row_len=4)",
    ]
    assert res["oom_ladder"] == [
        "step=1 mbs 2->1",
        "step=1 ckpt_stride 2->1",
        "step=1 row cap 4096 on 2 rows",
    ]
    assert (res["final_mbs"], res["final_ckpt_stride"], res["final_max_row_len"]) == (1, 1, 4)
    assert res["final_row_len_hist"] == {"4": 2}
    assert res["lm_head_device"] == "cpu"


def test_stage5_gdn_dense_long_context_guard(tmp_path: Path) -> None:
    gdn_dir = tmp_path / "gdn_dense"
    gdn_dir.mkdir()
    (gdn_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForCausalLM"],
                "layer_types": ["linear_attention", "full_attention"],
                "linear_num_key_heads": 16,
            }
        ),
        encoding="utf-8",
    )
    assert _is_gdn_dense_architecture(gdn_dir) is True
    ok_short, m_short = _check_gdn_long_context_batches([torch.zeros((1, 512))])
    assert ok_short is False and m_short == 512
    ok_long, m_long = _check_gdn_long_context_batches([torch.zeros((1, 2048))])
    assert ok_long is True and m_long == 2048

    res = run_exl3_torch_polish(
        gdn_dir,
        gdn_dir,
        bits=3.5,
        train_batches=[torch.zeros((1, 512), dtype=torch.long)],
        val_batches=[torch.zeros((1, 512), dtype=torch.long)],
        device="cpu",
    )
    assert res["applied"] is False
    assert "gdn_dense_long_ctx_guard" in res["reason"]


@pytest.mark.gpu
def test_qwen4_polish_gpu_parity() -> None:
    import os

    from pack_llama.core.contract import load_shard_map
    from pack_llama.polish.blocks.trunk_builder import (
        _build_trait_runner_from_shards,
        _collect_exl3_pre_head_hiddens,
        _load_cpu_ple_embeddings,
    )

    ckpt_dir = os.environ.get("PACK_LLAMA_QWEN4_TEST_DIR", "").strip()
    if not torch.cuda.is_available() or not ckpt_dir:
        pytest.skip(
            "requires CUDA and PACK_LLAMA_QWEN4_TEST_DIR pointing to a Qwen4 EXL3 checkpoint"
        )
    ckpt = Path(ckpt_dir)
    assert is_trait_trunk_architecture(ckpt)
    cfg = parse_trait_trunk_config(json.loads((ckpt / "config.json").read_text(encoding="utf-8")))
    shard_map = load_shard_map(ckpt)
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(0)
    val_ids = torch.randint(0, min(1000, cfg.vocab_size), (1, 128), generator=g, dtype=torch.long)

    # First collect actual exllamav3 pre-head hidden states, then unload before loading runner.
    exl3_h, _ = _collect_exl3_pre_head_hiddens(ckpt, [val_ids], dev)

    ple_map, ple_cleanup = _load_cpu_ple_embeddings(ckpt, cfg, device=dev)
    try:
        (
            embed,
            blocks,
            final_mixer,
            _lm_head_w,
            _trainable,
            layer_devs,
            head_dev,
            used_compressed,
        ) = _build_trait_runner_from_shards(
            ckpt,
            cfg,
            shard_map,
            dev,
            compressed_linear_cls=_CompressedEXL3Linear,
            multi_gpu=torch.cuda.device_count() >= 2,
            ple_embeddings=ple_map,
        )
        assert used_compressed > 0
        with torch.no_grad():
            ids = val_ids.to(device=layer_devs[0], dtype=torch.long)
            streams = embed(ids).float().unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()
            ple_hist: torch.Tensor | None = None
            if cfg.ple_layer_ids:
                ctx = max(0, cfg.ngram_size - 1)
                pad = torch.full(
                    (ids.shape[0], ctx), cfg.eos_token_id, dtype=torch.long, device="cpu"
                )
                ple_hist = torch.cat((pad, val_ids.cpu()), dim=1)
            for li, blk in enumerate(blocks):
                l_dev = layer_devs[li]
                if streams.device != l_dev:
                    streams = streams.to(l_dev)
                cos, sin = _build_rope_tables(128, cfg.rotary_dim, cfg.rope_theta, l_dev)
                streams = blk(streams, cos=cos, sin=sin, token_history=ple_hist)
            if streams.device != head_dev:
                streams = streams.to(head_dev)
            h_student_0 = final_mixer(streams)
    finally:
        ple_cleanup()

    parity_ok, rel_err = evaluate_step0_parity(
        h_student_0, exl3_h[0], max_rel_err=0.10, min_cos_sim=0.995
    )
    cos_sim = float(
        F.cosine_similarity(
            h_student_0.detach().float().cpu().reshape(-1),
            exl3_h[0].detach().float().cpu().reshape(-1),
            dim=0,
        ).item()
    )
    assert parity_ok, f"Qwen4 Step-0 parity failed: rel_err={rel_err:.6g}, cos_sim={cos_sim:.8f}"


def test_qwen4_resolve_runtime_batching() -> None:
    from pack_llama.polish.blocks.trunk_builder import _resolve_trait_runtime_batching

    cuda0 = torch.device("cuda:0")
    cpu = torch.device("cpu")
    assert _resolve_trait_runtime_batching(cuda0, 4, None, None, True, free_vram_gib=45.0) == (
        4,
        1,
    )
    assert _resolve_trait_runtime_batching(cuda0, 4, None, None, True, free_vram_gib=24.0) == (
        2,
        1,
    )
    assert _resolve_trait_runtime_batching(cuda0, 4, None, None, True, free_vram_gib=10.0) == (
        1,
        1,
    )
    assert _resolve_trait_runtime_batching(cpu, 4, None, None, True) == (1, 1)
    assert _resolve_trait_runtime_batching(cuda0, 4, 2, 2, True, free_vram_gib=45.0) == (2, 2)
    assert _resolve_trait_runtime_batching(cuda0, 4, 1, None, True, free_vram_gib=30.0) == (1, 2)
    assert _resolve_trait_runtime_batching(cuda0, 4, None, 2, False, free_vram_gib=45.0) == (
        4,
        0,
    )


def test_qwen4_gdn_chunk_size_64_vs_32_equivalence() -> None:
    from pack_llama.polish.blocks.linear_attn import _chunk_gated_delta_rule_pytorch

    torch.manual_seed(123)
    bsz, seq_len, hk, hv, dk, dv = 2, 128, 2, 4, 8, 8
    q0 = torch.randn((bsz, seq_len, hk, dk), dtype=torch.float32) * 0.2
    k0 = torch.randn((bsz, seq_len, hk, dk), dtype=torch.float32) * 0.2
    v0 = torch.randn((bsz, seq_len, hv, dv), dtype=torch.float32) * 0.2
    g0 = -F.softplus(torch.randn((bsz, seq_len, hv), dtype=torch.float32))
    b0 = torch.sigmoid(torch.randn((bsz, seq_len, hv), dtype=torch.float32))

    outs: list[tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]] = []
    for cs in (32, 64):
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        g = g0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        o, s = _chunk_gated_delta_rule_pytorch(q, k, v, g, b, chunk_size=cs)
        (o.pow(2).mean() + s.pow(2).mean()).backward()
        grads = [t.grad.detach().clone() for t in (q, k, v, g, b) if t.grad is not None]
        outs.append((o.detach(), s.detach(), grads))

    assert (outs[0][0] - outs[1][0]).abs().max().item() < 1e-5
    assert (outs[0][1] - outs[1][1]).abs().max().item() < 1e-5
    for g32, g64 in zip(outs[0][2], outs[1][2], strict=True):
        assert (g32 - g64).abs().max().item() < 1e-5


def test_qwen4_microbatch_and_checkpoint_stride_equivalence(tmp_path: Path) -> None:
    import shutil

    from safetensors.torch import load_file

    base_ckpt = tmp_path / "base"
    _write_tiny_qwen4_ckpt(base_ckpt, seed=19)
    torch.manual_seed(23)
    train_b = [torch.randint(0, 32, (1, 8)) for _ in range(4)]
    val_b = [torch.randint(0, 32, (1, 8))]
    t_train = [torch.randn((1, 8, 16), dtype=torch.float16) for _ in range(4)]
    t_val = [torch.randn((1, 8, 16), dtype=torch.float16)]
    lm_head = torch.randn((32, 16), dtype=torch.float16)
    cache_path = tmp_path / "teacher.safetensors"
    _save_teacher_cache(cache_path, lm_head, t_train, t_val)

    def _run(tag: str, mbs: int, stride: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        ckpt = tmp_path / tag
        shutil.copytree(base_ckpt, ckpt)
        calls = {"n": 0}

        def _mock_accept(_d: Path, _b: Any, _dev: torch.device) -> tuple[list[torch.Tensor], None]:
            calls["n"] += 1
            if calls["n"] == 1:
                return [t_val[0] + 2.0], None
            return [t_val[0].clone()], None

        res = run_trait_trunk_polish(
            ckpt,
            ckpt,
            bits=3.5,
            train_batches=train_b,
            val_batches=val_b,
            steps=2,
            grad_accum=4,
            eval_every=2,
            teacher_cache_path=cache_path,
            device="cpu",
            multi_gpu=False,
            use_checkpoint=True,
            micro_batch_size=mbs,
            checkpoint_stride=stride,
            parity_max_rel_err=100.0,
            parity_min_cos_sim=-1.0,
            exl3_hidden_fn=_mock_accept,
        )
        assert res["applied"] is True and res["accepted"] is True
        return res, load_file(str(ckpt / "model.safetensors"))

    res1, sd1 = _run("mbs1", mbs=1, stride=1)
    res2, sd2 = _run("mbs2", mbs=2, stride=1)
    res4, sd4 = _run("mbs4", mbs=4, stride=1)
    res_s2, sd_s2 = _run("stride2", mbs=1, stride=2)

    for res_cmp, sd_cmp in ((res2, sd2), (res4, sd4), (res_s2, sd_s2)):
        assert abs(res_cmp["loss_start"] - res1["loss_start"]) < 1e-5
        assert abs(res_cmp["loss_end"] - res1["loss_end"]) < 1e-5
        assert set(sd_cmp.keys()) == set(sd1.keys())
        max_diff = max((sd_cmp[k].float() - sd1[k].float()).abs().max().item() for k in sd1)
        assert max_diff < 1e-5


def test_qwen4_ple_hoisted_out_of_checkpoint_and_val_cached(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    ckpt = tmp_path / "ple_ckpt"
    _write_tiny_qwen4_ckpt(ckpt, seed=31)
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cfg["text_config"]["ple_layer_ids"] = [1]
    cfg["text_config"]["ple_embed_dim"] = 16
    cfg["text_config"]["ple_conv_kernel_size"] = 2
    cfg["text_config"]["ngram_size"] = 2
    cfg["text_config"]["heads_per_ngram"] = 1
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    sd = load_file(str(ckpt / "model.safetensors"))
    pk = "model.language_model.layers.0.ple"
    d, hc = 16, 4
    sd[f"{pk}.norm_key.weight"] = torch.zeros((hc, d), dtype=torch.bfloat16)
    sd[f"{pk}.norm_query.weight"] = torch.zeros((hc, d), dtype=torch.bfloat16)
    sd[f"{pk}.norm_conv.weight"] = torch.zeros((hc, d), dtype=torch.bfloat16)
    sd[f"{pk}.conv1d.weight"] = torch.randn((hc * d, 1, 2), dtype=torch.float16) * 0.05
    sd[f"{pk}.key_proj.weight"] = torch.randn((hc * d, d), dtype=torch.float16) * 0.05
    sd[f"{pk}.value_proj.weight"] = torch.randn((d, d), dtype=torch.float16) * 0.05
    save_file(sd, str(ckpt / "model.safetensors"))

    torch.manual_seed(37)
    train_b = [torch.randint(0, 32, (1, 6)) for _ in range(4)]
    val_b = [torch.randint(0, 32, (1, 6)) for _ in range(2)]
    t_train = [torch.randn((1, 6, 16), dtype=torch.float16) for _ in range(4)]
    t_val = [torch.randn((1, 6, 16), dtype=torch.float16) for _ in range(2)]
    cache_path = tmp_path / "teacher_ple.safetensors"
    _save_teacher_cache(cache_path, torch.randn((32, 16), dtype=torch.float16), t_train, t_val)

    call_rows = {"count": 0}

    def _counting_ple(token_history: torch.Tensor) -> torch.Tensor:
        call_rows["count"] += int(token_history.shape[0])
        ids = token_history[:, -6:].float().unsqueeze(-1)
        return ids.expand(-1, -1, d).contiguous() * 0.01

    res = run_trait_trunk_polish(
        ckpt,
        ckpt,
        bits=3.5,
        train_batches=train_b,
        val_batches=val_b,
        steps=2,
        grad_accum=2,
        eval_every=1,
        val_eval_limit=2,
        teacher_cache_path=cache_path,
        device="cpu",
        multi_gpu=False,
        use_checkpoint=True,
        micro_batch_size=1,
        ple_embeddings={0: _counting_ple},
        parity_max_rel_err=100.0,
        parity_min_cos_sim=-1.0,
        exl3_hidden_fn=lambda _d, _b, _dev: ([t.clone() for t in t_val], None),
    )
    assert res["applied"] is True
    # Expected rows: 1 (step-0 parity) + 2 (val_ple_cache, reused across before+step1+step2 evals)
    # + 2 steps * 2 train microbatches (NO duplicate call during torch_checkpoint backward recompute) = 7.
    assert call_rows["count"] == 7, f"expected 7 PLE row lookups, got {call_rows['count']}"


def test_qwen4_norm_export_preserves_1d_disk_shape(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    from pack_llama.polish.blocks.trunk_builder import _build_trait_runner_from_shards

    ckpt = tmp_path / "norm_1d_ckpt"
    _write_tiny_qwen4_ckpt(ckpt, seed=41)
    cfg_dict = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    cfg_dict["text_config"]["ple_layer_ids"] = [1]
    cfg_dict["text_config"]["ple_embed_dim"] = 16
    cfg_dict["text_config"]["ple_conv_kernel_size"] = 2
    cfg_dict["text_config"]["ngram_size"] = 2
    cfg_dict["text_config"]["heads_per_ngram"] = 1
    (ckpt / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    sd = load_file(str(ckpt / "model.safetensors"))
    d, hc = 16, 4
    pk = "model.language_model.layers.0.ple"
    sd[f"{pk}.norm_key.weight"] = torch.zeros((hc * d,), dtype=torch.bfloat16)
    sd[f"{pk}.norm_query.weight"] = torch.zeros((hc * d,), dtype=torch.bfloat16)
    sd[f"{pk}.norm_conv.weight"] = torch.zeros((hc * d,), dtype=torch.bfloat16)
    sd[f"{pk}.conv1d.weight"] = torch.randn((hc * d, 1, 2), dtype=torch.float16) * 0.05
    sd[f"{pk}.key_proj.weight"] = torch.randn((hc * d, d), dtype=torch.float16) * 0.05
    sd[f"{pk}.value_proj.weight"] = torch.randn((d, d), dtype=torch.float16) * 0.05
    # Flatten all hc_norm weights to 1D [hc * d], matching real Qwen4 checkpoints on disk.
    for k in list(sd.keys()):
        if k.endswith(".hc_norm.weight"):
            sd[k] = sd[k].reshape(-1).contiguous()
    save_file(sd, str(ckpt / "model.safetensors"))

    shard_map = {k: "model.safetensors" for k in sd}
    cfg = parse_trait_trunk_config(cfg_dict)
    _, _, _, _, trainable, _, _, _ = _build_trait_runner_from_shards(
        ckpt,
        cfg,
        shard_map,
        torch.device("cpu"),
        multi_gpu=False,
        compressed_linear_cls=_CompressedEXL3Linear,
    )
    norm_entries = [t for t in trainable if t[5] == "norm"]
    assert norm_entries, "expected norm trainable entries"
    seen_1d_hc = 0
    seen_1d_ple = 0
    for key, _param, export_fn, orig_dt, _is_rel, _tag in norm_entries:
        exported = export_fn()
        assert tuple(exported.shape) == tuple(sd[key].shape), (
            f"shape mismatch on export for {key}: got {list(exported.shape)}, "
            f"expected {list(sd[key].shape)}"
        )
        assert orig_dt == sd[key].dtype
        if key.endswith(".hc_norm.weight"):
            seen_1d_hc += 1
        if ".ple.norm_" in key:
            seen_1d_ple += 1
    assert seen_1d_hc == 5  # 2 layers * 2 hc + final mixer
    assert seen_1d_ple == 3  # norm_key, norm_query, norm_conv
