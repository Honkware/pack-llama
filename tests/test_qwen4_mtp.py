"""CPU unit tests and optional GPU parity test for Qwen4Exp MTP HSM distillation and quant."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from pack_llama.cli import main as cli_main
from pack_llama.contract import METHOD_ID
from pack_llama.draft.qwen4_mtp_model import (
    Qwen4ExpMTPConfig,
    Qwen4ExpMTPModel,
    Qwen4GatedResidual,
)
from pack_llama.draft.qwen4_mtp_quant import (
    build_per_expert_affinity_h_in,
    classify_qwen4_mtp_role,
    compute_lm_head_hout_pullback,
    compute_qwen4_mtp_estimate_bytes,
    polish_svh_and_norms_skewed_fkl,
    run_qwen4_mtp_ab_gate,
    skewed_fkl_loss,
)
from pack_llama.draft.qwen4_mtp_train import (
    DOMAIN_WEIGHTS,
    DistillBatch,
    PinnedRingBuffer,
    apply_masked_l2_anchor_,
    build_param_groups,
    compute_chunked_top_k_tail_kl_loss,
    cosine_lr_multiplier,
    linear_p_mix,
    sample_domain_prompt,
    snapshot_initial_params,
)
from pack_llama.mtp_opt import detect_mtp_mode


def _tiny_qwen4_cfg() -> Qwen4ExpMTPConfig:
    return Qwen4ExpMTPConfig(
        hidden_size=32,
        hc_mult=4,
        hc_rank=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rotary_dim=4,
        rope_theta=10_000.0,
        rms_norm_eps=1e-6,
        num_experts=6,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
    )


def test_qwen4_mtp_config_and_estimate_bytes() -> None:
    raw = {
        "text_config": {
            "hidden_size": 2048,
            "hc_count": 4,
            "hc_rank": 64,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "partial_rotary_factor": 0.5,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
        }
    }
    cfg = Qwen4ExpMTPConfig.from_model_config(raw)
    assert cfg.rotary_dim == 64
    assert cfg.hc_mult == 4
    est = compute_qwen4_mtp_estimate_bytes(cfg)
    assert 290 <= est["total_mib"] <= 340

    raw_lowrank = {"text_config": {**raw["text_config"], "hc_lowrank": 256}}
    raw_lowrank["text_config"].pop("hc_rank", None)
    assert Qwen4ExpMTPConfig.from_model_config(raw_lowrank).hc_rank == 256


def test_qwen4_gated_residual_matches_exllamav3_reference() -> None:
    torch.manual_seed(0)
    gr = Qwen4GatedResidual(hc_mult=4, hidden_size=16, rank=8, rms_norm_eps=1e-6, use_combine=True)
    with torch.no_grad():
        gr.hc_norm.weight.uniform_(-0.1, 0.1)
        gr.input_mix_weight_down.weight.normal_(0, 0.1)
        gr.input_mix_weight_up.weight.normal_(0, 0.1)
        gr.block_inject_weight.weight.normal_(0, 0.1)

    streams = torch.randn(2, 5, 4, 16)
    post, mixed = gr.mix(streams)

    # Exact formula from exllamav3 GatedResidual._mix_ref.
    x = streams.float()
    norm_w = (1.0 + gr.hc_norm.weight.float()).view(4, 16)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w
    flat = normed.flatten(-2)
    t = F.silu(F.linear(flat, gr.input_mix_weight_down.weight.float()) / 4.0)
    w = torch.sigmoid(F.linear(t, gr.input_mix_weight_up.weight.float()))
    ref_mixed = (w.unflatten(-1, (4, 16)) * normed).mean(dim=-2)
    ref_post = 2.0 * torch.sigmoid(F.linear(flat, gr.block_inject_weight.weight.float()) / 4.0)

    assert post is not None
    assert torch.allclose(mixed, ref_mixed, atol=1e-6)
    assert torch.allclose(post, ref_post, atol=1e-6)


def test_qwen4_mtp_model_forward_hsm_and_roundtrip() -> None:
    torch.manual_seed(7)
    cfg = _tiny_qwen4_cfg()
    model = Qwen4ExpMTPModel(cfg)

    # Indexer weights must stay frozen.
    for name, p in model.named_parameters():
        if ".indexer." in name:
            assert p.requires_grad is False
        else:
            assert p.requires_grad is True

    bsz, seq = 2, 6
    hc_stack = torch.randn(bsz, seq, cfg.hc_mult * cfg.hidden_size)
    tok_emb = torch.randn(bsz, seq, cfg.hidden_size)

    outs = model.forward_hsm_depths(hc_stack, tok_emb, depths=3, p_mix=0.5)
    assert len(outs) == 3
    loss = sum(y.pow(2).mean() for _, y in outs)
    loss.backward()

    # Gradients must reach fc_hidden, router, and active experts, never frozen indexer.
    assert model.fc_hidden.weight.grad is not None
    assert model.layers[0].mlp.gate.weight.grad is not None
    assert model.layers[0].mlp.expert_down_weight.grad is not None
    assert model.layers[0].self_attn.indexer.index_qk_proj.weight.grad is None

    # Per-depth checkpointing must match uncheckpointed outputs and gradients.
    model.zero_grad(set_to_none=True)
    outs_det = model.forward_hsm_depths(
        hc_stack, tok_emb, depths=3, p_mix=1.0, use_checkpoint=False
    )
    sum(y.pow(2).mean() for _, y in outs_det).backward()
    assert model.fc_hidden.weight.grad is not None
    det_grad = model.fc_hidden.weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)
    outs_ckpt = model.forward_hsm_depths(
        hc_stack, tok_emb, depths=3, p_mix=1.0, use_checkpoint=True
    )
    sum(y.pow(2).mean() for _, y in outs_ckpt).backward()
    assert model.fc_hidden.weight.grad is not None
    assert torch.allclose(outs_ckpt[-1][1], outs_det[-1][1], atol=1e-6)
    assert torch.allclose(model.fc_hidden.weight.grad, det_grad, atol=1e-5)

    # Export -> load round-trip must have zero missing/unexpected keys and match exactly.
    exported = model.export_mtp_state_dict(dtype=torch.float32)
    model2 = Qwen4ExpMTPModel(cfg)
    missing, unexpected = model2.load_from_mtp_state_dict(exported)
    assert missing == []
    assert unexpected == []
    s1, y1 = model.forward(hc_stack, tok_emb)
    s2, y2 = model2.forward(hc_stack, tok_emb)
    assert torch.allclose(s1, s2, atol=1e-6)
    assert torch.allclose(y1, y2, atol=1e-6)

    # Fused HF expert key loading must match unfused per-expert loading.
    fused_sd = {k: v for k, v in exported.items() if ".experts." not in k}
    mlp = model.layers[0].mlp
    fused_sd["mtp.layers.0.mlp.experts.gate_up_proj"] = torch.cat(
        (mlp.expert_gate_weight.detach(), mlp.expert_up_weight.detach()), dim=1
    )
    fused_sd["mtp.layers.0.mlp.experts.down_proj"] = mlp.expert_down_weight.detach().clone()
    model3 = Qwen4ExpMTPModel(cfg)
    missing3, unexpected3 = model3.load_from_mtp_state_dict(fused_sd)
    assert missing3 == []
    assert unexpected3 == []
    _, y3 = model3.forward(hc_stack, tok_emb)
    assert torch.allclose(y1, y3, atol=1e-6)

    # Dense causal SDPA guard rejects seq_len > 2051.
    with pytest.raises(ValueError, match="<= 2051"):
        model.layers[0].self_attn(torch.zeros(1, 2052, cfg.hidden_size))


def test_qwen4_moe_grouped_mm_matches_loop_and_zeros_unvisited_experts() -> None:
    torch.manual_seed(19)
    cfg = _tiny_qwen4_cfg()
    model = Qwen4ExpMTPModel(cfg)
    mlp = model.layers[0].mlp
    # Bias router and input so experts 0 and 1 always win top-2 and expert 5 is never selected.
    with torch.no_grad():
        mlp.gate.weight.zero_()
        mlp.gate.weight[0, 0] = 100.0
        mlp.gate.weight[1, 1] = 100.0
        mlp.gate.weight[5, :] = 0.0
    x_raw = torch.randn(2, 4, cfg.hidden_size)
    x_raw[:, :, 0] = 2.0
    x_raw[:, :, 1] = 2.0
    x = x_raw.requires_grad_(True)
    y_grouped = mlp(x)
    g = torch.randn_like(y_grouped)
    (y_grouped * g).sum().backward()
    assert mlp.expert_down_weight.grad is not None
    assert mlp.expert_gate_weight.grad is not None
    assert float(mlp.expert_down_weight.grad[5].abs().max().item()) == 0.0
    assert float(mlp.expert_gate_weight.grad[5].abs().max().item()) == 0.0
    grad_x_grp = x.grad.detach().clone() if x.grad is not None else torch.zeros_like(x)
    grad_dn_grp = mlp.expert_down_weight.grad.detach().clone()

    # Reference manual loop over selected experts.
    x_ref = x.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    x_flat = x_ref.reshape(-1, cfg.hidden_size)
    logits = F.linear(x_flat.float(), mlp.gate.weight.float())
    probs = torch.softmax(logits, dim=-1)
    tw, ti = torch.topk(probs, k=cfg.num_experts_per_tok, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    routed_ref = torch.zeros_like(x_flat, dtype=torch.float32)
    for t_i in range(x_flat.shape[0]):
        for s_i in range(tw.shape[1]):
            e_id = int(ti[t_i, s_i].item())
            w_val = tw[t_i, s_i]
            xe = x_flat[t_i : t_i + 1].float()
            act = F.silu(F.linear(xe, mlp.expert_gate_weight[e_id].float())) * F.linear(
                xe, mlp.expert_up_weight[e_id].float()
            )
            routed_ref[t_i : t_i + 1] = routed_ref[t_i : t_i + 1] + w_val * F.linear(
                act, mlp.expert_down_weight[e_id].float()
            )
    sh_g = torch.sigmoid(F.linear(x_flat.float(), mlp.shared_expert_gate.weight.float()))
    y_ref = (routed_ref + sh_g * mlp.shared_expert(x_flat)).view_as(y_grouped)
    assert torch.allclose(y_grouped, y_ref, atol=1e-5)
    (y_ref * g).sum().backward()
    assert x_ref.grad is not None and mlp.expert_down_weight.grad is not None
    assert torch.allclose(grad_x_grp, x_ref.grad, atol=1e-5)
    assert torch.allclose(grad_dn_grp, mlp.expert_down_weight.grad, atol=1e-5)


def test_qwen4_hsm_distill_primitives() -> None:
    torch.manual_seed(11)
    n_tok, dim, vocab = 12, 16, 40
    h = torch.randn(n_tok, dim, requires_grad=True)
    lm_w = torch.randn(vocab, dim)
    t_logits = torch.randn(n_tok, vocab)
    t_logp_full = F.log_softmax(t_logits, dim=-1)

    # Exact match when K == V (both loss and analytical gradient).
    top_lp_all, top_idx_all = torch.topk(t_logp_full, k=vocab, dim=-1)
    loss_chunk = compute_chunked_top_k_tail_kl_loss(
        h, lm_w, top_idx_all, top_lp_all, chunk_size=5, use_checkpoint=True
    )
    h_ref = h.detach().clone().requires_grad_(True)
    s_logp_full = F.log_softmax(F.linear(h_ref, lm_w), dim=-1)
    loss_ref = (t_logp_full.exp() * (t_logp_full - s_logp_full)).sum(dim=-1).mean()
    assert torch.allclose(loss_chunk, loss_ref, atol=1e-5)
    loss_chunk.backward()
    loss_ref.backward()
    assert h.grad is not None and h_ref.grad is not None
    assert torch.allclose(h.grad, h_ref.grad, atol=1e-5)

    # Tail mass handling when K < V: loss and analytical grad match exact autograd.
    top_lp_sub, top_idx_sub = torch.topk(t_logp_full, k=8, dim=-1)
    h_sub = h.detach().clone().requires_grad_(True)
    loss_sub = compute_chunked_top_k_tail_kl_loss(
        h_sub, lm_w, top_idx_sub, top_lp_sub, chunk_size=4, use_checkpoint=False
    )
    h_sub_ref = h.detach().clone().requires_grad_(True)
    lm_w_grad = lm_w.detach().clone().requires_grad_(True)
    loss_sub_ref = compute_chunked_top_k_tail_kl_loss(
        h_sub_ref, lm_w_grad, top_idx_sub, top_lp_sub, chunk_size=4, use_checkpoint=False
    )
    assert float(loss_sub.item()) >= 0.0 and torch.isfinite(loss_sub)
    assert torch.allclose(loss_sub, loss_sub_ref, atol=1e-5)
    loss_sub.backward()
    loss_sub_ref.backward()
    assert h_sub.grad is not None and h_sub_ref.grad is not None
    assert torch.allclose(h_sub.grad, h_sub_ref.grad, atol=1e-5)

    # BF16 lm_head_w stays finite with exact non-zero gradients (no FP32 lm_head cast).
    h_bf = h.detach().clone().requires_grad_(True)
    loss_bf = compute_chunked_top_k_tail_kl_loss(
        h_bf, lm_w.bfloat16(), top_idx_sub, top_lp_sub, chunk_size=4, use_checkpoint=False
    )
    loss_bf.backward()
    assert torch.isfinite(loss_bf) and h_bf.grad is not None and torch.isfinite(h_bf.grad).all()
    assert torch.allclose(loss_bf, loss_sub_ref, atol=2e-2)

    # Param groups split dense/experts/router with exact LRs.
    model = Qwen4ExpMTPModel(_tiny_qwen4_cfg())
    groups = {g["name"]: g for g in build_param_groups(model)}
    assert groups["dense"]["lr"] == 1e-4
    assert groups["experts"]["lr"] == 5e-5
    assert groups["router"]["lr"] == 2e-5

    # Nonzero-grad masked L2 anchor touches only nonzero grad entries.
    init_p = snapshot_initial_params(model)
    with torch.no_grad():
        model.fc_hidden.weight.add_(1.0)
        model.fc_hidden.weight.grad = torch.zeros_like(model.fc_hidden.weight)
        model.fc_hidden.weight.grad[0, 0] = 0.5
    anchored = apply_masked_l2_anchor_(model, init_p, anchor_lambda=2e-4)
    assert anchored == 1
    assert torch.isclose(model.fc_hidden.weight.grad[0, 0], torch.tensor(0.5 + 2e-4), atol=1e-7)
    assert float(model.fc_hidden.weight.grad[1, 0].item()) == 0.0

    # Schedules and domain weights.
    assert abs(sum(DOMAIN_WEIGHTS.values()) - 1.0) < 1e-9
    assert linear_p_mix(0, 10, 0.5, 0.8) == pytest.approx(0.5)
    assert linear_p_mix(9, 10, 0.5, 0.8) == pytest.approx(0.8)
    assert cosine_lr_multiplier(0, 100) < cosine_lr_multiplier(5, 100)
    assert cosine_lr_multiplier(99, 100) == pytest.approx(0.1, abs=0.02)
    dom, think, text = sample_domain_prompt(random.Random(1))
    assert dom in DOMAIN_WEIGHTS and isinstance(think, bool) and len(text) > 10

    # PinnedRingBuffer propagates producer error cleanly.
    ring = PinnedRingBuffer(slots=2)
    ring.put(
        DistillBatch(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            target_hc_stack=torch.zeros((1, 2, 8), dtype=torch.float16),
            top_k_idx=torch.zeros((1, 2, 4), dtype=torch.int32),
            top_k_logprobs=torch.zeros((1, 2, 4), dtype=torch.float16),
        )
    )
    assert ring.get() is not None
    ring.fail(RuntimeError("producer boom"))
    with pytest.raises(RuntimeError, match="producer boom"):
        ring.get()


def test_qwen4_hsm_cal_data_window_sampling(tmp_path: Path) -> None:
    from pack_llama.draft.qwen4_mtp_train import _load_cal_data_matrix, _sample_cal_window

    cal_file = tmp_path / "cal.safetensors"
    mat = torch.arange(4 * 256, dtype=torch.int32).reshape(4, 256)
    save_file({"input_ids": mat}, str(cal_file))
    loaded = _load_cal_data_matrix(cal_file)
    assert loaded.dtype == torch.long
    assert tuple(loaded.shape) == (4, 256)

    rng = random.Random(123)
    win = _sample_cal_window(loaded, rng, min_len=64, max_len=128)
    assert win.shape[0] == 1 and 64 <= win.shape[1] <= 128
    # Contiguous strictly increasing slice proves zero prompt repetition.
    diffs = win[0, 1:] - win[0, :-1]
    assert torch.all(diffs == 1)


def test_qwen4_mtp_quant_primitives_and_ab_rollback(tmp_path: Path) -> None:
    assert classify_qwen4_mtp_role("mtp.fc_hidden") == ("bf16", None)
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.gate") == ("bf16", None)
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.shared_expert_gate") == ("bf16", None)
    assert classify_qwen4_mtp_role("mtp.layers.0.self_attn.q_proj") == ("attn", 8.0)
    assert classify_qwen4_mtp_role("mtp.layers.0.self_attn.indexer.index_qk_proj") == ("attn", 8.0)
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.shared_expert.up_proj") == (
        "shared_expert",
        8.0,
    )
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.experts.5.gate_proj") == (
        "expert_gate_up",
        2.5,
    )
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.experts.5.up_proj") == ("expert_gate_up", 2.5)
    assert classify_qwen4_mtp_role("mtp.layers.0.mlp.experts.5.down_proj") == ("expert_down", 3.0)

    from pack_llama.draft.qwen4_mtp_quant import _overlay_hf_linear_weight

    rect_dst = SimpleNamespace(key="mlp.gate", inner=SimpleNamespace(weight=torch.zeros((8, 4))))
    rect_src = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    assert _overlay_hf_linear_weight(rect_dst, rect_src) is True
    assert torch.equal(rect_dst.inner.weight, rect_src.T.float())

    sq_dst = SimpleNamespace(key="fc_hidden", inner=SimpleNamespace(weight=torch.zeros((4, 4))))
    sq_src = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    assert _overlay_hf_linear_weight(sq_dst, sq_src) is True
    assert torch.equal(sq_dst.inner.weight, sq_src.T.float())

    from pack_llama.draft.qwen4_mtp_quant import _normalize_exl3_k

    k8 = _normalize_exl3_k(8.0)
    k3 = _normalize_exl3_k(3.0)
    k25 = _normalize_exl3_k(2.5)
    assert type(k8) is int and k8 == 8
    assert type(k3) is int and k3 == 3
    assert type(k25) is float and k25 == 2.5

    # H_out pullback matches exact W^T W / mean(diag).
    torch.manual_seed(3)
    w_lm = torch.randn(64, 16)
    ho = compute_lm_head_hout_pullback(w_lm, chunk_rows=17)
    ref = w_lm.T @ w_lm
    ref = ref / ref.diagonal().mean()
    assert torch.allclose(ho, ref, atol=1e-5)

    # Per-expert affinity H_in shrinks active expert and falls back for sparse expert.
    acts = torch.randn(40, 8)
    sel = torch.zeros((40, 1), dtype=torch.long)
    wts = torch.ones((40, 1))
    shared_h = torch.eye(8)
    exp_h = build_per_expert_affinity_h_in(
        acts, sel, wts, n_experts=3, shared_h_in=shared_h, min_tokens=16
    )
    assert not torch.allclose(exp_h[0], shared_h)
    assert torch.allclose(exp_h[1], shared_h)

    # Skewed FKL properties.
    t_logits = torch.randn(8, 12)
    assert skewed_fkl_loss(t_logits, t_logits, alpha=0.1).item() == pytest.approx(0.0, abs=1e-6)
    s_logits = t_logits + 0.5 * torch.randn_like(t_logits)
    assert skewed_fkl_loss(s_logits, t_logits, alpha=0.1).item() > 0.0

    # Skewed FKL polish improves validation loss when scale is biased.
    svh = {"k": torch.ones(12)}
    norms = {"n": torch.ones(4)}
    y_tr = torch.randn(24, 12)
    y_va = torch.randn(16, 12)
    flag = {"val": False}

    def _fwd(svh_m: dict[str, torch.Tensor], _nm: dict[str, torch.Tensor]) -> torch.Tensor:
        src = y_va if flag["val"] else y_tr
        return src * (1.12 * svh_m["k"]).unsqueeze(0)

    res = polish_svh_and_norms_skewed_fkl(
        svh, norms, _fwd, y_tr, y_va, steps=64, alpha=0.1, lr=2e-2, is_val_flag=flag
    )
    assert res["accepted"] is True
    assert res["val_after"] < res["val_before"]

    # Live A/B gate rollback on regression.
    qdir = tmp_path / "target_q"
    qdir.mkdir()
    save_file(
        {
            "model.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 56), dtype=torch.int16),
            "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
            "mtp.fc_hidden.weight": torch.zeros((8, 8), dtype=torch.bfloat16),
        },
        str(qdir / "model.safetensors"),
    )
    (qdir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8")
    (qdir / "quantization_config.json").write_text(
        json.dumps({"quant_method": "exl3", "pack_llama_method": METHOD_ID, "mtp_bits": 3.0}),
        encoding="utf-8",
    )
    calls = {"n": 0}

    def _fake_bench(*_args, **_kwargs):
        calls["n"] += 1
        tau = 2.8 if calls["n"] == 1 else 2.2
        return {"modes": {"greedy": {"tau": tau, "tok_per_s": 100.0 if calls["n"] == 1 else 80.0}}}

    ab = run_qwen4_mtp_ab_gate(
        qdir,
        {"mtp.fc_hidden.weight": torch.ones((8, 8), dtype=torch.bfloat16)},
        mtp_bits=4,
        backup_dir=tmp_path / "bak",
        bench_fn=_fake_bench,
    )
    assert ab["accepted"] is False
    assert ab["rollback"] is not None
    assert not (qdir / "mtp.safetensors").exists()


def test_cli_mtp_qwen4_dispatch_and_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        detect_mtp_mode(
            SimpleNamespace(
                has_dfly_mtp=True,
                has_mtp=True,
                arch="HyV4",
                is_moe=False,
                has_qsa_indexer=False,
                has_mhc=False,
            )
        )
        == "dfly_mtp"
    )
    assert (
        detect_mtp_mode(
            SimpleNamespace(
                has_dfly_mtp=False,
                has_mtp=True,
                arch="Qwen4ExpForConditionalGeneration",
                is_moe=True,
                has_qsa_indexer=True,
                has_mhc=True,
            )
        )
        == "qwen4_exp_mtp"
    )
    assert (
        detect_mtp_mode(
            SimpleNamespace(
                has_dfly_mtp=False,
                has_mtp=True,
                arch="Qwen3_5ForCausalLM",
                is_moe=False,
                has_qsa_indexer=False,
                has_mhc=False,
            )
        )
        == "standard_mtp"
    )
    assert (
        detect_mtp_mode(
            SimpleNamespace(
                has_dfly_mtp=False,
                has_mtp=False,
                arch="LlamaForCausalLM",
                is_moe=False,
                has_qsa_indexer=False,
                has_mhc=False,
            )
        )
        == "none"
    )

    q4_dir = tmp_path / "qwen4_bf16"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 128,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "hc_count": 4,
                    "indexer_n_heads": 4,
                    "indexer_head_dim": 128,
                    "mtp_num_hidden_layers": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "mtp",
            "-i",
            str(q4_dir),
            "-w",
            str(tmp_path / "work"),
            "-o",
            str(tmp_path / "mtp.safetensors"),
            "--target-quant",
            str(tmp_path / "target_q"),
            "--distill-hsm",
            "--hot-patch",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["mtp_mode"] == "qwen4_exp_mtp"
    assert payload["distill_hsm"] is True
    assert payload["hot_patch"] is True


@pytest.mark.gpu
def test_qwen4_mtp_model_exllamav3_gpu_parity() -> None:
    model_dir = os.environ.get("EXL3_PARITY_MODEL_DIR")
    if not torch.cuda.is_available() or not model_dir:
        pytest.skip("requires CUDA and EXL3_PARITY_MODEL_DIR pointing to a Qwen4Exp checkpoint")
    from exllamav3 import Cache, Config, Model

    cfg = Config.from_directory(model_dir)
    target = Model.from_config(cfg)
    mtp_ref = Model.from_config(cfg, component="mtp")
    mtp_ref.attach_to(target)
    try:
        # Load only target embedding + MTP module so BF16 checkpoints fit on a single 32 GiB GPU.
        target.modules[0].load(torch.device("cpu"))
        mtp_ref.load(progressbar=False)
        cache = Cache(mtp_ref, max_num_tokens=256)
        _ = cache

        qcfg = Qwen4ExpMTPConfig.from_model_config(model_dir)
        from pack_llama.draft.qwen4_mtp_train import load_mtp_source_tensors

        student = Qwen4ExpMTPModel(qcfg).to(device="cuda:0", dtype=torch.float32)
        missing, _unexpected = student.load_from_mtp_state_dict(
            load_mtp_source_tensors(model_dir, prefix="mtp.")
        )
        assert not missing, f"missing BF16 mtp.* tensors in {model_dir}: {missing[:8]}"

        ids_cpu = torch.tensor([[1, 2, 3, 4, 5, 6]], device="cpu", dtype=torch.long)
        hc = torch.randn(
            (1, 6, qcfg.hc_mult * qcfg.hidden_size), device="cuda:0", dtype=torch.float16
        )
        with torch.inference_mode():
            emb_h = target.modules[0].forward(ids_cpu, {}, out_dtype=torch.half).to("cuda:0")
            ref_out = mtp_ref.forward(ids_cpu, {"target_hidden": hc, "draft_embedding": emb_h})
            stu_stack, _ = student.forward_stack(hc.float(), emb_h.float())
        ref_f = ref_out.float()
        stu_f = stu_stack.float()
        diff = (stu_f - ref_f).abs()
        mean_diff = float(diff.mean().item())
        rel_l2 = float((diff.norm() / ref_f.norm().clamp_min(1e-12)).item())
        cos_sim = float(F.cosine_similarity(stu_f.reshape(-1), ref_f.reshape(-1), dim=0).item())
        assert rel_l2 < 2e-3, f"Qwen4ExpMTPModel parity mismatch: rel_l2={rel_l2:.6e}"
        assert mean_diff < 1e-3, f"Qwen4ExpMTPModel parity mismatch: mean_diff={mean_diff:.6e}"
        assert cos_sim > 0.99999, f"Qwen4ExpMTPModel parity mismatch: cos_sim={cos_sim:.8f}"
    finally:
        mtp_ref.unload()
        target.modules[0].unload()
        cfg.stc.close()
