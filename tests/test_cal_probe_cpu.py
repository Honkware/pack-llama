"""Offline CPU tests for Tier-2 cal_probe activation-only VJP probe."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from pack_llama.cal_probe import (
    project_to_common_subspace,
    run_activation_vjp_probe,
    select_probe_layers,
)


class _TinyExpert(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)


class _TinyHybridBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int, *, is_gdn: bool) -> None:
        super().__init__()
        if is_gdn:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(d_model, d_model, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(d_model, d_model, bias=False)
            self.linear_attn.out_proj = nn.Linear(d_model, d_model, bias=False)
        else:
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.is_gdn = is_gdn
        self.mlp = nn.Module()
        self.mlp.gate = nn.Linear(d_model, num_experts, bias=False)
        self.mlp.experts = nn.ModuleList([_TinyExpert(d_model, d_ff) for _ in range(num_experts)])
        self.mlp.shared_expert = nn.Module()
        self.mlp.shared_expert.down_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_gdn:
            h = self.linear_attn.in_proj_qkv(x) * torch.sigmoid(self.linear_attn.in_proj_z(x))
            x = x + self.linear_attn.out_proj(h)
        else:
            x = x + self.self_attn.o_proj(x)
        # Lightweight top-1 MoE routing with differentiable shared expert path.
        _logits = self.mlp.gate(x)
        sh = torch.relu(self.mlp.shared_expert.down_proj(x))
        return x + 0.5 * sh


class _TinyHybridMoELM(nn.Module):
    def __init__(
        self,
        vocab: int = 48,
        d_model: int = 16,
        d_ff: int = 8,
        num_layers: int = 12,
        num_experts: int = 4,
    ) -> None:
        super().__init__()
        layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
        self.config = types.SimpleNamespace(
            num_hidden_layers=num_layers,
            layer_types=layer_types,
        )
        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                _TinyHybridBlock(d_model, d_ff, num_experts, is_gdn=(lt == "linear_attention"))
                for lt in layer_types
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> types.SimpleNamespace:
        _ = use_cache
        h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        return types.SimpleNamespace(logits=self.lm_head(h))


class _InputIdsOnlyTinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 12) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(num_hidden_layers=2)
        self.emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "self_attn": nn.ModuleDict({"o_proj": nn.Linear(d_model, d_model, bias=False)}),
                        "mlp": nn.ModuleDict({"down_proj": nn.Linear(d_model, d_model, bias=False)}),
                    }
                )
                for _ in range(2)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def forward(self, input_ids: torch.Tensor) -> types.SimpleNamespace:
        h = self.emb(input_ids)
        for lyr in self.layers:
            h = h + lyr["self_attn"]["o_proj"](h)
            h = h + torch.relu(lyr["mlp"]["down_proj"](h))
        return types.SimpleNamespace(logits=self.lm_head(h))


def test_select_probe_layers_dense_and_hybrid() -> None:
    dense_52 = select_probe_layers("dense", 52)
    assert dense_52 == [0, 1, 13, 26, 39, 50, 51]
    assert 6 <= len(dense_52) <= 8

    # Explicit hybrid layer types: 16 layers with QSA at 3,7,11,15 and rest GDN.
    ltypes = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(16)]
    hyb = select_probe_layers("moe_hybrid", 16, layer_types=ltypes)
    assert 6 <= len(hyb) <= 8
    assert 0 in hyb and 15 in hyb
    assert hyb == sorted(set(hyb))
    qsa_picked = [i for i in hyb if ltypes[i] == "full_attention"]
    gdn_picked = [i for i in hyb if ltypes[i] == "linear_attention"]
    assert len(qsa_picked) >= 3
    assert len(gdn_picked) >= 2

    # Implicit hybrid cadence when layer_types is omitted.
    hyb_auto = select_probe_layers("moe_hybrid", 24)
    assert 6 <= len(hyb_auto) <= 8
    assert 0 in hyb_auto and 23 in hyb_auto

    assert select_probe_layers("dense", 4) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        select_probe_layers("dense", 0)


def test_project_to_common_subspace_exact_trace_conservation() -> None:
    rng = np.random.default_rng(7)
    d, r = 24, 8
    mats = []
    for scale in (1.0, 3.0, 0.5):
        a = rng.normal(size=(d, d))
        mats.append((a @ a.T) / d * scale)

    proj, tails, vr = project_to_common_subspace(mats, rank=r)
    assert vr.shape == (d, r)
    assert len(proj) == 3
    assert tails.shape == (3,)
    for m_orig, m_sub, tail in zip(mats, proj, tails, strict=True):
        assert m_sub.shape == (r, r)
        tr_reconstructed = float(np.trace(m_sub)) + (d - r) * float(tail)
        assert math.isclose(tr_reconstructed, float(np.trace(m_orig)), rel_tol=1e-9, abs_tol=1e-9)


def test_run_activation_vjp_probe_freeze_hooks_alpha_vis_and_solve() -> None:
    torch.manual_seed(17)
    model = _TinyHybridMoELM(vocab=48, d_model=16, d_ff=8, num_layers=12, num_experts=4)
    # Deliberately mark all parameters trainable and confirm probe freezes and leaves .grad None.
    for p in model.parameters():
        p.requires_grad_(True)
        p.grad = None

    image_tok_id = 47
    pool_batches = {
        "code": [torch.randint(0, 40, (10,), dtype=torch.long) for _ in range(3)],
        "prose": [torch.randint(0, 40, (10,), dtype=torch.long) for _ in range(3)],
        "wiki": [torch.randint(0, 40, (10,), dtype=torch.long) for _ in range(3)],
    }
    probe_batches = {
        "p_code": [torch.randint(0, 40, (8,), dtype=torch.long) for _ in range(2)],
        "p_mix": [torch.randint(0, 40, (8,), dtype=torch.long) for _ in range(2)],
    }
    # Add visual patch tokens via both image_token_id and multimodal_batches visual_mask.
    mm_row = {
        "input_ids": torch.tensor([1, 2, image_tok_id, image_tok_id, 5, 6, 7, 8], dtype=torch.long),
        "visual_mask": torch.tensor([False, False, False, False, True, True, False, False]),
    }
    mm_batches = {"prose": [mm_row]}

    opt_w, diag = run_activation_vjp_probe(
        model,
        pool_batches,
        probe_batches,
        arch="moe_hybrid",
        multimodal_batches=mm_batches,
        image_token_id=image_tok_id,
        alpha_vis=0.10,
        max_rows_per_bucket=4,
        max_seq_len=32,
        subspace_rank=8,
        device="cpu",
    )

    # Optimal weights live on the simplex over all pools.
    assert set(opt_w.keys()) == {"code", "prose", "wiki"}
    assert all(v >= 0.0 for v in opt_w.values())
    assert math.isclose(sum(opt_w.values()), 1.0, rel_tol=1e-4, abs_tol=1e-4)
    assert opt_w["wiki"] <= 0.10 + 1e-6

    # Activation-only VJP invariant: zero parameter gradients populated and original flags restored.
    assert diag["params_with_grad"] == 0
    for p in model.parameters():
        assert p.grad is None
        assert p.requires_grad is True

    # GDN recurrent input projections must never be hooked.
    hooked = diag["hooked_modules"]
    assert hooked
    assert all("in_proj_qkv" not in nm and "in_proj_z" not in nm for nm in hooked)
    assert any("out_proj" in nm or "o_proj" in nm for nm in hooked)
    assert any("shared_expert.down_proj" in nm for nm in hooked)

    # Zero-FLOP MoE router forward hooks attach across ALL 12 MoE layers (top_k=2 default).
    assert diag["num_moe_layers_hooked"] == 12
    assert len(diag["router_counts"]["pool:code"]) == 12
    for arr in diag["router_counts"]["pool:code"].values():
        assert arr.shape == (4,)
        assert float(arr.sum()) == pytest.approx(60.0)

    # Check exact alpha_vis=0.10 downweighting on prose (30 text + 4 text + 4 visual = 34.4).
    assert diag["visual_token_count"] == 4
    expected_prose_w = 30.0 + 4.0 + 4.0 * 0.10
    first_key = hooked[0]
    assert diag["h_in_counts"]["pool:prose"][first_key] == 38
    assert diag["h_out_counts"]["pool:prose"][first_key] == 38
    assert diag["h_in_weight_sums"]["pool:prose"][first_key] == pytest.approx(expected_prose_w, abs=1e-5)
    assert diag["h_out_weight_sums"]["pool:prose"][first_key] == pytest.approx(expected_prose_w, abs=1e-5)
    # Router counts also reflect alpha_vis=0.10 weighting across top_k=2 slots.
    for arr in diag["router_counts"]["pool:prose"].values():
        assert float(arr.sum()) == pytest.approx(2.0 * expected_prose_w, abs=1e-5)

    # Exact tail scalars recorded for subspace_rank=8 < d_model=16.
    assert diag["subspace_rank"] == 8
    assert first_key in diag["subspace_tail_scalars"]
    assert diag["solver_diag"]["converged"] is True
    assert diag["solver_diag"]["two_sided"] is True


def test_run_activation_vjp_probe_input_ids_only_mock() -> None:
    torch.manual_seed(9)
    model = _InputIdsOnlyTinyLM(vocab=32, d_model=12)
    pools = {
        "a": [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(2)],
        "b": [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(2)],
    }
    probes = {"p": [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(2)]}

    opt_w, diag = run_activation_vjp_probe(
        model,
        pools,
        probes,
        arch="dense",
        subspace_rank=6,
        device="cpu",
    )
    assert math.isclose(sum(opt_w.values()), 1.0, abs_tol=1e-4)
    assert diag["params_with_grad"] == 0
    assert all(p.grad is None for p in model.parameters())
