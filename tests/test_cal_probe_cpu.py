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


class _TinyCompositeVLM(nn.Module):
    """Composite VLM mock matching MuseGlimmerConfig / HF VLM forward semantics."""

    def __init__(
        self,
        vocab: int = 64,
        d_model: int = 12,
        num_text_layers: int = 52,
        image_token_id: int = 60,
    ) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            image_token_id=image_token_id,
            vision_config=types.SimpleNamespace(num_hidden_layers=24),
            text_config=types.SimpleNamespace(
                num_hidden_layers=num_text_layers,
                layer_types=["full_attention"] * num_text_layers,
            ),
        )
        # Vision tower + projector + MTP blocks that MUST NEVER be hooked as text layers.
        self.vision_tower = nn.Module()
        self.vision_tower.encoder = nn.Module()
        self.vision_tower.encoder.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "self_attn": nn.ModuleDict(
                            {"out_proj": nn.Linear(d_model, d_model, bias=False)}
                        ),
                        "mlp": nn.ModuleDict({"fc1": nn.Linear(d_model, d_model, bias=False)}),
                    }
                )
                for _ in range(2)
            ]
        )
        self.multi_modal_projector = nn.ModuleDict(
            {"fc1": nn.Linear(d_model, d_model, bias=False)}
        )
        self.mtp = nn.Module()
        self.mtp.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {"self_attn": nn.ModuleDict({"o_proj": nn.Linear(d_model, d_model, bias=False)})}
                )
            ]
        )

        # Text decoder backbone with 52 layers.
        self.language_model = nn.Module()
        self.language_model.model = nn.Module()
        self.language_model.model.embed_tokens = nn.Embedding(vocab, d_model)
        self.language_model.model.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "self_attn": nn.ModuleDict(
                            {"o_proj": nn.Linear(d_model, d_model, bias=False)}
                        ),
                        "mlp": nn.ModuleDict(
                            {"down_proj": nn.Linear(d_model, d_model, bias=False)}
                        ),
                    }
                )
                for _ in range(num_text_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.seen_pixel_values_calls = 0

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> types.SimpleNamespace:
        _ = (attention_mask, use_cache)
        if pixel_values is not None and input_ids is None:
            raise ValueError("MuseGlimmer requires input_ids when pixel_values are provided")
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided")
            h = self.language_model.model.embed_tokens(input_ids)
        else:
            h = inputs_embeds

        if pixel_values is not None:
            self.seen_pixel_values_calls += 1
            v = pixel_values
            for v_lyr in self.vision_tower.encoder.layers:
                v = v + v_lyr["self_attn"]["out_proj"](v) + v_lyr["mlp"]["fc1"](v)
            v = self.multi_modal_projector["fc1"](v)
            mask = input_ids == int(self.config.image_token_id)
            n_img = int(mask.sum().item())
            if n_img > 0:
                # Exercise real in-place masked scatter onto embedding outputs.
                h[mask] = v.reshape(-1, h.shape[-1])[:n_img].to(h.dtype)

        for lyr in self.language_model.model.layers:
            h = h + 0.1 * lyr["self_attn"]["o_proj"](h)
            h = h + 0.1 * torch.tanh(lyr["mlp"]["down_proj"](h))
        return types.SimpleNamespace(logits=self.lm_head(h))


def test_load_model_from_dir_falls_back_to_image_text_to_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from pack_llama.cal_probe import _load_model_from_dir

    calls: list[tuple[str, dict[str, object]]] = []
    expected_model = _InputIdsOnlyTinyLM(vocab=16, d_model=8)
    expected_model.train()

    class _FakeCausalLM:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: object) -> nn.Module:
            calls.append(("AutoModelForCausalLM", {"path": model_path, **kwargs}))
            raise ValueError(
                "Unrecognized configuration class MuseGlimmerConfig for AutoModelForCausalLM"
            )

    class _FakeImageTextToText:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: object) -> nn.Module:
            calls.append(("AutoModelForImageTextToText", {"path": model_path, **kwargs}))
            return expected_model

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoModelForCausalLM = _FakeCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeImageTextToText  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    loaded = _load_model_from_dir("/tmp/fake_muse_glimmer", torch.device("cpu"))
    assert loaded is expected_model
    assert not loaded.training
    assert [c[0] for c in calls] == ["AutoModelForCausalLM", "AutoModelForImageTextToText"]
    assert calls[1][1]["dtype"] == torch.float32
    assert calls[1][1]["low_cpu_mem_usage"] is True
    assert calls[1][1]["trust_remote_code"] is True


def test_composite_vlm_text_config_layers_vision_exclusion_and_pixel_values_vjp() -> None:
    from pack_llama.cal_probe import _infer_layer_types, _infer_num_layers

    torch.manual_seed(23)
    img_tok = 60
    vlm = _TinyCompositeVLM(vocab=64, d_model=12, num_text_layers=52, image_token_id=img_tok)
    for p in vlm.parameters():
        p.requires_grad_(True)
        p.grad = None

    assert _infer_num_layers(vlm) == 52
    assert _infer_layer_types(vlm, 52) == ["full_attention"] * 52

    # Also verify named_modules fallback when text_config lacks num_hidden_layers:
    # vision_tower/mtp layers must still be ignored.
    saved_cfg = vlm.config
    try:
        vlm.config = types.SimpleNamespace(image_token_id=img_tok)
        assert _infer_num_layers(vlm) == 52
    finally:
        vlm.config = saved_cfg

    pools = {
        "code": [torch.randint(0, 50, (8,), dtype=torch.long) for _ in range(2)],
        "prose": [torch.randint(0, 50, (8,), dtype=torch.long) for _ in range(2)],
    }
    probes = {
        "p_eval": [torch.randint(0, 50, (8,), dtype=torch.long) for _ in range(2)],
    }
    # Multimodal row carrying pixel_values + image_token_id tokens (caller leaves image_token_id=None).
    mm_batches = {
        "prose": [
            {
                "input_ids": torch.tensor([1, 2, img_tok, img_tok, 5, 6, 7, 8], dtype=torch.long),
                "pixel_values": torch.randn(1, 2, 12),
            }
        ]
    }

    opt_w, diag = run_activation_vjp_probe(
        vlm,
        pools,
        probes,
        arch="dense",
        multimodal_batches=mm_batches,
        image_token_id=None,
        alpha_vis=0.10,
        max_rows_per_bucket=3,
        max_seq_len=32,
        subspace_rank=6,
        device="cpu",
    )

    assert math.isclose(sum(opt_w.values()), 1.0, abs_tol=1e-4)
    assert diag["selected_probe_layers"] == [0, 1, 13, 26, 39, 50, 51]
    assert diag["probe_layers"] == [0, 1, 13, 26, 39, 50, 51]

    hooked = diag["hooked_modules"]
    assert hooked
    assert all(
        not any(bad in nm for bad in ("vision_tower", "multi_modal_projector", "mtp"))
        for nm in hooked
    )
    assert any("language_model.model.layers.0.self_attn.o_proj" in nm for nm in hooked)
    assert any("language_model.model.layers.51.mlp.down_proj" in nm for nm in hooked)

    # Confirm multimodal pixel_values row ran through input_ids + temporary embedding grad hook,
    # auto-resolved image_token_id=60 from config, left zero hooks behind, and kept params_with_grad == 0.
    assert vlm.seen_pixel_values_calls == 1
    assert diag["visual_token_count"] == 2
    assert len(vlm.get_input_embeddings()._forward_hooks) == 0
    assert diag["params_with_grad"] == 0
    for p in vlm.parameters():
        assert p.grad is None
        assert p.requires_grad is True
