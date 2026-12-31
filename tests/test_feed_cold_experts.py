"""Offline CPU tests for FEED cold-expert boundary vectors, token_weights scaling, and 8K fallback."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.ldlq.hessian import (
    accumulate_moe_hessians_with_cold_supplement,
    generate_feed_boundary_vectors,
    shrink_lw_qis,
)
from pack_llama.yaqa import collect_yaqa_1pass
from pack_llama.yaqa.dma import (
    _apply_row_token_weight_scale,
    _fallback_slice_8k_rows,
    _load_cal_token_weights_and_multimodal,
)
from pack_llama.yaqa.moe_hout import _finalize_moe_accum_state, _init_moe_accum_state


def test_generate_feed_boundary_vectors_router_verified_topk() -> None:
    torch.manual_seed(21)
    num_experts, d_model, top_k = 16, 32, 4
    router_w = torch.randn((num_experts, d_model), dtype=torch.float32)
    # Non-uniform skewed RMSNorm gamma to verify inverse-gamma compensation path.
    rms_gamma = torch.linspace(0.25, 3.0, d_model, dtype=torch.float32)

    for gamma in (None, rms_gamma):
        for exp_idx in (0, 5, 15):
            vecs = generate_feed_boundary_vectors(
                router_w, gamma, exp_idx, top_k=top_k, n_needed=64
            )
            assert vecs.shape == (64, d_model)
            assert torch.isfinite(vecs).all()
            logits = vecs @ router_w.T
            tk = torch.topk(logits, k=top_k, dim=-1).indices
            assert bool((tk == exp_idx).any(dim=-1).all()), (
                f"Found unverified boundary vector for expert {exp_idx}"
            )
            # Returned vectors must span multiple directions (not copies of one vector).
            rank = int(torch.linalg.matrix_rank(vecs.double()).item())
            assert rank >= min(16, d_model // 2)

    # Zero requested returns empty shape cleanly.
    empty = generate_feed_boundary_vectors(router_w, rms_gamma, 0, top_k=top_k, n_needed=0)
    assert empty.shape == (0, d_model)

    with pytest.raises(ValueError):
        generate_feed_boundary_vectors(router_w, rms_gamma, 99, top_k=top_k, n_needed=8)
    with pytest.raises(ValueError):
        generate_feed_boundary_vectors(
            router_w, torch.ones(d_model + 1), 0, top_k=top_k, n_needed=8
        )


def test_accumulate_moe_hessians_feed_restores_cold_expert_rank() -> None:
    torch.manual_seed(33)
    d_in = 24
    num_experts = 6
    router_w = torch.randn((num_experts, d_in), dtype=torch.float32)
    rms_gamma = torch.linspace(0.5, 2.0, d_in, dtype=torch.float32)

    # Expert 0 is hot (300 tokens >= cold_tau=256); expert 1..5 are cold (<= 3 tokens).
    x_base = torch.randn((310, d_in), dtype=torch.float32)

    def router_fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = x.shape[0]
        ids = torch.zeros((n, 1), dtype=torch.long)
        ids[300:303, 0] = 1
        ids[303:305, 0] = 2
        ids[305:306, 0] = 3
        # Experts 4 and 5 receive 0 base tokens.
        w = torch.ones((n, 1), dtype=torch.float32)
        return ids, w

    res_no_feed = accumulate_moe_hessians_with_cold_supplement(
        router_fn,
        x_base,
        None,
        num_experts=num_experts,
        tau_min=64,
        feed_cold_experts=False,
        cold_tau=256,
        router_weight=router_w,
        rms_gamma=rms_gamma,
        feed_top_k=3,
    )
    res_feed = accumulate_moe_hessians_with_cold_supplement(
        router_fn,
        x_base,
        None,
        num_experts=num_experts,
        tau_min=64,
        feed_cold_experts=True,
        cold_tau=256,
        router_weight=router_w,
        rms_gamma=rms_gamma,
        feed_top_k=3,
    )

    # Hot expert 0 is strictly untouched by FEED.
    assert res_feed["feed_counts"][0] == 0
    assert torch.allclose(res_feed["hessians"][0], res_no_feed["hessians"][0], atol=1e-7)

    # Cold experts (1..5) are filled up to cold_tau=256 with substantial rank restoration.
    for e in range(1, num_experts):
        assert res_no_feed["total_counts"][e] < 256
        assert res_feed["feed_counts"][e] == 256 - res_feed["base_counts"][e]
        assert res_feed["total_counts"][e] == 256

        rank_before = int(
            torch.linalg.matrix_rank(res_no_feed["hessians"][e].double(), rtol=1e-5).item()
        )
        rank_after = int(
            torch.linalg.matrix_rank(res_feed["hessians"][e].double(), rtol=1e-5).item()
        )
        assert rank_after > rank_before
        assert rank_after >= d_in - 2

        h_qis = shrink_lw_qis(res_feed["hessians"][e], n_eff=res_feed["n_eff"][e])
        _, info = torch.linalg.cholesky_ex(h_qis.float())
        assert int(info.item()) == 0


def test_yaqa_token_weights_multimodal_sidecar_and_scaling(tmp_path: Path) -> None:
    cal_path = tmp_path / "cal.safetensors"
    ids = torch.tensor([[1, 2, 99, 99, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.long)
    tw = torch.tensor([[1.0, 2.0, 1.0, 1.0, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    save_file({"input_ids": ids, "token_weights": tw}, str(cal_path))

    # Write optional multimodal sidecar <cal_path>.multimodal.json with span on row 1.
    sidecar = Path(f"{cal_path}.multimodal.json")
    sidecar.write_text(
        json.dumps(
            {
                "image_token_id": 99,
                "alpha_vis": 0.10,
                "visual_masks": [[], [[1, 3]]],
            }
        ),
        encoding="utf-8",
    )

    cal_rows = [ids[0], ids[1]]
    loaded_w, meta = _load_cal_token_weights_and_multimodal(cal_path, cal_rows)
    assert loaded_w is not None
    assert meta["has_token_weights"] is True
    assert meta["sidecar_path"] == str(sidecar)
    assert meta["visual_tokens"] == 4
    assert torch.allclose(loaded_w[0], torch.tensor([1.0, 2.0, 0.10, 0.10, 0.5, 1.0]))
    assert torch.allclose(loaded_w[1], torch.tensor([1.0, 0.10, 0.10, 1.0, 1.0, 1.0]))

    # Verify outer product g^T g scales linearly with token_weights (not quadratically).
    g = torch.randn((6, 8), dtype=torch.float32)
    w_vec = torch.tensor([0.10, 0.10, 1.0, 2.0, 0.0, 0.5], dtype=torch.float32)
    g_scaled = _apply_row_token_weight_scale(g, w_vec)
    got_gram = g_scaled.T @ g_scaled
    ref_gram = g.T @ (g * w_vec.unsqueeze(-1))
    assert torch.allclose(got_gram, ref_gram, atol=1e-5)


def test_yaqa_fallback_slice_8k_rows_50_50_split() -> None:
    rows = [
        torch.arange(1024, dtype=torch.long),
        torch.arange(8192, dtype=torch.long),
        torch.arange(8192, dtype=torch.long),
        torch.arange(2048, dtype=torch.long),
    ]
    rws = [torch.full((int(r.numel()),), float(i + 1)) for i, r in enumerate(rows)]
    sliced, sliced_w, n_long = _fallback_slice_8k_rows(rows, rws, split_threshold=4096, start_idx=0)
    assert n_long == 2
    assert sliced_w is not None
    # Row 0 (1024) + Row 1 split into 4x2048 + Row 2 split into 2x4096 + Row 3 (2048).
    lens = [int(r.numel()) for r in sliced]
    assert lens == [1024, 2048, 2048, 2048, 2048, 4096, 4096, 2048]
    assert [int(w.numel()) for w in sliced_w] == lens
    assert all(float(w[0].item()) == 2.0 for w in sliced_w[1:5])
    assert all(float(w[0].item()) == 3.0 for w in sliced_w[5:7])


def test_collect_yaqa_1pass_8k_oom_fallback_and_finalize_feed(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(77)

    class _OOMOnce8KLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.layer0 = torch.nn.Module()
            self.layer0.mlp = torch.nn.Module()
            self.layer0.mlp.down_proj = torch.nn.Linear(8, 8, bias=False)
            self.lm_head = torch.nn.Linear(8, 32, bias=False)
            self.seen_lens: list[int] = []

        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb

        def forward(
            self, input_ids: torch.Tensor, use_cache: bool = False
        ) -> types.SimpleNamespace:
            _ = use_cache
            seqlen = int(input_ids.shape[-1])
            self.seen_lens.append(seqlen)
            if seqlen > 4096:
                raise torch.cuda.OutOfMemoryError("simulated 8K CUDA OOM")
            h = self.emb(input_ids)
            h = h + self.layer0.mlp.down_proj(h)
            return types.SimpleNamespace(logits=self.lm_head(h))

    model = _OOMOnce8KLM()
    cal_rows = [
        torch.randint(0, 32, (8192,), dtype=torch.long),
        torch.randint(0, 32, (8192,), dtype=torch.long),
    ]
    fake_yh = types.SimpleNamespace(
        load_rows=lambda _ns: list(cal_rows),
        load_model=lambda _ns, _devs: model,
        find_targets=lambda _ns, m: (
            {
                "model.layers.0.mlp.down_proj": (
                    "model.layers.0.mlp.down_proj",
                    m.layer0.mlp.down_proj,
                )
            },
            m.layer0,
            m.layer0,
            m.lm_head,
        ),
    )
    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: fake_yh)

    out_dir = tmp_path / "h_out"
    saved = collect_yaqa_1pass(
        tmp_path,
        tmp_path / "cal.safetensors",
        out_dir,
        devices=[],
        flush_rows=2,
        grad_ckpt=False,
        resume=False,
        backend="hf",
    )
    err = capsys.readouterr().err
    assert "[yaqa_fast] 8K OOM fallback -> 50% 2K / 50% 4K" in err
    assert saved == 2
    assert 2048 in model.seen_lens and 4096 in model.seen_lens
    st = load_file(str(out_dir / "model.layers.0.mlp.down_proj.safetensors"), device="cpu")
    assert torch.isfinite(st["hout"]).all()
    assert (st["hout_diag"] > 0).all()
    lm_st = load_file(str(out_dir / "lm_head.safetensors"), device="cpu")
    assert torch.isfinite(lm_st["hout_diag"]).all() and (lm_st["hout_diag"] >= 0).all()

    # Also verify _finalize_moe_accum_state invokes FEED when router_weight is provided.
    moe_dir = tmp_path / "moe_out"
    n_exp, d_h, d_m = 4, 8, 6
    state = _init_moe_accum_state(n_exp, d_h, d_m, expert_gateup_full_hout=True)
    state["counts"][0] = 300
    state["counts"][1] = 2
    router_w = torch.randn((n_exp, d_h), dtype=torch.float32)
    gate_w = [torch.randn((d_m, d_h), dtype=torch.float32) for _ in range(n_exp)]
    up_w = [torch.randn((d_m, d_h), dtype=torch.float32) for _ in range(n_exp)]
    res = _finalize_moe_accum_state(
        moe_dir,
        0,
        "model",
        state,
        feed_cold_experts=True,
        cold_tau=256,
        router_weight=router_w,
        gate_weights=gate_w,
        up_weights=up_w,
    )
    assert res["feed_counts"][0] == 0
    assert res["feed_counts"][1] == 254
    assert res["feed_counts"][2] == 256
    assert res["feed_counts"][3] == 256
    assert res["expert_counts"] == [300, 256, 256, 256]
    g2_data = load_file(
        str(moe_dir / "model.layers.0.mlp.experts.2.gate_proj.safetensors"), device="cpu"
    )
    assert (g2_data["hout_diag"] > 0).all()
