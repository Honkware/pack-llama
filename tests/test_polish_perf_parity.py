"""Parity and safety tests for Stage-5 polish performance optimizations (Subsystem B)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from pack_llama.polish import autograd as ag_mod
from pack_llama.polish import loss_stream as str_mod
from pack_llama.polish import surgery_hf as s5_surg_mod
from pack_llama.polish import teacher_cache as s5_cache_mod
from pack_llama.polish.blocks import moe as moeg_mod


class _DummyDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 16, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.drop = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.proj(x))


class _DummyModel(nn.Module):
    def __init__(
        self,
        *,
        num_layers: int = 4,
        hidden: int = 16,
        dropout_p: float = 0.0,
        config: Any = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_DummyDecoderLayer(hidden=hidden, dropout_p=dropout_p) for _ in range(num_layers)]
        )
        self.gc_kwargs: dict[str, Any] | None = None
        self.input_require_grads_called = False

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
    ) -> None:
        self.gc_kwargs = gradient_checkpointing_kwargs
        for layer in self.model.layers:
            layer.gradient_checkpointing = True

    def enable_input_require_grads(self) -> None:
        self.input_require_grads_called = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.model.layers:
            h = layer(h)
        return h


def test_b1_zero_dropout_guard_passes_at_zero_and_sets_stride(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PACK_LLAMA_DISABLE_GC_TRAIN", raising=False)
    monkeypatch.delenv("PACK_LLAMA_STAGE5_CKPT_STRIDE", raising=False)
    cfg = SimpleNamespace(
        attention_dropout=0.0,
        hidden_dropout=0.0,
        residual_dropout=0.0,
        dropout=0.0,
        drop_path_rate=0.0,
    )
    mdl = _DummyModel(num_layers=6, dropout_p=0.0, config=cfg)
    mdl.eval()

    info = s5_surg_mod._enable_train_for_grad_ckpt_with_zero_dropout_guard(mdl)
    assert info["training_enabled"] is True
    assert info["gc_enabled"] is True
    assert info["failed_closed"] is False
    assert info["ckpt_stride"] == 2
    assert info["pinned_dropouts"] == []
    assert mdl.training is True
    assert mdl.gc_kwargs == {"use_reentrant": False}
    assert mdl.input_require_grads_called is True
    assert [bool(layer.gradient_checkpointing) for layer in mdl.model.layers] == [
        True,
        False,
        True,
        False,
        True,
        False,
    ]

    monkeypatch.setenv("PACK_LLAMA_STAGE5_CKPT_STRIDE", "3")
    info3 = s5_surg_mod._enable_train_for_grad_ckpt_with_zero_dropout_guard(mdl)
    assert info3["ckpt_stride"] == 3
    assert [bool(layer.gradient_checkpointing) for layer in mdl.model.layers] == [
        True,
        False,
        False,
        True,
        False,
        False,
    ]


def test_b1_zero_dropout_guard_pins_submodule_and_fails_closed_on_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PACK_LLAMA_DISABLE_GC_TRAIN", raising=False)
    cfg_zero = SimpleNamespace(attention_dropout=0.0, hidden_dropout=0.0)
    mdl = _DummyModel(num_layers=2, dropout_p=0.1, config=cfg_zero)
    info = s5_surg_mod._enable_train_for_grad_ckpt_with_zero_dropout_guard(mdl)
    assert info["training_enabled"] is True
    assert info["failed_closed"] is False
    assert len(info["pinned_dropouts"]) == 2
    for layer in mdl.model.layers:
        assert layer.drop.training is False
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        y1 = mdl(x)
        y2 = mdl(x)
    assert torch.equal(y1, y2)

    cfg_nested = SimpleNamespace(text_config=SimpleNamespace(attention_dropout=0.1))
    mdl_bad = _DummyModel(num_layers=2, dropout_p=0.0, config=cfg_nested)
    info_bad = s5_surg_mod._enable_train_for_grad_ckpt_with_zero_dropout_guard(mdl_bad)
    assert info_bad["training_enabled"] is False
    assert info_bad["gc_enabled"] is False
    assert info_bad["failed_closed"] is True
    assert mdl_bad.training is False
    assert info_bad["nonzero_config_dropouts"] == [("text_config.attention_dropout", 0.1)]


def test_b1_zero_dropout_guard_env_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PACK_LLAMA_DISABLE_GC_TRAIN", "1")
    mdl = _DummyModel(num_layers=2, dropout_p=0.0, config=SimpleNamespace(attention_dropout=0.0))
    info = s5_surg_mod._enable_train_for_grad_ckpt_with_zero_dropout_guard(mdl)
    assert info["training_enabled"] is False
    assert info["gc_enabled"] is False
    assert info["reason"] == "disabled_by_env"
    assert mdl.training is False


def test_b2_length_bucketed_planner_and_mbs4_vs_mbs1_grad_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seq_lens = [512, 1536, 512, 512, 3072, 1536, 512, 512]
    groups = s5_cache_mod._plan_length_bucketed_microbatches(
        list(range(len(seq_lens))), seq_lens, base_mbs=2
    )
    assert groups == [[0, 2, 3, 6], [1, 5], [4], [7]]

    monkeypatch.setenv("PACK_LLAMA_STAGE5_MBS", "1")
    assert s5_cache_mod._resolve_stage5_mbs(4) == 1
    assert s5_cache_mod._plan_length_bucketed_microbatches(
        [0, 1, 2], [512, 512, 512], base_mbs=1
    ) == [
        [0],
        [1],
        [2],
    ]
    monkeypatch.delenv("PACK_LLAMA_STAGE5_MBS", raising=False)

    # Exact row-weighted + token-weighted + fused OnQ gradient sum parity: mbs=4 vs mbs=1.
    torch.manual_seed(123)
    d_model = 16
    vocab = 48
    row_len = 12
    n_rows = 4
    alpha = 0.1
    out_mult = 0.1961
    softcap = 20.0
    huber_delta = 0.25
    conf_gamma = 0.5
    onq_frac = 0.3

    lin = nn.Linear(d_model, d_model, bias=False)
    x_rows = [torch.randn(1, row_len, d_model) for _ in range(n_rows)]
    ht_rows = [torch.randn(1, row_len, d_model) for _ in range(n_rows)]
    tw_rows = [torch.rand(row_len) + 0.2 for _ in range(n_rows)]
    rw_rows = [0.5, 1.8, 0.7, 1.4]
    w_head = torch.randn(vocab, d_model)

    # Reference: mbs=1 accumulated over all 4 rows.
    lin.zero_grad()
    loss_ref = 0.0
    for i in range(n_rows):
        h_s = lin(x_rows[i])
        li = str_mod.weighted_chunked_skewed_fkl(
            h_s,
            ht_rows[i],
            w_head,
            tw_rows[i],
            alpha=alpha,
            chunk_size=16,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            onq_frac=onq_frac,
        ) * (rw_rows[i] / float(n_rows))
        li.backward()
        loss_ref += float(li.item())
    assert lin.weight.grad is not None
    grad_ref = lin.weight.grad.detach().clone()

    # Bucketed mbs=4 over the exact same 4 rows.
    lin.zero_grad()
    eff_tw = [tw * (rw / float(tw.sum().item())) for tw, rw in zip(tw_rows, rw_rows, strict=True)]
    cat_tw = torch.cat(eff_tw, dim=0)
    sum_rw = sum(rw_rows)
    onq_w = str_mod.build_onq_weights(
        n_rows * row_len, onq_frac, torch.device("cpu"), per_row_len=row_len, row_weights=rw_rows
    )
    h_s_cat = lin(torch.cat(x_rows, dim=0))
    l_bat = str_mod.weighted_chunked_skewed_fkl(
        h_s_cat,
        torch.cat(ht_rows, dim=0),
        w_head,
        cat_tw,
        alpha=alpha,
        chunk_size=16,
        output_multiplier=out_mult,
        final_logit_softcapping=softcap,
        huber_delta=huber_delta,
        conf_gamma=conf_gamma,
        onq_frac=onq_frac,
        onq_weights=onq_w,
    ) * (sum_rw / float(n_rows))
    l_bat.backward()
    assert lin.weight.grad is not None
    grad_bat = lin.weight.grad.detach().clone()

    assert abs(float(l_bat.item()) - loss_ref) < 1e-6
    assert torch.allclose(grad_bat, grad_ref, rtol=1e-5, atol=1e-6)

    # Pass-1 batched collector matches sequential mbs=1 in original order.
    class _ToyEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, d_model)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.emb(ids)

    enc = _ToyEnc()
    seq_batches = [
        torch.randint(0, 32, (1, 10)),
        torch.randint(0, 32, (1, 6)),
        torch.randint(0, 32, (1, 10)),
        torch.randint(0, 32, (1, 6)),
    ]
    ref_h = [enc(b).to(torch.float16) for b in seq_batches]
    bat_h = s5_cache_mod._collect_pre_head_batched(
        enc, seq_batches, get_pre_head_fn=lambda m, b: m(b)
    )
    for h_r, h_b in zip(ref_h, bat_h, strict=True):
        assert torch.equal(h_r, h_b)


def test_b3_unified_weighted_fkl_and_fused_onq_parity() -> None:
    torch.manual_seed(7)
    d_model = 24
    vocab = 97
    n_tok = 23
    alpha = 0.1
    out_mult = 0.1961
    softcap = 20.0
    huber_delta = 0.15
    conf_gamma = 0.5
    onq_frac = 0.3

    for transposed in (False, True):
        h_s_ref = torch.randn(1, n_tok, d_model, requires_grad=True)
        h_s_got = h_s_ref.detach().clone().requires_grad_(True)
        h_t = torch.randn(1, n_tok, d_model)
        w_base = torch.randn(vocab, d_model)
        w_head = w_base.T.contiguous() if transposed else w_base
        tok_w = torch.rand(n_tok) + 0.1

        # Naive dense FP32 reference: (1 - onq_frac) * off_loss + onq_frac * onq_loss.
        def _logits_fp32(h: torch.Tensor, _w: torch.Tensor = w_base) -> torch.Tensor:
            z = (h.reshape(-1, d_model) @ _w.T) * out_mult
            return softcap * torch.tanh(z / softcap)

        ls = _logits_fp32(h_s_ref)
        lt = _logits_fp32(h_t.detach())
        log_q = torch.log_softmax(ls, dim=-1)
        log_p = torch.log_softmax(lt, dim=-1)
        q = log_q.exp()
        p = log_p.exp()
        mix = (alpha * p + (1.0 - alpha) * q).clamp(min=1e-12)
        d_tok = (p * (log_p - mix.log())).sum(dim=-1).clamp(min=0.0)
        c_tok = 1.0 + conf_gamma * p.max(dim=-1).values
        off_tok = tok_w * c_tok * huber_delta * torch.log1p(d_tok / huber_delta)
        off_loss = off_tok.sum() / tok_w.sum()

        n_sel = max(1, min(n_tok, int(round(n_tok * onq_frac))))
        step = max(1, n_tok // n_sel)
        sel_idx = torch.arange(n_tok - 1, -1, -step)[:n_sel].flip(0)
        onq_loss = d_tok.index_select(0, sel_idx).mean()
        loss_ref = (1.0 - onq_frac) * off_loss + onq_frac * onq_loss
        loss_ref.backward()
        assert h_s_ref.grad is not None

        loss_got = str_mod.weighted_chunked_skewed_fkl(
            h_s_got,
            h_t,
            w_head,
            tok_w,
            alpha=alpha,
            chunk_size=19,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
            huber_delta=huber_delta,
            conf_gamma=conf_gamma,
            onq_frac=onq_frac,
        )
        loss_got.backward()
        assert h_s_got.grad is not None

        assert torch.allclose(loss_got, loss_ref, rtol=1e-5, atol=1e-6)
        assert torch.allclose(h_s_got.grad, h_s_ref.grad, rtol=1e-5, atol=1e-6)

        # _chunked_kl_per_token parity at alpha=0.0.
        kl_got = s5_surg_mod._chunked_kl_per_token(
            h_s_ref.detach(),
            h_t,
            w_head,
            chunk_size=19,
            output_multiplier=out_mult,
            final_logit_softcapping=softcap,
        )
        kl_ref = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
        assert torch.allclose(kl_got, kl_ref.detach(), rtol=1e-5, atol=1e-6)

    # Edge case: all-zero tok_w still computes exact OnQ loss & gradient.
    h_s_z = torch.randn(1, n_tok, d_model, requires_grad=True)
    h_t_z = torch.randn(1, n_tok, d_model)
    w_z = torch.randn(vocab, d_model)
    loss_z = str_mod.weighted_chunked_skewed_fkl(
        h_s_z,
        h_t_z,
        w_z,
        torch.zeros(n_tok),
        alpha=alpha,
        chunk_size=17,
        onq_frac=0.3,
    )
    loss_z.backward()
    onq_only = str_mod.onq_loss_from_hidden(
        h_s_z.detach(), h_t_z, w_z, onq_frac=0.3, skew_alpha=alpha, chunk_size=17
    )
    assert torch.allclose(loss_z.detach(), 0.3 * onq_only, rtol=1e-5, atol=1e-6)
    assert h_s_z.grad is not None and float(h_s_z.grad.abs().sum().item()) > 0.0


def test_b4_dynamic_l2_slice_cols_and_pow2_scale_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PACK_LLAMA_SLICE_COLS", raising=False)
    for l2_bytes, exp_6656, exp_19968 in (
        (40 * 1024 * 1024, 2048, 768),  # A100 40 MiB
        (40_000_000, 2048, 768),  # A100 40 MB
        (50 * 1024 * 1024, 2048, 896),  # H100 50 MiB
        (50_000_000, 2048, 896),  # H100 50 MB
        (126 * 1024 * 1024, 2048, 2048),  # B200 126 MiB
        (126_000_000, 2048, 2048),  # B200 126 MB
    ):
        assert ag_mod.compute_l2_slice_cols(6656, l2_cache_bytes=l2_bytes) == exp_6656
        assert ag_mod.compute_l2_slice_cols(19968, l2_cache_bytes=l2_bytes) == exp_19968

    monkeypatch.setenv("PACK_LLAMA_SLICE_COLS", "512")
    assert ag_mod.compute_l2_slice_cols(19968, l2_cache_bytes=126 * 1024 * 1024) == 512
    monkeypatch.delenv("PACK_LLAMA_SLICE_COLS", raising=False)

    # Normal range stays unscaled.
    t_norm = torch.tensor([-123.5, 0.0, 1024.0], dtype=torch.float32)
    f16_n, scale_n = ag_mod.prepare_fp16_with_pow2_scale(t_norm)
    assert scale_n == 1.0
    assert f16_n.dtype == torch.float16
    assert torch.isfinite(f16_n).all()

    # Extreme absmax=6e4 hits exact power-of-2 scale guard (scale=2.0).
    t_big = torch.tensor([-6.0e4, 1.5e4, 6.0e4], dtype=torch.float32)
    f16_b, scale_b = ag_mod.prepare_fp16_with_pow2_scale(t_big)
    assert scale_b == 2.0
    assert f16_b.dtype == torch.float16
    assert torch.isfinite(f16_b).all()
    assert float(f16_b.abs().max().item()) <= 32768.0
    assert torch.allclose(f16_b.float() * scale_b, t_big, rtol=1e-3, atol=1.0)


def test_b6_moe_grouped_w_sub_reuse_and_backward_no_bf16_bank_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(11)
    num_experts = 4
    k_dim = 128
    n_dim = 128
    seen_ptrs: list[int] = []
    w_ref_3d = torch.randn(num_experts, k_dim, n_dim, dtype=torch.float16) * 0.1

    class _FakeExt:
        @staticmethod
        def reconstruct_had_batch(
            out_buf: torch.Tensor,
            packed_ptrs: torch.Tensor,
            suh_ptrs: torch.Tensor,
            svh_ptrs: torch.Tensor,
            k_bits: float,
            mcg: bool,
            mul1: bool,
        ) -> None:
            _ = packed_ptrs, suh_ptrs, svh_ptrs, k_bits, mcg, mul1
            seen_ptrs.append(int(out_buf.untyped_storage().data_ptr()))
            out_buf.copy_(w_ref_3d[: out_buf.shape[0]])

    # Build multi-bitrate metadata (two groups of 2 experts each).
    g0 = moeg_mod._BitrateGroup(
        k_bits=3.0,
        mcg=False,
        mul1=True,
        expert_ids=torch.tensor([0, 2], dtype=torch.long),
        packed_ptrs=torch.zeros(2, dtype=torch.int64),
        suh_ptrs=torch.zeros(2, dtype=torch.int64),
        ones_n_ptrs=torch.zeros(2, dtype=torch.int64),
        is_identity=False,
    )
    g1 = moeg_mod._BitrateGroup(
        k_bits=4.0,
        mcg=False,
        mul1=True,
        expert_ids=torch.tensor([1, 3], dtype=torch.long),
        packed_ptrs=torch.zeros(2, dtype=torch.int64),
        suh_ptrs=torch.zeros(2, dtype=torch.int64),
        ones_n_ptrs=torch.zeros(2, dtype=torch.int64),
        is_identity=False,
    )
    meta = moeg_mod._GroupedProjectionMeta(
        num_experts=num_experts,
        k_dim=k_dim,
        n_dim=n_dim,
        use_ext=True,
        is_rotated=False,
        groups=[g0, g1],
        trellis_refs=[],
        ones_n_buf=None,
        w_unit_3d=None,
    )
    moeg_mod._GROUPED_W_SUB_BUF_CACHE.clear()
    svh = torch.ones((num_experts, n_dim), dtype=torch.float16)
    _ = moeg_mod._reconstruct_grouped_weights(meta, svh, use_unit_svh=False, ext_mod=_FakeExt)
    assert len(seen_ptrs) == 2
    assert seen_ptrs[0] == seen_ptrs[1]

    # EXL3GroupedLinearAutograd.backward stays in FP16 (no [E, K, N] FP16->BF16 bank copy)
    # and matches pure-PyTorch reference gradients.
    w_unit = torch.randn(num_experts, k_dim, n_dim, dtype=torch.float16) * 0.1
    suh_f16 = (torch.rand(num_experts, k_dim) + 0.5).to(torch.float16)
    svh_f32 = (torch.rand(num_experts, n_dim) + 0.5).to(torch.float32)
    x_sorted = torch.randn(6, k_dim, dtype=torch.float32, requires_grad=True)
    sorted_e = torch.tensor([0, 0, 1, 2, 2, 3], dtype=torch.long)
    offs = torch.tensor([2, 3, 5, 6], dtype=torch.int32)
    dy = torch.randn(6, n_dim, dtype=torch.float32)

    # Pure-PyTorch reference.
    svh_ref = svh_f32.clone().detach().requires_grad_(True)
    x_ref = x_sorted.detach().clone().requires_grad_(True)
    w_suh = w_unit.float() * suh_f16.float().unsqueeze(-1)
    y_ref_parts = []
    start = 0
    for e_i, end in enumerate(offs.tolist()):
        u_e = x_ref[start:end] @ w_suh[e_i]
        y_ref_parts.append(u_e * svh_ref[e_i])
        start = end
    y_ref = torch.cat(y_ref_parts, dim=0)
    (y_ref * dy).sum().backward()

    dispatched_dtypes: list[torch.dtype] = []
    orig_dispatch = moeg_mod.grouped_mm_dispatch

    def _spy_dispatch(a_2d: torch.Tensor, b_3d: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        dispatched_dtypes.append(b_3d.dtype)
        return orig_dispatch(a_2d, b_3d, o)

    def _fake_recon(
        m: moeg_mod._GroupedProjectionMeta,
        svh_in: torch.Tensor,
        *,
        use_unit_svh: bool,
        ext_mod: Any = None,
    ) -> torch.Tensor:
        _ = m, ext_mod
        if use_unit_svh:
            return w_suh.to(torch.float16)
        return (w_suh * svh_in.float().unsqueeze(1)).to(torch.float16)

    monkeypatch.setattr(moeg_mod, "_reconstruct_grouped_weights", _fake_recon)
    monkeypatch.setattr(moeg_mod, "grouped_mm_dispatch", _spy_dispatch)

    svh_ext = svh_f32.clone().detach().requires_grad_(True)
    x_ext = x_sorted.detach().clone().requires_grad_(True)
    y_ext = moeg_mod.EXL3GroupedLinearAutograd.apply(x_ext, sorted_e, offs, suh_f16, svh_ext, meta)
    (y_ext * dy).sum().backward()

    assert dispatched_dtypes
    assert all(dt == torch.float16 for dt in dispatched_dtypes)
    assert x_ext.grad is not None and x_ref.grad is not None
    assert svh_ext.grad is not None and svh_ref.grad is not None
    assert torch.allclose(x_ext.grad, x_ref.grad, rtol=5e-3, atol=5e-3)
    assert torch.allclose(svh_ext.grad, svh_ref.grad, rtol=5e-3, atol=5e-3)


def test_reg_high3_try_finally_restores_teacher_train_and_gc_flags() -> None:
    """HIGH #3: run_exl3_torch_polish restores teacher.training and layer GC flags via finally."""
    import ast
    from pathlib import Path

    src = Path("src/pack_llama/polish/trunk_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_exl3_torch_polish"
    )
    has_restore_finally = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Try) and node.finalbody:
            dump = ast.dump(ast.Module(body=node.finalbody, type_ignores=[]))
            if "orig_teacher_training" in dump and "orig_layer_gc_flags" in dump:
                has_restore_finally = True
                break
    assert has_restore_finally, "Missing try/finally restoring orig_teacher_training/gc flags"
