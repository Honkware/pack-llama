"""Tier-0 proof tests for HZ-PTQ token-gradient-weighted H_in and additive domain Hessian blending."""

from __future__ import annotations

import hashlib
import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.core.sym_ops import unpack_sym_fast
from pack_llama.encode.scale_meta import Exl3HookConfig, blend_hin_trace_matched
from pack_llama.exl3_adapter.patches_encode import install_exl3_hooks, remove_exl3_hooks
from pack_llama.yaqa import (
    blend_yaqa_hessian_dirs,
    collect_yaqa_1pass,
    compute_hz_token_weights,
    pack_sym_gpu,
)


class _DummyOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyHZLM(torch.nn.Module):
    def __init__(self, vocab: int = 32, d_in: int = 8, d_out: int = 10) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d_in)
        self.proj = torch.nn.Linear(d_in, d_out, bias=False)
        self.lm_head = torch.nn.Linear(d_out, vocab, bias=False)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _DummyOut:
        h = self.embed(input_ids)
        z = torch.tanh(self.proj(h))
        return _DummyOut(self.lm_head(z))


def test_hz_ptq_token_weights_psd_and_dense_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove HZ-PTQ hin_hz is PSD and matches dense (1/T) sum_t w_tilde_t x_t x_t^T to < 1e-5."""
    import pack_llama.yaqa.collector as yf_col

    # 1. Direct unit check on compute_hz_token_weights bounds [0.1, 10.0].
    g_spike = torch.ones((16, 4), dtype=torch.float32) * 1e-3
    g_spike[0] = 1e3
    w_hz = compute_hz_token_weights(g_spike, gamma=0.5, min_w=0.1, max_w=10.0)
    assert float(w_hz.min().item()) >= 0.1 - 1e-6
    assert float(w_hz.max().item()) <= 10.0 + 1e-6

    # 2. End-to-end dense parity inside collect_yaqa_1pass (zero extra backward passes).
    torch.manual_seed(17)
    base_model = _TinyHZLM(vocab=32, d_in=8, d_out=10)
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]

    # Capture reference dense sum_t w_tilde_t * x_t x_t^T on the exact same backward pass.
    ref_h_dense = torch.zeros((8, 8), dtype=torch.float64)
    ref_toks = 0

    def _mk_model_with_ref() -> _TinyHZLM:
        m = _TinyHZLM(vocab=32, d_in=8, d_out=10)
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})

        def _ref_fwd(_mod: Any, inp: tuple[Any, ...], out: torch.Tensor) -> None:
            if out.requires_grad:
                x_ref = inp[0].detach().reshape(-1, 8).to(torch.float64)

                def _ref_bwd(grad: torch.Tensor) -> None:
                    nonlocal ref_toks
                    g_ref = grad.detach().reshape(-1, 10)
                    w_ref = compute_hz_token_weights(g_ref, gamma=0.5).to(torch.float64)
                    xw = x_ref * torch.sqrt(w_ref).unsqueeze(-1)
                    ref_h_dense.add_(xw.T @ xw)
                    ref_toks += int(x_ref.shape[0])

                out.register_hook(_ref_bwd)

        m.proj.register_forward_hook(_ref_fwd)
        return m

    fake_yh = types.SimpleNamespace(
        load_rows=lambda _ns: [r.clone() for r in cal_rows],
        load_model=lambda _ns, _devs: _mk_model_with_ref(),
        find_targets=lambda _ns, m: (
            {"proj": ("model.layers.0.proj", m.proj)},
            m.proj,
            m.proj,
            m.lm_head,
        ),
    )
    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: fake_yh)

    out_dir = tmp_path / "hz_out"
    saved = collect_yaqa_1pass(
        tmp_path,
        tmp_path / "cal.safetensors",
        out_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        samples=1,
        seed=9,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=1,
        max_ram_gb=4.0,
        backend="hf",
        hz_weighted_hin=True,
        hz_weight_gamma=0.5,
    )
    assert saved == 2  # proj + lm_head
    shard = load_file(str(out_dir / "model.layers.0.proj.safetensors"), device="cpu")
    assert "hin_hz" in shard
    hin_hz_2d = unpack_sym_fast(shard["hin_hz"], 8, torch.device("cpu"))
    ref_norm = (ref_h_dense / float(ref_toks)).to(torch.float32)

    max_diff = float((hin_hz_2d - ref_norm).abs().max().item())
    assert max_diff < 1e-5, f"HZ-PTQ dense parity diff {max_diff:.2e} >= 1e-5"
    eigs = torch.linalg.eigvalsh(hin_hz_2d.to(torch.float64))
    assert float(eigs.min().item()) >= -1e-6


def test_hz_ptq_partial_ckpt_resume_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify partial checkpoint resume produces bit-for-bit identical hin_hz shards."""
    import pack_llama.yaqa as yf
    import pack_llama.yaqa.collector as yf_col

    torch.manual_seed(29)
    base_state = {k: v.clone() for k, v in _TinyHZLM().state_dict().items()}
    cal_rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]

    def _mk_model() -> _TinyHZLM:
        m = _TinyHZLM()
        m.load_state_dict({k: v.clone() for k, v in base_state.items()})
        return m

    fake_yh = types.SimpleNamespace(
        load_rows=lambda _ns: [r.clone() for r in cal_rows],
        load_model=lambda _ns, _devs: _mk_model(),
        find_targets=lambda _ns, m: (
            {"proj": ("model.layers.0.proj", m.proj)},
            m.proj,
            m.proj,
            m.lm_head,
        ),
    )
    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", lambda: fake_yh)

    ref_dir = tmp_path / "ref"
    collect_yaqa_1pass(
        tmp_path,
        tmp_path / "cal.safetensors",
        ref_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        ckpt_every_rows=2,
        ckpt_min_interval_s=0.0,
        samples=1,
        seed=11,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=1,
        max_ram_gb=4.0,
        backend="hf",
        hz_weighted_hin=True,
        hz_weight_gamma=0.5,
    )

    res_dir = tmp_path / "resumed"
    orig_save = yf._save_partial_ckpt

    def _crash_after_row2(ckpt_path: Path, payload: dict[str, Any]) -> bool:
        ok = orig_save(ckpt_path, payload)
        assert ok
        if int(payload["meta"]["completed_rows"]) == 2:
            raise RuntimeError("simulated crash after row 2")
        return ok

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", _crash_after_row2)
    with pytest.raises(RuntimeError, match="simulated crash after row 2"):
        collect_yaqa_1pass(
            tmp_path,
            tmp_path / "cal.safetensors",
            res_dir,
            devices=[],
            rows=4,
            cols=6,
            flush_rows=2,
            ckpt_every_rows=2,
            ckpt_min_interval_s=0.0,
            samples=1,
            seed=11,
            tf32=False,
            grad_ckpt=False,
            resume=True,
            save_workers=1,
            max_ram_gb=4.0,
            backend="hf",
            hz_weighted_hin=True,
            hz_weight_gamma=0.5,
        )

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", orig_save)
    collect_yaqa_1pass(
        tmp_path,
        tmp_path / "cal.safetensors",
        res_dir,
        devices=[],
        rows=4,
        cols=6,
        flush_rows=2,
        ckpt_every_rows=2,
        ckpt_min_interval_s=0.0,
        samples=1,
        seed=11,
        tf32=False,
        grad_ckpt=False,
        resume=True,
        save_workers=1,
        max_ram_gb=4.0,
        backend="hf",
        hz_weighted_hin=True,
        hz_weight_gamma=0.5,
    )

    s_ref = load_file(str(ref_dir / "model.layers.0.proj.safetensors"), device="cpu")
    s_res = load_file(str(res_dir / "model.layers.0.proj.safetensors"), device="cpu")
    assert set(s_ref.keys()) == set(s_res.keys())
    for k in ("hout", "hout_diag", "hin_hz"):
        assert torch.equal(s_ref[k], s_res[k]), f"Resume mismatch on {k}"


def test_patches_encode_hz_hin_trace_matched_blend_and_fallback(tmp_path: Path) -> None:
    """Prove trace invariance, PSD, patches_encode blend, and missing-hin_hz graceful no-op."""
    from pack_llama import encode as _enc_mod

    # Verify locked defaults
    cfg_default = Exl3HookConfig()
    assert cfg_default.enable_hz_weighted_hin is False
    assert cfg_default.enable_sinkhorn_fisher is False
    assert cfg_default.hout_max_2d_dim == 4096

    torch.manual_seed(41)
    a = torch.randn((16, 16), dtype=torch.float32)
    b = torch.randn((16, 16), dtype=torch.float32)
    h_std = a @ a.T + 0.2 * torch.eye(16)
    h_hz_2d = 7.5 * (b @ b.T + 0.1 * torch.eye(16))  # different trace scale!
    h_hz_packed = pack_sym_gpu(h_hz_2d)

    # Trace invariance + PSD + packed/dense parity + beta endpoints
    h_blend_p = blend_hin_trace_matched(h_std, h_hz_packed, beta=0.4)
    h_blend_d = blend_hin_trace_matched(h_std, h_hz_2d, beta=0.4)
    assert float((h_blend_p - h_blend_d).abs().max().item()) < 1e-5
    assert float(h_blend_p.diagonal().sum().item()) == pytest.approx(
        float(h_std.diagonal().sum().item()), rel=1e-5
    )
    assert float(torch.linalg.eigvalsh(h_blend_p.to(torch.float64)).min().item()) >= -1e-6
    assert torch.equal(blend_hin_trace_matched(h_std, h_hz_2d, beta=0.0), h_std)
    expected_b1 = h_hz_2d * (float(h_std.diagonal().sum()) / float(h_hz_2d.diagonal().sum()))
    assert float((blend_hin_trace_matched(h_std, h_hz_2d, beta=1.0) - expected_b1).abs().max()) < 1e-5

    # Wire through patches_encode.py scaled_ldl with real shard on disk + missing-shard fallback.
    hess_dir = tmp_path / "hess"
    hess_dir.mkdir()
    save_file({"hin_hz": h_hz_packed}, str(hess_dir / "model.layers.0.proj.safetensors"))

    seen_h: list[torch.Tensor] = []
    mock_mod = types.SimpleNamespace(
        scaled_ldl=lambda H, su, qa: (seen_h.append(H.detach().clone()), H)[1],
    )
    install_exl3_hooks(
        Exl3HookConfig(
            enable_hz_weighted_hin=True,
            hz_hin_beta=0.5,
            cache_scaled_ldl=False,
        ),
        target_module=mock_mod,
    )
    try:
        su = torch.ones((16, 1), dtype=torch.float32)
        # Case 1: hin_hz present -> trace-matched blend applied
        mock_mod.scaled_ldl(
            h_std,
            su,
            {"hessians_dir": str(hess_dir), "key": "model.layers.0.proj"},
        )
        assert _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("hz_hin_blend", 0) == 1
        expected_mid = blend_hin_trace_matched(h_std, h_hz_packed, beta=0.5)
        assert torch.allclose(seen_h[-1], expected_mid, atol=1e-5)

        # Case 2: hin_hz absent -> graceful no-op, H_std unchanged
        mock_mod.scaled_ldl(
            h_std,
            su,
            {"hessians_dir": str(hess_dir), "key": "model.layers.99.missing"},
        )
        assert _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"].get("hz_hin_blend", 0) == 1
        assert torch.equal(seen_h[-1], h_std)
    finally:
        remove_exl3_hooks(target_module=mock_mod)


def test_blend_yaqa_hessian_dirs_convex_endpoints_trace_deadmask_and_sha256(tmp_path: Path) -> None:
    """Prove convex endpoint identity, trace-normalized blend, dead_mask intersection, and SHA-256 provenance."""
    torch.manual_seed(61)
    dir_a = tmp_path / "dom_a"
    dir_b = tmp_path / "dom_b"
    dir_a.mkdir()
    dir_b.mkdir()

    a1 = torch.randn((8, 8), dtype=torch.float32)
    b1 = torch.randn((8, 8), dtype=torch.float32)
    ha = a1 @ a1.T + 0.5 * torch.eye(8)
    hb = 20.0 * (b1 @ b1.T + 0.5 * torch.eye(8))  # 20x larger trace scale
    hin_a = a1.T @ a1 + 0.1 * torch.eye(8)
    hin_b = 10.0 * (b1.T @ b1 + 0.1 * torch.eye(8))

    save_file(
        {
            "hout": pack_sym_gpu(ha),
            "hout_diag": ha.diagonal().contiguous(),
            "hin_hz": pack_sym_gpu(hin_a),
        },
        str(dir_a / "layer0.safetensors"),
    )
    save_file(
        {
            "hout": pack_sym_gpu(hb),
            "hout_diag": hb.diagonal().contiguous(),
            "hin_hz": pack_sym_gpu(hin_b),
        },
        str(dir_b / "layer0.safetensors"),
    )
    lm_a = torch.linspace(0.1, 1.0, 16)
    lm_b = torch.linspace(2.0, 5.0, 16)
    save_file({"hout_diag": lm_a}, str(dir_a / "lm_head.safetensors"))
    save_file({"hout_diag": lm_b}, str(dir_b / "lm_head.safetensors"))

    # Dead masks: A has {0, 1, 2} dead; B has {1, 2, 3} dead -> intersection MUST be {1, 2}!
    mask_a = torch.tensor([1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.uint8)
    mask_b = torch.tensor([0, 1, 1, 1, 0, 0, 0, 0], dtype=torch.uint8)
    act_a = torch.tensor([0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    act_b = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.5, 4.0, 1.0, 1.0], dtype=torch.float32)
    save_file(
        {"l0.down.dead_mask": mask_a, "l0.down.act_max_abs": act_a},
        str(dir_a / "_dead_neurons.safetensors"),
    )
    save_file(
        {"l0.down.dead_mask": mask_b, "l0.down.act_max_abs": act_b},
        str(dir_b / "_dead_neurons.safetensors"),
    )

    # 1. Convex endpoint identity: alpha=(1, 0) -> dir_a, alpha=(0, 1) -> dir_b
    out_a = tmp_path / "blend_10"
    blend_yaqa_hessian_dirs([(dir_a, 1.0), (dir_b, 0.0)], out_a, trace_normalize=True)
    sa = load_file(str(out_a / "layer0.safetensors"), device="cpu")
    assert torch.allclose(sa["hout"], pack_sym_gpu(ha), atol=1e-6)
    assert torch.allclose(sa["hin_hz"], pack_sym_gpu(hin_a), atol=1e-6)

    out_b = tmp_path / "blend_01"
    blend_yaqa_hessian_dirs([(dir_a, 0.0), (dir_b, 1.0)], out_b, trace_normalize=True)
    sb = load_file(str(out_b / "layer0.safetensors"), device="cpu")
    assert torch.allclose(sb["hout"], pack_sym_gpu(hb), atol=1e-6)

    # 2. Trace-normalized convex blend (0.4, 0.6) + dead_mask intersection + SHA-256 provenance
    out_mix = tmp_path / "blend_mix"
    manifest = blend_yaqa_hessian_dirs([(dir_a, 0.4), (dir_b, 0.6)], out_mix, trace_normalize=True)
    sm = load_file(str(out_mix / "layer0.safetensors"), device="cpu")
    hm_2d = unpack_sym_fast(sm["hout"], 8, torch.device("cpu"))
    assert float(torch.linalg.eigvalsh(hm_2d.to(torch.float64)).min().item()) >= -1e-5
    target_tr = 0.4 * float(ha.diagonal().sum()) + 0.6 * float(hb.diagonal().sum())
    assert float(hm_2d.diagonal().sum().item()) == pytest.approx(target_tr, rel=1e-5)

    dn = load_file(str(out_mix / "_dead_neurons.safetensors"), device="cpu")
    assert torch.equal(dn["l0.down.dead_mask"], torch.tensor([0, 1, 1, 0, 0, 0, 0, 0], dtype=torch.uint8))
    assert torch.allclose(dn["l0.down.act_max_abs"], torch.maximum(act_a, act_b))

    # Provenance manifest SHA-256 check
    m_disk = json.loads((out_mix / "_blend_manifest.json").read_text(encoding="utf-8"))
    assert m_disk == manifest
    expected_sha = hashlib.sha256((dir_a / "layer0.safetensors").read_bytes()).hexdigest()
    assert m_disk["sources"][0]["sha256"]["layer0.safetensors"] == expected_sha

    # 3. Invalid weights rejected
    with pytest.raises(ValueError, match="non-negative"):
        blend_yaqa_hessian_dirs([(dir_a, -0.1), (dir_b, 1.1)], tmp_path / "bad1")
    with pytest.raises(ValueError, match="sum to 1.0"):
        blend_yaqa_hessian_dirs([(dir_a, 0.3), (dir_b, 0.3)], tmp_path / "bad2")


def test_hz_blend_resolves_shard_from_hook_config_dir(tmp_path: Path) -> None:
    """Stock exllamav3 quant_args carry `key` but no Hessian dir; the hook config supplies it."""
    torch.manual_seed(43)
    a = torch.randn((16, 16), dtype=torch.float32)
    b = torch.randn((16, 16), dtype=torch.float32)
    h_std = a @ a.T + 0.2 * torch.eye(16)
    h_hz_packed = pack_sym_gpu(3.0 * (b @ b.T + 0.1 * torch.eye(16)))
    save_file({"hin_hz": h_hz_packed}, str(tmp_path / "model.layers.0.proj.safetensors"))

    seen_h: list[torch.Tensor] = []
    mock_mod = types.SimpleNamespace(
        scaled_ldl=lambda H, su, qa: (seen_h.append(H.detach().clone()), H)[1],
    )
    install_exl3_hooks(
        Exl3HookConfig(
            enable_hz_weighted_hin=True,
            hz_hin_beta=0.5,
            hz_hessians_dir=tmp_path,
            cache_scaled_ldl=False,
        ),
        target_module=mock_mod,
    )
    try:
        su = torch.ones((16, 1), dtype=torch.float32)
        mock_mod.scaled_ldl(h_std, su, {"key": "model.layers.0.proj"})
        assert torch.allclose(
            seen_h[-1], blend_hin_trace_matched(h_std, h_hz_packed, beta=0.5), atol=1e-5
        )
        mock_mod.scaled_ldl(h_std, su, {"key": "model.layers.9.absent"})
        assert torch.equal(seen_h[-1], h_std)
    finally:
        remove_exl3_hooks(target_module=mock_mod)
