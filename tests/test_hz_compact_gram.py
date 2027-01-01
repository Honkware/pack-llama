"""Tests for compact single-pass HZ-PTQ Gram accumulation, hz_max_in_dim, and cgroup v2 RAM detection."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.core.sym_ops import unpack_sym_fast
from pack_llama.encode.scale_meta import Exl3HookConfig, check_hz_blend_used
from pack_llama.yaqa.dma import (
    _detect_available_ram_bytes,
    _packed_accum_bytes,
    _read_cgroup_v2_available_ram_bytes,
    plan_collection_passes,
)
from pack_llama.yaqa.hz_gram import (
    SharedInputSnapshotCache,
    accumulate_hz_gram_inplace,
    should_collect_hz_for_dim,
)
from pack_llama.yaqa.hz_guard import reject_moe_and_stale_shards, reject_partial_ckpt
from pack_llama.yaqa.shrinkage import compute_hz_token_weights

GIB = 1024**3


def test_immediate_hz_gram_matches_buffered_fp32_within_1e_5() -> None:
    """Immediate Gram accumulation matches buffered FP32 X_hz^T X_hz within <= 1e-5 relative error."""
    torch.manual_seed(123)
    k_in, d_out = 48, 32
    packed_acc = torch.zeros((k_in * (k_in + 1) // 2,), dtype=torch.float32)
    diag_acc = torch.zeros((k_in,), dtype=torch.float32)

    ref_mat = torch.zeros((k_in, k_in), dtype=torch.float64)
    total_toks = 0
    for step in range(3):
        x = torch.randn((2, 16, k_in), dtype=torch.float32)
        g = torch.randn((2, 16, d_out), dtype=torch.float32)
        tw = torch.linspace(0.5, 1.5, 32) if step == 1 else None
        n_acc = accumulate_hz_gram_inplace(
            packed_acc, diag_acc, x, g, gamma=0.5, token_weights=tw, token_chunk=11
        )
        assert n_acc == 32
        total_toks += n_acc

        x2 = x.reshape(-1, k_in).to(torch.float64)
        w_hz = compute_hz_token_weights(g.reshape(-1, d_out), gamma=0.5, token_weights=tw).to(
            torch.float64
        )
        x_hz = x2 * torch.sqrt(w_hz).unsqueeze(-1)
        ref_mat.add_(x_hz.T @ x_hz)

    assert total_toks == 96
    got = unpack_sym_fast(packed_acc, k_in, torch.device("cpu")).to(torch.float64)
    rel_err = float((got - ref_mat).norm().item() / ref_mat.norm().clamp(min=1e-12).item())
    assert rel_err <= 1e-5, f"Immediate HZ Gram rel_err={rel_err:.2e} > 1e-5"
    diag_rel = float(
        (diag_acc.to(torch.float64) - ref_mat.diagonal()).norm().item()
        / ref_mat.diagonal().norm().clamp(min=1e-12).item()
    )
    assert diag_rel <= 1e-5


def test_shared_input_snapshot_cache_deduplicates_shared_storage() -> None:
    """Projections sharing an RMSNorm output (q/k/v/attn_gate) share 1 detached snapshot."""
    cache = SharedInputSnapshotCache()
    x_norm = torch.randn((1, 16, 64), dtype=torch.float32, requires_grad=True)
    x_other = torch.randn((1, 16, 64), dtype=torch.float32, requires_grad=True)

    snaps = [cache.capture(x_norm) for _ in range(4)]
    assert cache.misses == 1
    assert cache.hits == 3
    assert cache.size == 1
    assert all(s is snaps[0] for s in snaps)
    assert not snaps[0].requires_grad

    snap_other = cache.capture(x_other)
    assert snap_other is not snaps[0]
    assert cache.misses == 2
    assert cache.size == 2

    import gc

    cache.clear()
    assert cache.size == 0

    # Weak eviction: once all caller refs drop, entries are reclaimed without calling clear().
    s1 = cache.capture(x_norm)
    s2 = cache.capture(x_norm)
    assert s2 is s1 and cache.size == 1
    del s1
    assert cache.size == 1
    del s2
    gc.collect()
    assert cache.size == 0


def test_glimmer_30b_plans_1_pass_at_64_gib_with_hz_max_in_dim_8192() -> None:
    """Glimmer-30B (52L, H=6656, M=19968, Q=4096, KV=1024) plans to 1 pass @ 64 GiB with down_proj skipped."""

    def _lin(d_in: int, d_out: int) -> Any:
        return types.SimpleNamespace(
            in_features=d_in,
            out_features=d_out,
            weight=types.SimpleNamespace(
                device=torch.device("cpu"), element_size=lambda: 2, dtype=torch.bfloat16
            ),
        )

    assert should_collect_hz_for_dim(6656, 8192) is True
    assert should_collect_hz_for_dim(4096, 8192) is True
    assert should_collect_hz_for_dim(19968, 8192) is False
    assert should_collect_hz_for_dim(19968, 0) is True

    targets: dict[str, tuple[str, Any]] = {}
    for layer in range(52):
        p = f"model.layers.{layer}"
        specs = [
            (f"{p}.self_attn.q_proj", 6656, 4096),
            (f"{p}.self_attn.k_proj", 6656, 1024),
            (f"{p}.self_attn.v_proj", 6656, 1024),
            (f"{p}.self_attn.o_proj", 4096, 6656),
            (f"{p}.mlp.gate_proj", 6656, 19968),
            (f"{p}.mlp.up_proj", 6656, 19968),
            (f"{p}.mlp.down_proj", 19968, 6656),
        ]
        for key, d_in, d_out in specs:
            targets[key] = (key, _lin(d_in, d_out))

    # Verify HZ accumulator footprint drops dramatically when 19968-wide down_proj is skipped.
    hz_all_gb = sum(_packed_accum_bytes(m.in_features) for _, m in targets.values()) / 1e9
    hz_capped_gb = (
        sum(
            _packed_accum_bytes(m.in_features)
            for _, m in targets.values()
            if should_collect_hz_for_dim(m.in_features, 8192)
        )
        / 1e9
    )
    assert hz_all_gb > 60.0
    assert hz_capped_gb < 30.0

    # Gate/up use diag-only H_out; with immediate Gram + hz_max_in_dim=8192, all 52L fit in 1 pass @ 64 GiB.
    passes, flush_rows = plan_collection_passes(
        targets,
        devices=[],
        diag_only_suffixes=(".gate_proj", ".up_proj"),
        seq_len=2048,
        avail_ram_bytes=64 * GIB,
        requested_flush_rows=16,
        samples=1,
        hz_weighted_hin=True,
        hz_max_in_dim=8192,
        hz_immediate_gram=True,
    )
    assert len(passes) == 1
    assert len(passes[0]) == len(targets)
    assert flush_rows >= 2


def test_hz_guard_and_check_hz_blend_used_handle_hz_max_in_dim(tmp_path: Path) -> None:
    """Skipped wide tensors (> hz_max_in_dim) do not trip hz_guard or check_hz_blend_used."""
    q_key = "model.layers.0.self_attn.q_proj"
    d_key = "model.layers.0.mlp.down_proj"
    save_file({"hout_diag": torch.ones(8), "hin_hz": torch.ones(36)}, str(tmp_path / f"{q_key}.safetensors"))
    # down_proj intentionally has no hin_hz because in_features=19968 > 8192
    save_file({"hout_diag": torch.ones(8)}, str(tmp_path / f"{d_key}.safetensors"))

    in_dims = {q_key: 6656, d_key: 19968}
    # Must pass when down_proj is excluded by hz_max_in_dim=8192
    reject_moe_and_stale_shards(
        True, [], tmp_path, [q_key, d_key], in_dims=in_dims, hz_max_in_dim=8192
    )
    # Must raise when cap is disabled (hz_max_in_dim=0)
    with pytest.raises(RuntimeError, match="saved without HZ"):
        reject_moe_and_stale_shards(
            True, [], tmp_path, [q_key, d_key], in_dims=in_dims, hz_max_in_dim=0
        )

    # Partial checkpoint guard also respects hz_max_in_dim
    reject_partial_ckpt(
        True, [q_key, d_key], {q_key: torch.zeros(1)}, tmp_path / "p.pt", in_dims=in_dims, hz_max_in_dim=8192
    )
    with pytest.raises(RuntimeError, match="partial checkpoint"):
        reject_partial_ckpt(
            True, [q_key, d_key], {q_key: torch.zeros(1)}, tmp_path / "p.pt", in_dims=in_dims, hz_max_in_dim=0
        )

    # check_hz_blend_used reports hz_hin_skipped_max_dim explicitly
    cfg = Exl3HookConfig(enable_hz_weighted_hin=True, hz_max_in_dim=8192)
    line = check_hz_blend_used(
        {"hz_hin_blend": 312, "hz_hin_tensors": 364, "hz_hin_skipped_max_dim": 52}, cfg
    )
    assert line is not None
    assert "blended 312 of 364 quantized tensors" in line
    assert "skipped 52 with in_features > 8192" in line

    # If every quantized tensor was skipped by hz_max_in_dim, do not falsely raise
    line_all = check_hz_blend_used(
        {"hz_hin_blend": 0, "hz_hin_tensors": 4, "hz_hin_skipped_max_dim": 4}, cfg
    )
    assert line_all is not None and "skipped 4 with in_features > 8192" in line_all


def test_cgroup_v2_ram_detection_and_meminfo_fallback(tmp_path: Path) -> None:
    """_detect_available_ram_bytes reads cgroup v2 memory.max - memory.current before /proc/meminfo."""
    cg = tmp_path / "cgroup"
    cg.mkdir()
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {256 * 1024**2} kB\nMemAvailable:   {200 * 1024**2} kB\n")

    # Bounded cgroup v2 container (64 GiB max, 12 GiB used -> 52 GiB available < 200 GiB host)
    (cg / "memory.max").write_text(str(64 * GIB), encoding="utf-8")
    (cg / "memory.current").write_text(str(12 * GIB), encoding="utf-8")
    assert _read_cgroup_v2_available_ram_bytes(cg) == 52 * GIB
    assert _detect_available_ram_bytes(cgroup_dir=cg, meminfo_path=meminfo) == 52 * GIB

    # Unbounded cgroup v2 ("max") falls back cleanly to /proc/meminfo
    (cg / "memory.max").write_text("max\n", encoding="utf-8")
    assert _read_cgroup_v2_available_ram_bytes(cg) is None
    assert _detect_available_ram_bytes(cgroup_dir=cg, meminfo_path=meminfo) == 200 * GIB


def test_accumulate_hz_diag_inplace_matches_exact_diag() -> None:
    """Oracle test: accumulate_hz_diag_inplace matches exact FP64 diag(X_hz^T X_hz) within <= 1e-5."""
    from pack_llama.yaqa.hz_gram import accumulate_hz_diag_inplace

    torch.manual_seed(321)
    k_in, d_out = 64, 24
    diag_acc = torch.zeros((k_in,), dtype=torch.float32)
    ref_diag = torch.zeros((k_in,), dtype=torch.float64)

    for step in range(3):
        x = torch.randn((2, 15, k_in), dtype=torch.float32)
        g = torch.randn((2, 15, d_out), dtype=torch.float32)
        tw = torch.linspace(0.3, 1.8, 30) if step == 2 else None
        n_tok = accumulate_hz_diag_inplace(
            diag_acc, x, g, gamma=0.5, token_weights=tw, token_chunk=9
        )
        assert n_tok == 30
        x2 = x.reshape(-1, k_in).to(torch.float64)
        w_hz = compute_hz_token_weights(g.reshape(-1, d_out), gamma=0.5, token_weights=tw).to(
            torch.float64
        )
        ref_diag.add_((w_hz.unsqueeze(-1) * x2.square()).sum(dim=0))

    rel_err = float(
        (diag_acc.to(torch.float64) - ref_diag).norm().item()
        / ref_diag.norm().clamp(min=1e-12).item()
    )
    assert rel_err <= 1e-5, f"accumulate_hz_diag_inplace rel_err={rel_err:.2e} > 1e-5"


def test_blend_hin_trace_matched_1d_diag_oracle() -> None:
    """Oracle test for 1D hin_hz_diag congruence scaling: symmetry, PSD, trace, diag, correlation, identity."""
    from pack_llama.encode.scale_meta import blend_hin_trace_matched

    torch.manual_seed(42)
    k_dim = 28  # triangular number (7*8//2 == 28) as extra guard
    a = torch.randn((k_dim, k_dim), dtype=torch.float32)
    h_std = a @ a.T + 0.5 * torch.eye(k_dim, dtype=torch.float32)
    d_std = torch.diagonal(h_std).to(torch.float64)
    d_hz = torch.linspace(0.5, 5.0, k_dim, dtype=torch.float32)
    beta = 0.4

    h_b = blend_hin_trace_matched(h_std, d_hz, beta=beta)
    assert h_b.shape == h_std.shape and h_b.dtype == h_std.dtype
    # 1. Exact symmetry
    assert float((h_b - h_b.T).abs().max().item()) < 1e-6
    # 2. PSD
    eigs = torch.linalg.eigvalsh(h_b.to(torch.float64))
    assert float(eigs.min().item()) >= -1e-6
    # 3. Exact trace preservation
    tr_std = float(d_std.sum().item())
    tr_b = float(torch.diagonal(h_b).to(torch.float64).sum().item())
    assert abs(tr_b - tr_std) <= 1e-5 * tr_std
    # 4. Exact diagonal match to (1 - b) * diag(H_std) + b * (tr_std / tr_hz) * d_hz
    d_hz64 = d_hz.to(torch.float64)
    d_exp = (1.0 - beta) * d_std + beta * (tr_std / float(d_hz64.sum().item())) * d_hz64
    assert torch.allclose(torch.diagonal(h_b).to(torch.float64), d_exp, rtol=1e-5, atol=1e-5)
    # 5. Exact correlation preservation
    corr_std = h_std.to(torch.float64) / torch.sqrt(d_std[:, None] * d_std[None, :])
    d_b = torch.diagonal(h_b).to(torch.float64)
    corr_b = h_b.to(torch.float64) / torch.sqrt(d_b[:, None] * d_b[None, :])
    assert float((corr_b - corr_std).abs().max().item()) < 1e-5
    # 6. Identity when beta=0 or d_hz == c * diag(H_std)
    assert torch.equal(blend_hin_trace_matched(h_std, d_hz, beta=0.0), h_std)
    h_id = blend_hin_trace_matched(h_std, (3.7 * d_std).to(torch.float32), beta=0.7)
    assert torch.allclose(h_id, h_std, rtol=1e-5, atol=1e-5)
    # 7. k_dim == 1 handled cleanly (1 == 1*2//2)
    h_1 = torch.tensor([[4.0]], dtype=torch.float32)
    assert torch.allclose(blend_hin_trace_matched(h_1, torch.tensor([9.0]), beta=0.5), h_1, atol=1e-6)


def test_hin_hz_diag_save_blend_triangular_dim_load_and_check(tmp_path: Path) -> None:
    """Verify save_hessian_shards, blend_yaqa_hessian_dirs (triangular k_in=10), loader, and check_hz_blend_used."""
    from pack_llama import encode as _enc_mod
    from pack_llama.encode.scale_meta import _load_hin_hz_for_quant_args
    from pack_llama.exl3_adapter.patches_encode import install_exl3_hooks, remove_exl3_hooks
    from pack_llama.yaqa.blend import blend_yaqa_hessian_dirs
    from pack_llama.yaqa.flush import save_hessian_shards

    k_tri = 10  # triangular number (4*5//2 == 10)
    key = "model.layers.0.mlp.down_proj"
    dir_a = tmp_path / "dom_a"
    dir_b = tmp_path / "dom_b"
    dir_a.mkdir()
    dir_b.mkdir()

    d_a = torch.linspace(1.0, 10.0, k_tri, dtype=torch.float32)
    d_b = 5.0 * torch.linspace(10.0, 1.0, k_tri, dtype=torch.float32)

    save_hessian_shards(
        dir_a,
        hout_packed={key: torch.zeros((0,), dtype=torch.float32)},
        hout_diag={key: torch.ones((4,), dtype=torch.float32)},
        tok_counts={key: 1},
        tok_weight_sums={key: 1.0},
        diag_only_keys={key},
        save_workers=1,
        hin_hz_packed={},
        hin_hz_diag={key: d_a},
    )
    save_hessian_shards(
        dir_b,
        hout_packed={key: torch.zeros((0,), dtype=torch.float32)},
        hout_diag={key: torch.ones((4,), dtype=torch.float32)},
        tok_counts={key: 1},
        tok_weight_sums={key: 1.0},
        diag_only_keys={key},
        save_workers=1,
        hin_hz_packed={},
        hin_hz_diag={key: d_b},
    )

    # Blend with trace_normalize=True: must NOT misclassify len=10 hin_hz_diag as 4x4 packed upper-tri!
    out_blend = tmp_path / "blended"
    blend_yaqa_hessian_dirs([(dir_a, 0.4), (dir_b, 0.6)], out_blend, trace_normalize=True)
    loaded = _load_hin_hz_for_quant_args({"key": key}, k_tri, torch.device("cpu"), out_blend)
    assert loaded is not None and loaded.shape == (k_tri,)
    tr_a, tr_b = float(d_a.sum().item()), float(d_b.sum().item())
    tr_tgt = 0.4 * tr_a + 0.6 * tr_b
    expected = (0.4 * (tr_tgt / tr_a) * d_a + 0.6 * (tr_tgt / tr_b) * d_b).to(torch.float32)
    assert torch.allclose(loaded, expected, rtol=1e-5, atol=1e-5)

    # Direct quant_args["hin_hz_diag"] / ["H_in_hz_diag"] loading
    assert torch.equal(
        _load_hin_hz_for_quant_args({"key": key, "hin_hz_diag": d_a}, k_tri, torch.device("cpu")),
        d_a,
    )

    # End-to-end patches_encode scaled_ldl + check_hz_blend_used diag-scaled reporting
    mock_mod = types.SimpleNamespace(scaled_ldl=lambda H, su, qa: H)
    cfg = Exl3HookConfig(
        enable_hz_weighted_hin=True,
        hz_hin_beta=0.5,
        hz_hessians_dir=out_blend,
        cache_scaled_ldl=False,
    )
    install_exl3_hooks(cfg, target_module=mock_mod)
    try:
        h_std = torch.eye(k_tri, dtype=torch.float32) * 2.0
        su = torch.ones((k_tri, 1), dtype=torch.float32)
        h_out = mock_mod.scaled_ldl(h_std, su, {"key": key})
        assert not torch.equal(h_out, h_std)
        calls = _enc_mod._ACTIVE_HOOKS[id(mock_mod)]["calls"]
        assert calls.get("hz_hin_blend", 0) == 1
        assert calls.get("hz_hin_diag_blend", 0) == 1
        calls["hz_hin_tensors"] = 1
        line = check_hz_blend_used(calls, cfg)
        assert line is not None and "blended 1 of 1 quantized tensors (1 diag-scaled)" in line
    finally:
        remove_exl3_hooks(target_module=mock_mod)

