"""Unit tests for Subsystem C (C1+C2+C3) in pack_llama.yaqa."""

from __future__ import annotations

import json
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import pack_llama.yaqa as yf
import pack_llama.yaqa.ckpt as yf_ckpt
import pack_llama.yaqa.moe_hout as yf_moe
from pack_llama.core.sym_ops import unpack_sym_fast


def test_pinned_slab_pool_reuse_bounds_and_threads() -> None:
    pool = yf._PinnedSlabPool(slab_bytes=1024, max_total_bytes=2048, pin_memory=False)
    a1 = pool.alloc((8, 16), torch.bfloat16)
    a2 = pool.alloc((8, 16), torch.bfloat16)
    assert a1.shape == (8, 16) and a1.dtype == torch.bfloat16
    assert a2.shape == (8, 16) and a2.dtype == torch.bfloat16
    assert a1.is_contiguous() and a2.is_contiguous()
    assert a1.data_ptr() % 16 == 0 and a2.data_ptr() % 16 == 0
    assert a1.data_ptr() != a2.data_ptr()
    ptr_first = a1.data_ptr()
    st1 = pool.stats()
    assert st1["slab_allocs"] == 1
    assert st1["pool_hits"] == 1
    assert st1["total_bytes"] == 1024

    # Reset reuses exact backing slab memory with zero extra slab allocation.
    pool.reset()
    b1 = pool.alloc((8, 16), torch.bfloat16)
    assert b1.data_ptr() == ptr_first
    st2 = pool.stats()
    assert st2["slab_allocs"] == 1
    assert st2["pool_hits"] == 2
    assert st2["resets"] == 1

    # Strict max_total_bytes bound: overflowing request returns pageable fallback without growing pool.
    big1 = pool.alloc((256,), torch.float32)  # 1024 bytes -> fits in second slab (total 2048)
    assert big1.shape == (256,)
    assert pool.stats()["total_bytes"] <= 2048
    big2 = pool.alloc((512,), torch.float32)  # 2048 bytes -> overflows cap cleanly
    assert big2.shape == (512,)
    st3 = pool.stats()
    assert st3["total_bytes"] <= 2048
    assert st3["overflow_allocs"] == 1

    # Concurrent allocations never collide or violate max_total_bytes.
    pool.reset()

    def _worker(idx: int) -> tuple[int, int]:
        t = pool.alloc((4, 8), torch.bfloat16)
        t.fill_(float(idx))
        return t.data_ptr(), int(t.view(-1)[0].item())

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_worker, range(16)))
    ptrs = [p for p, _ in results]
    assert len(set(ptrs)) == len(ptrs)
    assert pool.stats()["total_bytes"] <= 2048

    pool.close()
    assert pool.stats()["num_slabs"] == 0
    assert pool.stats()["total_bytes"] == 0


def test_gpu_accum_planner_and_ram_budget() -> None:
    dims = [("l0.q", 2048), ("l0.o", 2048)]
    acc_bytes = yf.estimate_hessian_accum_bytes(dims)
    expected = 2 * (2048 * 2049 // 2 + 2048) * 4
    assert acc_bytes == expected

    # Enough VRAM -> True; tight VRAM -> False.
    assert yf.can_accumulate_on_gpu(
        dims, free_vram_bytes=acc_bytes + 8 * 1024**3, headroom_bytes=1024**3, token_chunk=512
    )
    assert not yf.can_accumulate_on_gpu(
        dims, free_vram_bytes=acc_bytes + 1024, headroom_bytes=1024**3, token_chunk=512
    )

    # plan_yaqa_ram_batches credits GPU-resident accumulator bytes cleanly.
    b_cpu, f_cpu = yf.plan_yaqa_ram_batches(
        dims,
        seq_len=1024,
        avail_ram_bytes=int(32 * 1024**2 / 0.65),
        requested_flush_rows=8,
        min_flush_rows=2,
    )
    b_gpu, f_gpu = yf.plan_yaqa_ram_batches(
        dims,
        seq_len=1024,
        avail_ram_bytes=int(32 * 1024**2 / 0.65),
        requested_flush_rows=8,
        min_flush_rows=2,
        gpu_accum_bytes=acc_bytes,
    )
    assert len(b_gpu) <= len(b_cpu)
    assert f_gpu >= f_cpu


def test_cpu_accum_env_rollback(monkeypatch: pytest.MonkeyPatch) -> None:
    dims = [("l0.q", 512)]
    monkeypatch.setenv("PACK_LLAMA_YAQA_CPU_ACCUM", "1")
    assert not yf.can_accumulate_on_gpu(
        dims, free_vram_bytes=80 * 1024**3, headroom_bytes=1024**3, token_chunk=256
    )


def test_hessian_accumulation_bf16_f32_parity() -> None:
    torch.manual_seed(17)
    n = 64
    # Include both normal and very small values (which would underflow FP16) to prove BF16->FP32 safety.
    b1 = (torch.randn((23, n), dtype=torch.float32) * 0.5).to(torch.bfloat16)
    b2 = (torch.randn((19, n), dtype=torch.float32) * 1e-12).to(torch.bfloat16)
    b3 = torch.randn((31, n), dtype=torch.bfloat16)

    ref_mat = torch.zeros((n, n), dtype=torch.float32)
    for b in (b1, b2, b3):
        bf = b.float()
        ref_mat.addmm_(bf.T, bf)
    ref_packed = yf.pack_sym_gpu(ref_mat)
    ref_diag = ref_mat.diagonal().contiguous()

    # CPU helper parity.
    out_p_cpu = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32)
    out_d_cpu = torch.zeros((n,), dtype=torch.float32)
    scratch_cpu = torch.empty((n, n), dtype=torch.float32)
    n_tok = yf.accumulate_hessian_from_buffers(
        [b1, b2, b3], out_p_cpu, out_d_cpu, scratch=scratch_cpu, token_chunk=7
    )
    assert n_tok == 23 + 19 + 31
    assert torch.allclose(out_p_cpu, ref_packed, rtol=1e-5, atol=1e-6)
    assert torch.allclose(out_d_cpu, ref_diag, rtol=1e-5, atol=1e-6)

    # Verify subnormal-for-FP16 batch actually contributes non-zero energy.
    sub_p = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32)
    sub_d = torch.zeros((n,), dtype=torch.float32)
    yf.accumulate_hessian_from_buffers([b2], sub_p, sub_d)
    assert float(sub_d.sum().item()) > 0.0

    # If CUDA is available, verify direct GPU vs CPU parity (rtol=1e-5).
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        out_p_gpu = torch.zeros((n * (n + 1) // 2,), dtype=torch.float32, device=dev)
        out_d_gpu = torch.zeros((n,), dtype=torch.float32, device=dev)
        scratch_gpu = torch.empty((n, n), dtype=torch.float32, device=dev)
        stage_gpu = torch.empty((11, n), dtype=torch.float32, device=dev)
        n_tok_g = yf.accumulate_hessian_from_buffers(
            [b1, b2, b3],
            out_p_gpu,
            out_d_gpu,
            scratch=scratch_gpu,
            f32_stage=stage_gpu,
            token_chunk=11,
        )
        assert n_tok_g == n_tok
        assert torch.allclose(out_p_gpu.cpu(), ref_packed, rtol=1e-5, atol=1e-5)
        assert torch.allclose(out_d_gpu.cpu(), ref_diag, rtol=1e-5, atol=1e-5)


def _sample_ckpt_fixture(
    tmp_path: Path, *, with_moe: bool = False
) -> tuple[dict, dict, dict[str, int], set[int]]:
    dims = {"model.layers.0.q_proj": 16, "model.layers.0.down_proj": 12}
    meta = yf_ckpt._build_partial_ckpt_meta(
        model_dir=tmp_path,
        rows=8,
        seqlen=16,
        cal_hash="abc123",
        samples=2,
        temperature=1.0,
        seed=42,
        tf32=False,
        targets_hash=yf_ckpt._hash_targets(dims),
        moe_layers_hash="moe0" if with_moe else "",
        expert_gateup_full_hout=bool(with_moe),
        pass_index=1,
        total_passes=1,
    )
    payload: dict = {
        "meta": {**meta, "completed_rows": 4},
        "hout_packed": {
            k: torch.randn((n * (n + 1) // 2,), dtype=torch.float32) for k, n in dims.items()
        },
        "hout_diag": {k: torch.randn((n,), dtype=torch.float32) for k, n in dims.items()},
        "tok_counts": {k: 64 for k in dims},
    }
    expected_moe: set[int] = set()
    if with_moe:
        st = yf_moe._init_moe_accum_state(3, 12, 8, expert_gateup_full_hout=True)
        st["down_packed"].normal_()
        st["down_diag"].normal_()
        st["gate_diag"].normal_()
        st["up_diag"].normal_()
        st["counts"].copy_(torch.tensor([5, 0, 3], dtype=torch.long))
        st["down_tokens"] = 8
        st["gate_hout"].normal_()
        st["up_hout"].normal_()
        payload["moe_accum"] = {0: ("model", st)}
        expected_moe = {0}
    return payload, meta, dims, expected_moe


def test_raw_ckpt_atomic_roundtrip_and_corruption_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PACK_LLAMA_YAQA_SYNC_CKPT", raising=False)
    torch.manual_seed(2026)
    payload, meta, dims, expected_moe = _sample_ckpt_fixture(tmp_path, with_moe=True)
    ckpt = tmp_path / "_yaqa_partial_pass1.pt"

    assert yf._save_partial_ckpt(ckpt, payload)
    assert ckpt.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert yf_ckpt._sniff_ckpt_format(ckpt) == "raw_safetensors"

    # Bit-exact resume parity across dense + MoE accumulators.
    loaded = yf._load_partial_ckpt(ckpt, meta, dims, expected_moe_layers=expected_moe)
    assert loaded is not None
    assert loaded["completed_rows"] == 4
    for k in dims:
        assert torch.equal(loaded["hout_packed"][k], payload["hout_packed"][k])
        assert torch.equal(loaded["hout_diag"][k], payload["hout_diag"][k])
        assert loaded["tok_counts"][k] == payload["tok_counts"][k]
    l_pref, l_st = loaded["moe_accum"][0]
    p_pref, p_st = payload["moe_accum"][0]
    assert l_pref == p_pref
    for tk in (
        "down_packed",
        "down_diag",
        "gate_diag",
        "up_diag",
        "counts",
        "gate_hout",
        "up_hout",
    ):
        assert torch.equal(l_st[tk], p_st[tk])

    # Single-byte flip inside tensor payload data -> rejected, warned, deleted.
    raw = bytearray(ckpt.read_bytes())
    raw[-5] ^= 0xFF
    corrupt_data = tmp_path / "corrupt_data.pt"
    corrupt_data.write_bytes(bytes(raw))
    assert yf._load_partial_ckpt(corrupt_data, meta, dims, expected_moe_layers=expected_moe) is None
    assert not corrupt_data.exists()
    assert "Warning: ignoring partial checkpoint" in capsys.readouterr().err

    # Single-byte flip inside JSON manifest metadata -> rejected, warned, deleted.
    raw2 = bytearray(ckpt.read_bytes())
    hdr_len = struct.unpack("<Q", raw2[:8])[0]
    hdr_obj = json.loads(raw2[8 : 8 + hdr_len].decode("utf-8"))
    hdr_obj["__metadata__"]["yaqa_partial_manifest"] = hdr_obj["__metadata__"][
        "yaqa_partial_manifest"
    ].replace('"completed_rows":4', '"completed_rows":5')
    new_hdr = json.dumps(hdr_obj).encode("utf-8")
    corrupt_meta = tmp_path / "corrupt_meta.pt"
    corrupt_meta.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + raw2[8 + hdr_len :])
    assert yf._load_partial_ckpt(corrupt_meta, meta, dims, expected_moe_layers=expected_moe) is None
    assert not corrupt_meta.exists()
    assert "Warning: ignoring partial checkpoint" in capsys.readouterr().err

    # Truncated file -> rejected, warned, deleted.
    trunc = tmp_path / "trunc.pt"
    trunc.write_bytes(ckpt.read_bytes()[: max(16, ckpt.stat().st_size // 2)])
    assert yf._load_partial_ckpt(trunc, meta, dims, expected_moe_layers=expected_moe) is None
    assert not trunc.exists()
    assert "Warning: ignoring partial checkpoint" in capsys.readouterr().err


def test_async_ckpt_writer_double_buffer_and_sync_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PACK_LLAMA_YAQA_SYNC_CKPT", raising=False)
    torch.manual_seed(9)
    payload, meta, dims, _ = _sample_ckpt_fixture(tmp_path, with_moe=False)
    ckpt = tmp_path / "_yaqa_partial_pass1.pt"

    started = threading.Event()
    release = threading.Event()
    saved_snapshots: list[tuple[int, torch.Tensor]] = []

    def _gated_save(path: Path, snap: dict) -> bool:
        started.set()
        release.wait(timeout=5.0)
        saved_snapshots.append(
            (
                int(snap["meta"]["completed_rows"]),
                snap["hout_packed"]["model.layers.0.q_proj"].clone(),
            )
        )
        return yf._save_partial_ckpt_raw(path, snap)

    writer = yf._AsyncPartialCkptWriter(save_fn=_gated_save)
    try:
        orig_q = payload["hout_packed"]["model.layers.0.q_proj"].clone()
        t0 = time.monotonic()
        assert writer.submit(ckpt, payload)
        dt = time.monotonic() - t0
        assert dt < 0.5  # submit must return immediately without blocking on release event
        assert started.wait(timeout=2.0)

        # Mutate caller tensor in place right after submit(); snapshot must remain immune.
        payload["hout_packed"]["model.layers.0.q_proj"].fill_(999.0)
        payload["meta"]["completed_rows"] = 6
        release.set()
        assert writer.wait()
        assert saved_snapshots[0][0] == 4
        assert torch.equal(saved_snapshots[0][1], orig_q)

        # Second submit reuses pre-allocated double-buffer slots cleanly.
        assert writer.submit(ckpt, payload)
        assert writer.wait()
        st = writer.stats()
        assert st["completed"] == 2
        assert st["sync_writes"] == 0
        assert st["slot_allocs"] >= 1
    finally:
        writer.close()

    # Rollback guard PACK_LLAMA_YAQA_SYNC_CKPT=1 forces legacy sync torch.save format.
    monkeypatch.setenv("PACK_LLAMA_YAQA_SYNC_CKPT", "1")
    legacy_ckpt = tmp_path / "legacy_pass1.pt"
    sync_writer = yf._AsyncPartialCkptWriter()
    try:
        assert sync_writer.submit(legacy_ckpt, payload)
        assert sync_writer.stats()["sync_writes"] == 1
        assert sync_writer.stats()["completed"] == 1
    finally:
        sync_writer.close()
    assert yf_ckpt._sniff_ckpt_format(legacy_ckpt) == "legacy_pt"
    loaded_legacy = yf._load_partial_ckpt(legacy_ckpt, meta, dims)
    assert loaded_legacy is not None
    assert loaded_legacy["completed_rows"] == 6


def _ref_nonzero_moe_pullback(
    *,
    g_mlp: torch.Tensor,
    x_mlp: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    down_weights: list[torch.Tensor] | torch.Tensor,
    gate_weights: list[torch.Tensor] | torch.Tensor | None,
    up_weights: list[torch.Tensor] | torch.Tensor | None,
    num_experts: int,
    intermediate_size: int,
    weight_layout: str,
    full_gu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    gate_diag = torch.zeros((num_experts, intermediate_size), dtype=torch.float32)
    up_diag = torch.zeros((num_experts, intermediate_size), dtype=torch.float32)
    counts = torch.zeros((num_experts,), dtype=torch.long)
    gate_hout = (
        torch.zeros((num_experts, intermediate_size, intermediate_size), dtype=torch.float32)
        if full_gu
        else None
    )
    up_hout = (
        torch.zeros((num_experts, intermediate_size, intermediate_size), dtype=torch.float32)
        if full_gu
        else None
    )
    for e in range(num_experts):
        tok_idx, slot_idx = torch.nonzero(topk_idx == e, as_tuple=True)
        n_e = int(tok_idx.numel())
        if n_e == 0:
            continue
        g_e = g_mlp.index_select(0, tok_idx)
        r_e = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
        w_down = yf_moe._get_expert_matrix(down_weights, e, layout=weight_layout).float()
        g_h = r_e * (g_e @ w_down)
        if gate_weights is not None and up_weights is not None:
            x_e = x_mlp.index_select(0, tok_idx)
            w_gate = yf_moe._get_expert_matrix(gate_weights, e, layout=weight_layout).float()
            w_up = yf_moe._get_expert_matrix(up_weights, e, layout=weight_layout).float()
            u_e = x_e @ w_gate.T
            v_e = x_e @ w_up.T
            sig = torch.sigmoid(u_e)
            g_gate = g_h * (sig * (1.0 + u_e * (1.0 - sig))) * v_e
            g_up = g_h * (u_e * sig)
        else:
            g_gate = g_h
            g_up = g_h
        gate_diag[e].add_(g_gate.square().sum(dim=0))
        up_diag[e].add_(g_up.square().sum(dim=0))
        counts[e] += n_e
        if gate_hout is not None and up_hout is not None:
            gate_hout[e].add_(g_gate.T @ g_gate)
            up_hout[e].add_(g_up.T @ g_up)
    return gate_diag, up_diag, counts, gate_hout, up_hout


@pytest.mark.parametrize("layout", ["out_in", "in_out"])
@pytest.mark.parametrize("with_gu", [True, False])
def test_vectorized_argsort_moe_hout_matches_nonzero_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, with_gu: bool
) -> None:
    torch.manual_seed(314)
    n_exp, hidden_d, inter_m, n_tok, top_k = 8, 16, 12, 37, 3
    g_mlp = torch.randn((n_tok, hidden_d), dtype=torch.float32)
    x_mlp = torch.randn((n_tok, hidden_d), dtype=torch.float32)
    # Include cold experts (6, 7), skewed routing, and invalid expert IDs (-1, n_exp).
    topk_idx = torch.randint(0, n_exp - 2, (n_tok, top_k), dtype=torch.long)
    topk_idx[0, 0] = -1
    topk_idx[3, 1] = n_exp
    topk_weights = torch.rand((n_tok, top_k), dtype=torch.float32) + 0.1

    if layout == "out_in":
        down_w = [torch.randn((hidden_d, inter_m)) * 0.2 for _ in range(n_exp)]
        gate_w = [torch.randn((inter_m, hidden_d)) * 0.2 for _ in range(n_exp)] if with_gu else None
        up_w = [torch.randn((inter_m, hidden_d)) * 0.2 for _ in range(n_exp)] if with_gu else None
    else:
        down_w = [torch.randn((inter_m, hidden_d)) * 0.2 for _ in range(n_exp)]
        gate_w = [torch.randn((hidden_d, inter_m)) * 0.2 for _ in range(n_exp)] if with_gu else None
        up_w = [torch.randn((hidden_d, inter_m)) * 0.2 for _ in range(n_exp)] if with_gu else None

    ref_gd, ref_ud, ref_c, ref_gh, ref_uh = _ref_nonzero_moe_pullback(
        g_mlp=g_mlp,
        x_mlp=x_mlp,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        down_weights=down_w,
        gate_weights=gate_w,
        up_weights=up_w,
        num_experts=n_exp,
        intermediate_size=inter_m,
        weight_layout=layout,
        full_gu=True,
    )

    # Ensure torch.nonzero is never called inside vectorized collect_routed_moe_hout.
    def _forbid_nonzero(*_a, **_kw):
        raise AssertionError("collect_routed_moe_hout must use argsort bucketing, not nonzero")

    monkeypatch.setattr(torch, "nonzero", _forbid_nonzero)
    res = yf.collect_routed_moe_hout(
        tmp_path,
        0,
        key_prefix="model",
        g_mlp=g_mlp,
        num_experts=n_exp,
        intermediate_size=inter_m,
        x_mlp=x_mlp,
        topk_idx=topk_idx,
        topk_weights=topk_weights,
        down_weights=down_w,
        gate_weights=gate_w,
        up_weights=up_w,
        expert_gateup_full_hout=True,
        finalize=False,
        weight_layout=layout,
    )
    st = res["state"]
    assert torch.equal(st["counts"], ref_c)
    assert torch.allclose(st["gate_diag"], ref_gd, rtol=1e-6, atol=1e-6)
    assert torch.allclose(st["up_diag"], ref_ud, rtol=1e-6, atol=1e-6)
    assert ref_gh is not None and ref_uh is not None
    assert torch.allclose(st["gate_hout"], ref_gh, rtol=1e-6, atol=1e-6)
    assert torch.allclose(st["up_hout"], ref_uh, rtol=1e-6, atol=1e-6)


def test_should_stream_yaqa_layers_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard = tmp_path / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"\x00" * 1000)

    monkeypatch.delenv("PACK_LLAMA_YAQA_STREAM_LAYERS", raising=False)
    assert not yf.should_stream_yaqa_layers(tmp_path, avail_ram_bytes=2000, ram_fraction=0.8)
    assert yf.should_stream_yaqa_layers(tmp_path, avail_ram_bytes=1200, ram_fraction=0.8)

    monkeypatch.setenv("PACK_LLAMA_YAQA_STREAM_LAYERS", "1")
    assert yf.should_stream_yaqa_layers(tmp_path, avail_ram_bytes=10**9)
    monkeypatch.setenv("PACK_LLAMA_YAQA_STREAM_LAYERS", "0")
    assert not yf.should_stream_yaqa_layers(tmp_path, avail_ram_bytes=100)


@pytest.mark.parametrize("force_spill", [False, True])
def test_batch_over_layer_streaming_exact_parity_and_single_layer_residency(
    tmp_path: Path, force_spill: bool
) -> None:
    torch.manual_seed(77)
    vocab, hidden, n_layers, n_rows, seq_len = 24, 16, 3, 5, 6

    class _Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = torch.nn.Linear(hidden, hidden, bias=False)
            self.down = torch.nn.Linear(hidden, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.down(torch.nn.functional.gelu(self.up(x)))

    emb = torch.nn.Embedding(vocab, hidden)
    block_list = [_Block() for _ in range(n_layers)]
    layers = torch.nn.ModuleList(block_list)
    head = torch.nn.Linear(hidden, vocab, bias=False)
    cal_rows = [torch.randint(0, vocab, (1, seq_len), dtype=torch.long) for _ in range(n_rows)]
    grad_targets = [torch.randn((1, seq_len, vocab), dtype=torch.float32) for _ in range(n_rows)]

    # Reference full-model autograd Hessians.
    ref_accum: dict[str, list[torch.Tensor]] = {}
    for l_idx, lyr in enumerate(block_list):
        for s_name, mod in (("up", lyr.up), ("down", lyr.down)):
            key = f"model.layers.{l_idx}.{s_name}"
            ref_accum[key] = []

            def _mk(k=key):
                def _fwd(_m, _i, out):
                    out.register_hook(
                        lambda g: ref_accum[k].append(g.detach().reshape(-1, hidden).clone())
                    )

                return _fwd

            mod.register_forward_hook(_mk())

    for r_idx, row in enumerate(cal_rows):
        h = emb(row)
        for lyr in block_list:
            h = lyr(h)
        logits = head(h)
        logits.backward(grad_targets[r_idx])

    # Clear hooks on layers before running batch-over-layer streaming.
    for lyr in block_list:
        for mod in (lyr.up, lyr.down):
            mod._forward_hooks.clear()

    resident: set[int] = set()
    peak_resident = 0
    load_counts = [0] * n_layers

    def _load(l_idx: int) -> torch.nn.Module:
        nonlocal peak_resident
        resident.add(l_idx)
        peak_resident = max(peak_resident, len(resident))
        load_counts[l_idx] += 1
        return layers[l_idx]

    def _unload(l_idx: int, _mod: torch.nn.Module) -> None:
        resident.discard(l_idx)

    def _head_grad(h_cpu: torch.Tensor, r_idx: int, _k: int) -> torch.Tensor:
        h_in = h_cpu.detach().requires_grad_(True)
        logits = head(h_in)
        logits.backward(grad_targets[r_idx])
        assert h_in.grad is not None
        return h_in.grad.detach()

    out_dir = tmp_path / ("spill_out" if force_spill else "ram_out")
    saved = yf.collect_yaqa_batch_over_layer(
        num_layers=n_layers,
        cal_rows=cal_rows,
        out_dir=out_dir,
        embed_fn=lambda row: emb(row),
        load_layer_fn=_load,
        unload_layer_fn=_unload,
        lm_head_grad_fn=_head_grad,
        find_layer_targets_fn=lambda l_idx, m: {
            f"model.layers.{l_idx}.up": block_list[l_idx].up,
            f"model.layers.{l_idx}.down": block_list[l_idx].down,
        },
        compute_device="cpu",
        samples=1,
        resume=False,
        max_act_ram_bytes=1 if force_spill else 1024**3,
    )

    assert saved == n_layers * 2
    assert peak_resident == 1
    assert load_counts == [2] * n_layers  # exactly 1 fwd + 1 bwd per layer, independent of n_rows=5
    assert not (out_dir / "_yaqa_stream_acts").exists()

    for key, grads in ref_accum.items():
        g_all = torch.cat(grads, dim=0)
        exp_h = (g_all.T @ g_all) / float(g_all.shape[0])
        got = load_file(str(out_dir / f"{key}.safetensors"), device="cpu")
        unpacked = unpack_sym_fast(got["hout"], hidden, torch.device("cpu"))
        assert torch.allclose(unpacked, exp_h, rtol=1e-5, atol=1e-5)
        assert torch.allclose(got["hout_diag"], exp_h.diagonal(), rtol=1e-5, atol=1e-5)
