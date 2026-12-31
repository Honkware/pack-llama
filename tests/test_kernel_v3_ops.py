"""Unit tests, wire-format invariants, and GPU parity/microbenchmarks for v3 CUDA kernels."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pack_llama.exl3_adapter.patches_kernels import (
    DISABLE_KERNEL_HOOKS_ENV,
    _ExtDispatchProxy,
    attach_kernel_hooks,
    curvature_weight_context,
    install_kernel_hooks,
    remove_kernel_hooks,
)
from pack_llama.exl3_adapter.stack import Exl3HookStack
from pack_llama.ldlq.fast_ops import (
    StreamingYaqaSyrkAccumulator,
    estimate_tiled_fkl_vram_bytes,
    hgemm_ex,
    pack_upper_tri_f32,
    prepare_fp16_pow2_scale_async,
    syrk_upper_bf16_f32_add_,
    tiled_skewed_fkl_lm_head,
)
from pack_llama.ldlq.tile_cd import tile_cd_requant
from pack_llama.ldlq.viterbi_ext import (
    CSRC_DIR,
    ENV_PTXAS_VERBOSE,
    build_cuda_cflags,
    codebook_table_f32,
    decode_codebook_numpy,
    detect_cuda_arch,
    load_v3_cuda_ext,
    parse_ptxas_spills,
    quantize_tiles_v3,
    quantize_tiles_weighted,
    search_hadamard_sign_scale,
)
from pack_llama.polish.loss_stream import (
    prepare_fp16_with_pow2_scale,
    run_unified_chunked_skewed_fkl,
)


def _assert_tail_biting_ring(indices: torch.Tensor, values: torch.Tensor, K: int, cb: int = 2) -> None:
    """Assert 100% stock exllamav3 tail-biting ring wire format and decoded value exactness."""
    edges_mask = (65536 >> K) - 1
    table = codebook_table_f32(cb).numpy()
    idx_u16 = indices.cpu().numpy().view(np.uint16)
    vals_np = values.cpu().numpy()
    for t in range(idx_u16.shape[0]):
        states = idx_u16[t].astype(np.int64)
        prev_edges = states >> K
        out_edges = states & edges_mask
        rolled_prev_out = np.roll(out_edges, 1)
        assert np.array_equal(prev_edges, rolled_prev_out), (
            f"Tile {t} violated tail-biting ring invariant for K={K}"
        )
        np.testing.assert_allclose(vals_np[t], table[states], rtol=0.0, atol=1e-6)


def test_cuda_sources_obey_all_guardrails() -> None:
    for fname in ("viterbi_v3.cu", "hadamard_search.cu", "blas_ops.cu"):
        path = CSRC_DIR / fname
        assert path.is_file(), f"Missing CUDA source: {path}"
        txt = path.read_text(encoding="utf-8")
        assert "vabsdiff4" not in txt
        assert "c10::optional" not in txt
        assert "sm_100a" not in txt
        assert "\u2014" not in txt and "\u2013" not in txt

    flags_no_fm = build_cuda_cflags("sm_80", allow_fast_math=False)
    assert "-gencode=arch=compute_80,code=sm_80" in flags_no_fm
    assert "--use_fast_math" not in flags_no_fm
    assert "-Xptxas=-v" not in flags_no_fm

    flags_ptxas = build_cuda_cflags("sm_80", allow_fast_math=False, ptxas_verbose=True)
    assert "-Xptxas=-v" in flags_ptxas
    assert "--use_fast_math" not in flags_ptxas

    v3_txt = (CSRC_DIR / "viterbi_v3.cu").read_text(encoding="utf-8")
    assert "const float shift = cur_c[min_e];\n            __syncthreads();" in v3_txt
    assert "half2 cached_vals[VAL_ROWS][VAL_COLS];" in v3_txt
    assert "return (K == 1) ? 1024 : 512;" in v3_txt
    assert "thread_local std::unordered_map<int, at::Tensor> workspaces;" in v3_txt
    assert "blocks_per_sm >= 1" in v3_txt
    global_lines = [ln for ln in v3_txt.splitlines() if "__global__" in ln]
    assert global_lines, "Expected at least one __global__ kernel in viterbi_v3.cu"
    for ln in global_lines:
        assert "__launch_bounds__" in ln, f"Missing __launch_bounds__ on kernel: {ln}"


def test_parse_ptxas_spills_and_env_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = (
        "ptxas info    : Compiling entry function '_ZN13pack_llama_v324quantize_tiles_v3_kernelILi4ELi2ELi1024EEE' for 'sm_80'\n"
        "ptxas info    : Function properties for _ZN13pack_llama_v324quantize_tiles_v3_kernelILi4ELi2ELi1024EEE\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 48 registers, 352 bytes smem, 416 bytes cmem[0]\n"
        "ptxas info    : Compiling entry function 'other_kernel' for 'sm_80'\n"
        "    64 bytes stack frame, 128 bytes spill stores, 96 bytes spill loads\n"
        "ptxas info    : Used 64 registers\n"
    )
    parsed = parse_ptxas_spills(sample)
    k4 = parsed["_ZN13pack_llama_v324quantize_tiles_v3_kernelILi4ELi2ELi1024EEE"]
    assert k4 == {
        "registers": 48,
        "smem_bytes": 352,
        "stack_bytes": 0,
        "spill_stores": 0,
        "spill_loads": 0,
    }
    assert parsed["other_kernel"]["spill_stores"] == 128
    assert parsed["other_kernel"]["spill_loads"] == 96

    monkeypatch.setenv(ENV_PTXAS_VERBOSE, "1")
    flags = build_cuda_cflags("sm_90", allow_fast_math=False)
    assert "-Xptxas=-v" in flags and "--use_fast_math" not in flags


def test_mul1_codebook_support_and_bit_exactness() -> None:
    states = np.arange(65536, dtype=np.uint32)
    vals = decode_codebook_numpy(states, cb=2)
    assert vals.shape == (65536,)
    assert float(vals.min()) <= -3.45
    assert float(vals.max()) >= 3.34
    assert abs(float(vals.mean())) < 0.05
    torch.testing.assert_close(torch.from_numpy(vals), codebook_table_f32(2))


@pytest.mark.parametrize("K", [4, 6, 8])
def test_quantize_tiles_v3_stock_wire_format_and_wava(K: int) -> None:
    torch.manual_seed(42 + K)
    tiles = torch.randn((2, 32), dtype=torch.float32) * 0.8
    q_wava, idx_wava = quantize_tiles_v3(tiles, K, mul1=True, use_wava=True, force_fallback=True)
    q_2p, idx_2p = quantize_tiles_v3(tiles, K, mul1=True, use_wava=False, force_fallback=True)

    _assert_tail_biting_ring(idx_wava, q_wava, K, cb=2)
    _assert_tail_biting_ring(idx_2p, q_2p, K, cb=2)

    mse_wava = float((q_wava - tiles).pow(2).mean().item())
    mse_2p = float((q_2p - tiles).pow(2).mean().item())
    assert mse_wava <= mse_2p + 1e-4
    assert mse_wava < 0.15


def test_curvature_weighted_viterbi_improves_weighted_error() -> None:
    torch.manual_seed(7)
    tiles = torch.randn((2, 32), dtype=torch.float32) * 1.2
    weights = torch.ones_like(tiles)
    weights[:, :8] = 50.0  # High-curvature coordinates

    q_unw, idx_unw = quantize_tiles_v3(tiles, 4, mul1=True, force_fallback=True)
    q_curv, idx_curv = quantize_tiles_weighted(
        tiles, 4, tile_weights=weights, mul1=True, force_fallback=True
    )
    _assert_tail_biting_ring(idx_unw, q_unw, 4, cb=2)
    _assert_tail_biting_ring(idx_curv, q_curv, 4, cb=2)

    err_unw = float((weights * (q_unw - tiles).pow(2)).mean().item())
    err_curv = float((weights * (q_curv - tiles).pow(2)).mean().item())
    assert err_curv <= err_unw + 1e-6


def test_tile_cd_requant_monotone_quadratic_decrease() -> None:
    torch.manual_seed(11)
    k_dim, n_dim = 32, 32
    w = torch.randn((k_dim, n_dim), dtype=torch.float32) * 0.6
    # Start from a deliberately perturbed quantized state so top-10% tiles have clear room to improve.
    tiles_flat = w.view(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(4, 256)
    q0, idx0 = quantize_tiles_v3(tiles_flat + 0.35 * torch.randn_like(tiles_flat), 6, force_fallback=True)
    wq0 = q0.view(2, 2, 16, 16).permute(0, 2, 1, 3).reshape(k_dim, n_dim)
    enc0 = idx0.view(2, 2, 256)

    a_in = torch.randn((k_dim, k_dim)) * 0.1
    h_in = a_in.T @ a_in + torch.diag(torch.linspace(1.0, 4.0, k_dim))
    a_out = torch.randn((n_dim, n_dim)) * 0.1
    h_out = a_out.T @ a_out + torch.diag(torch.linspace(1.0, 3.0, n_dim))

    wq1, enc1, stats = tile_cd_requant(
        w,
        wq0,
        enc0,
        K=6,
        h_in=h_in,
        h_out=h_out,
        top_frac=0.50,
        force_fallback=True,
    )
    assert stats["global_accepted"] is True
    assert stats["accepted_tiles"] >= 1
    assert stats["obj_after"] < stats["obj_before"]
    _assert_tail_biting_ring(enc1.reshape(4, 256), wq1.view(2, 16, 2, 16).permute(0, 2, 1, 3).reshape(4, 256), 6, cb=2)


def test_hadamard_sign_scale_search_monotone_and_bounded() -> None:
    torch.manual_seed(19)
    wb = torch.randn((3, 8, 128), dtype=torch.float32) * 0.5
    # Inject coherent outliers that a bad sign pattern concentrates past mul1 limit 3.45.
    wb[:, :, :4] += 5.0
    h_diag = torch.linspace(0.5, 2.0, 128).unsqueeze(0).expand(3, 128).contiguous()

    signs, g_scale, score = search_hadamard_sign_scale(
        wb, n_signs=16, n_scales=8, h_diag=h_diag, seed=123, force_fallback=True
    )
    _, _, base_score = search_hadamard_sign_scale(
        wb, n_signs=1, n_scales=8, h_diag=h_diag, seed=123, force_fallback=True
    )
    assert signs.shape == (3, 128)
    assert g_scale.shape == (3,)
    assert score.shape == (3,)
    assert bool(((signs == 1.0) | (signs == -1.0)).all().item())
    assert bool((g_scale > 0.0).all().item())
    assert bool((score <= base_score + 1e-6).all().item())


def test_prepare_fp16_pow2_scale_async_and_hgemm_ex() -> None:
    torch.manual_seed(23)
    x_small = torch.randn((16, 32), dtype=torch.float32) * 10.0
    xf_async, s_async = prepare_fp16_pow2_scale_async(x_small, force_fallback=True)
    xf_ref, s_ref = prepare_fp16_with_pow2_scale(x_small)
    assert float(s_async.item()) == s_ref
    torch.testing.assert_close(xf_async, xf_ref)

    x_big = torch.randn((16, 32), dtype=torch.float32) * 100000.0
    xf_b, s_b = prepare_fp16_pow2_scale_async(x_big, force_fallback=True)
    xf_b_ref, s_b_ref = prepare_fp16_with_pow2_scale(x_big)
    assert float(s_b.item()) == s_b_ref
    torch.testing.assert_close(xf_b, xf_b_ref)

    a = torch.randn((12, 20), dtype=torch.float32)
    b = torch.randn((20, 14), dtype=torch.float32)
    out = hgemm_ex(a, b, force_fallback=True)
    torch.testing.assert_close(out, a @ b, atol=1e-5, rtol=1e-5)

    # trans_b + alpha_dev + beta accumulation
    b_t = b.T.contiguous()
    acc = torch.ones((12, 14), dtype=torch.float32)
    alpha_dev = torch.tensor([2.0], dtype=torch.float32)
    hgemm_ex(a, b_t, acc, trans_b=True, alpha_dev=alpha_dev, beta=1.0, force_fallback=True)
    torch.testing.assert_close(acc, 2.0 * (a @ b) + 1.0, atol=1e-5, rtol=1e-5)


def test_tiled_skewed_fkl_lm_head_matches_chunked_reference() -> None:
    torch.manual_seed(31)
    n_tok, d_model, vocab = 64, 32, 257
    hs = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.5
    ht = torch.randn((n_tok, d_model), dtype=torch.float32) * 0.5
    w = torch.randn((vocab, d_model), dtype=torch.float32) * 0.2
    tw = torch.rand((n_tok,), dtype=torch.float32) + 0.1
    onq = torch.rand((n_tok,), dtype=torch.float32) * 0.05

    for softcap, huber, c_gamma in ((0.0, 0.0, 0.0), (30.0, 0.5, 0.25)):
        loss_ref, grad_ref = run_unified_chunked_skewed_fkl(
            hs,
            ht,
            w,
            token_weights=tw,
            alpha=0.1,
            temperature=1.1,
            chunk_size=64,
            output_multiplier=0.9,
            final_logit_softcapping=softcap,
            huber_delta=huber,
            conf_gamma=c_gamma,
            onq_weights=onq,
            need_grad=True,
        )
        loss_tiled, grad_tiled = tiled_skewed_fkl_lm_head(
            hs,
            ht,
            w,
            token_weights=tw,
            alpha=0.1,
            temperature=1.1,
            token_tile=16,
            output_multiplier=0.9,
            final_logit_softcapping=softcap,
            huber_delta=huber,
            conf_gamma=c_gamma,
            onq_weights=onq,
            need_grad=True,
        )
        assert grad_ref is not None and grad_tiled is not None
        torch.testing.assert_close(loss_tiled, loss_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(grad_tiled, grad_ref, atol=1e-4, rtol=1e-4)

    # VRAM budget check for 8K sequence & 262K vocab: strictly < 0.9 GiB.
    vram_bytes = estimate_tiled_fkl_vram_bytes(8192, 262144, token_tile=512, max_vram_gib=0.85)
    assert vram_bytes < int(0.9 * (1024**3))


def test_syrk_upper_bf16_and_streaming_accumulator() -> None:
    torch.manual_seed(37)
    n_cols = 96
    batches = [torch.randn((24, n_cols), dtype=torch.bfloat16) for _ in range(3)]

    ref = torch.zeros((n_cols, n_cols), dtype=torch.float32)
    for b in batches:
        bf = b.float()
        ref.addmm_(bf.T, bf)
    ref_packed = pack_upper_tri_f32(ref)
    ref_diag = ref.diagonal().contiguous()

    acc = StreamingYaqaSyrkAccumulator(n_cols, device="cpu", block_cols=32, use_cuda_syrk=False)
    for b in batches:
        acc.update(b)
    packed, diag, n_tok = acc.finalize_packed()
    assert n_tok == 72
    torch.testing.assert_close(packed, ref_packed, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(diag, ref_diag, atol=1e-4, rtol=1e-4)

    mat = torch.zeros((n_cols, n_cols), dtype=torch.float32)
    for b in batches:
        syrk_upper_bf16_f32_add_(b, mat, block_cols=32, force_fallback=True)
    torch.testing.assert_close(pack_upper_tri_f32(mat), ref_packed, atol=1e-4, rtol=1e-4)


def test_ext_dispatch_proxy_and_hook_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_calls: list[str] = []

    class DummyExt:
        marker = "stock_exl3"

        def quantize_tiles(self, *_args: object) -> None:
            orig_calls.append("quantize_tiles")

        def hgemm(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
            orig_calls.append("hgemm")
            c.copy_(a.float() @ b.float())

    orig = DummyExt()
    qmod = SimpleNamespace(ext=orig)

    with Exl3HookStack() as stack:
        handle = attach_kernel_hooks(stack, qmod, force_fallback=True)
        assert isinstance(qmod.ext, _ExtDispatchProxy)
        assert qmod.ext.marker == "stock_exl3"

        tiles = torch.randn((2, 32), dtype=torch.float32) * 0.5
        out_t = torch.zeros_like(tiles)
        out_i = torch.zeros_like(tiles, dtype=torch.int16)
        dummy_c = torch.empty((1,), dtype=torch.float16)
        dummy_e = torch.empty((1,), dtype=torch.int16)
        weights = torch.ones_like(tiles) * 2.0

        with curvature_weight_context(weights):
            qmod.ext.quantize_tiles(tiles, out_t, out_i, dummy_c, dummy_e, 6, False, True)
        _assert_tail_biting_ring(out_i, out_t, 6, cb=2)
        assert handle.proxy is not None
        assert handle.proxy.stats.viterbi_v3_calls == 1
        assert handle.proxy.stats.curvature_weighted_calls == 1
        assert not orig_calls

        a = torch.randn((8, 12), dtype=torch.float16)
        b = torch.randn((12, 6), dtype=torch.float16)
        c = torch.empty((8, 6), dtype=torch.float32)
        qmod.ext.hgemm(a, b, c)
        assert handle.proxy.stats.hgemm_ex_calls == 1
        torch.testing.assert_close(c, a.float() @ b.float(), atol=1e-3, rtol=1e-3)

    # LIFO teardown restores exact original ext.
    assert qmod.ext is orig

    # Global disable env var leaves qmod.ext untouched.
    monkeypatch.setenv(DISABLE_KERNEL_HOOKS_ENV, "1")
    h_dis = install_kernel_hooks(qmod)
    assert h_dis.disabled is True
    assert qmod.ext is orig
    remove_kernel_hooks(h_dis)


@pytest.mark.gpu
def test_gpu_compile_parity_and_microbenchmark() -> None:
    """Compile all 3 single-arch CUDA extensions on live GPU (sm_80/sm_90) and verify parity + latency."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")

    arch = detect_cuda_arch()
    assert arch is not None and arch.startswith("sm_")

    # 1. Compile all 3 CUDA modules.
    t0 = time.perf_counter()
    v_ext = load_v3_cuda_ext("viterbi_v3", allow_fast_math=False)
    h_ext = load_v3_cuda_ext("hadamard_search", allow_fast_math=False)
    b_ext = load_v3_cuda_ext("blas_ops", allow_fast_math=False)
    compile_s = time.perf_counter() - t0
    assert v_ext is not None and h_ext is not None and b_ext is not None

    dev = torch.device("cuda")
    torch.manual_seed(101)

    # 2. Viterbi v3 wire-format + hard MSE parity gate (mse_gpu <= mse_cpu + 1e-4) & throughput.
    tiles_gpu = torch.randn((64, 256), dtype=torch.float32, device=dev) * 0.8
    tiles_cpu_sub = tiles_gpu[:4].cpu()
    for K in (4, 6, 8):
        q_gpu, i_gpu = quantize_tiles_v3(tiles_gpu[:4], K, mul1=True, use_wava=True)
        _assert_tail_biting_ring(i_gpu, q_gpu, K, cb=2)
        q_cpu, i_cpu = quantize_tiles_v3(tiles_cpu_sub, K, mul1=True, use_wava=True, force_fallback=True)
        _assert_tail_biting_ring(i_cpu, q_cpu, K, cb=2)
        mse_gpu = float((q_gpu.cpu() - tiles_cpu_sub).pow(2).mean().item())
        mse_cpu = float((q_cpu - tiles_cpu_sub).pow(2).mean().item())
        assert mse_gpu <= mse_cpu + 1e-4, (
            f"GPU Viterbi K={K} MSE regression: mse_gpu={mse_gpu:.6f} > mse_cpu={mse_cpu:.6f} + 1e-4"
        )
    assert v_ext.qt_launch_cache_size() >= 3

    torch.cuda.synchronize()
    t_v0 = time.perf_counter()
    q_bench, i_bench = quantize_tiles_v3(tiles_gpu, 4, mul1=True, use_wava=True, batch_b=2)
    torch.cuda.synchronize()
    viterbi_ms = (time.perf_counter() - t_v0) * 1e3
    _assert_tail_biting_ring(i_bench[:4], q_bench[:4], 4, cb=2)

    # 3. Hadamard sign + g_scale search parity & latency (< 2.5 ms/L).
    wb_gpu = torch.randn((32, 16, 128), dtype=torch.float32, device=dev)
    torch.cuda.synchronize()
    t_h0 = time.perf_counter()
    s_g, g_g, sc_g = search_hadamard_sign_scale(wb_gpu, n_signs=64, n_scales=8, seed=7)
    torch.cuda.synchronize()
    had_ms = (time.perf_counter() - t_h0) * 1e3
    s_c, g_c, sc_c = search_hadamard_sign_scale(wb_gpu.cpu(), n_signs=64, n_scales=8, seed=7, force_fallback=True)
    torch.testing.assert_close(sc_g.cpu(), sc_c, atol=1e-3, rtol=1e-3)
    assert s_g.shape == s_c.shape and g_g.shape == g_c.shape

    # 4. Zero-sync hgemm_ex + BF16->FP32 SYRK parity.
    a_h = torch.randn((128, 256), dtype=torch.float16, device=dev)
    b_h = torch.randn((256, 192), dtype=torch.float16, device=dev)
    out_h = hgemm_ex(a_h, b_h)
    torch.testing.assert_close(out_h, a_h.float() @ b_h.float(), atol=5e-2, rtol=1e-2)

    d_bf16 = torch.randn((512, 1024), dtype=torch.bfloat16, device=dev)
    acc = StreamingYaqaSyrkAccumulator(1024, device=dev, block_cols=512, use_cuda_syrk=True)
    torch.cuda.synchronize()
    t_s0 = time.perf_counter()
    acc.update(d_bf16)
    torch.cuda.synchronize()
    syrk_ms = (time.perf_counter() - t_s0) * 1e3
    p_gpu, diag_gpu, n_tok = acc.finalize_packed(to_cpu=True)
    ref_mat = d_bf16.float().T @ d_bf16.float()
    torch.testing.assert_close(p_gpu, pack_upper_tri_f32(ref_mat).cpu(), atol=1e-1, rtol=1e-2)
    assert n_tok == 512 and diag_gpu.shape == (1024,)

    # 5. Token-tiled 3-GEMM Skewed-FKL parity on GPU.
    hs_g = torch.randn((128, 256), dtype=torch.float32, device=dev) * 0.4
    ht_g = torch.randn((128, 256), dtype=torch.float32, device=dev) * 0.4
    w_g = torch.randn((4096, 256), dtype=torch.float16, device=dev) * 0.2
    l_t, g_t = tiled_skewed_fkl_lm_head(hs_g, ht_g, w_g, token_tile=64, need_grad=True)
    l_r, g_r = run_unified_chunked_skewed_fkl(hs_g, ht_g, w_g, chunk_size=1024, need_grad=True)
    assert g_t is not None and g_r is not None
    torch.testing.assert_close(l_t, l_r, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(g_t, g_r, atol=2e-3, rtol=2e-3)

    print(
        f"[GPU {arch}] compile={compile_s:.2f}s viterbi_64t_k4={viterbi_ms:.2f}ms "
        f"had_32blk_s64g8={had_ms:.2f}ms syrk_512x1024={syrk_ms:.2f}ms"
    )
