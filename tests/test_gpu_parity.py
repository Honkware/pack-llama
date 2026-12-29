"""CUDA parity and safety tests (auto-skipped on CPU-only machines)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pack_llama.encode.kron import refit_scales_kronecker_batch_fp16, refit_scales_kronecker_fp16
from pack_llama.exl3_adapter.stack import Exl3HookStack
from pack_llama.ldlq.ext_kernels import verify_cuda_patch
from pack_llama.ldlq.ribbon_2s import ribbon_ldlq_2hess

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU"),
]


def test_gpu_kron_refit_batched_vs_single_signed_scales() -> None:
    gen = torch.Generator(device="cuda").manual_seed(42)
    bsz, k_dim, n_dim = 4, 64, 48
    w_b = torch.randn((bsz, k_dim, n_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.2
    row_scale = torch.linspace(0.75, 1.35, k_dim, device="cuda").view(1, k_dim, 1)
    col_scale = torch.linspace(1.25, 0.70, n_dim, device="cuda").view(1, 1, n_dim)
    noise = (
        torch.randn((bsz, k_dim, n_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.02
    )
    q_b = w_b * row_scale * col_scale + noise

    a_h = torch.randn((k_dim, k_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.05
    h_in = a_h @ a_h.T + torch.eye(k_dim, device="cuda", dtype=torch.float32)
    h_out = torch.linspace(0.5, 2.0, n_dim, device="cuda", dtype=torch.float32)

    su_sign = torch.where(
        torch.randint(0, 2, (bsz, k_dim), generator=gen, device="cuda") == 0,
        -1.0,
        1.0,
    ).to(torch.float32)
    sv_sign = torch.where(
        torch.randint(0, 2, (bsz, n_dim), generator=gen, device="cuda") == 0,
        -1.0,
        1.0,
    ).to(torch.float32)

    su_b = su_sign * (0.9 + 0.2 * torch.rand((bsz, k_dim), generator=gen, device="cuda"))
    sv_b = sv_sign * (0.9 + 0.2 * torch.rand((bsz, n_dim), generator=gen, device="cuda"))
    h_out_b = h_out.unsqueeze(0).expand(bsz, n_dim).contiguous()

    su_out_b, sv_out_b, init_b, best_b, _ = refit_scales_kronecker_batch_fp16(
        w_b.clone(),
        q_b.clone(),
        h_in.unsqueeze(0).expand(bsz, k_dim, k_dim).contiguous(),
        h_out_b.clone(),
        su_b.clone(),
        sv_b.clone(),
        rounds=2,
    )
    assert torch.isfinite(su_out_b).all() and torch.isfinite(sv_out_b).all()

    for i in range(bsz):
        su_s, sv_s, _init_s, best_s, _ = refit_scales_kronecker_fp16(
            w_b[i].clone(),
            q_b[i].clone(),
            h_in.clone(),
            h_out.clone(),
            su_b[i].clone(),
            sv_b[i].clone(),
            rounds=2,
            return_losses=True,
        )
        assert best_b[i] <= init_b[i] * (1.0 + 1e-5)
        assert best_s <= _init_s * (1.0 + 1e-5)
        torch.testing.assert_close(su_out_b[i].float(), su_s.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(sv_out_b[i].float(), sv_s.float(), atol=1e-2, rtol=1e-2)


def _reference_stock_ldlq_2hess_cuda(
    weight: torch.Tensor,
    l_in: torch.Tensor,
    l_out: torch.Tensor,
    quant_mod: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = l_in.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    lk = l_in.clone()
    lk.diagonal().fill_(1.0)
    ln = l_out.clone()
    ln.diagonal().fill_(1.0)
    acc = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
    w4 = weight.view(tiles_k, 16, tiles_n, 16)
    q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    f4 = acc.view(tiles_k, 16, tiles_n, 16)
    perm = quant_mod.tensor_core_perm(device)
    perm_i = quant_mod.tensor_core_perm_i(device)
    ar16 = torch.arange(16, device=device)
    steps = tiles_k + tiles_n - 1
    for s in range(steps - 1, -1, -1):
        a = torch.arange(max(0, s - (tiles_n - 1)), min(tiles_k - 1, s) + 1, device=device)
        c = s - a
        tiles = (w4[a, :, c, :] + f4[a, :, c, :]).reshape(-1, 256)
        quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), {})
        quant_w = quant_w[:, perm_i].view(-1, 16, 16)
        q4[a, :, c, :] = quant_w
        encoded[a, c] = quant_i
        if s > 0:
            de = w4[a, :, c, :] - quant_w
            rows = (a.unsqueeze(1) * 16 + ar16).flatten()
            cols = c.unsqueeze(1) * 16 + ar16
            k_hi = int(a.max().item()) * 16 + 16
            n_hi = int(c.max().item()) * 16 + 16
            right = torch.bmm(de, ln[cols][:, :, :n_hi])
            acc[:k_hi, :n_hi].addmm_(lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return weight_q, encoded


def _make_block_ldl_cuda(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    mat = torch.tril(torch.randn((n, n), generator=g, device="cuda", dtype=torch.float32) * 0.05)
    m = n // 16
    mb = mat.view(m, 16, m, 16).permute(0, 2, 1, 3)
    dr = torch.arange(m, device="cuda")
    mb[dr, dr] = 0.0
    return mat.contiguous()


def test_gpu_ribbon_ldlq_2hess_non_mutation_and_parity() -> None:
    gen = torch.Generator(device="cuda").manual_seed(7)
    k_dim, n_dim = 128, 128
    w = torch.randn((k_dim, n_dim), generator=gen, device="cuda", dtype=torch.float32) * 0.5
    l_in = _make_block_ldl_cuda(k_dim, seed=11)
    l_out = _make_block_ldl_cuda(n_dim, seed=22)
    l_in_ref = l_in.clone()
    l_out_ref = l_out.clone()

    perm_g = torch.Generator().manual_seed(42)
    perm_cpu = torch.randperm(256, generator=perm_g)
    perm_i_cpu = torch.argsort(perm_cpu)

    def _quant_multi(
        tiles: torch.Tensor, _qa: dict[str, object]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_idx = torch.round(tiles * 4.0).clamp(-8, 7)
        return q_idx / 4.0, q_idx.to(torch.short)

    mock_quant_mod = SimpleNamespace(
        tensor_core_perm=lambda d: perm_cpu.to(d),
        tensor_core_perm_i=lambda d: perm_i_cpu.to(d),
        quantize_tiles_multigpu=_quant_multi,
        get_quant_stream=lambda d: torch.cuda.current_stream(d),
    )

    q_ref, enc_ref = _reference_stock_ldlq_2hess_cuda(w, l_in, l_out, mock_quant_mod)
    wq, enc = ribbon_ldlq_2hess(
        w,
        l_in,
        l_out,
        {"devices": [0]},
        quant_mod=mock_quant_mod,
        ribbon_width=8,
    )
    assert wq.shape == w.shape
    assert torch.isfinite(wq).all()
    torch.testing.assert_close(wq, q_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(enc, enc_ref)
    torch.testing.assert_close(l_in, l_in_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(l_out, l_out_ref, atol=0.0, rtol=0.0)


def test_gpu_hook_stack_tf32_restore() -> None:
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cd = torch.backends.cudnn.allow_tf32
    try:
        with Exl3HookStack() as stack:

            def _restore_mm() -> None:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm

            def _restore_cd() -> None:
                torch.backends.cudnn.allow_tf32 = prev_cd

            torch.backends.cuda.matmul.allow_tf32 = not prev_mm
            stack.push("mm_tf32", _restore_mm)
            torch.backends.cudnn.allow_tf32 = not prev_cd
            stack.push("cd_tf32", _restore_cd)
        assert torch.backends.cuda.matmul.allow_tf32 == prev_mm
        assert torch.backends.cudnn.allow_tf32 == prev_cd
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cd


def test_gpu_cuda_patch_verify_synthetic(tmp_path: Path) -> None:
    from pack_llama.ldlq.ext_kernels import CURVATURE_MARKER, PATCH_MARKER

    with pytest.raises(FileNotFoundError):
        verify_cuda_patch(tmp_path)

    hdr = tmp_path / "quantize_tiles_grouped.cuh"
    hdr.write_text(
        f"// {PATCH_MARKER}\n// {CURVATURE_MARKER}\n"
        "__hsub(pl_old, pl_shift);\nfloat pl_warp_min[2][32];\npl_curv_weight(0);\n",
        encoding="utf-8",
    )
    res = verify_cuda_patch(tmp_path, require_2sided_weights=True)
    assert res == {"quantize_tiles_grouped.cuh": True}


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires >= 2 CUDA GPUs")
def test_gpu_fast_2sided_triton_multigpu_threads() -> None:
    import threading

    from pack_llama.core.sym_ops import pack_tril_fast, unpack_sym_fast, unpack_tril_fast

    n = 256
    packed_sym = torch.zeros(n * (n + 1) // 2, dtype=torch.float32)
    packed_tril = torch.zeros(n * (n + 1) // 2, dtype=torch.float32)
    errors: list[tuple[int, Exception]] = []

    def _worker(idx: int) -> None:
        try:
            dev = torch.device(f"cuda:{idx}")
            sym = unpack_sym_fast(packed_sym, n, dev)
            assert sym.device == dev
            tril = unpack_tril_fast(packed_tril, n, dev)
            assert tril.device == dev
            repacked = pack_tril_fast(tril)
            assert repacked.device == dev
        except Exception as exc:
            errors.append((idx, exc))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"multi-GPU Triton worker failures: {errors}"
