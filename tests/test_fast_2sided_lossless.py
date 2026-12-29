"""Bit-exact losslessness proofs for Opt A (diag-H_out 1-sided fast-path) and Opt B (fused anti-diagonal kernels)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

import pack_llama.core.sym_ops as f2s
from pack_llama.ldlq.ribbon_2s import _is_diagonal_lout, ldlq_2hess_fast
from pack_llama.ldlq.unrotate import _antidiag_gather_perm, _antidiag_scatter_de


def _reference_stock_ldlq_2hess(
    weight: torch.Tensor, L_in: torch.Tensor, L_out: torch.Tensor, quant_mod: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of stock EXL3 2-sided LDLQ for bit-exact reference checking."""
    device = L_in.device
    size_k, size_n = weight.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    Lk = L_in.clone()
    Lk.diagonal().fill_(1.0)
    Ln = L_out.clone()
    Ln.diagonal().fill_(1.0)
    F = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(weight)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    F4 = F.view(tiles_k, 16, tiles_n, 16)
    perm = quant_mod.tensor_core_perm(device)
    perm_i = quant_mod.tensor_core_perm_i(device)
    ar16 = torch.arange(16, device=device)

    steps = tiles_k + tiles_n - 1
    for s in range(steps - 1, -1, -1):
        a = torch.arange(max(0, s - (tiles_n - 1)), min(tiles_k - 1, s) + 1, device=device)
        c = s - a
        tiles = (W4[a, :, c, :] + F4[a, :, c, :]).reshape(-1, 256)
        quant_w, quant_i = quant_mod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), {})
        quant_w = quant_w[:, perm_i].view(-1, 16, 16)
        Q4[a, :, c, :] = quant_w
        encoded[a, c] = quant_i
        if s > 0:
            dE = W4[a, :, c, :] - quant_w
            rows = (a.unsqueeze(1) * 16 + ar16).flatten()
            cols = c.unsqueeze(1) * 16 + ar16
            k_hi = int(a.max().item()) * 16 + 16
            n_hi = int(c.max().item()) * 16 + 16
            right = torch.bmm(dE, Ln[cols][:, :, :n_hi])
            F[:k_hi, :n_hi].addmm_(Lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return weight_q, encoded


def _make_mock_quant_mod(
    call_log: list[int] | None = None, *, discrete: bool = True
) -> SimpleNamespace:
    g = torch.Generator().manual_seed(42)
    perm_cpu = torch.randperm(256, generator=g)
    perm_i_cpu = torch.argsort(perm_cpu)

    def quantize_tiles_multigpu(tiles: torch.Tensor, quant_args: dict):
        _ = quant_args
        if call_log is not None:
            call_log.append(int(tiles.shape[0]))
        if discrete:
            q_idx = torch.round(tiles * 4.0).clamp(-8, 7)
            return q_idx / 4.0, q_idx.to(torch.short)
        q_val = tiles * 0.75
        q_idx = torch.round(q_val * 16.0).clamp(-32768, 32767).to(torch.short)
        return q_val, q_idx

    return SimpleNamespace(
        tensor_core_perm=lambda d: perm_cpu.to(d),
        tensor_core_perm_i=lambda d: perm_i_cpu.to(d),
        quantize_tiles_multigpu=quantize_tiles_multigpu,
    )


def _make_block_ldl(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    L = torch.tril(torch.randn((n, n), generator=g) * 0.05)
    m = n // 16
    Lb = L.view(m, 16, m, 16).permute(0, 2, 1, 3)
    dr = torch.arange(m)
    Lb[dr, dr] = 0.0
    return L.contiguous()


def test_is_diagonal_lout_detection() -> None:
    assert _is_diagonal_lout(torch.zeros((32, 32), dtype=torch.float32))
    assert _is_diagonal_lout(torch.eye(32, dtype=torch.float32))
    assert _is_diagonal_lout(torch.diag(torch.arange(1, 33, dtype=torch.float32)))

    dense = _make_block_ldl(64, seed=3)
    assert not _is_diagonal_lout(dense)

    single_off = torch.zeros((32, 32), dtype=torch.float32)
    single_off[17, 2] = 1e-7
    assert not _is_diagonal_lout(single_off)


@pytest.mark.parametrize(
    "k,n,diag_mode",
    [
        (128, 128, "zeros"),
        (128, 384, "zeros"),
        (384, 128, "zeros"),
        (256, 384, "diag"),
        (160, 224, "diag"),
    ],
)
def test_opt_a_diagonal_lout_fastpath_bit_exact(k: int, n: int, diag_mode: str) -> None:
    torch.manual_seed(2026)
    W = torch.randn((k, n), dtype=torch.float32) * 0.5
    L_in = _make_block_ldl(k, seed=19)
    if diag_mode == "zeros":
        L_out = torch.zeros((n, n), dtype=torch.float32)
    else:
        L_out = torch.diag(torch.linspace(0.5, 2.0, n, dtype=torch.float32))

    fast_calls: list[int] = []
    ref_calls: list[int] = []
    qmod_fast = _make_mock_quant_mod(fast_calls, discrete=True)
    qmod_ref = _make_mock_quant_mod(ref_calls, discrete=True)

    wq_fast, enc_fast = ldlq_2hess_fast(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=qmod_fast,
        ribbon_width=8,
        use_diag_fastpath=True,
    )
    wq_ref, enc_ref = ldlq_2hess_fast(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=qmod_ref,
        ribbon_width=8,
        use_diag_fastpath=False,
        use_2d_push=False,
    )
    wq_stock, enc_stock = _reference_stock_ldlq_2hess(
        W, L_in, L_out, _make_mock_quant_mod(discrete=True)
    )

    # Row-by-row fast-path calls quantize_tiles_multigpu exactly tiles_k times with tiles_n tiles each.
    assert fast_calls == [n // 16] * (k // 16)
    assert len(ref_calls) == (k // 16) + (n // 16) - 1

    # Bit-exact equivalence on encoded indices AND weight_q!
    assert torch.equal(enc_fast, enc_ref)
    assert torch.equal(enc_fast, enc_stock)
    max_abs_diff = (wq_fast - wq_ref).abs().max().item()
    assert torch.allclose(wq_fast, wq_ref, atol=1e-6, rtol=0.0), f"max_abs_diff={max_abs_diff}"
    assert torch.equal(wq_fast, wq_ref)
    assert torch.equal(wq_fast, wq_stock)
    assert torch.all(L_in.diagonal() == 0.0)

    # Also test continuous feedback propagation (no rounding absorption) to bound FP32 diff < 1e-6.
    wq_c_fast, _ = ldlq_2hess_fast(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=_make_mock_quant_mod(discrete=False),
        ribbon_width=8,
        use_diag_fastpath=True,
    )
    wq_c_ref, _ = ldlq_2hess_fast(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=_make_mock_quant_mod(discrete=False),
        ribbon_width=8,
        use_diag_fastpath=False,
    )
    c_diff = (wq_c_fast - wq_c_ref).abs().max().item()
    assert torch.allclose(wq_c_fast, wq_c_ref, atol=1e-6, rtol=0.0), (
        f"continuous max_abs_diff={c_diff}"
    )


def test_opt_b_antidiag_gather_perm_and_scatter_de_bit_exact() -> None:
    torch.manual_seed(303)
    size_k, size_n = 128, 192
    tiles_k, tiles_n = size_k // 16, size_n // 16
    t_max = min(tiles_k, tiles_n)

    def _run_on_device(device: torch.device, *, use_triton: bool) -> None:
        W = torch.randn((size_k, size_n), dtype=torch.float32, device=device)
        F_ext = torch.randn((size_k, size_n), dtype=torch.float32, device=device) * 0.25
        g = torch.Generator().manual_seed(77)
        perm = torch.randperm(256, generator=g).to(device)
        perm_i = torch.argsort(perm)

        W4 = W.view(tiles_k, 16, tiles_n, 16)
        F4 = F_ext.view(tiles_k, 16, tiles_n, 16)

        Q_opt = torch.zeros_like(W)
        E_opt = torch.zeros_like(W)
        enc_opt = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)

        Q_ref = torch.zeros_like(W)
        E_ref = torch.zeros_like(W)
        enc_ref = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)
        Q4_ref = Q_ref.view(tiles_k, 16, tiles_n, 16)
        E4_ref = E_ref.view(tiles_k, 16, tiles_n, 16)

        out_buf = torch.empty((t_max, 256), dtype=torch.float32, device=device)
        tmp_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
        dE_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
        qw_tmp_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
        ar_tk = torch.arange(tiles_k, device=device)

        steps = tiles_k + tiles_n - 1
        for s in range(steps - 1, -1, -1):
            a_min = max(0, s - (tiles_n - 1))
            a_max = min(tiles_k - 1, s)
            a = ar_tk[a_min : a_max + 1]
            c = s - a
            T = a_max - a_min + 1
            fb = (
                torch.randn((T, 16, 16), dtype=torch.float32, device=device) * 0.1
                if (s % 2 == 0)
                else None
            )

            tiles_perm_opt = _antidiag_gather_perm(
                W, F_ext, fb, perm, a, c, a_min, s, T, out_buf, tmp_buf, use_triton=use_triton
            )
            tiles_ref = (W4[a, :, c, :] + F4[a, :, c, :] + (fb if fb is not None else 0.0)).reshape(
                -1, 256
            )
            tiles_perm_ref = tiles_ref[:, perm].contiguous()
            assert torch.equal(tiles_perm_opt, tiles_perm_ref)

            q_idx = torch.round(tiles_perm_opt * 4.0).clamp(-8, 7)
            quant_w = q_idx / 4.0
            quant_i = q_idx.to(torch.short)

            dE_opt = _antidiag_scatter_de(
                W,
                Q_opt,
                E_opt,
                enc_opt,
                quant_w,
                quant_i,
                perm_i,
                a,
                c,
                a_min,
                s,
                T,
                dE_buf,
                qw_tmp_buf,
                write_de_buf=True,
                use_triton=use_triton,
            )

            qw_ref = quant_w[:, perm_i].view(-1, 16, 16)
            Q4_ref[a, :, c, :] = qw_ref
            enc_ref[a, c] = quant_i
            dE_ref = W4[a, :, c, :] - qw_ref
            E4_ref[a, :, c, :] = dE_ref

            assert torch.equal(dE_opt, dE_ref)

        assert torch.equal(Q_opt, Q_ref)
        assert torch.equal(E_opt, E_ref)
        assert torch.equal(enc_opt, enc_ref)

    # Always prove CPU pre-allocated path bit-exactness.
    _run_on_device(torch.device("cpu"), use_triton=False)

    # When CUDA + Triton are available, also prove fused Triton kernels bit-exactness on GPU.
    if torch.cuda.is_available() and f2s._HAS_TRITON:
        _run_on_device(torch.device("cuda:0"), use_triton=True)


@pytest.mark.parametrize(
    "k,n,ribbon_m",
    [
        (128, 128, 4),
        (128, 384, 8),
        (256, 192, 16),
    ],
)
def test_opt_b_full_2sided_preallocated_matches_stock_bit_exact(
    k: int, n: int, ribbon_m: int
) -> None:
    torch.manual_seed(909)
    W = torch.randn((k, n), dtype=torch.float32) * 0.5
    L_in = _make_block_ldl(k, seed=31)
    L_out = _make_block_ldl(n, seed=47)
    qmod = _make_mock_quant_mod(discrete=True)

    wq_ref, enc_ref = _reference_stock_ldlq_2hess(W, L_in, L_out, qmod)
    wq_opt, enc_opt = ldlq_2hess_fast(
        W,
        L_in,
        L_out,
        {"devices": [0]},
        quant_mod=qmod,
        ribbon_width=ribbon_m,
        use_diag_fastpath=True,
        use_triton_antidiag=True,
    )
    assert torch.equal(enc_opt, enc_ref)
    assert torch.equal(wq_opt, wq_ref)
