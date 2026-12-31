"""Single-arch CUDA JIT loader and exact PyTorch/CPU fallbacks for v3 Viterbi & Hadamard kernels.

Provides:
- Single-arch `load_inline` compilation auto-detecting `sm_XX` from
  `torch.cuda.get_device_capability()` (~15s cold compile, NEVER passes `--use_fast_math`
  on Viterbi kernels, zero `vabsdiff4`, zero `c10::optional`).
- `quantize_tiles_v3` / `quantize_tiles_weighted`: FP32-SMEM Viterbi trellis solver with
  optional curvature weighting, WAVA 1-pass closed-ring early-accept, Radix-4, warp K=6..8,
  multi-tile batching B=1..4, and QtLaunch caching (100% stock exllamav3 wire format).
- `search_hadamard_sign_scale`: Fused per-128-block Hadamard sign (S=64) + g_scale (G=8)
  search exploiting block-128 separability and mul1 support [-3.45, 3.45].
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

CSRC_DIR = Path(__file__).resolve().parent / "csrc"

# Ablatable environment flags (all opt-out/opt-in cleanly).
ENV_VITERBI_V3 = "PACK_LLAMA_VITERBI_V3"
ENV_VITERBI_WAVA = "PACK_LLAMA_VITERBI_WAVA"
ENV_VITERBI_CURV = "PACK_LLAMA_VITERBI_CURV"
ENV_VITERBI_RADIX4 = "PACK_LLAMA_VITERBI_RADIX4"
ENV_HAD_SEARCH = "PACK_LLAMA_HAD_SEARCH"
ENV_PTXAS_VERBOSE = "PACK_LLAMA_PTXAS_VERBOSE"


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def detect_cuda_arch(device: int | torch.device | None = None) -> str | None:
    """Return single-arch `sm_XY` string from `torch.cuda.get_device_capability()`, or None."""
    if not torch.cuda.is_available():
        return None
    dev = 0 if device is None else (device.index if isinstance(device, torch.device) else int(device))
    major, minor = torch.cuda.get_device_capability(dev)
    return f"sm_{major}{minor}"


def build_cuda_cflags(
    arch: str,
    *,
    allow_fast_math: bool = False,
    ptxas_verbose: bool | None = None,
) -> list[str]:
    """Build single-arch nvcc flags. NEVER enables `--use_fast_math` unless explicitly requested."""
    flags = [
        "-O3",
        f"-gencode=arch=compute_{arch.removeprefix('sm_')},code={arch}",
        "--expt-relaxed-constexpr",
    ]
    eff_ptxas = _env_flag(ENV_PTXAS_VERBOSE, False) if ptxas_verbose is None else bool(ptxas_verbose)
    if eff_ptxas:
        flags.append("-Xptxas=-v")
    if allow_fast_math:
        flags.append("--use_fast_math")
    return flags


_PTXAS_FUNC_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_STACK_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+(\d+)\s+bytes\s+smem)?")


def parse_ptxas_spills(log_text: str) -> dict[str, dict[str, int]]:
    """Parse nvcc `-Xptxas=-v` output into per-kernel register, smem, and spill telemetry."""
    results: dict[str, dict[str, int]] = {}
    current_fn: str | None = None
    for line in log_text.splitlines():
        m_fn = _PTXAS_FUNC_RE.search(line)
        if m_fn:
            current_fn = m_fn.group(1)
            results.setdefault(
                current_fn,
                {"registers": 0, "smem_bytes": 0, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0},
            )
            continue
        if current_fn is None:
            continue
        m_st = _PTXAS_STACK_RE.search(line)
        if m_st:
            results[current_fn]["stack_bytes"] = int(m_st.group(1))
            results[current_fn]["spill_stores"] = int(m_st.group(2))
            results[current_fn]["spill_loads"] = int(m_st.group(3))
        m_rg = _PTXAS_REGS_RE.search(line)
        if m_rg:
            results[current_fn]["registers"] = int(m_rg.group(1))
            if m_rg.group(2) is not None:
                results[current_fn]["smem_bytes"] = int(m_rg.group(2))
    return results


@lru_cache(maxsize=8)
def load_v3_cuda_ext(module_stem: str, *, allow_fast_math: bool = False) -> Any | None:
    """Lazily compile and cache a single-arch CUDA extension from `ldlq/csrc/<stem>.cu`."""
    if not torch.cuda.is_available():
        return None
    if os.environ.get("PACK_LLAMA_DISABLE_CUDA_JIT", "0") == "1":
        return None
    src_path = CSRC_DIR / f"{module_stem}.cu"
    if not src_path.is_file():
        return None
    arch = detect_cuda_arch()
    if arch is None:
        return None
    from torch.utils.cpp_extension import load_inline

    # Viterbi kernels NEVER get --use_fast_math regardless of caller argument.
    eff_fast_math = False if "viterbi" in module_stem else bool(allow_fast_math)
    ptxas_v = _env_flag(ENV_PTXAS_VERBOSE, False)
    cuda_src = src_path.read_text(encoding="utf-8")
    return load_inline(
        name=f"pack_llama_{module_stem}_{arch}",
        cpp_sources="",
        cuda_sources=cuda_src,
        extra_cuda_cflags=build_cuda_cflags(
            arch, allow_fast_math=eff_fast_math, ptxas_verbose=ptxas_v
        ),
        with_cuda=True,
        verbose=ptxas_v or os.environ.get("PACK_LLAMA_JIT_VERBOSE", "0") == "1",
    )


def decode_codebook_numpy(states: np.ndarray, cb: int = 2) -> np.ndarray:
    """Exact bit-for-bit stock exllamav3 codebook decoder (cb: 0=3inst, 1=mcg, 2=mul1)."""
    st = np.asarray(states, dtype=np.uint32)
    if cb == 2:
        # Stock mul1: x = state * 0x83DCD12D; byte sum + 0x6400 -> fp16 -> fma(k_inv, k_bias)
        x = (st * np.uint32(0x83DCD12D)).astype(np.uint32)
        b0 = x & np.uint32(0xFF)
        b1 = (x >> np.uint32(8)) & np.uint32(0xFF)
        b2 = (x >> np.uint32(16)) & np.uint32(0xFF)
        b3 = (x >> np.uint32(24)) & np.uint32(0xFF)
        acc = (np.uint32(0x6400) + b0 + b1 + b2 + b3).astype(np.uint16)
        h = acc.view(np.float16).astype(np.float32)
        k_inv = np.uint16(0x1EEE).view(np.float16).astype(np.float32)
        k_bias = np.uint16(0xC931).view(np.float16).astype(np.float32)
        return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)
    if cb == 1:
        x = (st * np.uint32(0xCBAC1FED)).astype(np.uint32)
    else:
        x = (st * np.uint32(89226354) + np.uint32(64248484)).astype(np.uint32)
    # EXL3_CB_LOP3: (x & 0x8fff8fff) ^ 0x3b603b60
    bits = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (bits & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = ((bits >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    return (lo + hi).astype(np.float16).astype(np.float32)


@lru_cache(maxsize=6)
def codebook_table_f32(cb: int = 2) -> torch.Tensor:
    """Return cached 65536-entry float32 codebook lookup table on CPU."""
    states = np.arange(65536, dtype=np.uint32)
    vals = decode_codebook_numpy(states, cb=cb)
    return torch.from_numpy(vals.copy())


def _quantize_tiles_v3_fallback(
    input_tiles: torch.Tensor,
    K: int,
    *,
    cb: int = 2,
    tile_weights: torch.Tensor | None = None,
    use_wava: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-cost Viterbi fallback (CPU or CUDA) with WAVA 1-pass closed-ring accept."""
    device = input_tiles.device
    num_tiles, length = int(input_tiles.shape[0]), int(input_tiles.shape[1])
    out_tiles = torch.zeros((num_tiles, length), dtype=torch.float32, device=device)
    out_idx = torch.zeros((num_tiles, length), dtype=torch.int16, device=device)
    if num_tiles == 0:
        return out_tiles, out_idx

    edges = 65536 >> K
    kr = 16 - K
    branches = 1 << K
    table = codebook_table_f32(cb).to(device=device)

    # Precompute state grid [branches, edges] and predecessor edges [branches, edges].
    b_ar = torch.arange(branches, dtype=torch.int64, device=device).unsqueeze(1)
    e_ar = torch.arange(edges, dtype=torch.int64, device=device).unsqueeze(0)
    states_grid = (b_ar << kr) | e_ar  # [B, E]
    preds_grid = states_grid >> K  # [B, E]
    decoded_grid = table[states_grid]  # [B, E]

    warmup = min(
        {1: 80, 2: 56, 3: 42, 4: 28, 5: 20}.get(K, 16) if use_wava else (length // 2),
        length,
    )
    warm_start = (length - warmup) % length
    w_all = tile_weights.to(device=device, dtype=torch.float32) if tile_weights is not None else None
    in_f32 = input_tiles.to(dtype=torch.float32)

    def _step(
        costs: torch.Tensor, target: torch.Tensor, curv_w: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        diff = decoded_grid - target
        cand = costs[preds_grid] + (curv_w * diff) * diff
        best_c, best_b = cand.min(dim=0)
        return best_c, best_b

    for t in range(num_tiles):
        x_row = in_f32[t]
        w_row = w_all[t] if w_all is not None else None

        costs = torch.zeros((edges,), dtype=torch.float32, device=device)
        for s in range(warmup):
            ri = (warm_start + s) % length
            cw = w_row[ri] if w_row is not None else torch.tensor(1.0, device=device)
            costs, _ = _step(costs, x_row[ri], cw)
        costs = costs - costs.min()

        hist = torch.empty((length, edges), dtype=torch.int16, device=device)
        for ri in range(length):
            cw = w_row[ri] if w_row is not None else torch.tensor(1.0, device=device)
            costs, best_b = _step(costs, x_row[ri], cw)
            hist[ri] = best_b.to(torch.int16)

        end_edge = int(costs.argmin().item())
        edge = end_edge
        hist_cpu = hist.cpu().numpy()
        for ri in range(length - 1, -1, -1):
            branch = int(hist_cpu[ri, edge])
            state = (branch << kr) | edge
            edge = state >> K
        start_edge = edge

        if not (use_wava and start_edge == end_edge):
            costs = torch.full((edges,), 1e30, dtype=torch.float32, device=device)
            costs[start_edge] = 0.0
            for ri in range(length):
                cw = w_row[ri] if w_row is not None else torch.tensor(1.0, device=device)
                costs, best_b = _step(costs, x_row[ri], cw)
                hist[ri] = best_b.to(torch.int16)
            hist_cpu = hist.cpu().numpy()
            end_edge = start_edge

        edge = end_edge
        idx_arr = np.empty((length,), dtype=np.uint16)
        for ri in range(length - 1, -1, -1):
            branch = int(hist_cpu[ri, edge])
            state = (branch << kr) | edge
            idx_arr[ri] = np.uint16(state)
            edge = state >> K
        idx_t = torch.from_numpy(idx_arr.view(np.int16).copy()).to(device=device)
        out_idx[t] = idx_t
        out_tiles[t] = table[torch.from_numpy(idx_arr.astype(np.int64)).to(device=device)]

    return out_tiles, out_idx


def quantize_tiles_v3(
    input_tiles: torch.Tensor,
    K: int,
    *,
    mcg: bool = False,
    mul1: bool = True,
    tile_weights: torch.Tensor | None = None,
    use_wava: bool | None = None,
    use_radix4: bool | None = None,
    batch_b: int = 2,
    out_tiles: torch.Tensor | None = None,
    out_indices: torch.Tensor | None = None,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, L]` float32 tiles with FP32-SMEM Viterbi (100% stock EXL3 wire format).

    Args:
        input_tiles: `[num_tiles, L]` float32 tensor (`L` even >= 16, typically 256).
        K: Integer bitrate in `1..8`.
        mcg: Use MCG codebook (cb=1) when `mul1=False`.
        mul1: Use stock mul1 codebook (cb=2, default).
        tile_weights: Optional `[num_tiles, L]` positive curvature weights (e.g. `sqrt(d_in * d_out)`).
        use_wava: Enable WAVA 1-pass closed-ring early-accept.
        use_radix4: Enable Radix-4 unrolled transitions on CUDA.
        batch_b: Multi-tile CTA batch size (`1..4`) on CUDA.
        out_tiles: Optional preallocated contiguous `[N, L]` float32 output buffer (zero-copy).
        out_indices: Optional preallocated contiguous `[N, L]` int16 output buffer (zero-copy).
        force_fallback: Force PyTorch/CPU fallback even when CUDA is available.

    Returns:
        `(output_tiles [N, L] float32, output_indices [N, L] int16)` matching stock `exllamav3`.
    """
    if input_tiles.ndim != 2:
        raise ValueError(f"input_tiles must be 2D [N, L], got {tuple(input_tiles.shape)}")
    if not (1 <= int(K) <= 8):
        raise ValueError(f"K must be in 1..8, got {K}")
    length = int(input_tiles.shape[1])
    if length < 16 or (length % 2) != 0:
        raise ValueError(f"tile length must be even and >= 16, got {length}")

    eff_wava = _env_flag(ENV_VITERBI_WAVA, True) if use_wava is None else bool(use_wava)
    eff_r4 = _env_flag(ENV_VITERBI_RADIX4, True) if use_radix4 is None else bool(use_radix4)
    eff_curv = _env_flag(ENV_VITERBI_CURV, True)
    weights = tile_weights if eff_curv else None
    if weights is not None and tuple(weights.shape) != tuple(input_tiles.shape):
        raise ValueError(
            f"tile_weights shape {tuple(weights.shape)} != input_tiles shape {tuple(input_tiles.shape)}"
        )

    in_c = input_tiles.to(dtype=torch.float32).contiguous()
    if in_c.is_cuda and not force_fallback:
        ext = load_v3_cuda_ext("viterbi_v3", allow_fast_math=False)
        if ext is not None:
            direct_t = (
                out_tiles is not None
                and out_tiles.device == in_c.device
                and out_tiles.dtype == torch.float32
                and out_tiles.shape == in_c.shape
                and out_tiles.is_contiguous()
            )
            direct_i = (
                out_indices is not None
                and out_indices.device == in_c.device
                and out_indices.dtype == torch.int16
                and out_indices.shape == in_c.shape
                and out_indices.is_contiguous()
            )
            dst_tiles = out_tiles if (direct_t and out_tiles is not None) else torch.empty_like(in_c)
            dst_idx = (
                out_indices
                if (direct_i and out_indices is not None)
                else torch.empty(in_c.shape, dtype=torch.int16, device=in_c.device)
            )
            w_c = (
                weights.to(device=in_c.device, dtype=torch.float32).contiguous()
                if weights is not None
                else torch.empty((0,), dtype=torch.float32, device=in_c.device)
            )
            ext.quantize_tiles_v3(
                in_c,
                w_c,
                dst_tiles,
                dst_idx,
                int(K),
                bool(mcg),
                bool(mul1),
                eff_wava,
                eff_r4,
                max(1, min(int(batch_b), 4)),
            )
            if out_tiles is not None and dst_tiles is not out_tiles:
                out_tiles.copy_(dst_tiles)
            if out_indices is not None and dst_idx is not out_indices:
                out_indices.copy_(dst_idx)
            return dst_tiles, dst_idx

    cb = 2 if mul1 else (1 if mcg else 0)
    res_t, res_i = _quantize_tiles_v3_fallback(
        in_c, int(K), cb=cb, tile_weights=weights, use_wava=eff_wava
    )
    if out_tiles is not None:
        out_tiles.copy_(res_t)
    if out_indices is not None:
        out_indices.copy_(res_i)
    return res_t, res_i


def quantize_tiles_weighted(
    input_tiles: torch.Tensor,
    K: int,
    *,
    d_in: torch.Tensor | None = None,
    d_out: torch.Tensor | None = None,
    tile_weights: torch.Tensor | None = None,
    mcg: bool = False,
    mul1: bool = True,
    use_wava: bool | None = None,
    batch_b: int = 2,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Curvature-weighted Viterbi using `sqrt(d_in * d_out)` (or explicit `tile_weights`)."""
    eff_weights = tile_weights
    if eff_weights is None and (d_in is not None or d_out is not None):
        n_tiles, length = int(input_tiles.shape[0]), int(input_tiles.shape[1])
        w_in = (
            d_in.to(device=input_tiles.device, dtype=torch.float32).clamp(min=1e-8)
            if d_in is not None
            else torch.ones((n_tiles, length), dtype=torch.float32, device=input_tiles.device)
        )
        w_out = (
            d_out.to(device=input_tiles.device, dtype=torch.float32).clamp(min=1e-8)
            if d_out is not None
            else torch.ones((n_tiles, length), dtype=torch.float32, device=input_tiles.device)
        )
        eff_weights = torch.sqrt(w_in * w_out).expand(n_tiles, length).contiguous()
    return quantize_tiles_v3(
        input_tiles,
        K,
        mcg=mcg,
        mul1=mul1,
        tile_weights=eff_weights,
        use_wava=use_wava,
        batch_b=batch_b,
        force_fallback=force_fallback,
    )


def _fwht_128_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized 128-point Fast Walsh-Hadamard Transform along last dim (exact match to CUDA)."""
    y = x.to(torch.float32)
    orig_shape = y.shape
    y = y.reshape(-1, 128)
    step = 1
    while step < 128:
        y = y.view(-1, 128 // (2 * step), 2, step)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, 128)
        step *= 2
    return (y * (128.0**-0.5)).reshape(orig_shape)


def _det_signs_cpu(seed: int, n_blocks: int, n_signs: int) -> np.ndarray:
    """Deterministic {+1, -1} sign bank [n_blocks, n_signs, 128] matching hadamard_search.cu."""
    blks = np.arange(n_blocks, dtype=np.uint64)[:, None, None]
    sidx = np.arange(n_signs, dtype=np.uint64)[None, :, None]
    cols = np.arange(128, dtype=np.uint64)[None, None, :]
    z = (
        np.uint64(seed)
        ^ (blks * np.uint64(0x9E3779B97F4A7C15))
        ^ (sidx * np.uint64(0xBF58476D1CE4E5B9))
        ^ (cols * np.uint64(0x94D049BB133111EB))
    )
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    signs = np.where((z & np.uint64(1)) != 0, 1.0, -1.0).astype(np.float32)
    signs[:, 0, :] = 1.0  # Identity candidate guarantees monotone >= baseline.
    return signs


def search_hadamard_sign_scale(
    weight_blocks: torch.Tensor,
    *,
    n_signs: int = 64,
    n_scales: int = 8,
    h_diag: torch.Tensor | None = None,
    seed: int = 0,
    mul1_limit: float = 3.45,
    q_var: float = 0.012,
    force_fallback: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused per-128-block Hadamard sign (S=64) + g_scale (G=8) search.

    Args:
        weight_blocks: `[n_blocks, R, 128]` or `[n_blocks, 128]` float32 tensor.
        n_signs: Number of candidate sign vectors per block (s_idx=0 is identity +1).
        n_scales: Number of `g_scale` candidates around block RMS (`1..16`).
        h_diag: Optional `[n_blocks, 128]` positive diagonal salience weights.
        seed: Deterministic PRNG seed for sign candidates.
        mul1_limit: Codebook support boundary (`3.45` for stock `mul1`).
        q_var: Lattice quantization variance constant (`~0.012` at 4 bpw).
        force_fallback: Force PyTorch fallback even on CUDA.

    Returns:
        `(best_signs [n_blocks, 128], best_g_scale [n_blocks], best_score [n_blocks])`.
    """
    if weight_blocks.ndim == 2 and weight_blocks.shape[1] == 128:
        wb = weight_blocks.unsqueeze(1)
    elif weight_blocks.ndim == 3 and weight_blocks.shape[2] == 128:
        wb = weight_blocks
    else:
        raise ValueError(
            f"weight_blocks must be [n_blocks, R, 128] or [n_blocks, 128], got {tuple(weight_blocks.shape)}"
        )

    wb_f32 = wb.to(dtype=torch.float32).contiguous()
    n_blocks, r_dim, _ = wb_f32.shape
    if n_blocks == 0:
        empty_s = torch.empty((0, 128), dtype=torch.float32, device=wb_f32.device)
        empty_1 = torch.empty((0,), dtype=torch.float32, device=wb_f32.device)
        return empty_s, empty_1, empty_1

    s_cnt = max(1, int(n_signs))
    g_cnt = max(1, min(int(n_scales), 16))
    if wb_f32.is_cuda and not force_fallback:
        ext = load_v3_cuda_ext("hadamard_search", allow_fast_math=False)
        if ext is not None:
            hd = (
                h_diag.to(device=wb_f32.device, dtype=torch.float32).contiguous()
                if h_diag is not None
                else torch.empty((0,), dtype=torch.float32, device=wb_f32.device)
            )
            return ext.hadamard_sign_scale_search(
                wb_f32, hd, s_cnt, g_cnt, int(seed), float(mul1_limit), float(q_var)
            )

    # Exact PyTorch fallback.
    dev = wb_f32.device
    signs_bank = torch.from_numpy(_det_signs_cpu(int(seed), n_blocks, s_cnt)).to(dev)
    col_w = (
        h_diag.to(device=dev, dtype=torch.float32).reshape(n_blocks, 1, 128).clamp(min=1e-8)
        if h_diag is not None
        else torch.ones((n_blocks, 1, 128), dtype=torch.float32, device=dev)
    )
    rms = wb_f32.pow(2).mean(dim=(1, 2)).sqrt().clamp(min=1e-7)  # [B]
    mults = (
        torch.tensor([1.0], dtype=torch.float32, device=dev)
        if g_cnt == 1
        else torch.linspace(0.72, 1.28, g_cnt, dtype=torch.float32, device=dev)
    )
    g_cands = rms.unsqueeze(1) * mults.unsqueeze(0)  # [B, G]

    best_score = torch.full((n_blocks,), float("inf"), dtype=torch.float32, device=dev)
    best_signs = torch.ones((n_blocks, 128), dtype=torch.float32, device=dev)
    best_g = rms.clone()

    for s_idx in range(s_cnt):
        sgn = signs_bank[:, s_idx, :]  # [B, 128]
        y_abs = _fwht_128_torch(wb_f32 * sgn.unsqueeze(1)).abs()  # [B, R, 128]
        for g_idx in range(g_cnt):
            gs = g_cands[:, g_idx]  # [B]
            lim = (gs * float(mul1_limit)).view(n_blocks, 1, 1)
            excess = (y_abs - lim).clamp(min=0.0)
            err = (col_w * (excess.pow(2) + float(q_var) * gs.view(n_blocks, 1, 1).pow(2))).sum(
                dim=(1, 2)
            )
            better = err < best_score
            if bool(better.any()):
                best_score = torch.where(better, err, best_score)
                best_g = torch.where(better, gs, best_g)
                best_signs = torch.where(better.unsqueeze(1), sgn, best_signs)

    return best_signs, best_g, best_score / float(r_dim * 128)


__all__ = [
    "CSRC_DIR",
    "ENV_HAD_SEARCH",
    "ENV_PTXAS_VERBOSE",
    "ENV_VITERBI_CURV",
    "ENV_VITERBI_RADIX4",
    "ENV_VITERBI_V3",
    "ENV_VITERBI_WAVA",
    "build_cuda_cflags",
    "codebook_table_f32",
    "decode_codebook_numpy",
    "detect_cuda_arch",
    "load_v3_cuda_ext",
    "parse_ptxas_spills",
    "quantize_tiles_v3",
    "quantize_tiles_weighted",
    "search_hadamard_sign_scale",
]
