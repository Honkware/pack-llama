"""Reproducible paired ABBA microbenchmark for pack-llama core quantization kernels."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from pack_llama.core.sym_ops import pack_upper_tri, unpack_upper_tri
from pack_llama.encode.kron import refit_scales_kronecker_batch_fp16, refit_scales_kronecker_fp16
from pack_llama.ldlq.ribbon_2s import ribbon_ldlq_2hess


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _gpu_driver_version() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out.splitlines()[0].strip() if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _collect_provenance(device: torch.device) -> dict[str, Any]:
    prov: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_toolkit": torch.version.cuda or "cpu",
        "device": str(device),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        prov["gpu_name"] = props.name
        prov["gpu_cc"] = f"{props.major}.{props.minor}"
        prov["gpu_vram_gib"] = round(props.total_memory / float(1024**3), 2)
        prov["driver_version"] = _gpu_driver_version()
    return prov


def _time_fn(fn: Callable[[], Any], device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        return float(start.elapsed_time(end))
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def _stats_ms(samples: list[float]) -> dict[str, float]:
    s = sorted(samples)
    q1 = statistics.quantiles(s, n=4)[0] if len(s) >= 4 else s[0]
    q3 = statistics.quantiles(s, n=4)[2] if len(s) >= 4 else s[-1]
    return {
        "median_ms": statistics.median(s),
        "iqr_ms": q3 - q1,
        "min_ms": s[0],
        "max_ms": s[-1],
    }


def _paired_abba(
    label: str,
    baseline_fn: Callable[[], Any],
    candidate_fn: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int,
    pairs: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline_fn()
        candidate_fn()

    base_ms: list[float] = []
    cand_ms: list[float] = []
    for p in range(pairs):
        if p % 2 == 0:
            base_ms.append(_time_fn(baseline_fn, device))
            cand_ms.append(_time_fn(candidate_fn, device))
        else:
            cand_ms.append(_time_fn(candidate_fn, device))
            base_ms.append(_time_fn(baseline_fn, device))

    b = _stats_ms(base_ms)
    c = _stats_ms(cand_ms)
    speedup = b["median_ms"] / max(c["median_ms"], 1e-12)
    return {
        "name": label,
        "pairs": pairs,
        "warmup": warmup,
        "baseline": b,
        "candidate": c,
        "speedup": speedup,
    }


def _reference_stock_ldlq_2hess(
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


def _make_block_ldl(n: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    mat = torch.tril(torch.randn((n, n), generator=g, device=device, dtype=torch.float32) * 0.05)
    m = n // 16
    mb = mat.view(m, 16, m, 16).permute(0, 2, 1, 3)
    dr = torch.arange(m, device=device)
    mb[dr, dr] = 0.0
    return mat.contiguous()


def run_benchmarks(device: torch.device, *, quick: bool) -> dict[str, Any]:
    warmup = 1 if quick else 3
    pairs = 4 if quick else 10
    results: list[dict[str, Any]] = []

    gen = torch.Generator(device=device).manual_seed(0)

    # 1. Kronecker refit: single loop vs batched bmm + batched cholesky_ex
    bsz, k_dim, n_dim = (4, 64, 48) if quick else (8, 256, 256)
    w_b = torch.randn((bsz, k_dim, n_dim), generator=gen, device=device, dtype=torch.float32) * 0.2
    q_b = (
        w_b
        + torch.randn((bsz, k_dim, n_dim), generator=gen, device=device, dtype=torch.float32) * 0.02
    )
    a_h = torch.randn((k_dim, k_dim), generator=gen, device=device, dtype=torch.float32) * 0.05
    h_in = a_h @ a_h.T + torch.eye(k_dim, device=device)
    h_in_b = h_in.unsqueeze(0).expand(bsz, k_dim, k_dim).contiguous()
    h_out = torch.linspace(0.5, 2.0, n_dim, device=device)
    h_out_b = h_out.unsqueeze(0).expand(bsz, n_dim).contiguous()
    su_b = torch.ones((bsz, k_dim), device=device)
    sv_b = torch.ones((bsz, n_dim), device=device)

    def _kron_single() -> None:
        for i in range(bsz):
            refit_scales_kronecker_fp16(w_b[i], q_b[i], h_in, h_out, su_b[i], sv_b[i], rounds=2)

    def _kron_batched() -> None:
        refit_scales_kronecker_batch_fp16(w_b, q_b, h_in_b, h_out_b, su_b, sv_b, rounds=2)

    results.append(
        _paired_abba(
            f"kron_refit_b{bsz}_{k_dim}x{n_dim}",
            _kron_single,
            _kron_batched,
            device=device,
            warmup=warmup,
            pairs=pairs,
        )
    )

    # 2. 2-sided LDLQ: stock anti-diagonal loop vs ribbon_ldlq_2hess
    lk, ln = (128, 128) if quick else (512, 512)
    lw = torch.randn((lk, ln), generator=gen, device=device, dtype=torch.float32) * 0.5
    l_in = _make_block_ldl(lk, seed=11, device=device)
    l_out = _make_block_ldl(ln, seed=22, device=device)
    perm_g = torch.Generator().manual_seed(42)
    perm_cpu = torch.randperm(256, generator=perm_g)
    perm_i_cpu = torch.argsort(perm_cpu)
    dev_idx = int(device.index or 0) if device.type == "cuda" else 0
    mock_qm = SimpleNamespace(
        tensor_core_perm=lambda d: perm_cpu.to(d),
        tensor_core_perm_i=lambda d: perm_i_cpu.to(d),
        quantize_tiles_multigpu=lambda tiles, _qa: (
            torch.round(tiles * 4.0).clamp(-8, 7) / 4.0,
            torch.round(tiles * 4.0).clamp(-8, 7).to(torch.short),
        ),
        get_quant_stream=lambda d: torch.cuda.current_stream(d),
    )

    results.append(
        _paired_abba(
            f"ldlq_2hess_ribbon_{lk}x{ln}",
            lambda: _reference_stock_ldlq_2hess(lw, l_in, l_out, mock_qm),
            lambda: ribbon_ldlq_2hess(
                lw,
                l_in,
                l_out,
                {"devices": [dev_idx]},
                quant_mod=mock_qm,
                ribbon_width=16,
            ),
            device=device,
            warmup=warmup,
            pairs=pairs,
        )
    )

    # 3. Upper-tri symmetric pack/unpack round-trip (FP32 vs FP16 storage)
    dim = 128 if quick else 1024
    sm = torch.randn((dim, dim), generator=gen, device=device, dtype=torch.float32)
    sym = 0.5 * (sm + sm.T)

    sym_fp16 = sym.half()

    def _pack_fp32() -> None:
        packed = pack_upper_tri(sym)
        unpack_upper_tri(packed, dim)

    def _pack_fp16() -> None:
        packed = pack_upper_tri(sym_fp16)
        unpack_upper_tri(packed, dim)

    results.append(
        _paired_abba(
            f"sym_pack_roundtrip_{dim}",
            _pack_fp32,
            _pack_fp16,
            device=device,
            warmup=warmup,
            pairs=pairs,
        )
    )

    return {"provenance": _collect_provenance(device), "benchmarks": results}


def _format_table(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    lines = [
        f"pack-llama bench | device={prov.get('gpu_name', prov['device'])} | "
        f"torch={prov['torch']} | cuda={prov['cuda_toolkit']} | git={prov['git_sha']}",
        "",
        "| Benchmark | Baseline median (IQR) ms | Candidate median (IQR) ms | Ratio |",
        "|---|---:|---:|---:|",
    ]
    for r in report["benchmarks"]:
        b, c = r["baseline"], r["candidate"]
        lines.append(
            f"| `{r['name']}` | {b['median_ms']:.3f} ({b['iqr_ms']:.3f}) | "
            f"{c['median_ms']:.3f} ({c['iqr_ms']:.3f}) | {r['speedup']:.2f}x |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired ABBA microbenchmark for pack-llama kernels"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--quick", action="store_true", help="Run small shapes for smoke testing")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    if args.device == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)

    report = run_benchmarks(dev, quick=bool(args.quick))
    print(_format_table(report))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
