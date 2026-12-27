# Benchmarks

## Methodology

Kernel microbenchmarks are implemented in [bench/run_bench.py](../bench/run_bench.py). Each benchmark runs explicit warmup iterations, measures CUDA elapsed time with `torch.cuda.Event` and `torch.cuda.synchronize()` (or `time.perf_counter()` on CPU), interleaves baseline and candidate in paired ABBA order, and reports median and interquartile range (IQR) along with full hardware, driver, CUDA, PyTorch, Python, and git SHA provenance.

Run locally or on a CUDA host:

```bash
python bench/run_bench.py --out bench_results.json
# Quick CPU smoke test:
python bench/run_bench.py --quick --device cpu
```

## RTX 5090 Kernel Microbenchmarks

Measured at `pack-llama` commit `b40c17c` (`pytest -m gpu -v`: 5/5 passed across 2x RTX 5090, including multi-GPU Triton thread safety; `pack-llama doctor --json`: 0 warnings, `triton_gather_ready=true`).

Environment provenance: NVIDIA GeForce RTX 5090 (`sm_120`, 31.36 GiB VRAM), driver `580.159.03`, CUDA `12.8`, PyTorch `2.11.0+cu128`, `exllamav3` `1.7.6`, Python `3.12.3`, Linux `6.8.0-134-generic-x86_64`, `warmup=3`, `pairs=10`, timestamp `2026-12-27T02:19:41Z`.

| Benchmark | Baseline median (IQR) ms | Candidate median (IQR) ms | Ratio |
|---|---:|---:|---:|
| `kron_refit_b8_256x256` (single loop vs batched) | 11.205 (0.063) | 2.006 (0.012) | 5.59x |
| `ldlq_2hess_ribbon_512x512` (stock anti-diag loop vs ribbon, mock quantizer) | 12.487 (0.060) | 13.433 (0.105) | 0.93x |
| `sym_pack_roundtrip_1024` (FP32 vs FP16 pack/unpack) | 24.652 (0.091) | 24.714 (0.102) | 1.00x |

Batched Kronecker refit cuts 8x256x256 wall time from 11.21 ms to 2.01 ms (5.59x) by replacing per-tensor launches with batched `bmm` and `cholesky_ex`. At `512x512` with a lightweight mock quantizer, `ribbon_ldlq_2hess` is slightly slower than the unbuffered loop (0.93x) due to ribbon staging overhead; FP16 symmetric pack/unpack matches FP32 latency (1.00x) while halving storage.

## Qwen4-35B-A3B Batched MoE Quantization (Stage A, with YAQA)

Measured on 2x NVIDIA GeForce RTX 5090 (32 GB each) using real 2-sided YAQA Hessians (`qwen4_yaqa_hess`, 260 files, 7.111 GB, 64x2048 rows), comparing `exllamav3` `dev` (`09131db`) against `feat/batched-moe-quant` (`bee3697`):

| Metric | `dev` (s) | `feat/batched-moe-quant` (s) | Speedup |
|---|---:|---:|---:|
| `layers.0` MoE | 94.16 | 50.23 | 1.88x |
| `layers.1` MoE | 75.42 | 49.65 | 1.52x |
| Combined MoE | 169.58 | 99.88 | 1.70x |
| Total wall time | 671.81 | 572.81 | 1.17x |

## Experiment Ledger

Historical run and ablation records are stored in [docs/experiments/ledger.jsonl](experiments/ledger.jsonl).
