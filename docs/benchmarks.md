# Benchmarks

## Methodology

Kernel microbenchmarks are implemented in [bench/run_bench.py](../bench/run_bench.py). Each benchmark runs explicit warmup iterations, measures CUDA elapsed time with `torch.cuda.Event` and `torch.cuda.synchronize()` (or `time.perf_counter()` on CPU), interleaves baseline and candidate in paired ABBA order, and reports median and interquartile range (IQR) along with full hardware, driver, CUDA, PyTorch, Python, and git SHA provenance.

Run locally or on a CUDA host:

```bash
python bench/run_bench.py --out bench_results.json
# Quick CPU smoke test:
python bench/run_bench.py --quick --device cpu
```

## Qwen4-35B-A3B Batched MoE Quantization (Stage A, with YAQA)

Measured on 2x NVIDIA GeForce RTX 5090 (32 GB each) using real 2-sided YAQA Hessians (`qwen4_yaqa_hess`, 260 files, 7.111 GB, 64x2048 rows), comparing `exllamav3` `dev` (`09131db`) against `feat/batched-moe-quant` (`bee3697`):

| Metric | `dev` (s) | `feat/batched-moe-quant` (s) | Speedup |
|---|---:|---:|---:|
| `layers.0` MoE | 94.16 | 50.23 | 1.88x |
| `layers.1` MoE | 75.42 | 49.65 | 1.52x |
| Combined MoE | 169.58 | 99.88 | 1.70x |
| Total wall time | 671.81 | 572.81 | 1.17x |

## RTX 5090 Kernel Microbenchmarks

Pending final RTX 5090 run of `bench/run_bench.py` after the active Qwen4 quantization suite completes. Results and provenance JSON summary will be recorded here.

## Experiment Ledger

Historical run and ablation records are stored in [docs/experiments/ledger.jsonl](experiments/ledger.jsonl).
