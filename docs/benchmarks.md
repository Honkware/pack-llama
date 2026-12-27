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

Measured at `pack-llama` commit `b40c17c` (`pytest -m gpu -v`: 5/5 passed across 2x RTX 5090, including multi-GPU Triton thread safety; `pack-llama doctor --json`: 0 warnings, `triton_gather_ready=true`). Full suite confirmation at `43ab054` on the same 2x RTX 5090 host passed 219/219 tests (214 CPU + 5 GPU).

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

## Qwen4-35B-A3B End-to-End Quantization and Evaluation (Stages B and C)

Quantized with real 2-sided YAQA Hessians, `--effort max --out-scales auto -ngb 8`, and `--polish auto` (module-streamed closed-form `ridge` on 3.0 and 3.5 bpw; off on 4.0 bpw). Full `stage5`/`full` polish is skipped because the BF16 checkpoint is ~106 GB with a single 38.15 GiB `ngram_embedding` tensor that exceeds a 32 GB GPU. WikiText-2 metrics were measured via module-streamed `eval/qbench.py -d 0` on 32x2048 rows against exact BF16 logits.

| Target | Layer / Head bpw | WikiText-2 PPL (delta vs BF16) | Mean KLD | Median KLD | Wall (min) | Disk GB (weights + ngram) | Ridge polish | `pack-llama eval` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| BF16 ref | 16.000 / 16.000 | 7.5835 | n/a | n/a | n/a | n/a | n/a | n/a |
| Noise floor | 16.000 / 16.000 | 7.5764 (-0.0070) | 0.0150 | 0.0045 | n/a | n/a | n/a | n/a |
| 3.0 bpw | 3.058 / 6.008 | 7.7253 (+0.1418) | 0.1324 | 0.0457 | 34.63 | 36.756 (15.956 + 20.800) | 80/80 accepted | pass (0 violations) |
| 3.5 bpw | 3.557 / 6.008 | 7.6696 (+0.0862) | 0.0843 | 0.0277 | 36.77 | 38.858 (18.057 + 20.800) | 71/80 accepted | pass (0 violations) |
| 4.0 bpw | 4.056 / 6.008 | 7.6177 (+0.0343) | 0.0538 | 0.0175 | 34.60 | 40.959 (20.158 + 20.800) | off (`auto`) | pass (0 violations) |

Single-GPU RTX 5090 (32 GB) allocated VRAM and greedy MTP speculative-decode throughput (`eval/spec_decode.py -mtp -tokens 256 -nbl`):

| Target | VRAM no-MTP / MTP (GiB) | Coding | Agentic, code | Agentic, curl | Creative | Repetition |
|---|---:|---:|---:|---:|---:|---:|
| 3.0 bpw | 13.673 / 14.147 | 343.92 t/s (2.54/4.00) | 400.09 t/s (3.17/4.00) | 317.63 t/s (2.30/4.00) | 189.21 t/s (0.92/4.00) | 423.16 t/s (3.92/4.00) |
| 3.5 bpw | 15.673 / 16.022 | 323.52 t/s (2.40/4.00) | 375.22 t/s (3.11/4.00) | 331.43 t/s (2.45/4.00) | 229.91 t/s (1.46/4.00) | 392.50 t/s (3.83/4.00) |
| 4.0 bpw | 17.548 / 18.022 | 331.47 t/s (2.43/4.00) | 187.03 t/s (3.11/4.00) | 325.39 t/s (2.53/4.00) | 190.77 t/s (1.01/4.00) | 142.27 t/s (3.83/4.00) |

All three checkpoints fit on one 32 GB RTX 5090 with or without MTP and pass generation sanity checks. On 4.0 bpw, acceptance rates matched 3.0/3.5 bpw (`3.11/4.00` on Agentic code, `3.83/4.00` on repetition) while two categories saw lower single-run throughput (`187.03` and `142.27 t/s`).

## Experiment Ledger

Historical run and ablation records are stored in [docs/experiments/ledger.jsonl](experiments/ledger.jsonl).
