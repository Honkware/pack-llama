# pack-llama

Stock-compatible EXL3 quantization with Fisher MILP bit allocation, two-sided Kronecker scale refit, block V/O balancing, and export contract verification.

Every checkpoint produced by `pack-llama` loads unmodified in stock `exllamav3`. Rather than forking the runtime format, `pack-llama` installs reversible in-process hooks via `Exl3HookStack`, injects tighter mathematical transforms and optimal bit allocations during conversion, runs optional post-quantization scale polish, and verifies the resulting shards against the EXL3 binary contract before publishing.

## Install

```bash
pip install -e ".[dev]"
# Optional: adjoint sensitivity via transformers, or faster Hub transfers
pip install -e ".[adjoint,xet]"
```

Requires Python 3.12+ and PyTorch 2.5+. Running `quant`, `sc`, `draft`, or `mtp` requires `exllamav3` and a CUDA GPU; `doctor`, `inspect`, `eval`, and unit tests run on CPU.

## Quickstart

Check host readiness, inspect model traits (0 VRAM), quantize, and verify:

```bash
pack-llama doctor
pack-llama doctor --json
pack-llama inspect -i /path/to/hf-model

pack-llama quant \
  -i /path/to/hf-model \
  -w /path/to/work \
  -o /path/to/out \
  -b 3.5 \
  --effort max

pack-llama eval -o /path/to/out --base-config /path/to/hf-model/config.json
```

See [docs/cli-reference.md](docs/cli-reference.md) for all subcommands (`sc`, `draft`, `mtp`, `yaqa`, `polish`, `publish`, `convert-mistral`), `--effort` profiles, and YAML configs in [configs/](configs/).

## Architecture

The codebase is organized as a strictly acyclic 8-tier DAG enforced by `tests/test_dag_acyclic.py`. Core monoliths are split into cohesive subpackages (`encode/`, `polish/`, `draft/`, `allocate/`, `runner/`), and `import pack_llama` / `pack-llama --help` stay free of `torch`, `scipy`, `transformers`, and `exllamav3` (enforced by `tests/test_lean_import.py`).

Details on tier boundaries, hook lifecycle, and provenance schema v2 are in [docs/architecture.md](docs/architecture.md).

## Benchmarks

Kernel microbenchmarks live in [bench/run_bench.py](bench/run_bench.py) and use warmup, CUDA event timing, paired ABBA ordering, and median + IQR reporting. Reproducible measurements and Qwen4 MoE A/B timings are tracked in [docs/benchmarks.md](docs/benchmarks.md).

```bash
python bench/run_bench.py --out bench_results.json
```

## Development

```bash
ruff check src tests bench
ruff format --check src tests bench
mypy src
pytest -m "not gpu" -q
# On a CUDA host:
pytest -m gpu -v
```

CI runs lint, format checks, `mypy src`, CPU unit tests, wheel build, and a clean-venv smoke test on every push and pull request.
