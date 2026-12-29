<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.png">
    <img src="assets/banner-light.png" width="480" alt="pack-llama">
  </picture>

  <p>Stock-compatible EXL3 quantization, allocation, polish, and verification.</p>

  <p>
    <img src="https://img.shields.io/badge/python-3.12%2B-3776ab" alt="Python 3.12+">
    <a href="https://github.com/Honkware/pack-llama/actions/workflows/ci.yml"><img src="https://github.com/Honkware/pack-llama/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="Apache-2.0"></a>
  </p>

  <p>
    <a href="#about">About</a> |
    <a href="#getting-started">Getting Started</a> |
    <a href="#docs">Docs</a> |
    <a href="#tests">Tests</a> |
    <a href="#credits">Credits</a>
  </p>
</div>

## About

`pack-llama` wraps stock ExLlamaV3 (`exllamav3`) and emits stock-compatible EXL3 checkpoints that load without custom runtime patches.

- Attaches reversible in-process hooks through one fail-loud `exl3_adapter` that checks upstream symbols before patching.
- Combines Fisher MILP bit allocation, two-sided Kronecker scale refit, block V/O balancing, and generalized `PolishEngine` scale optimization.
- Verifies exported shards and metadata locally with provenance schema v3 checks before finishing.

## Getting Started

Requires Python 3.12+ and PyTorch 2.5+. Commands `calibrate --mode collect`, `yaqa`, `quant`, `ladder`, `polish`, and `draft` require `exllamav3` and a CUDA GPU; `doctor`, `inspect`, `bench --gate`, and unit tests run on CPU.

```bash
pip install -e ".[dev]"
# Optional: adjoint sensitivity via transformers, or Triton/FLA kernels
pip install -e ".[adjoint,fast]"
```

```bash
pack-llama doctor --json
pack-llama inspect -i /path/to/hf-model

pack-llama quant \
  --config configs/max_quality.yaml \
  -i /path/to/hf-model \
  -w /path/to/work \
  -o /path/to/out-3.5bpw \
  -b 3.5

pack-llama ladder \
  -i /path/to/hf-model \
  -w /path/to/work \
  -o /path/to/out \
  -b 2.5,3.0,3.5,4.0

pack-llama bench --gate --model-dir /path/to/out-3.5bpw --base-config /path/to/hf-model/config.json
```

## Docs

- [Architecture](docs/architecture.md)
- [CLI Reference](docs/cli-reference.md)
- [Benchmarks](docs/benchmarks.md)

## Tests

```bash
ruff check src tests bench
ruff format --check src tests bench
mypy src
pytest -m "not gpu" -q
```

## Credits

- [ExLlamaV3](https://github.com/turboderp-org/exllamav3)
- [QTIP](https://github.com/Cornell-RelaxML/qtip)
- YAQA

## License

[Apache-2.0](LICENSE)
