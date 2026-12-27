# Changelog

## Unreleased

Hardened core correctness, concurrency, and bounds across `fast_2sided`, `cuda_patch`, `pool`, `geometry`, `traits`, `contract`, `yaqa_fast`, `draft_opt`, `mtp_opt`, `encode`, `mistral_convert`, and `publish`.

Refactored monolith modules into strictly acyclic subpackages: `encode/`, `polish/`, `draft/`, `allocate/`, and `runner/`. Added shared `sym_ops.py` for upper-triangular packing and batched Cholesky, unified reversible monkey-patching in `Exl3HookStack` (`hooks.py`), and consolidated topology detection in `traits.inspect_topology`.

Fixed Qwen4 `shaped_sens` host RAM spike by streaming layer activations with O(1)-layer memory in `allocate/shaped_sens.py`.

Upgraded CI and quality gates: full package + intra-package DAG acyclicity check (`tests/test_dag_acyclic.py`), lean-import subprocess checks (`tests/test_lean_import.py`), deterministic RNG fixture (`tests/conftest.py`), CUDA parity suite (`tests/test_gpu_parity.py`, `@pytest.mark.gpu`), `mypy src`, `ruff format --check`, wheel build, and clean-venv smoke test.

Added paired ABBA kernel microbenchmark (`bench/run_bench.py`), provenance `schema_version: 2`, enriched `pack-llama doctor` (text + `--json`), and peer-calibrated documentation under `docs/`. Moved `experiment_ledger.jsonl` to `docs/experiments/ledger.jsonl`.
