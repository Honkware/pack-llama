# Architecture

`pack-llama` wraps stock `exllamav3` conversion with a reversible, strictly layered pipeline. Checkpoints remain binary-compatible with upstream `exllamav3`.

## Tiered DAG

Every top-level module and subpackage under `src/pack_llama/` belongs to one tier and may only import from the same or lower tiers. `tests/test_dag_acyclic.py` enforces 100% tier coverage, zero upward edges, zero package cycles, and zero intra-package file cycles.

| Tier | Modules | Responsibility |
|---:|---|---|
| 0 | `specs`, `cuda_patch`, `calibrate`, `config`, `sym_ops`, `hooks`, `draft_opt`, `fast_2sided`, `mistral_convert`, `moe_batch` | Dataclasses, shared upper-tri/Cholesky ops, `Exl3HookStack`, CUDA patcher, fast 2-sided LDLQ, batched MoE hooks, calibration packing |
| 1 | `traits`, `pool`, `hessian`, `fast_convert`, `yaqa_fast`, `mtp_opt` | Canonical model topology and trait detection, host probing, Hessian utilities, YAQA collection, DFly MTP optimization |
| 2 | `contract`, `encode` | Stock EXL3 export contract verification, schema v2 provenance stamping, quantization hooks (`scales`, `kron`, `hooks`, `block_vo`) |
| 3 | `geometry`, `polish` | Tensor role/geometry classification and post-quantization polish (`autograd`, `stage5`, `ridge`, `stream`) |
| 4 | `allocate`, `eptp`, `verify` | GA-EB anchoring, HiGHS MCKP MILP allocation (`milp`, `sensitivity`, `recipe`, `shaped_sens`), EPTP, red-flag checks |
| 5 | `draft`, `publish` | DFlash-2 drafter pipeline (`recipe`, `dfly`, `polish`, `eval`) and Xet/HF publishing with contract gate |
| 6 | `runner` | Job orchestration (`hooks`, `convert_args`, `prep`, `orchestrator`) |
| 7 | `cli`, `__init__` | Stdlib `argparse` CLI with lazy imports and lightweight package root |

## Hook Lifecycle (`Exl3HookStack`)

In-process monkey-patches against `exllamav3` are owned by `Exl3HookStack` (`src/pack_llama/hooks.py`). During `run_quant_job`, environment overrides (`EXL3_SIDE_QTENSORS_CACHE`), `fast_2sided` hooks, `encode` hooks, block V/O hooks, `moe_batch` hooks, and runner hooks are registered on one re-entrant LIFO stack. On normal exit or exception, every teardown callback runs in strict reverse order, stats are captured before hooks are removed, and individual teardown errors are collected without blocking remaining cleanups.

## Canonical Shared Primitives

Symmetric upper-triangular packing, unpacking, and batched Cholesky factorization live in `src/pack_llama/sym_ops.py`. Model topology and trait detection live in `src/pack_llama/traits.py` (`inspect_topology`); `contract.inspect_model_topology` delegates directly to it. Safe bounded safetensors header parsing (`MAX_SAFETENSORS_HEADER_BYTES = 64 MiB`) lives in `src/pack_llama/traits.py`.

## Lean Imports

`import pack_llama` and `pack-llama --help` avoid importing `torch`, `scipy`, `transformers`, and `exllamav3`. `src/pack_llama/cli.py` resolves `runner` symbols lazily via `_runner_attr` and module-level `__getattr__`. This is guarded by subprocess tests in `tests/test_lean_import.py`.

## Provenance Schema v2

`stamp_provenance` (`src/pack_llama/contract.py`) writes `quantization_config.json` with `pack_llama_method = "pack_llama_v2"` alongside stock EXL3 fields plus `schema_version: 2`, `package_version`, `git_sha`, `exllamav3_version`, `torch_version`, `cuda_version`, `hardware`, `config_digest` (SHA-256 of canonical sorted config JSON), and `created_at_utc`.

`publish_checkpoint` enforces `assert_export_contract(root)` by default before uploading.
