# Architecture

`pack-llama` wraps stock `exllamav3` conversion with reversible, strictly layered hooks. Output checkpoints load directly in upstream `exllamav3`.

## Tiered DAG

Every subpackage under `src/pack_llama/` imports only from its own tier or below. `tests/test_dag_acyclic.py` enforces zero cycles, a 1,200-line module cap, and plain naming.

| Tier | Subpackages | Responsibility |
|---:|---|---|
| 0 | `core` | Schemas, configs, traits, EXL3 contract, normalization, symmetric pack/unpack kernels |
| 1 | `ldlq` | Hessian damping, PR shrinkage, median diag cap, ribbon/push solvers, optional CUDA patches |
| 2 | `yaqa`, `encode` | 1-pass/compact/streamed `H_out` collection and scale/Kronecker/V-O/algebraic folding math |
| 3 | `calibration`, `exl3_adapter` | Pools, boilerplate-aware decontam, BFD packing, D-optimal mix solver, and fail-loud `exllamav3` hooks |
| 4 | `polish` | Triton loss streaming, log-coordinate HF surgery, Pareto alpha blending, fallback blocks, `PolishEngine` |
| 5 | `allocate`, `bench` | Sensitivity probes, HiGHS MILP allocation, EPTP, contract gates, and eval metrics |
| 6 | `draft` | DFlash, DFly, and MTP head quantization and polishing via `PolishEngine` |
| 7 | `runner` | Arg compilation, prep, orchestration, and multi-rung ladder reuse |
| 8 | `cli` | Stdlib `argparse` CLI with 9 subcommands and lazy imports |

## Key Invariants

- All `exllamav3` patches install through `Exl3HookStack` (`exl3_adapter/`), verify upstream symbols before patching (`Exl3AdapterDriftError` on drift), and opt out only via `PACK_LLAMA_DISABLE_*`.
- `patches_fold.py` applies exact SwiGLU/GeGLU `up -> down`, SSM norm, and opt-in RMSNorm folds; `patches_ptq.py` passes aligned assistant/boundary `tmask` weights into `capture_H`; `calibration/packing.py` sweeps boilerplate tokens before n-gram decontam and packs EOS-separated rows in length blocks.
- `PolishEngine` swaps linear, MoE, and linear-attention layers in-place using bounded sign-preserving log-coordinate deltas (`base * exp(clamp(delta, -d_max, d_max))`). `alpha_blend.py` picks the largest blend `alpha*` in `[0, 1]` that improves primary val KLD without regressing general val KLD past tolerance. Trait-composed `polish/blocks/` run only when no HF `AutoModel` class fits.
