# Architecture

`pack-llama` wraps stock `exllamav3` conversion with a reversible, strictly layered pipeline. Output checkpoints stay binary-compatible with upstream `exllamav3` and end locally at contract verification and benchmarking.

## Tiered DAG

Every subpackage under `src/pack_llama/` belongs to one tier and may import only from the same or lower tiers. `tests/test_dag_acyclic.py` enforces 100% tier coverage, zero upward edges, zero package or intra-package cycles (including nested `polish/blocks`, `draft/heads`, and `cli`), a 1,200-line cap per module, no model-named or phase-named source filenames, and plain ASCII punctuation.

| Tier | Subpackages | Responsibility |
|---:|---|---|
| 0 | `core` | Lean schemas (`specs`), YAML run configs (`config`), topology traits (`traits`), binary contract (`contract`), geometry (`geometry`), consolidated MXFP4/FP8 normalizer (`normalize`), host pool (`pool`), canonical symmetric pack/unpack kernels (`sym_ops`) |
| 1 | `ldlq` | Hessian damping (`hessian`), zero-sync staircase solver (`ribbon_2s`), opt-in 2D push and jagged solvers (`push_2d`), unrotate and fingerprint cache helpers (`unrotate`), pinned state pool (`state_pool`), optional CUDA encoder patches (`ext_kernels`) |
| 2 | `yaqa`, `encode` | 1-pass and streamed YAQA `H_out` collection (`dma`, `syrk`, `ckpt`, `moe_hout`, `stream_layers`, `collector`) and pure EXL3 scale/Kronecker/block-V/O math (`scales`, `kron`, `block_vo`, `scale_meta`) |
| 3 | `calibration`, `exl3_adapter` | Calibration pools, prompts, decontamination, adaptive packs, D-optimal mix solver, CountSketch probe, and the single fail-loud `exllamav3` hook boundary (`stack`, `contract_check`, `patches_*`) |
| 4 | `polish` | Autograd wrappers, Triton kernels, chunked skewed-FKL + OnQ loss streaming, teacher pre-head cache, closed-form ridge, in-place HF `AutoModel` surgery (`surgery_hf`, `trunk_surgery`, `trunk_engine`), trait-composed fallback blocks (`blocks/`), and shared `PolishEngine` (`engine`) |
| 5 | `allocate`, `bench` | Sensitivity measurement (`sensitivity`, `block_kl`, `shaped_ldlq`, `shaped_stream`, `shaped_pullback`), HiGHS MCKP MILP (`milp`, `anchors`), EPTP (`eptp`), and local verification gates/stats (`verify_metrics`, `verify_gates`, `manifest`, `stats`, `runners`, `tier1`) |
| 6 | `draft` | Speculative drafter recipes (`recipe`), embedded quantization (`quant`), acceptance-rate benchmarking (`eval`), and head adapters (`heads/{mtp,mtp_model,mtp_train,mtp_prompts,dfly,dfly_capture,dflash,dflash_ridge,dflash_opt}`) routed into `PolishEngine` |
| 7 | `runner` | Conversion arg compilation (`convert_args`), preflight/normalization (`prep`), single-run orchestration (`orchestrator`), SC/batch/async I/O helpers (`job_stages`), and multi-rung ladder reuse (`ladder`) |
| 8 | `cli`, `__init__` | Stdlib `argparse` CLI (`parser`, `commands`) exposing 9 verb-first subcommands with lazy imports |

## Fail-Loud Adapter Boundary

All runtime monkey-patches against `exllamav3` live inside `src/pack_llama/exl3_adapter/` on one re-entrant LIFO `Exl3HookStack`. `attach_exl3_adapter(..., strict=True)` verifies expected callable symbols and signatures before patching and raises `Exl3AdapterDriftError` if upstream internals drift, with no duplicate fallback math. Explicit `PACK_LLAMA_DISABLE_*` environment variables are the sole opt-out path.

## Generalized Polish Architecture

`PolishEngine` (`src/pack_llama/polish/engine.py`) drives both trunk and speculative-head optimization:

1. HF `AutoModel` submodule surgery (`surgery_hf.py` + `trunk_surgery.py`) swaps `nn.Linear`, 3D MoE expert banks, and non-differentiable linear-attention/PLE submodules in-place.
2. Trait-composed blocks (`polish/blocks/`) run only when no HF `AutoModel` class can load the checkpoint architecture.
3. Speculative heads (`draft/heads/`) implement `PolishTargetAdapter` and dispatch through `PolishEngine.polish_target`.

## Provenance Schema v3

`stamp_provenance` (`src/pack_llama/core/contract.py`) writes `quantization_config.json` with `pack_llama_method = "pack_llama_v3"` and `schema_version = 3` alongside stock EXL3 fields. Contract checks accept legacy `pack_llama_v2` and `honkquant_v1` checkpoints when auditing existing exports.
