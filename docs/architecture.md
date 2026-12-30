# Architecture

`pack-llama` wraps stock `exllamav3` conversion with a reversible, strictly layered pipeline. Output checkpoints stay binary-compatible with upstream `exllamav3` and end locally at contract verification and benchmarking.

## Tiered DAG

Every subpackage under `src/pack_llama/` belongs to one tier and may import only from the same or lower tiers. `tests/test_dag_acyclic.py` enforces 100% tier coverage, zero upward edges, zero package or intra-package cycles (including nested `polish/blocks`, `draft/heads`, and `cli`), a 1,200-line cap per module, no model-named or phase-named source filenames, and plain ASCII punctuation.

| Tier | Subpackages | Responsibility |
|---:|---|---|
| 0 | `core` | Lean schemas (`specs`), YAML run configs (`config`), topology traits (`traits`), binary contract (`contract`), geometry (`geometry`), consolidated MXFP4/FP8 normalizer (`normalize`), host pool (`pool`), canonical symmetric pack/unpack kernels (`sym_ops`) |
| 1 | `ldlq` | Hessian damping, PR-targeted `H_out` shrinkage, and robust median diagonal capping (`hessian`), zero-sync staircase solver (`ribbon_2s`), opt-in 2D push and jagged solvers (`push_2d`), unrotate and fingerprint cache helpers (`unrotate`), pinned state pool (`state_pool`), optional CUDA encoder patches (`ext_kernels`) |
| 2 | `yaqa`, `encode` | 1-pass, compact (`diag_only_suffixes`), and streamed YAQA `H_out` collection with `tok_weight_sums` checkpointing (`dma`, `syrk`, `ckpt`, `moe_hout`, `stream_layers`, `collector`) and pure EXL3 scale, Kronecker, block-V/O, and algebraic folding math (`scales`, `kron`, `block_vo`, `algebraic_fold`, `scale_meta`) |
| 3 | `calibration`, `exl3_adapter` | Calibration pools, prompts, decontamination, boilerplate-masked token sweeping and EOS-separated BFD packing (`packing`), adaptive packs (`adaptive`), D-optimal mix solver, CountSketch probe, and the single fail-loud `exllamav3` hook boundary (`stack`, `contract_check`, `patches_2sided`, `patches_block_vo`, `patches_encode`, `patches_fold`, `patches_moe`, `patches_ptq`) |
| 4 | `polish` | Autograd wrappers, Triton kernels, chunked skewed-FKL + OnQ loss streaming (`loss_stream`), teacher pre-head cache, closed-form ridge, bounded multiplicative log-coordinate HF `AutoModel` surgery (`surgery_hf`, `trunk_surgery`, `trunk_engine`), bitrate-calibrated schedules and dual-domain Pareto alpha blending (`alpha_blend`), trait-composed fallback blocks (`blocks/`), and shared `PolishEngine` (`engine`) |
| 5 | `allocate`, `bench` | Sensitivity measurement (`sensitivity`, `block_kl`, `shaped_ldlq`, `shaped_stream`, `shaped_pullback`), HiGHS MCKP MILP (`milp`, `anchors`), EPTP (`eptp`), and local verification gates/stats (`verify_metrics`, `verify_gates`, `manifest`, `stats`, `runners`, `tier1`) |
| 6 | `draft` | Speculative drafter recipes (`recipe`), embedded quantization (`quant`), acceptance-rate benchmarking (`eval`), and head adapters (`heads/{mtp,mtp_model,mtp_train,mtp_prompts,dfly,dfly_capture,dflash,dflash_ridge,dflash_opt}`) routed into `PolishEngine` |
| 7 | `runner` | Conversion arg compilation (`convert_args`), preflight/normalization and aligned polish bundle loading (`prep`), single-run orchestration (`orchestrator`), SC/batch/async I/O helpers (`job_stages`), and multi-rung ladder reuse (`ladder`) |
| 8 | `cli`, `__init__` | Stdlib `argparse` CLI (`parser`, `commands`) exposing 9 verb-first subcommands with lazy imports |

## Fail-Loud Adapter Boundary

All runtime monkey-patches against `exllamav3` live inside `src/pack_llama/exl3_adapter/` on one re-entrant LIFO `Exl3HookStack`. `attach_exl3_adapter(..., strict=True)` verifies expected callable symbols and signatures before patching and raises `Exl3AdapterDriftError` if upstream internals drift, with no duplicate fallback math. Explicit `PACK_LLAMA_DISABLE_*` environment variables are the sole opt-out path.

`patches_fold.py` installs exact pre-quant algebraic folds (SwiGLU/GeGLU `up -> down`, SSM norm to `out_proj`, and opt-in RMSNorm folding) while `patches_ptq.py` propagates aligned assistant/boundary `token_weights` and `tmask` rows into `capture_H`.

## Calibration Packing and Decontamination

`calibration/packing.py` provides:

- `iter_clean_ngrams`: O(L) two-pass token-level boilerplate sweep that skips any n-gram touching template/header tokens, eliminating header-to-user boundary collisions across both single and packed multi-document rows and checking all content-token n-grams.
- `detect_recurring_boilerplate_ngrams`: automatic corpus-level detection of dynamic system headers shared across `>= 50%` of unique rows in a pool or eval trace.
- `build_assistant_token_weights` and `detect_shared_prefix_len`: aligned `(token_weights, tmask)` emphasizing assistant responses and response/post-think boundaries while downweighting dynamic headers.
- `pack_pool_documents` and `interleave_length_blocked`: EOS-separated best-fit-decreasing packing with length-blocked stratification.

## Generalized Polish Architecture

`PolishEngine` (`src/pack_llama/polish/engine.py`) drives both trunk and speculative-head optimization:

1. HF `AutoModel` submodule surgery (`surgery_hf.py` + `trunk_surgery.py`) swaps `nn.Linear`, 3D MoE expert banks, and non-differentiable linear-attention/PLE submodules in-place using bounded sign-preserving log-coordinate deltas (`base * exp(clamp(delta, -d_max, d_max))`) and automatic norm offset probing (`w` vs `1 + w`).
2. `alpha_blend.py` calibrates learning rate, steps, and decoupled L2 anchor weight by bitrate, then selects the largest Pareto-feasible blend `alpha*` in `[0, 1]` that improves primary validation KLD without regressing held-out general-domain KLD beyond tolerance.
3. Trait-composed blocks (`polish/blocks/`) run only when no HF `AutoModel` class can load the checkpoint architecture.
4. Speculative heads (`draft/heads/`) implement `PolishTargetAdapter` and dispatch through `PolishEngine.polish_target`.

## Provenance Schema v3

`stamp_provenance` (`src/pack_llama/core/contract.py`) writes `quantization_config.json` with `pack_llama_method = "pack_llama_v3"` and `schema_version = 3` alongside stock EXL3 fields. Contract checks accept legacy `pack_llama_v2` and `honkquant_v1` checkpoints when auditing existing exports.
