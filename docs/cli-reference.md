# CLI Reference

Run `pack-llama <command> --help` for full flags on any subcommand. Preset YAML configurations live in [configs/](../configs/).

## Subcommands

| Command | Purpose | GPU Required |
|---|---|---|
| `doctor` | Inspect GPUs, RAM, `/dev/shm`, disk, `torch`/`CUDA`/`exllamav3` compatibility, and extension symbols (`--json`) | No |
| `inspect` | Inspect model architecture traits and tensor geometry from safetensors headers (`-i <model>`) | No |
| `calibrate` | Build adaptive packs (`--mode build`), solve D-optimal pool weights (`--mode mix`), or run probe collection (`--mode collect`) | `collect` only |
| `yaqa` | Collect RAM-auto-batched 1-pass or streamed YAQA `H_out` Hessians (`--mode collect`) or blend two directories (`--mode mix`) | `collect` only |
| `quant` | Quantize one EXL3 checkpoint using `exl3_adapter`, MILP allocation, auto consolidated normalization, and optional `PolishEngine` | Yes |
| `ladder` | Quantize a multi-rung bitrate ladder (`-b 2.5,3.0,3.5,4.0`) or `--sc-recipe` stack sharing one `-w` prep cache | Yes |
| `polish` | Run standalone `PolishEngine` scale polish (`auto`, `ridge`, `fast`, `full`, `deep`) against a BF16 reference | Yes |
| `draft` | Quantize, polish, or benchmark (`--bench-tau`) DFlash, DFly, or embedded MTP heads selected by model traits | Yes |
| `bench` | Verify stock EXL3 export contracts and red-flag gates (`--gate`) or evaluate held-out PPL/KLD/compliance suites | Full suite only |

## Effort Profiles

`--effort fast` skips automatic `H_out` collection and polish, uses 128 calibration rows, and runs one Kronecker refit round. `--effort standard` uses 250 calibration rows and automatic polish selection (`POLISH_AUTO_MAX_BPW = 4.2`, `POLISH_HARD_DISABLE_BPW = 4.6`). `--effort max` enables sign search, full polish mode, and probe-free LDLQ-shaped MILP allocation.

If Stage-5 polish runs out of GPU memory, `quant` exits non-zero without trying `ridge`. The failure is recorded under `pack_llama_stage5` in `<out_dir>/quantization_config.json`, and `bench --gate` rejects the checkpoint. A Stage-5 result rejected by its own validation check still falls back to `ridge` in `auto` mode.

Stage-5 first caches BF16 teacher hidden states with the whole teacher on the GPU (`resident`). If that runs out of GPU memory, it retries once with the same teacher in host RAM and one decoder layer at a time on the GPU (`layer_offload`). When the preflight check finds too little VRAM for a resident teacher (1.08 times the BF16 size plus 4 GB), `quant` and `ladder` start with `layer_offload` directly. Both modes run the same Hugging Face teacher. `layer_offload` needs free host RAM for the BF16 weights, the hidden-state cache, and 4 GiB, and the job fails if that is not available. Set `PACK_LLAMA_STAGE5_TEACHER=resident` or `layer_offload` to force one mode: it disables the retry, skips any existing teacher cache file, and overrides the preflight choice. The `exllamav3` layer-streamed teacher, which is numerically different, runs only when `polish --stream-layers` asks for it. Models polished by the trait trunk runner (Qwen4) always use the `exllamav3` teacher and ignore these modes. `teacher_mode` and `teacher_oom_retry` under `pack_llama_stage5` record what ran.

## Key Quantization Flags (`quant`, `ladder`)

| Flag | Purpose |
|---|---|
| `--out-scales auto\|always\|never` | Policy for output-scale refitting and emission (`auto` respects Hessian availability) |
| `--hout-pr-target <float>` | Participation-ratio floor for trace-preserving `H_out` shrinkage (`0` disables) |
| `--hout-rho-max <float>` | Maximum retention weight during PR-targeted `H_out` shrinkage |
| `--hout-diag-cap <float>` | Upper-tail cap on `H_out` diagonal relative to the robust positive median |
| `--no-up-down-fold` | Disable exact pre-quant SwiGLU/GeGLU `up -> down` algebraic folding |
| `--no-ssm-norm-fold` | Disable exact pre-quant SSM norm to `out_proj` algebraic folding |
| `--enable-rms-norm-fold` | Enable opt-in RMSNorm input folding |
| `--polish-train-data <path>` | Optional safetensors pack for `PolishEngine` training |
| `--polish-val-data <path>` | Held-out primary validation safetensors for early stopping and blending |
| `--polish-general-val <path>` | Held-out general-domain safetensors for dual-domain Pareto alpha-blend guarding |
| `--polish-max-general-regress <float>` | Maximum relative regression permitted on general-domain validation KLD |
| `--eptp-max-tensors <int>` | Maximum number of tensors EPTP re-packs (default `48`, YAML `eptp.max_tensors`) |
| `--eptp-min-kl-share <float>` | Share of the summed KL score at which EPTP selection stops (default `0.75`, YAML `eptp.min_kl_share`). `1.0` disables the stop, leaving `--eptp-max-tensors` as the only limit |
| `--eptp-zero-step` | Diagnostic, not for production checkpoints: EPTP re-encodes each selected tensor from its unmodified target weights, with the usual acceptance checks (default off, YAML `eptp.zero_step`) |
| `--checkpoint-interval <sec>` | Layer checkpoint write interval during `exllamav3` conversion |

EPTP (`--eptp`) runs after polish and uses the same training, validation, and general validation rows as Stage-5, including with `--stock-cal`. It scores the checkpoint as written to `<out_dir>`, with polished norms and biases. For each tensor it tries every backtrack scale and keeps the passing one with the lowest validation KLD. `pack_llama_eptp_data` in `<out_dir>/quantization_config.json` records the source, row count, and token count of each set.

## Evaluation Flags (`bench`)

| Flag | Purpose |
|---|---|
| `--gate` | Verify stock `exllamav3` binary contract, provenance metadata, Stage-5 completion, and red-flag checks |
| `--profile main\|unbound` | Select evaluation profile and ship-gate thresholds |
| `--suites wiki2,owt,selfgen` | Comma-separated held-out evaluation suites |
| `--selfgen-trace <path>` | Held-out BF16 self-generation trace JSON for `selfgen` KLD |
| `--baseline-dir <dir>` | Optional baseline EXL3 checkpoint directory for parity comparison |
| `--cal-path <path>` | Calibration safetensors path for disjointness verification |
| `--kv-modes <csv>` | Comma-separated KV cache modes (default `fp16`) |
| `--target-bpw <float>` | Target bitrate used for ship-gate thresholds |
| `--out-json <path>` / `--out-md <path>` | Output JSON and Markdown benchmark reports |

## Common Workflows

Quantize a single checkpoint with a preset config:

```bash
pack-llama quant --config configs/max_quality.yaml -i /models/base -w /work/base -o /out/base-3.5bpw -b 3.5
```

Quantize with PR-targeted `H_out` shrinkage and dual-domain guarded polish:

```bash
pack-llama quant -i /models/base -w /work/base -o /out/base-3.5bpw -b 3.5 \
  -hess /work/base_yaqa_hess --out-scales auto --hout-pr-target 0.05 \
  -cd /work/cal_train.safetensors \
  --polish-train-data /work/polish_train.safetensors \
  --polish-val-data /work/cal_val.safetensors \
  --polish-general-val /work/general_val.safetensors \
  --effort max --polish auto
```

Quantize a multi-rung ladder sharing cached prep artifacts and Hessians:

```bash
pack-llama ladder -i /models/base -w /work/base -o /out/base -b 2.5,3.0,3.5,4.0 --effort max --hessians /work/base_yaqa_hess
```

Verify an exported checkpoint against the stock `exllamav3` contract:

```bash
pack-llama bench --gate --model-dir /out/base-3.5bpw --base-config /models/base/config.json
```

Run standalone `PolishEngine` polish on an existing checkpoint:

```bash
pack-llama polish --base-model /models/base -o /out/base-3.0bpw -b 3.0 -cd /work/cal.safetensors --mode auto
```

Check host diagnostics as JSON:

```bash
pack-llama doctor --json
```
