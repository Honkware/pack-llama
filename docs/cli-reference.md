# CLI Reference

Run `pack-llama <command> --help` for full flags on any subcommand. Preset YAML configurations live in [configs/](../configs/).

## Subcommands

| Command | Purpose | GPU Required |
|---|---|---|
| `doctor` | Inspect GPUs, RAM, `/dev/shm`, disk, `torch`/`CUDA`/`exllamav3` compatibility, and `exllamav3_ext` symbols (`--json` for full JSON) | No |
| `inspect` | Inspect model architecture traits and tensor geometry from headers (`-i <model>`) | No |
| `quant` | Run stock `exllamav3` conversion with `pack-llama` hooks, recipe compilation, optional polish, and contract check | Yes |
| `sc` | Run cached `exllamav3` SC flow (trace, measure, MILP optimize, convert) | Yes |
| `draft` | Quantize a standalone DFlash-2 drafter with target-coupled cache, 16-bit glue, ridge polish, and tau benchmark | Yes |
| `mtp` | Calibrate, allocate, and `.svh`-polish an embedded DFly2/DFly2-LC MTP drafter (`exllamav3 >= 1.7.6`) | Yes |
| `yaqa` | Collect RAM-auto-batched 2-sided YAQA `H_out` Hessians or blend two Hessian directories | Yes |
| `polish` | Polish an existing stock EXL3 checkpoint against its BF16 teacher (`ridge`, `fast`, `full`, `deep`) | Yes |
| `eval` | Verify stock `exllamav3` export contract and optional diagnostic red-flag gates | No |
| `publish` | Verify export contract and upload checkpoint via Xet to Hugging Face | No |
| `convert-mistral` | Losslessly convert Mistral consolidated NemoChonk checkpoints to HF format preserving MXFP4/FP8 packing | No |

## Effort Profiles

`--effort fast` skips automatic `H_out` collection and polish, uses 128 calibration rows, and runs a single Kronecker refit round. `--effort standard` uses 250 calibration rows and automatic polish selection (`stage5` at `<= 3.0 bpw` when VRAM fits, `ridge` below `4.0 bpw`, `off` at `>= 4.0 bpw`). `--effort max` enables sign search, full polish selection, and probe-free LDLQ-shaped MILP allocation with O(1)-layer activation streaming.

Polish policy thresholds are centralized in `src/pack_llama/specs.py` (`POLISH_AUTO_MAX_BPW = 3.0`, `POLISH_HARD_DISABLE_BPW = 4.0`, `resolve_polish_auto_action`).

## Common Workflows

Quantize at multiple bitrates reusing cached preparation artifacts:

```bash
pack-llama quant \
  -i /models/qwen4 \
  -w /work/qwen4 \
  -o /out/qwen4 \
  -b 3.0,3.5,4.0 \
  --effort max \
  --hessians /work/qwen4_yaqa_hess \
  --out-scales auto
```

Verify a finished checkpoint and stamp provenance:

```bash
pack-llama eval -o /out/qwen4_3.5bpw --base-config /models/qwen4/config.json
```

Polish an existing checkpoint with diagonal ridge or Stage 5:

```bash
pack-llama polish \
  --base-model /models/qwen4 \
  -o /out/qwen4_3.0bpw \
  --mode auto
```

## Diagnostics

`pack-llama doctor` prints a compact one-block summary (versions, GPUs, available RAM, free disk, and warnings). Pass `--json` for machine-readable output suitable for CI and scripts:

```bash
pack-llama doctor
pack-llama doctor --json
```
