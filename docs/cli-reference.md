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

## Common Workflows

Quantize a single checkpoint with a preset config:

```bash
pack-llama quant --config configs/max_quality.yaml -i /models/base -w /work/base -o /out/base-3.5bpw -b 3.5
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
