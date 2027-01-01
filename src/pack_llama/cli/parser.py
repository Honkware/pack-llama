"""Tier 8 lean argparse CLI exposing 9 verb-first subcommands."""

from __future__ import annotations

import argparse
from typing import Any

from .commands import (
    cmd_bench,
    cmd_calibrate,
    cmd_doctor,
    cmd_draft,
    cmd_inspect,
    cmd_ladder,
    cmd_polish,
    cmd_quant,
    cmd_yaqa,
    cmd_yaqa_blend,
)

SUBCOMMANDS: tuple[str, ...] = (
    "doctor",
    "inspect",
    "calibrate",
    "yaqa",
    "quant",
    "ladder",
    "polish",
    "draft",
    "bench",
)


def _add_shared_quant_args(parser: argparse.ArgumentParser, *, bits_help: str) -> None:
    parser.add_argument("--config", default=None, help="YAML run-config file")
    parser.add_argument(
        "-i", "--in-dir", dest="in_dir", default=None, help="Base HF/consolidated model dir"
    )
    parser.add_argument(
        "-w", "--work-dir", dest="work_dir", default=None, help="Scratch working directory"
    )
    parser.add_argument(
        "-o", "--out-dir", dest="out_dir", default=None, help="Output EXL3 checkpoint directory"
    )
    parser.add_argument("-b", "--bits", dest="bits", default=None, help=bits_help)
    parser.add_argument(
        "-hb", "--head-bits", dest="head_bits", type=float, default=None, help="lm_head bitrate"
    )
    parser.add_argument(
        "-eb", "--embed-bits", dest="embed_bits", type=int, default=None, help="Embedding bitrate"
    )
    parser.add_argument(
        "-vb",
        "--vision-bits",
        dest="vision_bits",
        type=int,
        default=None,
        help="Vision tower bitrate",
    )
    parser.add_argument(
        "-mb",
        "--mtp-bits",
        dest="mtp_bits",
        type=float,
        default=None,
        help="Embedded MTP head bitrate",
    )
    parser.add_argument(
        "-ngb", "--ngram-bits", dest="ngram_bits", type=int, default=None, help="PLE/Engram bitrate"
    )
    parser.add_argument(
        "-ngf", "--ngram-file", dest="ngram_file", default=None, help="Cached Engram table path"
    )
    parser.add_argument(
        "-cr", "--cal-rows", dest="cal_rows", type=int, default=None, help="Calibration rows"
    )
    parser.add_argument(
        "-cc",
        "--cal-cols",
        dest="cal_cols",
        type=int,
        default=None,
        help="Calibration sequence length",
    )
    parser.add_argument(
        "-cd", "--cal-data", dest="cal_data", default=None, help="Calibration safetensors path"
    )
    parser.add_argument(
        "--polish-val-data",
        dest="polish_val_data",
        default=None,
        help="Held-out polish validation safetensors",
    )
    parser.add_argument(
        "--stock-cal", dest="stock_cal", action="store_true", help="Use stock calibration packing"
    )
    parser.add_argument(
        "-hess", "--hessians", dest="hessians", default=None, help="YAQA Hessian directory"
    )
    parser.add_argument(
        "--one-sided-hout",
        dest="one_sided_hout",
        action="store_true",
        help="Use 1-sided H_out mode",
    )
    parser.add_argument(
        "--out-scales",
        dest="out_scales",
        default=None,
        help="Output scales policy (auto/always/never)",
    )
    parser.add_argument(
        "-hreg",
        "--hessians-reg",
        dest="hessians_reg",
        type=float,
        default=None,
        help="Hessian regularization",
    )
    parser.add_argument(
        "-rcp", "--recipe", dest="recipe", default=None, help="Explicit EXL3 YAML recipe path"
    )
    parser.add_argument(
        "--prep-dir", dest="prep_dir", default=None, help="Shared prep cache directory"
    )
    parser.add_argument(
        "-d", "--devices", dest="devices", default=None, help="Comma-separated CUDA device indices"
    )
    parser.add_argument(
        "--shard-size-mb",
        dest="shard_size_mb",
        type=int,
        default=None,
        help="Max output shard size in MiB",
    )
    parser.add_argument(
        "--effort", default=None, choices=("fast", "standard", "high", "max"), help="Effort profile"
    )
    parser.add_argument(
        "--alloc-mode",
        dest="alloc_mode",
        choices=("auto", "sc", "flat"),
        default=None,
        help="Allocation mode",
    )
    parser.add_argument(
        "--polish",
        dest="polish_mode",
        choices=("auto", "off", "ridge", "fast", "full", "deep"),
        default=None,
        help="Post-quantization polish mode",
    )
    parser.add_argument(
        "--no-auto-polish-mix",
        dest="no_auto_polish_mix",
        action="store_true",
        help="Disable automatic polish pool weighting",
    )
    parser.add_argument(
        "--no-feed-cold-experts",
        dest="no_feed_cold_experts",
        action="store_true",
        help="Disable cold-expert Hessian supplement",
    )
    parser.add_argument(
        "--polish-onpolicy-frac",
        dest="polish_onpolicy_frac",
        type=float,
        default=None,
        help="Override on-policy fraction in polish",
    )
    parser.add_argument(
        "--no-onq", dest="no_onq", action="store_true", help="Disable OnQ anti-loop loss term"
    )
    parser.add_argument(
        "--polish-train-data",
        dest="polish_train_data",
        default=None,
        help="Optional polish training safetensors pack",
    )
    parser.add_argument(
        "--polish-general-val",
        dest="polish_general_val",
        default=None,
        help="Optional held-out general validation safetensors pack for dual-domain guard",
    )
    parser.add_argument(
        "--polish-max-general-regress",
        dest="polish_max_general_regress",
        type=float,
        default=None,
        help="Max allowed relative regression on general validation KLD",
    )
    parser.add_argument(
        "--hout-pr-target",
        dest="hout_pr_target",
        type=float,
        default=None,
        help="PR-targeted H_out shrinkage floor (0 disables)",
    )
    parser.add_argument(
        "--hout-rho-max",
        dest="hout_rho_max",
        type=float,
        default=None,
        help="Max retention weight for PR-targeted H_out shrinkage",
    )
    parser.add_argument(
        "--hout-diag-cap",
        dest="hout_diag_cap",
        type=float,
        default=None,
        help="Max H_out diagonal ratio cap",
    )
    parser.add_argument(
        "--no-up-down-fold",
        dest="no_up_down_fold",
        action="store_true",
        help="Disable pre-quant SwiGLU/GeGLU up->down folding",
    )
    parser.add_argument(
        "--no-ssm-norm-fold",
        dest="no_ssm_norm_fold",
        action="store_true",
        help="Disable pre-quant SSM norm->o_proj folding",
    )
    parser.add_argument(
        "--enable-rms-norm-fold",
        dest="enable_rms_norm_fold",
        action="store_true",
        help="Enable opt-in RMSNorm input folding",
    )
    parser.add_argument(
        "--sign-search", dest="sign_search", action="store_true", help="Enable Hadamard sign search"
    )
    parser.add_argument(
        "--sign-search-trials",
        dest="sign_search_trials",
        type=int,
        default=None,
        help="Sign search trial count",
    )
    parser.add_argument(
        "--kron-refit-rounds",
        dest="kron_refit_rounds",
        type=int,
        default=None,
        help="Kronecker refit rounds",
    )
    parser.add_argument(
        "--adjoint-alloc",
        dest="adjoint_alloc",
        action="store_true",
        help="Enable adjoint H_out allocation",
    )
    parser.add_argument(
        "--eptp", dest="enable_eptp", action="store_true", help="Enable EPTP refinement"
    )
    parser.add_argument(
        "--eptp-max-tensors",
        dest="eptp_max_tensors",
        type=int,
        default=None,
        help="Maximum tensors EPTP re-packs (default 48)",
    )
    parser.add_argument(
        "--eptp-min-kl-share",
        dest="eptp_min_kl_share",
        type=float,
        default=None,
        help="Share of the summed KL score at which EPTP selection stops (default 0.75, 1.0 disables)",
    )
    parser.add_argument(
        "--eptp-zero-step",
        dest="eptp_zero_step",
        action="store_true",
        help="Diagnostic: EPTP re-encodes the unmodified target weights instead of stepped ones",
    )
    parser.add_argument(
        "--eptp-clip-ratio",
        dest="eptp_clip_ratio",
        type=float,
        default=None,
        help="Adaptive trust-region clip ratio for EPTP",
    )
    parser.add_argument(
        "--eptp-patience",
        dest="eptp_patience",
        type=int,
        default=None,
        help="Consecutive EPTP rejections before early stop",
    )
    parser.add_argument(
        "--eptp-use-tile-cd",
        dest="eptp_use_tile_cd",
        action="store_true",
        help="Enable post-repack tile_cd_requant under EPTP",
    )
    parser.add_argument(
        "--no-eptp-general-val-guard",
        dest="no_eptp_general_val_guard",
        action="store_true",
        help="Disable dual-domain general_val guard in EPTP",
    )
    parser.add_argument(
        "--hz-weighted-hin",
        dest="hz_weighted_hin",
        action="store_true",
        help="Enable HZ-PTQ token-gradient-weighted H_in",
    )
    parser.add_argument(
        "--hz-weight-gamma",
        dest="hz_weight_gamma",
        type=float,
        default=None,
        help="Exponent gamma for HZ-PTQ token gradient weighting",
    )
    parser.add_argument(
        "--hz-hin-beta",
        dest="hz_hin_beta",
        type=float,
        default=None,
        help="Blend weight beta for trace-matched H_in_hz",
    )
    parser.add_argument(
        "--hz-max-in-dim",
        dest="hz_max_in_dim",
        type=int,
        default=None,
        help="Max in_features for full 2D HZ-PTQ H_in accumulation (default 8192)",
    )
    parser.add_argument(
        "--fastkron",
        dest="enable_fastkron",
        action="store_true",
        help="Enable FastKron cubic two-sided Kronecker LDLQ",
    )
    parser.add_argument(
        "--stop-after",
        dest="stop_after",
        choices=("allocate", "encode", "polish"),
        default=None,
        help="Stop cleanly after the given stage boundary and emit stage_receipt.json",
    )
    parser.add_argument(
        "--polish-from",
        dest="polish_from",
        default=None,
        help="Immutable encode snapshot directory to stage into --out-dir and polish directly",
    )
    parser.add_argument(
        "--polish-resume",
        dest="polish_resume",
        action="store_true",
        help="Resume Stage-5 polish from an existing step checkpoint",
    )
    parser.add_argument(
        "--polish-ckpt-every",
        dest="polish_ckpt_every",
        type=int,
        default=None,
        help="Save atomic Stage-5 polish step checkpoint every N steps (default 16)",
    )
    parser.add_argument(
        "--telemetry-jsonl",
        dest="telemetry_jsonl",
        default=None,
        help="Append structured JSONL telemetry events to this file",
    )
    parser.add_argument(
        "--no-swap", dest="no_swap", action="store_true", help="Disable Hessian CPU swap"
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint")
    parser.add_argument(
        "--checkpoint-interval",
        dest="checkpoint_interval",
        type=int,
        default=None,
        help="Layer checkpoint interval",
    )
    parser.add_argument(
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Emit plan without running conversion",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level pack-llama v3.0.0 CLI parser."""
    from .. import __version__

    parser = argparse.ArgumentParser(
        prog="pack-llama",
        description="Stock-compatible EXL3 quantization, optimal bit allocation, polish, and verification",
    )
    parser.add_argument("--version", action="version", version=f"pack-llama {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    doc = sub.add_parser("doctor", help="Inspect GPUs, RAM, disk, torch, CUDA, and exllamav3")
    doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    doc.set_defaults(fn=cmd_doctor)

    ins = sub.add_parser("inspect", help="Inspect model traits and tensor geometry (0 VRAM)")
    ins.add_argument("-i", "--in-dir", dest="in_dir", required=True, help="Model directory")
    ins.add_argument("--json", action="store_true", help="Emit JSON output")
    ins.set_defaults(fn=cmd_inspect)

    cal = sub.add_parser("calibrate", help="Build, solve optimal mix, or collect calibration packs")
    cal.add_argument(
        "--mode", choices=("build", "mix", "collect"), default="build", help="Calibration action"
    )
    cal.add_argument(
        "-i", "--model-dir", dest="model_dir", default=None, help="Base model directory"
    )
    cal.add_argument(
        "--out-train", dest="out_train", default=None, help="Output train safetensors path"
    )
    cal.add_argument("--out-val", dest="out_val", default=None, help="Output val safetensors path")
    cal.add_argument("--rows", type=int, default=250, help="Target train calibration rows")
    cal.add_argument("--val-rows", dest="val_rows", type=int, default=32, help="Target val rows")
    cal.add_argument("--cols", type=int, default=2048, help="Max sequence length")
    cal.add_argument(
        "--is-unbound",
        dest="is_unbound",
        action="store_true",
        help="Include compliance boundary pools",
    )
    cal.add_argument(
        "--is-vlm", dest="is_vlm", action="store_true", help="Include multimodal pools"
    )
    cal.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    cal.add_argument(
        "--probe-json",
        dest="probe_json",
        default=None,
        help="Input probe covariance JSON for mix mode",
    )
    cal.add_argument("--out-json", dest="out_json", default=None, help="Output solver weights JSON")
    cal.add_argument(
        "--no-auto-polish-mix",
        dest="no_auto_polish_mix",
        action="store_true",
        help="Disable automatic pool weighting",
    )
    cal.add_argument(
        "--no-feed-cold-experts",
        dest="no_feed_cold_experts",
        action="store_true",
        help="Disable cold-expert supplement",
    )
    cal.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device indices")
    cal.set_defaults(fn=cmd_calibrate)

    yqa = sub.add_parser("yaqa", help="Collect 1-pass YAQA H_out Hessians or blend Hessian dirs")
    yqa.add_argument(
        "--mode", choices=("collect", "mix"), default="collect", help="Collect or blend Hessians"
    )
    yqa.add_argument(
        "-i", "--model-dir", dest="model_dir", default=None, help="Base model directory"
    )
    yqa.add_argument(
        "-cd", "--cal-data", dest="cal_data", default=None, help="Calibration safetensors path"
    )
    yqa.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Output Hessian directory"
    )
    yqa.add_argument("--rows", type=int, default=250, help="Calibration rows to process")
    yqa.add_argument(
        "--max-seq-len", dest="max_seq_len", type=int, default=2048, help="Max sequence length"
    )
    yqa.add_argument(
        "-d", "--devices", dest="devices", default="0", help="Comma-separated CUDA device indices"
    )
    yqa.add_argument(
        "--blend-dir", dest="blend_dir", default=None, help="Secondary Hessian dir when blending"
    )
    yqa.add_argument(
        "--blend-weight",
        dest="blend_weight",
        type=float,
        default=0.5,
        help="Weight on primary Hessian dir",
    )
    yqa.add_argument(
        "--no-feed-cold-experts",
        dest="no_feed_cold_experts",
        action="store_true",
        help="Disable cold-expert supplement",
    )
    yqa.add_argument(
        "--stream-layers",
        dest="stream_layers",
        action="store_true",
        help="Force layer-by-layer streaming",
    )
    yqa.add_argument(
        "--harvest-dead-neurons",
        dest="harvest_dead_neurons",
        action="store_true",
        help="Track and export dead-neuron masks for sparse-gated MLPs",
    )
    yqa.add_argument(
        "--no-lm-head-diag",
        dest="no_lm_head_diag",
        action="store_true",
        help="Disable exact O(T*V) lm_head diagonal H_out collection",
    )
    yqa.add_argument(
        "--ledoit-wolf-shrink",
        dest="ledoit_wolf_shrink",
        action="store_true",
        help="Apply OAS/Ledoit-Wolf shrinkage to collected H_out Hessians",
    )
    yqa.add_argument(
        "--samples",
        dest="samples",
        type=int,
        default=1,
        help="Number of Monte Carlo Fisher draws per row",
    )
    yqa.add_argument(
        "--hz-weighted-hin",
        dest="hz_weighted_hin",
        action="store_true",
        help="Enable HZ-PTQ token-gradient-weighted H_in accumulation",
    )
    yqa.add_argument(
        "--hz-weight-gamma",
        dest="hz_weight_gamma",
        type=float,
        default=0.5,
        help="Exponent gamma for HZ-PTQ token gradient weighting",
    )
    yqa.add_argument(
        "--max-ram-gb",
        dest="max_ram_gb",
        type=float,
        default=None,
        help="Explicit host RAM budget in GiB for YAQA Hessian collection",
    )
    yqa.add_argument(
        "--hz-max-in-dim",
        dest="hz_max_in_dim",
        type=int,
        default=8192,
        help="Max in_features for full 2D HZ-PTQ H_in accumulation (default 8192)",
    )
    yqa.set_defaults(fn=cmd_yaqa)

    ybl = sub.add_parser(
        "yaqa-blend",
        help="Blend multiple domain YAQA Hessian directories with convex weights",
    )
    ybl.add_argument(
        "--source",
        dest="sources",
        action="append",
        required=True,
        help="Repeatable PATH:ALPHA source spec (e.g. --source dir_a:0.7 --source dir_b:0.3)",
    )
    ybl.add_argument(
        "-o",
        "--out-dir",
        dest="out_dir",
        required=True,
        help="Output blended Hessian directory",
    )
    ybl.add_argument(
        "--no-trace-normalize",
        dest="no_trace_normalize",
        action="store_true",
        help="Disable per-shard trace normalization before convex blending",
    )
    ybl.set_defaults(fn=cmd_yaqa_blend)

    qnt = sub.add_parser("quant", help="Quantize a single EXL3 checkpoint via stock exllamav3")
    _add_shared_quant_args(qnt, bits_help="Target bitrate in bpw (e.g. 3.5)")
    qnt.set_defaults(fn=cmd_quant)

    lad = sub.add_parser("ladder", help="Run a multi-rung bitrate ladder or SC recipe stack")
    _add_shared_quant_args(lad, bits_help="Comma-separated bitrates (e.g. 2.5,3.0,3.5,4.0)")
    lad.add_argument(
        "--sc-recipe",
        dest="sc_recipe",
        action="store_true",
        help="Use cached exllamav3 SC optimization flow",
    )
    lad.add_argument(
        "--sc-dir",
        dest="sc_dir",
        default=None,
        help="Optional exllamav3 checkout containing SC scripts",
    )
    lad.add_argument(
        "--pure-sc",
        dest="pure_sc",
        action="store_true",
        help="Skip pack-llama encode hooks inside SC runs",
    )
    lad.set_defaults(fn=cmd_ladder)

    pol = sub.add_parser(
        "polish", help="Run standalone PolishEngine scale polish on an EXL3 export"
    )
    pol.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Target EXL3 checkpoint directory"
    )
    pol.add_argument(
        "--base-model", dest="base_model", default=None, help="Reference BF16 model directory"
    )
    pol.add_argument(
        "-b", "--bits", dest="bits", type=float, required=True, help="Checkpoint bitrate in bpw"
    )
    pol.add_argument(
        "--mode",
        choices=("auto", "ridge", "fast", "full", "deep"),
        default="auto",
        help="Polish mode",
    )
    pol.add_argument(
        "-cd", "--cal-data", dest="cal_data", default=None, help="Calibration safetensors path"
    )
    pol.add_argument(
        "--val-data", dest="val_data", default=None, help="Held-out validation safetensors path"
    )
    pol.add_argument(
        "--teacher-cache", dest="teacher_cache", default=None, help="Teacher pre-head cache path"
    )
    pol.add_argument("--steps", type=int, default=64, help="Optimization steps")
    pol.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    pol.add_argument(
        "--stream-layers",
        dest="stream_layers",
        action="store_true",
        help="Stream one decoder block at a time",
    )
    pol.add_argument(
        "--prefer-trait-blocks",
        dest="prefer_trait_blocks",
        action="store_true",
        help="Prefer trait-composed trunk fallback",
    )
    pol.add_argument(
        "--no-auto-polish-mix",
        dest="no_auto_polish_mix",
        action="store_true",
        help="Disable automatic pool weighting",
    )
    pol.add_argument(
        "--polish-onpolicy-frac",
        dest="polish_onpolicy_frac",
        type=float,
        default=None,
        help="Override on-policy fraction",
    )
    pol.add_argument(
        "--no-onq", dest="no_onq", action="store_true", help="Disable OnQ anti-loop loss term"
    )
    pol.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device string")
    pol.add_argument("--force", action="store_true", help="Override bitrate auto-disable gate")
    pol.set_defaults(fn=cmd_polish)

    drf = sub.add_parser("draft", help="Quantize, polish, or benchmark DFlash, DFly, or MTP heads")
    drf.add_argument(
        "-i", "--in-dir", dest="in_dir", required=True, help="Drafter or base model directory"
    )
    drf.add_argument(
        "-t",
        "--target-dir",
        dest="target_dir",
        default=None,
        help="Quantized target model directory",
    )
    drf.add_argument(
        "-w", "--work-dir", dest="work_dir", default=None, help="Scratch working directory"
    )
    drf.add_argument("-o", "--out-dir", dest="out_dir", required=True, help="Output directory")
    drf.add_argument(
        "-b", "--bits", dest="bits", default="6.0", help="Target bitrate or comma-separated ladder"
    )
    drf.add_argument(
        "-cd", "--cal-data", dest="cal_data", default=None, help="Calibration safetensors path"
    )
    drf.add_argument(
        "--head-type",
        dest="head_type",
        choices=("auto", "dflash", "dfly", "mtp"),
        default="auto",
        help="Override trait-detected head adapter",
    )
    drf.add_argument(
        "--e2e-dpal", dest="e2e_dpal", action="store_true", help="Run DFlash end-to-end DPAL polish"
    )
    drf.add_argument(
        "--bench-tau",
        dest="bench_tau",
        action="store_true",
        help="Benchmark accepted tokens per step (tau)",
    )
    drf.add_argument(
        "--no-target",
        dest="no_target",
        action="store_true",
        help="Dry-run without live target model",
    )
    drf.add_argument("-d", "--devices", dest="devices", default="0", help="CUDA device indices")
    drf.add_argument(
        "--dry-run", dest="dry_run", action="store_true", help="Plan recipe without writing shards"
    )
    drf.set_defaults(fn=cmd_draft)

    bn = sub.add_parser("bench", help="Run EXL3 export gates and held-out benchmark evaluations")
    bn.add_argument(
        "--model-dir", dest="model_dir", default=None, help="Exported EXL3 checkpoint directory"
    )
    bn.add_argument(
        "--ref-dir", dest="ref_dir", default=None, help="Reference BF16 model directory"
    )
    bn.add_argument(
        "--gate", action="store_true", help="Run stock EXL3 contract and red-flag gate checks"
    )
    bn.add_argument(
        "--base-config",
        dest="base_config",
        default=None,
        help="Base model config.json for gate checks",
    )
    bn.add_argument(
        "--report-json", dest="report_json", default=None, help="Optional DiagReport JSON path"
    )
    bn.add_argument(
        "--skip-provenance",
        dest="skip_provenance",
        action="store_true",
        help="Skip provenance verification in --gate",
    )
    bn.add_argument(
        "--kv-modes", dest="kv_modes", default="fp16", help="Comma-separated KV cache modes"
    )
    bn.add_argument(
        "--profile",
        dest="profile",
        choices=("main", "unbound"),
        default="main",
        help="Benchmark profile (main or unbound)",
    )
    bn.add_argument(
        "--suites",
        dest="suites",
        default="wiki2,owt,selfgen",
        help="Comma-separated held-out evaluation suites",
    )
    bn.add_argument(
        "--selfgen-trace",
        dest="selfgen_trace",
        default=None,
        help="Held-out BF16 self-gen trace JSON path",
    )
    bn.add_argument(
        "--baseline-dir",
        dest="baseline_dir",
        default=None,
        help="Optional baseline EXL3 checkpoint directory for parity check",
    )
    bn.add_argument(
        "--manifest-path",
        dest="manifest_path",
        default=None,
        help="External M_final manifest JSON path",
    )
    bn.add_argument(
        "--manifest-repo",
        dest="manifest_repo",
        default=None,
        help="External private HF dataset repo for manifest",
    )
    bn.add_argument(
        "--cal-path",
        dest="cal_path",
        default=None,
        help="Calibration safetensors for disjointness audit",
    )
    bn.add_argument(
        "--target-bpw",
        dest="target_bpw",
        type=float,
        default=None,
        help="Target bpw for ship-gate thresholds",
    )
    bn.add_argument("--out-json", dest="out_json", default=None, help="Output JSON report path")
    bn.add_argument("--out-md", dest="out_md", default=None, help="Output Markdown report path")
    bn.set_defaults(fn=cmd_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


def __getattr__(name: str) -> Any:
    if name == "QuantJobConfig":
        from ..core.specs import QuantJobConfig

        return QuantJobConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SUBCOMMANDS", "build_parser", "main"]
