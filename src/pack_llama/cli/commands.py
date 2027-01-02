"""Lazy command handlers for pack-llama v3.0.0 keeping CLI startup free of heavy ML deps."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _resolve_recipe_target_bpw(recipe_path: str | Path, fallback: float = 4.0) -> float:
    import yaml

    try:
        data = yaml.safe_load(Path(recipe_path).read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if data.get("target_bpw") is not None:
                return float(data["target_bpw"])
            if data.get("achieved_bpw") is not None:
                return float(data["achieved_bpw"])
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(
            f"[pack-llama] warn: could not read target_bpw from {recipe_path}: {exc}",
            file=sys.stderr,
        )
    return float(fallback)


def _validate_onpolicy_frac(value: Any) -> float | None:
    if value is None:
        return None
    frac = float(value)
    if not (0.0 <= frac <= 1.0):
        raise ValueError("--polish-onpolicy-frac must be in [0.0, 1.0]")
    return frac


def _build_quant_cfg(
    args: argparse.Namespace,
    *,
    bits_override: float | None = None,
    require_bits_or_recipe: bool = True,
) -> Any:
    from ..core.config import load_run_config, merge_config_and_cli
    from ..core.specs import QuantJobConfig, parse_bits_spec

    file_cfg = load_run_config(args.config) if args.config else {}
    raw_frac = _validate_onpolicy_frac(args.polish_onpolicy_frac)
    raw_ckpt_interval = getattr(args, "checkpoint_interval", None)
    if raw_ckpt_interval is not None and int(raw_ckpt_interval) <= 0:
        raise ValueError("--checkpoint-interval must be > 0 seconds")

    cli_overrides: dict[str, Any] = {
        "model": args.in_dir,
        "work_dir": args.work_dir,
        "out_dir": args.out_dir,
        "devices": args.devices,
        "head_bits": args.head_bits,
        "embed_bits": args.embed_bits,
        "vision_bits": args.vision_bits,
        "mtp_bits": args.mtp_bits,
        "ngram_bits": args.ngram_bits,
        "ngram_file": args.ngram_file,
        "shard_size_mb": args.shard_size_mb,
        "prep_dir": args.prep_dir,
        "cal_rows": args.cal_rows,
        "cal_cols": args.cal_cols,
        "cal_data": args.cal_data,
        "polish_val_data": args.polish_val_data,
        "stock_cal": True if args.stock_cal else None,
        "hessians_dir": args.hessians,
        "one_sided_hout": True if args.one_sided_hout else None,
        "out_scales": args.out_scales,
        "hessians_reg": args.hessians_reg,
        "recipe": args.recipe,
        "effort": args.effort,
        "alloc_mode": args.alloc_mode,
        "polish_mode": args.polish_mode,
        "auto_polish_mix": False if args.no_auto_polish_mix else None,
        "feed_cold_experts": False if args.no_feed_cold_experts else None,
        "polish_onpolicy_frac": raw_frac,
        "disable_onq": True if args.no_onq else None,
        "polish_train_data": args.polish_train_data,
        "polish_general_val": args.polish_general_val,
        "polish_max_general_regress": args.polish_max_general_regress,
        "hout_pr_target": args.hout_pr_target,
        "hout_rho_max": args.hout_rho_max,
        "hout_diag_cap": args.hout_diag_cap,
        "enable_up_down_fold": False if args.no_up_down_fold else None,
        "enable_ssm_norm_fold": False if args.no_ssm_norm_fold else None,
        "enable_rms_norm_fold": True if args.enable_rms_norm_fold else None,
        "sign_search": True if args.sign_search else None,
        "sign_search_trials": args.sign_search_trials,
        "kron_refit_rounds": args.kron_refit_rounds,
        "auto_hout": True if args.adjoint_alloc else None,
        "hz_weighted_hin": True if getattr(args, "hz_weighted_hin", False) else None,
        "hz_weight_gamma": getattr(args, "hz_weight_gamma", None),
        "hz_hin_beta": getattr(args, "hz_hin_beta", None),
        "hz_max_in_dim": getattr(args, "hz_max_in_dim", None),
        "fastkron": True if getattr(args, "enable_fastkron", False) else None,
        "stop_after": getattr(args, "stop_after", None),
        "polish_from": getattr(args, "polish_from", None),
        "polish_resume": True if getattr(args, "polish_resume", False) else None,
        "polish_ckpt_every": getattr(args, "polish_ckpt_every", None),
        "telemetry_jsonl": getattr(args, "telemetry_jsonl", None),
        "eptp_enabled": True if args.enable_eptp else None,
        "eptp_max_tensors": getattr(args, "eptp_max_tensors", None),
        "eptp_min_kl_share": getattr(args, "eptp_min_kl_share", None),
        "eptp_zero_step": True if getattr(args, "eptp_zero_step", False) else None,
        "eptp_clip_ratio": getattr(args, "eptp_clip_ratio", None),
        "eptp_patience": getattr(args, "eptp_patience", None),
        "eptp_use_tile_cd": True if getattr(args, "eptp_use_tile_cd", False) else None,
        "eptp_general_val_guard": (
            False if getattr(args, "no_eptp_general_val_guard", False) else None
        ),
        "no_swap": True if args.no_swap else None,
        "resume": True if args.resume else None,
        "checkpoint_interval": int(raw_ckpt_interval) if raw_ckpt_interval is not None else None,
    }
    resolved = merge_config_and_cli(file_cfg, cli_overrides)
    resolved_frac = _validate_onpolicy_frac(resolved.get("polish_onpolicy_frac"))

    recipe_val = resolved.get("recipe")
    bits_val = resolved.get("bits")
    explicit_bits = bits_override is not None or args.bits is not None or bits_val is not None
    if bits_override is not None:
        target_bpw = float(bits_override)
    elif args.bits is not None:
        target_bpw = parse_bits_spec(args.bits)[0]
    elif bits_val is not None:
        target_bpw = float(bits_val)
    elif require_bits_or_recipe and recipe_val:
        target_bpw = _resolve_recipe_target_bpw(recipe_val, fallback=4.0)
    else:
        raise ValueError("missing required -b/--bits value (or --recipe/-rcp)")

    in_dir = resolved.get("model") or args.in_dir
    work_dir = resolved.get("work_dir") or args.work_dir
    out_dir = resolved.get("out_dir") or args.out_dir
    if not in_dir or not work_dir or not out_dir:
        raise ValueError("missing required -i/--in-dir, -w/--work-dir, or -o/--out-dir")

    return QuantJobConfig(
        in_dir=Path(in_dir),
        work_dir=Path(work_dir),
        out_dir=Path(out_dir),
        target_bpw=target_bpw,
        head_bits=float(resolved["head_bits"]) if resolved.get("head_bits") is not None else None,
        vision_bits=int(resolved["vision_bits"]),
        mtp_bits=float(resolved["mtp_bits"]),
        ngram_bits=int(resolved["ngram_bits"]) if resolved.get("ngram_bits") is not None else None,
        ngram_file=Path(resolved["ngram_file"]) if resolved.get("ngram_file") else None,
        embed_bits=int(resolved["embed_bits"]),
        cal_rows=int(resolved["cal_rows"]),
        cal_cols=int(resolved["cal_cols"]),
        cal_data=Path(resolved["cal_data"]) if resolved.get("cal_data") else None,
        polish_val_data=(
            Path(resolved["polish_val_data"]) if resolved.get("polish_val_data") else None
        ),
        stock_cal=bool(resolved["stock_cal"]),
        hessians_dir=Path(resolved["hessians_dir"]) if resolved.get("hessians_dir") else None,
        hessians_one_sided=bool(resolved["one_sided_hout"]),
        out_scales=str(resolved.get("out_scales", "auto")),
        hessians_reg=(
            float(resolved["hessians_reg"]) if resolved.get("hessians_reg") is not None else None
        ),
        recipe_path=Path(recipe_val) if recipe_val else None,
        prep_dir=Path(resolved["prep_dir"]) if resolved.get("prep_dir") else None,
        devices=str(resolved["devices"]),
        shard_size_mb=int(resolved["shard_size_mb"]),
        moe_affinity_eps=float(resolved["moe_affinity_eps"]),
        no_swap=bool(resolved["no_swap"]),
        checkpoint_interval=(
            int(resolved["checkpoint_interval"])
            if resolved.get("checkpoint_interval") is not None
            else None
        ),
        resume=bool(resolved["resume"]),
        effort=str(resolved["effort"]),
        polish_mode=str(resolved["polish_mode"]),
        enable_salience_suh=bool(resolved["salience_suh"]),
        enable_slab_out_scales=bool(resolved["slab_out_scales"]),
        enable_two_sided_refit=bool(resolved["kron_refit"]),
        enable_fp16_gauge_balance=bool(resolved["fp16_gauge_balance"]),
        enable_hot_first=bool(resolved["hot_first"]),
        enable_adjoint_alloc=bool(resolved["auto_hout"]),
        enable_sinkhorn_fisher=bool(resolved["sinkhorn_fisher"]),
        enable_sign_search=bool(resolved["sign_search"]),
        sign_search_trials=int(resolved["sign_search_trials"]),
        kron_refit_rounds=int(resolved["kron_refit_rounds"]),
        enable_cholesky_cache=bool(resolved["cholesky_cache"]),
        enable_eptp=bool(resolved["eptp_enabled"]),
        eptp_max_tensors=int(resolved["eptp_max_tensors"]),
        eptp_min_kl_share=float(resolved["eptp_min_kl_share"]),
        eptp_zero_step=bool(resolved["eptp_zero_step"]),
        eptp_clip_ratio=float(resolved["eptp_clip_ratio"]),
        eptp_patience=int(resolved["eptp_patience"]),
        eptp_use_tile_cd=bool(resolved["eptp_use_tile_cd"]),
        eptp_general_val_guard=bool(resolved["eptp_general_val_guard"]),
        polish_norms=bool(resolved["polish_norms"]),
        polish_huber_delta=float(resolved["polish_huber_delta"]),
        polish_conf_gamma=float(resolved["polish_conf_gamma"]),
        polish_ulp_snap=bool(resolved["polish_ulp_snap"]),
        auto_polish_mix=bool(resolved["auto_polish_mix"]),
        feed_cold_experts=bool(resolved["feed_cold_experts"]),
        harvest_dead_neurons=bool(resolved["harvest_dead_neurons"]),
        collect_lm_head_diag=bool(resolved["collect_lm_head_diag"]),
        hz_weighted_hin=bool(resolved["hz_weighted_hin"]),
        hz_weight_gamma=float(resolved["hz_weight_gamma"]),
        hz_hin_beta=float(resolved["hz_hin_beta"]),
        hz_max_in_dim=int(resolved["hz_max_in_dim"]),
        enable_fastkron=bool(resolved["fastkron"]),
        polish_onpolicy_frac=resolved_frac,
        disable_onq=bool(resolved["disable_onq"]),
        polish_train_data=(
            Path(resolved["polish_train_data"]) if resolved.get("polish_train_data") else None
        ),
        polish_general_val=(
            Path(resolved["polish_general_val"]) if resolved.get("polish_general_val") else None
        ),
        polish_max_general_regress=(
            float(resolved["polish_max_general_regress"])
            if resolved.get("polish_max_general_regress") is not None
            else None
        ),
        polish_from=Path(resolved["polish_from"]) if resolved.get("polish_from") else None,
        polish_resume=bool(resolved["polish_resume"]),
        polish_ckpt_every=int(resolved["polish_ckpt_every"]),
        stop_after=str(resolved["stop_after"]) if resolved.get("stop_after") else None,
        telemetry_jsonl=(
            Path(resolved["telemetry_jsonl"]) if resolved.get("telemetry_jsonl") else None
        ),
        hout_pr_target=float(resolved["hout_pr_target"]),
        hout_rho_max=float(resolved["hout_rho_max"]),
        hout_diag_cap=float(resolved["hout_diag_cap"]),
        enable_up_down_fold=bool(resolved["enable_up_down_fold"]),
        enable_ssm_norm_fold=bool(resolved["enable_ssm_norm_fold"]),
        enable_rms_norm_fold=bool(resolved["enable_rms_norm_fold"]),
        sigma_reg_out_floor=float(resolved["sigma_reg_out_floor"]),
        probe_bpw=float(resolved["probe_bpw"]),
        alloc_mode=str(resolved["alloc_mode"]),
        dry_run=bool(args.dry_run),
        explicit_bits=explicit_bits,
        sc_general_mix=0.0
        if bool(getattr(args, "pure_sc", False))
        else float(getattr(args, "sc_general_mix", 0.15)),
        config_path=Path(args.config) if args.config else None,
    )


def cmd_doctor(args: argparse.Namespace) -> int:
    from ..runner.prep import run_doctor

    report = run_doctor()
    if args.json:
        _print_json(report)
    else:
        gpus = report.get("gpus") or []
        print(
            f"gpus={len(gpus)} ram_gb={report.get('ram_gb', 0):.1f} disk_free_gb={report.get('disk_free_gb', 0):.1f}"
        )
        for warn in report.get("warnings", ()):
            print(f"warn: {warn}", file=sys.stderr)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from ..runner.prep import inspect_model

    info = inspect_model(args.in_dir)
    if args.json:
        _print_json(info)
    else:
        print(
            f"arch={info.get('arch')} layers={info.get('num_layers')} traits={info.get('traits')}"
        )
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    if args.mode == "mix":
        from ..calibration.solver import solve_optimal_cal_mix

        if not args.probe_json:
            raise ValueError("--probe-json is required for calibrate --mode mix")
        import numpy as np

        raw = json.loads(Path(args.probe_json).read_text(encoding="utf-8"))
        pool_covs = {k: [np.asarray(m) for m in v] for k, v in raw["pool_covs"].items()}
        probe_covs = {k: [np.asarray(m) for m in v] for k, v in raw["probe_covs"].items()}
        res = solve_optimal_cal_mix(pool_covs, probe_covs)
        if args.out_json:
            Path(args.out_json).write_text(
                json.dumps(res, indent=2, default=str) + "\n", encoding="utf-8"
            )
        _print_json(res)
        return 0
    if args.mode == "collect":
        from ..calibration.probe import run_activation_vjp_probe

        if not args.model_dir:
            raise ValueError("-i/--model-dir is required for calibrate --mode collect")
        weights, probe_report = run_activation_vjp_probe(
            args.model_dir, {}, {}, device=f"cuda:{args.devices.split(',')[0]}"
        )
        _print_json({"weights": weights, "report": probe_report})
        return 0

    from ..calibration.adaptive import build_from_solver_weights
    from ..calibration.builder import build_boundary_token_weights
    from ..calibration.pools import CORE_POOL_NAMES, load_core_cal_pools

    if not args.model_dir or not args.out_train or not args.out_val:
        raise ValueError(
            "calibrate --mode build requires -i/--model-dir, --out-train, and --out-val"
        )
    from transformers import AutoTokenizer

    core_pools = load_core_cal_pools(
        pool_names=CORE_POOL_NAMES,
        max_samples_per_pool=max(32, int(args.rows)),
        use_cache=True,
    )
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    max_seq = int(args.cols)
    pool_rows: dict[str, list[list[int]]] = {}
    token_weights_by_pool: dict[str, list[list[float]]] = {}
    for name, texts in core_pools.items():
        toks = [tok.encode(t, add_special_tokens=False)[:max_seq] for t in texts]
        pool_rows[name] = [r for r in toks if len(r) >= 32]
    if args.is_unbound:
        from ..calibration.prompts import (
            load_creative_prose_prompts,
            load_multiturn_rp_dialogues,
            load_overrefusal_prompts,
        )

        boundary_prompts, _ = load_overrefusal_prompts(split="cal", n=64, seed=int(args.seed))
        creative_prompts, _ = load_creative_prose_prompts(split="cal", n=24, seed=int(args.seed))
        rp_dialogues, _ = load_multiturn_rp_dialogues(split="cal", n=8, seed=int(args.seed))
        spec_texts = (
            list(boundary_prompts)
            + list(creative_prompts)
            + ["\n".join(f"{m['role']}: {m['content']}" for m in conv) for conv in rp_dialogues]
        )
        spec_rows = [tok.encode(t, add_special_tokens=False)[:max_seq] for t in spec_texts]
        spec_rows = [r for r in spec_rows if len(r) >= 16]
        pool_rows["unbound_boundary"] = spec_rows
        token_weights_by_pool["unbound_boundary"] = build_boundary_token_weights(
            spec_rows, weight=4.0, window=32
        )
    live_names = [k for k, v in pool_rows.items() if v]
    uniform = 1.0 / max(1, len(live_names))
    cal_weights = {k: uniform for k in live_names}
    build_res = build_from_solver_weights(
        args.out_train,
        args.out_val,
        pool_rows=pool_rows,
        weights=cal_weights,
        token_weights_by_pool=token_weights_by_pool or None,
        n_train=int(args.rows),
        n_val=int(args.val_rows),
        seed=int(args.seed),
    )
    _print_json(build_res)
    return 0


def cmd_yaqa(args: argparse.Namespace) -> int:
    if args.mode == "mix" or args.blend_dir:
        from ..yaqa.syrk import mix_hessians

        if not args.model_dir or not args.blend_dir:
            raise ValueError(
                "yaqa --mode mix requires -i/--model-dir (dir A) and --blend-dir (dir B)"
            )
        res = mix_hessians(
            args.model_dir,
            float(args.blend_weight),
            args.blend_dir,
            1.0 - float(args.blend_weight),
            args.out_dir,
        )
        _print_json(res)
        return 0
    from ..core.specs import parse_device_indices
    from ..yaqa.collector import run_fast_yaqa_hessians

    if not args.model_dir or not args.cal_data:
        raise ValueError("yaqa --mode collect requires -i/--model-dir and -cd/--cal-data")
    yaqa_extra: dict[str, Any] = {}
    if int(getattr(args, "samples", 1)) != 1:
        yaqa_extra["samples"] = int(args.samples)
    if bool(getattr(args, "no_lm_head_diag", False)):
        yaqa_extra["collect_lm_head_diag"] = False
    if bool(getattr(args, "ledoit_wolf_shrink", False)):
        yaqa_extra["ledoit_wolf_shrink"] = True
    if bool(getattr(args, "harvest_dead_neurons", False)):
        yaqa_extra["harvest_dead_neurons"] = True
    if bool(getattr(args, "hz_weighted_hin", False)):
        yaqa_extra["hz_weighted_hin"] = True
    if getattr(args, "hz_weight_gamma", None) is not None and (
        bool(getattr(args, "hz_weighted_hin", False)) or float(args.hz_weight_gamma) != 0.5
    ):
        yaqa_extra["hz_weight_gamma"] = float(args.hz_weight_gamma)
    yaqa_optional: dict[str, Any] = {}
    if getattr(args, "max_ram_gb", None) is not None:
        yaqa_optional["max_ram_gb"] = float(args.max_ram_gb)
    if getattr(args, "hz_max_in_dim", None) is not None:
        hz_dim = int(args.hz_max_in_dim)
        if bool(getattr(args, "hz_weighted_hin", False)) or hz_dim != 8192:
            yaqa_optional["hz_max_in_dim"] = hz_dim
    if yaqa_optional:
        from ..runner.stage_control import filter_callable_kwargs

        yaqa_extra.update(filter_callable_kwargs(run_fast_yaqa_hessians, yaqa_optional))
    res = run_fast_yaqa_hessians(
        args.model_dir,
        args.cal_data,
        args.out_dir,
        devices=parse_device_indices(str(args.devices)),
        rows=int(args.rows),
        cols=int(args.max_seq_len),
        feed_cold_experts=not bool(args.no_feed_cold_experts),
        **yaqa_extra,
    )
    _print_json(res)
    return 0


def _parse_yaqa_blend_sources(raw_sources: list[str]) -> list[tuple[Path, float]]:
    parsed: list[tuple[Path, float]] = []
    for item in raw_sources:
        if ":" not in item:
            raise ValueError(f"Invalid --source {item!r}; expected PATH:ALPHA (e.g. dir_a:0.7)")
        raw_path, raw_alpha = item.rsplit(":", 1)
        if not raw_path.strip():
            raise ValueError(f"Invalid --source {item!r}; path must be non-empty")
        try:
            alpha = float(raw_alpha)
        except ValueError as exc:
            raise ValueError(f"Invalid alpha in --source {item!r}: {raw_alpha!r}") from exc
        parsed.append((Path(raw_path), alpha))
    if not parsed:
        raise ValueError("yaqa-blend requires at least one --source PATH:ALPHA")
    return parsed


def cmd_yaqa_blend(args: argparse.Namespace) -> int:
    from ..yaqa.blend import blend_yaqa_hessian_dirs

    sources = _parse_yaqa_blend_sources(list(args.sources or []))
    res = blend_yaqa_hessian_dirs(
        sources,
        Path(args.out_dir),
        trace_normalize=not bool(getattr(args, "no_trace_normalize", False)),
    )
    _print_json(res)
    return 0


def cmd_quant(args: argparse.Namespace) -> int:
    import os

    from ..runner.orchestrator import run_quant_job

    cfg = _build_quant_cfg(args)
    prev_fk = os.environ.get("PACK_LLAMA_FASTKRON")
    if cfg.enable_fastkron:
        os.environ["PACK_LLAMA_FASTKRON"] = "1"
    try:
        res = run_quant_job(cfg)
    finally:
        if cfg.enable_fastkron:
            if prev_fk is None:
                os.environ.pop("PACK_LLAMA_FASTKRON", None)
            else:
                os.environ["PACK_LLAMA_FASTKRON"] = prev_fk
    _print_json(res)
    return 0


def cmd_ladder(args: argparse.Namespace) -> int:
    import os

    from ..runner.ladder import run_ladder_job

    if not args.bits:
        raise ValueError("ladder requires -b/--bits (e.g. 2.5,3.0,3.5,4.0)")
    cfg = _build_quant_cfg(args, bits_override=float(str(args.bits).split(",")[0]))
    prev_fk = os.environ.get("PACK_LLAMA_FASTKRON")
    if cfg.enable_fastkron:
        os.environ["PACK_LLAMA_FASTKRON"] = "1"
    try:
        res = run_ladder_job(
            cfg,
            args.bits,
            sc_recipe=bool(args.sc_recipe),
            sc_dir=args.sc_dir,
        )
    finally:
        if cfg.enable_fastkron:
            if prev_fk is None:
                os.environ.pop("PACK_LLAMA_FASTKRON", None)
            else:
                os.environ["PACK_LLAMA_FASTKRON"] = prev_fk
    _print_json(res)
    return 0


def cmd_polish(args: argparse.Namespace) -> int:
    from ..polish.engine import PolishEngine
    from ..runner.prep import _load_cal_rows_only, _load_cal_split_rows

    frac = _validate_onpolicy_frac(args.polish_onpolicy_frac)
    if not args.base_model:
        _print_json(
            {
                "mode": str(args.mode),
                "status": "skipped",
                "reason": "skipped: missing --base-model",
            }
        )
        return 0
    if not args.cal_data:
        raise ValueError("polish requires -cd/--cal-data")
    if args.val_data:
        tr_b = _load_cal_rows_only(Path(args.cal_data))
        va_b = _load_cal_rows_only(Path(args.val_data))
    else:
        tr_b, va_b = _load_cal_split_rows(Path(args.cal_data))
    engine = PolishEngine(prefer_hf_surgery=not bool(args.prefer_trait_blocks))
    res = engine.polish_trunk(
        args.out_dir,
        args.base_model,
        bits=float(args.bits),
        train_batches=tr_b,
        val_batches=va_b,
        mode=str(args.mode),
        steps=int(args.steps),
        lr=float(args.lr),
        stream_layers=bool(args.stream_layers),
        teacher_cache_path=args.teacher_cache,
        cal_data_path=args.cal_data,
        auto_polish_mix=not bool(args.no_auto_polish_mix),
        polish_onpolicy_frac=frac,
        disable_onq=bool(args.no_onq),
        device=f"cuda:{str(args.devices).split(',')[0]}",
        force=bool(args.force),
    )
    _print_json(res)
    return 0


def cmd_draft(args: argparse.Namespace) -> int:
    from ..core.specs import parse_bits_spec
    from ..core.traits import inspect_topology
    from ..draft.eval import benchmark_draft_tau, run_draft_batch, run_draft_job
    from ..draft.heads import DFlyHeadAdapter, MtpHeadAdapter
    from ..draft.recipe import DraftJobConfig
    from ..polish.engine import PolishEngine

    bits_list = parse_bits_spec(args.bits)
    topo = inspect_topology(args.in_dir)
    head = args.head_type
    if head == "auto":
        if topo.is_dflash_draft or topo.has_dflash2:
            head = "dflash"
        elif topo.has_dfly_mtp:
            head = "dfly"
        else:
            head = "mtp"

    if args.bench_tau:
        if not args.target_dir:
            print("FAIL: draft --bench-tau requires -t/--target-dir", file=sys.stderr)
            return 2
        res = benchmark_draft_tau(
            args.target_dir, args.out_dir, device=f"cuda:{args.devices.split(',')[0]}"
        )
        _print_json(res)
        return 0

    if head == "dflash":
        d_cfg = DraftJobConfig(
            draft_dir=Path(args.in_dir),
            work_dir=Path(args.work_dir or args.out_dir),
            out_dir=Path(args.out_dir),
            target_bpw=bits_list[0],
            target_dir=Path(args.target_dir) if args.target_dir else None,
            no_target=bool(args.no_target),
            cal_data=Path(args.cal_data) if args.cal_data else None,
            devices=str(args.devices),
            dry_run=bool(args.dry_run),
        )
        try:
            res = run_draft_batch(d_cfg, bits_list) if len(bits_list) > 1 else run_draft_job(d_cfg)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
        _print_json(res)
        return 0

    adapter = DFlyHeadAdapter() if head == "dfly" else MtpHeadAdapter()
    res = PolishEngine().polish_target(
        adapter,
        args.out_dir,
        args.target_dir or args.in_dir,
        in_dir=args.in_dir,
        work_dir=args.work_dir or Path(args.out_dir).parent,
        bits=bits_list[0],
        cal_data=args.cal_data,
        devices=str(args.devices),
        dry_run=bool(args.dry_run),
    )
    _print_json(res)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    if args.gate:
        from ..runner.prep import run_verify

        if not args.model_dir:
            raise ValueError("bench --gate requires --model-dir")
        report_data = (
            json.loads(Path(args.report_json).read_text(encoding="utf-8"))
            if args.report_json
            else None
        )
        res = run_verify(
            args.model_dir,
            base_config=args.base_config,
            report=report_data,
            require_provenance=not bool(args.skip_provenance),
        )
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
            tmp_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp_p, out_p)
        _print_json(res)
        return 0 if res.get("passed", res.get("ok", True)) else 1

    from ..bench.tier1 import run_standard_bench

    if not args.model_dir or not args.ref_dir:
        raise ValueError("bench requires --model-dir and --ref-dir (or pass --gate)")
    res = run_standard_bench(
        args.model_dir,
        args.ref_dir,
        baseline_dir=args.baseline_dir,
        profile=str(args.profile),
        suites=[s.strip() for s in str(args.suites).split(",") if s.strip()],
        selfgen_trace=args.selfgen_trace,
        kv_modes=[m.strip() for m in str(args.kv_modes).split(",") if m.strip()],
        manifest_path=args.manifest_path,
        manifest_repo=args.manifest_repo,
        cal_path=args.cal_path,
        target_bpw=args.target_bpw,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    _print_json(res)
    return 0


__all__ = [
    "_build_quant_cfg",
    "_resolve_recipe_target_bpw",
    "cmd_bench",
    "cmd_calibrate",
    "cmd_doctor",
    "cmd_draft",
    "cmd_inspect",
    "cmd_ladder",
    "cmd_polish",
    "cmd_quant",
    "cmd_yaqa",
    "cmd_yaqa_blend",
]
