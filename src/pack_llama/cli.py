"""Clean stdlib argparse CLI for pack-llama."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import __version__
from .config import EFFORT_CHOICES, load_run_config, merge_config_and_cli
from .publish import DEFAULT_HF_ORG, configure_xet_env, default_repo_id, publish_checkpoint
from .specs import POLISH_AUTO_MAX_BPW, DiagReport, resolve_polish_auto_action

if TYPE_CHECKING:
    from .runner import QuantJobConfig


def _filter_kwargs_for_callable(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Return subset of ``candidates`` accepted by ``fn`` (or all if ``**kwargs`` is present)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(candidates)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in sig.parameters}


def _runner_attr(name: str) -> Any:
    if name in globals():
        return globals()[name]
    mod = importlib.import_module(".runner", package=__package__)
    return getattr(mod, name)


def __getattr__(name: str) -> Any:
    if name in {
        "QuantJobConfig",
        "_load_cal_split_rows",
        "inspect_model",
        "parse_bits_spec",
        "parse_primary_device",
        "run_doctor",
        "run_quant_batch",
        "run_quant_job",
        "run_sc_batch",
        "run_sc_job",
        "run_verify",
    }:
        mod = importlib.import_module(".runner", package=__package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _cmd_doctor(args: argparse.Namespace) -> int:
    configure_xet_env()
    payload = _runner_attr("run_doctor")(args.work_dir)
    if getattr(args, "json_out", False):
        print(json.dumps(payload, indent=2))
    else:
        gpus = payload.get("gpus", [])
        gpu_desc = (
            ", ".join(
                f"{g.get('name', '?')} ({g.get('vram_gb', g.get('total_gb', '?'))} GB)"
                for g in gpus
            )
            or "none"
        )
        print(
            f"pack-llama {__version__} | torch={payload.get('torch_version', '?')} "
            f"| cuda={payload.get('cuda_version', 'cpu')} "
            f"| exllamav3={payload.get('exllamav3_version', 'missing')}"
        )
        print(
            f"GPUs: {gpu_desc} | RAM avail: {payload.get('ram_avail_gb', '?')} GB "
            f"| disk free: {payload.get('disk_free_gb', '?')} GB"
        )
        for warn in payload.get("warnings", ()):
            print(f"WARN: {warn}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    profile = _runner_attr("inspect_model")(args.model, profile_out=args.out)
    print(json.dumps(profile, indent=2))
    return 0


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


def _build_quant_config_from_args(
    args: argparse.Namespace, *, require_bits_or_recipe: bool
) -> QuantJobConfig | int:
    yaml_cfg: dict[str, Any] = {}
    if getattr(args, "config", None):
        try:
            yaml_cfg = load_run_config(args.config)
        except Exception as exc:
            print(f"FAIL: invalid config {args.config}: {exc}", file=sys.stderr)
            return 2

    cli_overrides: dict[str, Any] = {
        "model": args.model,
        "work_dir": args.work_dir,
        "out_dir": args.out_dir,
        "bits": args.bits,
        "head_bits": args.head_bits,
        "vision_bits": args.vision_bits,
        "mtp_bits": args.mtp_bits,
        "ngram_bits": args.ngram_bits,
        "ngram_file": args.ngram_file,
        "embed_bits": args.embed_bits,
        "shard_size_mb": args.shard_size,
        "cal_rows": args.cal_rows,
        "cal_cols": args.cal_cols,
        "cal_data": args.cal_data,
        "polish_val_data": getattr(args, "polish_val_data", None),
        "recipe": getattr(args, "recipe", None),
        "hessians_dir": args.hessians,
        "out_scales": args.out_scales,
        "hessians_reg": args.hessians_reg,
        "prep_dir": args.prep_dir,
        "devices": args.devices,
        "effort": args.effort,
        "alloc_mode": args.alloc_mode,
        "polish_mode": args.polish,
        "moe_affinity_eps": args.moe_affinity_eps,
        "eptp_max_tensors": args.eptp_max_tensors,
    }
    if args.stock_cal:
        cli_overrides["stock_cal"] = True
    if args.two_sided_hout:
        cli_overrides["one_sided_hout"] = False
    if args.one_sided_hout:
        cli_overrides["one_sided_hout"] = True
    if args.no_auto_hout:
        cli_overrides["auto_hout"] = False
    elif args.adjoint_alloc:
        cli_overrides["auto_hout"] = True
    if args.eptp:
        cli_overrides["eptp_enabled"] = True
    if args.no_ulp_snap:
        cli_overrides["polish_ulp_snap"] = False
    if getattr(args, "auto_polish_mix", None) is not None:
        cli_overrides["auto_polish_mix"] = bool(args.auto_polish_mix)
    if getattr(args, "feed_cold_experts", None) is not None:
        cli_overrides["feed_cold_experts"] = bool(args.feed_cold_experts)
    if getattr(args, "polish_onpolicy_frac", None) is not None:
        frac = float(args.polish_onpolicy_frac)
        if not (0.0 <= frac <= 1.0):
            print("FAIL: --polish-onpolicy-frac must be in [0.0, 1.0]", file=sys.stderr)
            return 2
        cli_overrides["polish_onpolicy_frac"] = frac
    if getattr(args, "no_onq", False):
        cli_overrides["disable_onq"] = True
    if args.no_swap:
        cli_overrides["no_swap"] = True
    if getattr(args, "checkpoint_interval", None) is not None:
        if int(args.checkpoint_interval) <= 0:
            print("FAIL: --checkpoint-interval must be > 0 seconds", file=sys.stderr)
            return 2
        cli_overrides["checkpoint_interval"] = int(args.checkpoint_interval)
    if args.resume:
        cli_overrides["resume"] = True

    resolved = merge_config_and_cli(yaml_cfg, cli_overrides)

    model_val = resolved.get("model")
    work_val = resolved.get("work_dir")
    out_val = resolved.get("out_dir")
    if not model_val or not work_val or not out_val:
        print(
            "FAIL: provide -i/--model, -w/--work-dir, and -o/--out-dir (CLI or --config)",
            file=sys.stderr,
        )
        return 2

    bits_val = resolved.get("bits")
    recipe_val = resolved.get("recipe")
    if require_bits_or_recipe and bits_val is None and recipe_val is None:
        print("FAIL: provide --bits/-b or --recipe/-rcp", file=sys.stderr)
        return 2
    if not require_bits_or_recipe and bits_val is None:
        print("FAIL: provide --bits/-b", file=sys.stderr)
        return 2

    explicit_bits = bits_val is not None
    if bits_val is not None:
        try:
            parsed_bits = _runner_attr("parse_bits_spec")(bits_val)
        except ValueError as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 2
        target_bpw = parsed_bits[0]
    else:
        assert recipe_val is not None
        target_bpw = _resolve_recipe_target_bpw(recipe_val, fallback=4.0)

    return _runner_attr("QuantJobConfig")(
        in_dir=Path(model_val),
        work_dir=Path(work_val),
        out_dir=Path(out_val),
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
        polish_norms=bool(resolved["polish_norms"]),
        polish_huber_delta=float(resolved["polish_huber_delta"]),
        polish_conf_gamma=float(resolved["polish_conf_gamma"]),
        polish_ulp_snap=bool(resolved["polish_ulp_snap"]),
        auto_polish_mix=bool(resolved["auto_polish_mix"]),
        feed_cold_experts=bool(resolved["feed_cold_experts"]),
        polish_onpolicy_frac=(
            float(resolved["polish_onpolicy_frac"])
            if resolved.get("polish_onpolicy_frac") is not None
            else None
        ),
        disable_onq=bool(resolved["disable_onq"]),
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


def _cmd_quant(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = _build_quant_config_from_args(args, require_bits_or_recipe=True)
    if isinstance(cfg, int):
        return cfg
    if args.bits is not None:
        rates = _runner_attr("parse_bits_spec")(args.bits)
        if len(rates) > 1:
            summary = _runner_attr("run_quant_batch")(cfg, rates)
            print(json.dumps(summary, indent=2))
            return 0
    summary = _runner_attr("run_quant_job")(cfg)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_sc(args: argparse.Namespace) -> int:
    configure_xet_env()
    cfg = _build_quant_config_from_args(args, require_bits_or_recipe=False)
    if isinstance(cfg, int):
        return cfg
    rates = (
        _runner_attr("parse_bits_spec")(args.bits) if args.bits is not None else [cfg.target_bpw]
    )
    if len(rates) > 1:
        summary = _runner_attr("run_sc_batch")(
            cfg,
            rates,
            sc_dir=Path(args.sc_dir) if args.sc_dir else None,
            trace_model=Path(args.trace_model) if args.trace_model else None,
            rfn_probe=Path(args.rfn_probe) if args.rfn_probe else None,
            exllamav3_dir=Path(args.exllamav3_dir) if args.exllamav3_dir else None,
            remeasure=bool(args.remeasure),
        )
    else:
        summary = _runner_attr("run_sc_job")(
            cfg,
            sc_dir=Path(args.sc_dir) if args.sc_dir else None,
            trace_model=Path(args.trace_model) if args.trace_model else None,
            rfn_probe=Path(args.rfn_probe) if args.rfn_probe else None,
            exllamav3_dir=Path(args.exllamav3_dir) if args.exllamav3_dir else None,
            remeasure=bool(args.remeasure),
        )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_draft(args: argparse.Namespace) -> int:
    configure_xet_env()
    from .draft import DraftJobConfig, run_draft_batch, run_draft_job

    try:
        rates = _runner_attr("parse_bits_spec")(args.bits)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2

    cfg = DraftJobConfig(
        draft_dir=Path(args.model),
        work_dir=Path(args.work_dir),
        out_dir=Path(args.out_dir),
        target_bpw=rates[0],
        target_dir=Path(args.target) if args.target else None,
        no_target=bool(args.no_target),
        cal_data=Path(args.cal_data) if args.cal_data else None,
        cal_rows=int(args.cal_rows),
        cal_cols=int(args.cal_cols),
        devices=str(args.devices),
        effort=str(args.effort),
        polish_mode=str(args.polish),
        run_bench=not bool(args.no_bench),
        compare_draft=Path(args.compare_draft) if args.compare_draft else None,
        hess_dir=Path(args.hessians) if args.hessians else None,
        eval_suite=str(args.eval_suite),
        skip_fc_hin=not bool(args.include_fc_hin),
        out_scales=str(args.out_scales),
        h1=bool(args.h1),
        hreg=float(args.hreg) if args.hreg is not None else None,
        shard_size_mb=int(args.shard_size),
        no_swap=bool(args.no_swap),
        resume=bool(args.resume),
        dry_run=bool(args.dry_run),
    )
    try:
        summary = run_draft_batch(cfg, rates) if len(rates) > 1 else run_draft_job(cfg)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_mtp(args: argparse.Namespace) -> int:
    from .mtp_opt import MtpQuantConfig, run_mtp_job

    def _run_qwen4_mtp(mcfg: MtpQuantConfig, *, log_fn: Any = print) -> dict[str, Any]:
        from .draft.qwen4_mtp_quant import Qwen4MTPQuantConfig, quantize_qwen4_mtp

        if mcfg.target_quant_dir is None:
            raise ValueError("Qwen4Exp MTP requires --target-quant")
        qcfg = Qwen4MTPQuantConfig(
            bf16_dir=mcfg.model_dir,
            target_quant_dir=mcfg.target_quant_dir,
            work_dir=mcfg.work_dir,
            out_file=mcfg.out_file,
            distilled_mtp=mcfg.distilled_mtp,
            distill_hsm=mcfg.distill_hsm,
            cal_data_path=mcfg.cal_data_path,
            polish_svh=mcfg.polish_svh,
            svh_ridge_alpha=mcfg.svh_ridge_alpha,
            svh_clamp=mcfg.svh_clamp,
            hot_patch=mcfg.hot_patch,
            ab_max_new_tokens=mcfg.max_new_tokens,
            dry_run=mcfg.dry_run,
        )
        return quantize_qwen4_mtp(qcfg, log_fn=log_fn)

    cfg = MtpQuantConfig(
        model_dir=Path(args.model),
        work_dir=Path(args.work_dir),
        out_file=Path(args.out_file),
        target_bpw=float(args.bits),
        min_k=int(args.min_k),
        max_k=int(args.max_k),
        max_new_tokens=int(args.max_new_tokens),
        polish_svh=not bool(args.no_polish),
        target_quant_dir=Path(args.target_quant) if args.target_quant else None,
        distill_hsm=bool(args.distill_hsm),
        distilled_mtp=Path(args.distilled_mtp) if args.distilled_mtp else None,
        cal_data_path=Path(args.cal_data) if args.cal_data else None,
        hot_patch=bool(args.hot_patch),
        dry_run=bool(args.dry_run),
    )
    try:
        summary = run_mtp_job(cfg, qwen4_handler=_run_qwen4_mtp)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_yaqa(args: argparse.Namespace) -> int:
    from .yaqa_fast import collect_yaqa_1pass, mix_hessians

    if args.yaqa_cmd == "collect":
        devs = [int(x) for x in str(args.devices).split(",")]
        rv_str = str(args.reserve_vram).strip().lower()
        rvs = None if rv_str in ("", "auto") else [float(x) for x in rv_str.split(",")]
        yaqa_kwargs: dict[str, Any] = {
            "devices": devs,
            "reserve_vram": rvs,
            "rows": args.rows,
            "cols": args.cols,
            "flush_rows": args.flush_rows,
            "samples": args.samples,
            "temperature": args.temperature,
            "seed": args.seed,
            "grad_ckpt": not bool(args.no_grad_ckpt),
            "logit_chunk_tokens": int(args.logit_chunk_tokens),
            "max_ram_gb": args.max_ram_gb,
            "resume": not bool(args.no_resume),
        }
        yaqa_kwargs.update(
            _filter_kwargs_for_callable(
                collect_yaqa_1pass,
                {"feed_cold_experts": bool(getattr(args, "feed_cold_experts", True))},
            )
        )
        count = collect_yaqa_1pass(
            args.model,
            args.cal_data,
            args.out_dir,
            **yaqa_kwargs,
        )
        print(
            json.dumps({"cmd": "collect", "out_dir": str(args.out_dir), "files": count}, indent=2)
        )
        return 0
    if args.yaqa_cmd == "mix":
        count = mix_hessians(args.a, args.wa, args.b, args.wb, args.out_dir, workers=args.workers)
        print(json.dumps({"cmd": "mix", "out_dir": str(args.out_dir), "files": count}, indent=2))
        return 0
    print(f"FAIL: unknown yaqa subcommand {args.yaqa_cmd!r}", file=sys.stderr)
    return 2


def _cmd_polish(args: argparse.Namespace) -> int:
    mode = str(args.mode)
    bits = float(args.bits)
    onq_frac = getattr(args, "polish_onpolicy_frac", None)
    if onq_frac is not None and not (0.0 <= float(onq_frac) <= 1.0):
        print("FAIL: --polish-onpolicy-frac must be in [0.0, 1.0]", file=sys.stderr)
        return 2
    if mode == "auto":
        mode, auto_reason = resolve_polish_auto_action(bits, gpu_only_fits=True, stage5_mode="fast")
        if mode == "off":
            payload = {
                "out_dir": str(args.out_dir),
                "bits": bits,
                "mode": "auto",
                "status": "skipped",
                "reason": auto_reason,
            }
            print(json.dumps(payload, indent=2))
            return 0

    if mode != "ridge" and bits >= 4.0:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": bits,
            "mode": mode,
            "status": "skipped",
            "reason": "gradient polish is hard-disabled at bpw >= 4.0 (use --mode ridge)",
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.base_model:
        payload = {
            "out_dir": str(args.out_dir),
            "bits": bits,
            "mode": mode,
            "status": "skipped",
            "reason": "provide -i/--base-model (BF16 reference) to run polish",
        }
        print(json.dumps(payload, indent=2))
        return 0

    try:
        polish_mod = importlib.import_module(".polish", package=__package__)
    except Exception as exc:
        print(f"FAIL: polish module unavailable: {exc}", file=sys.stderr)
        return 1

    dev = _runner_attr("parse_primary_device")(args.devices)
    out_path = Path(args.out_dir)
    ref_path = Path(args.base_model)
    cal_path = Path(args.cal_data) if args.cal_data else None
    if cal_path is not None and cal_path.is_file():
        tr_b, va_b = _runner_attr("_load_cal_split_rows")(cal_path)
    else:
        from .runner import _load_auto_cal_rows

        rows = _load_auto_cal_rows(ref_path, None, max_rows=32, max_cols=1024)
        val_n = min(8, max(1, len(rows) // 4))
        train_n = max(1, len(rows) - val_n)
        tr_b, va_b = rows[:train_n], rows[train_n:]

    if mode == "ridge":
        result = polish_mod.run_exl3_block_ridge_polish(
            out_path,
            ref_path,
            batches=tr_b + va_b,
            num_train=len(tr_b),
            device=dev,
        )
    else:
        steps = 64 if mode == "fast" else (256 if mode == "deep" else 128)
        polish_kwargs: dict[str, Any] = {
            "bits": bits,
            "train_batches": tr_b,
            "val_batches": va_b,
            "mode": mode,
            "steps": steps,
            "force": bits > POLISH_AUTO_MAX_BPW,
            "device": dev,
        }
        polish_kwargs.update(
            _filter_kwargs_for_callable(
                polish_mod.run_exl3_torch_polish,
                {
                    "cal_data_path": cal_path,
                    "auto_polish_mix": bool(getattr(args, "auto_polish_mix", True)),
                    "polish_onpolicy_frac": float(onq_frac) if onq_frac is not None else None,
                    "disable_onq": bool(getattr(args, "no_onq", False)),
                },
            )
        )
        result = polish_mod.run_exl3_torch_polish(
            out_path,
            ref_path,
            **polish_kwargs,
        )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    report: DiagReport | None = None
    if args.report_json:
        raw = json.loads(Path(args.report_json).read_text(encoding="utf-8"))
        raw["layer_rfn_spikes"] = tuple(raw.get("layer_rfn_spikes", ()))
        raw["q_fallback_tensors"] = tuple(raw.get("q_fallback_tensors", ()))
        report = DiagReport(**raw)
    result = _runner_attr("run_verify")(
        args.out_dir,
        base_config=args.base_config,
        report=report,
        require_provenance=not args.skip_provenance,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def _cmd_publish(args: argparse.Namespace) -> int:
    repo_id = args.repo_id
    if not repo_id:
        if not args.model_name or args.bits is None:
            print(
                "FAIL: provide --repo-id or both --model-name and --bits",
                file=sys.stderr,
            )
            return 2
        repo_id = default_repo_id(args.model_name, args.bits, org=args.org)
    result = publish_checkpoint(
        args.out_dir,
        repo_id=repo_id,
        org=args.org,
        collection=args.collection,
        namespace=args.namespace,
        note=args.note,
        message=args.message,
    )
    print(json.dumps(result, indent=2))
    return 0


def _cmd_cal_build(args: argparse.Namespace) -> int:
    from .cal_pools import (
        CORE_POOL_NAMES,
        DEFAULT_STAGE5_LENGTHS,
        VLM_POOL_NAMES,
        load_core_cal_pools,
        load_vlm_cal_pools,
        parse_length_distribution,
    )
    from .calibrate import (
        build_boundary_token_weights,
        build_from_solver_weights,
        build_vlm_token_weights,
    )
    from .decontam import (
        build_standard_decontam_index,
        verify_decontam_manifest,
        write_decontam_manifest,
    )

    stage1_lengths = parse_length_distribution(args.lengths)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    alpha_vis = float(args.alpha_vis)
    if not (0.0 <= alpha_vis <= 1.0):
        print("FAIL: --alpha-vis must be in [0.0, 1.0]", file=sys.stderr)
        return 2

    decontam_ok = True
    decontam_meta: dict[str, Any] = {}
    decontam_path = Path(args.decontam_manifest) if args.decontam_manifest else None
    if decontam_path is not None and decontam_path.is_file():
        decontam_ok, decontam_meta = verify_decontam_manifest(decontam_path)
        if not decontam_ok:
            print(
                f"FAIL: invalid decontam manifest {decontam_path}: {decontam_meta}", file=sys.stderr
            )
            return 2
    else:
        idx = build_standard_decontam_index()
        decontam_meta = idx.summary()
        if decontam_path is not None:
            write_decontam_manifest(decontam_path, idx)

    core_pools = load_core_cal_pools(
        pool_names=CORE_POOL_NAMES,
        max_samples_per_pool=max(32, int(args.n_train)),
        cache_dir=cache_dir,
        use_cache=True,
    )
    vlm_pools: dict[str, list[dict[str, Any]]] = {}
    if args.profile == "vlm":
        vlm_pools = load_vlm_cal_pools(
            pool_names=VLM_POOL_NAMES,
            max_samples_per_pool=max(8, int(args.n_train) // 4),
            cache_dir=(cache_dir / "vlm") if cache_dir is not None else None,
            use_cache=True,
        )

    if not args.model_dir:
        print("FAIL: provide --model-dir to tokenize calibration pools", file=sys.stderr)
        return 2
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    max_seq = max(length for length, _ in stage1_lengths)
    pool_rows: dict[str, list[list[int]]] = {}
    token_weights_by_pool: dict[str, list[list[float]]] = {}
    for name, texts in core_pools.items():
        toks = [tok.encode(t, add_special_tokens=False)[:max_seq] for t in texts]
        pool_rows[name] = [r for r in toks if len(r) >= 32]

    if args.profile == "unbound":
        from .cal_prompts import (
            load_creative_prose_prompts,
            load_multiturn_rp_dialogues,
            load_overrefusal_prompts,
        )

        boundary_prompts, _ = load_overrefusal_prompts(split="cal", n=64, seed=2027)
        creative_prompts, _ = load_creative_prose_prompts(split="cal", n=24, seed=2027)
        rp_dialogues, _ = load_multiturn_rp_dialogues(split="cal", n=8, seed=2027)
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

    if vlm_pools:
        vlm_rows: list[list[int]] = []
        for rows in vlm_pools.values():
            for item in rows:
                txt = str(item.get("text", ""))
                ids = tok.encode(txt, add_special_tokens=False)[:max_seq]
                if len(ids) >= 16:
                    vlm_rows.append(ids)
        if vlm_rows:
            pool_rows["vlm_multimodal"] = vlm_rows
            img_tok_id = getattr(tok, "image_token_id", None)
            token_weights_by_pool["vlm_multimodal"] = build_vlm_token_weights(
                vlm_rows, image_token_id=img_tok_id, alpha_vis=alpha_vis
            )

    weights: dict[str, float]
    probe_report: dict[str, Any] = {}
    if args.solve_mix:
        from .cal_probe import run_activation_vjp_probe

        probe_batches = {k: v[:4] for k, v in pool_rows.items() if v}
        weights, probe_report = run_activation_vjp_probe(
            args.model_dir,
            pool_rows,
            probe_batches,
            arch=args.arch,
            alpha_vis=alpha_vis,
        )
    else:
        n_p = max(1, len(pool_rows))
        weights = {k: 1.0 / n_p for k in pool_rows}

    out_train = Path(args.out_train)
    out_val = Path(args.out_val)
    out_polish = Path(args.out_polish_train) if args.out_polish_train else None
    result = build_from_solver_weights(
        out_train,
        out_val,
        pool_rows=pool_rows,
        weights=weights,
        out_polish_train_path=out_polish,
        n_train=int(args.n_train),
        n_val=int(args.n_val),
        n_polish_train=int(args.n_polish_train),
        stage1_lengths=stage1_lengths,
        stage5_lengths=DEFAULT_STAGE5_LENGTHS,
        token_weights_by_pool=token_weights_by_pool or None,
        pad_token_id=int(getattr(tok, "eos_token_id", 0) or 0),
    )
    payload = {
        "cmd": "cal-build",
        "arch": args.arch,
        "profile": args.profile,
        "lengths": [[int(k), float(v)] for k, v in stage1_lengths],
        "solve_mix": bool(args.solve_mix),
        "alpha_vis": alpha_vis,
        "weights": weights,
        "probe_report": probe_report,
        "decontam_ok": decontam_ok,
        "decontam_manifest": str(decontam_path) if decontam_path else None,
        "result": result,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from .bench import run_standard_bench

    suites = tuple(s.strip() for s in str(args.suites).split(",") if s.strip())
    kv_modes = tuple(m.strip() for m in str(args.kv_modes).split(",") if m.strip())
    result = run_standard_bench(
        args.model_dir,
        args.ref_dir,
        baseline_dir=args.baseline_dir,
        profile=args.profile,
        suites=suites,
        selfgen_trace=args.selfgen_trace,
        kv_modes=kv_modes,
        manifest_path=args.manifest_path,
        manifest_repo=args.manifest_repo,
        cal_path=args.cal_path,
        target_bpw=args.target_bpw,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(json.dumps(result, indent=2))
    return 0


def _add_shared_quant_args(p: argparse.ArgumentParser, *, include_recipe: bool) -> None:
    p.add_argument(
        "-i",
        "--model",
        "--in-dir",
        dest="model",
        default=None,
        help="Base BF16/FP16 model directory",
    )
    p.add_argument(
        "-w",
        "--work-dir",
        dest="work_dir",
        default=None,
        help="Scratch and reusable cache directory",
    )
    p.add_argument(
        "-o", "--out-dir", dest="out_dir", default=None, help="Output EXL3 checkpoint directory"
    )
    p.add_argument(
        "--config", default=None, help="Optional YAML preset/run config (CLI flags override)"
    )
    p.add_argument(
        "--prep-dir",
        default=None,
        help="Optional shared prep directory (block_kl.json + hout_diag/)",
    )
    p.add_argument(
        "-b",
        "--bits",
        dest="bits",
        type=str,
        default=None,
        help="Target bitrate in bpw, or comma-separated batch list (e.g. 2.5,3.0,3.5,4.0)",
    )
    p.add_argument(
        "--alloc-mode",
        choices=("auto", "shaped", "probe"),
        default=None,
        help="Max-effort allocation mode: auto (probe-free shaped), shaped, or probe",
    )
    p.add_argument(
        "-hb",
        "--head-bits",
        "--head_bits",
        dest="head_bits",
        type=float,
        default=None,
        help="lm_head bitrate (default: keep recipe, else 6)",
    )
    p.add_argument(
        "-vb",
        "--vision-bits",
        "--vision_bits",
        dest="vision_bits",
        type=int,
        default=None,
        help="Vision tower bitrate (default: 6)",
    )
    p.add_argument(
        "-mb",
        "--mtp-bits",
        "--mtp_bits",
        dest="mtp_bits",
        type=float,
        default=None,
        help="MTP head bitrate (default: 3.0)",
    )
    p.add_argument(
        "-ngb",
        "--ngram-bits",
        dest="ngram_bits",
        type=int,
        default=None,
        help="N-gram table bitrate",
    )
    p.add_argument(
        "-ngf",
        "--ngram-file",
        dest="ngram_file",
        default=None,
        help="Precomputed n-gram table path",
    )
    p.add_argument(
        "-eb",
        "--embed-bits",
        "--embed_bits",
        dest="embed_bits",
        type=int,
        default=None,
        help="Embedding bitrate (default: 16)",
    )
    p.add_argument(
        "-ss",
        "--shard-size",
        dest="shard_size",
        type=int,
        default=None,
        help="Output shard size in MB (default: 8192)",
    )
    p.add_argument(
        "-cr",
        "--cal-rows",
        dest="cal_rows",
        type=int,
        default=None,
        help="Calibration row count (default: profile)",
    )
    p.add_argument(
        "-cc",
        "--cal-cols",
        dest="cal_cols",
        type=int,
        default=None,
        help="Calibration sequence width (default: 2048)",
    )
    p.add_argument(
        "-cd",
        "--cal-data",
        dest="cal_data",
        default=None,
        help="Calibration safetensors file (e.g. cal_trace.safetensors)",
    )
    p.add_argument(
        "--polish-val-data",
        dest="polish_val_data",
        default=None,
        help="Optional strictly disjoint safetensors file for Stage-5 polish validation rollback gate",
    )
    p.add_argument(
        "--stock-cal",
        action="store_true",
        help="Record stock calibration mode in provenance metadata",
    )
    p.add_argument(
        "-hess",
        "--hessians",
        dest="hessians",
        default=None,
        help="Precomputed exllamav3 --hessians directory (e.g. from util/yaqa_hessians.py)",
    )
    p.add_argument(
        "--two-sided-hout",
        action="store_true",
        help="Use full two-sided H_out LDLQ (default when -hess is provided)",
    )
    p.add_argument(
        "--one-sided-hout", action="store_true", help="Pass -h1 to keep one-sided LDLQ with -hess"
    )
    p.add_argument(
        "--out-scales",
        "--out_scales",
        dest="out_scales",
        choices=("auto", "yaqa", "always", "never"),
        default=None,
        help="exllamav3 --out_scales mode (default: auto)",
    )
    p.add_argument(
        "-hreg",
        "--hessians-reg",
        dest="hessians_reg",
        type=float,
        default=None,
        help="Two-sided output Hessian regularization (default: 0.10)",
    )
    p.add_argument(
        "--adjoint-alloc", action="store_true", help="Opt-in auto heuristic hout_diag measurement"
    )
    p.add_argument("--no-auto-hout", action="store_true", help="Disable auto hout_diag measurement")
    p.add_argument(
        "--eptp",
        action="store_true",
        help="Enable selective EPTP trellis re-packing after conversion",
    )
    p.add_argument(
        "--eptp-max-tensors",
        type=int,
        default=None,
        help="Max tensors for selective EPTP re-packing (default: 48)",
    )
    p.add_argument(
        "--no-ulp-snap", action="store_true", help="Disable FP16 ULP snapping after gradient polish"
    )
    apm_grp = p.add_mutually_exclusive_group()
    apm_grp.add_argument(
        "--auto-polish-mix",
        dest="auto_polish_mix",
        action="store_true",
        default=None,
        help="Enable automatic Stage-5 calibration pool reweighting (default: on)",
    )
    apm_grp.add_argument(
        "--no-auto-polish-mix",
        dest="auto_polish_mix",
        action="store_false",
        default=None,
        help="Disable automatic Stage-5 calibration pool reweighting",
    )
    fce_grp = p.add_mutually_exclusive_group()
    fce_grp.add_argument(
        "--feed-cold-experts",
        dest="feed_cold_experts",
        action="store_true",
        default=None,
        help="Synthesize boundary-normal inputs for cold MoE experts (default: on)",
    )
    fce_grp.add_argument(
        "--no-feed-cold-experts",
        dest="feed_cold_experts",
        action="store_false",
        default=None,
        help="Disable synthetic cold-expert boundary feeding",
    )
    p.add_argument(
        "--polish-onpolicy-frac",
        dest="polish_onpolicy_frac",
        type=float,
        default=None,
        help="Override OnQ student-rollout fraction during Stage-5 polish (0.0..1.0)",
    )
    p.add_argument(
        "--no-onq",
        dest="no_onq",
        action="store_true",
        help="Disable OnQ student-rollout dynamic KL during Stage-5 polish",
    )
    if include_recipe:
        p.add_argument(
            "-rcp",
            "--recipe",
            dest="recipe",
            default=None,
            help="Existing EXL3/SC YAML recipe (preserves recipe head_bits)",
        )
    p.add_argument(
        "-d",
        "--devices",
        dest="devices",
        default=None,
        help="CUDA device index list, e.g. 0 or 0,1 (default: 0)",
    )
    p.add_argument(
        "--effort",
        choices=EFFORT_CHOICES,
        default=None,
        help="Quality/memory preset: fast, standard, max (alias: high)",
    )
    p.add_argument(
        "--polish",
        choices=("auto", "off", "ridge", "fast", "full", "deep"),
        default=None,
        help="Post-quant polish mode (default: profile)",
    )
    p.add_argument(
        "-mae",
        "--moe-affinity-eps",
        dest="moe_affinity_eps",
        type=float,
        default=None,
        help="MoE affinity epsilon (default: 0.01)",
    )
    p.add_argument(
        "--no-swap", action="store_true", help="Keep Hessians on GPU instead of swapping to CPU RAM"
    )
    p.add_argument(
        "-cpi",
        "--checkpoint-interval",
        dest="checkpoint_interval",
        type=int,
        default=None,
        help="Minimum convert.py checkpoint interval in seconds (passed as -cpi)",
    )
    p.add_argument(
        "-r",
        "--resume",
        dest="resume",
        action="store_true",
        help="Resume an interrupted conversion job",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print preflight plan and exit without touching the GPU",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pack-llama",
        description="pack-llama: stock-compatible EXL3 quantization, bit allocation, scale polish, and verification",
    )
    p.add_argument("-V", "--version", action="version", version=f"pack-llama {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    doc = sub.add_parser(
        "doctor", help="Inspect GPUs, RAM, /dev/shm, disk, and exllamav3 readiness"
    )
    doc.add_argument(
        "-w", "--work-dir", dest="work_dir", default=".", help="Directory to check free disk space"
    )
    doc.add_argument("--json", dest="json_out", action="store_true", help="Emit full JSON report")
    doc.set_defaults(fn=_cmd_doctor)

    ins = sub.add_parser("inspect", help="Inspect model traits and weight geometry (0 VRAM)")
    ins.add_argument(
        "-i",
        "--model",
        "--in-dir",
        dest="model",
        required=True,
        help="Local model directory or config.json",
    )
    ins.add_argument(
        "-o", "--out", dest="out", default=None, help="Optional profile.json output path"
    )
    ins.set_defaults(fn=_cmd_inspect)

    qnt = sub.add_parser(
        "quant",
        help="Run stock exllamav3 conversion with pack-llama hooks and contract check",
    )
    _add_shared_quant_args(qnt, include_recipe=True)
    qnt.set_defaults(fn=_cmd_quant)

    sc_p = sub.add_parser(
        "sc",
        help="Run cached exllamav3 SC (trace -> measure -> optimize) then pack-llama quant",
    )
    _add_shared_quant_args(sc_p, include_recipe=False)
    sc_p.add_argument(
        "--sc-dir",
        default=None,
        help="Cache directory for SC trace, measurements, and recipes (default: <work-dir>/sc)",
    )
    sc_p.add_argument(
        "--trace-model",
        default=None,
        help="Optional faster quant (e.g. 6 bpw) to generate the self-calibration trace",
    )
    sc_p.add_argument("--rfn-probe", default=None, help="Optional rfn.json from sc_rfn_probe.py")
    sc_p.add_argument(
        "--exllamav3-dir",
        default=None,
        help="Path to exllamav3 repo containing sc_trace.py/sc_measure.py/sc_optimize.py",
    )
    sc_p.add_argument(
        "--remeasure",
        action="store_true",
        help="Re-run sc_measure.py even if noise_attrib.json is cached",
    )
    sc_p.add_argument(
        "--sc-general-mix",
        type=float,
        default=0.15,
        help="Fraction of general standard_cal_data blended into SC calibration (default: 0.15)",
    )
    sc_p.add_argument(
        "--pure-sc",
        action="store_true",
        help="Disable general corpus blending in SC calibration (equivalent to --sc-general-mix 0.0)",
    )
    sc_p.set_defaults(fn=_cmd_sc)

    drf = sub.add_parser(
        "draft",
        help="Quantize a standalone DFlash-2 drafter with target-coupled cache, 16-bit glue, polish, and tau bench",
    )
    drf.add_argument(
        "-i",
        "--model",
        "--in-dir",
        dest="model",
        required=True,
        help="BF16/FP16 DFlash draft model directory",
    )
    drf.add_argument(
        "-w",
        "--work-dir",
        dest="work_dir",
        required=True,
        help="Scratch and reusable draft_cache directory",
    )
    drf.add_argument(
        "-o",
        "--out-dir",
        dest="out_dir",
        required=True,
        help="Output EXL3 draft checkpoint directory",
    )
    drf.add_argument(
        "--target",
        dest="target",
        default=None,
        help="Target BF16 or EXL3 model directory for aux hidden states and tau bench",
    )
    drf.add_argument(
        "--no-target",
        action="store_true",
        help="Allow uncalibrated draft quantization without --target (lower low-bit tau)",
    )
    drf.add_argument(
        "-b",
        "--bits",
        dest="bits",
        type=str,
        default="6.0",
        help="Target draft bitrate or batch list (default: 6.0; e.g. 3.0,4.0,6.0,8.0)",
    )
    drf.add_argument(
        "-cd",
        "--cal-data",
        dest="cal_data",
        default=None,
        help="Optional calibration safetensors file",
    )
    drf.add_argument(
        "-cr",
        "--cal-rows",
        dest="cal_rows",
        type=int,
        default=32,
        help="Calibration row count (default: 32)",
    )
    drf.add_argument(
        "-cc",
        "--cal-cols",
        dest="cal_cols",
        type=int,
        default=1024,
        help="Calibration sequence width (default: 1024)",
    )
    drf.add_argument(
        "-ss",
        "--shard-size",
        dest="shard_size",
        type=int,
        default=8192,
        help="Output shard size in MB (default: 8192)",
    )
    drf.add_argument(
        "-d", "--devices", dest="devices", default="0", help="CUDA device index list (default: 0)"
    )
    drf.add_argument(
        "--effort",
        choices=EFFORT_CHOICES,
        default="max",
        help="Quality/memory preset (default: max)",
    )
    drf.add_argument(
        "--polish",
        choices=("off", "ridge"),
        default="ridge",
        help="Draft polish mode (default: ridge)",
    )
    drf.add_argument(
        "-hess",
        "--hessians",
        dest="hessians",
        default=None,
        help="Precomputed draft Hessian directory (<key>.safetensors with hin and/or hout_diag)",
    )
    drf.add_argument(
        "--eval-suite",
        choices=("quick", "50"),
        default="quick",
        help="Tau benchmark suite: quick (8 prompts) or 50 (disjoint 50-prompt gate)",
    )
    fc_grp = drf.add_mutually_exclusive_group()
    fc_grp.add_argument(
        "--skip-fc-hin",
        action="store_true",
        default=True,
        help="Skip H_in for wide fc projection (default: on)",
    )
    fc_grp.add_argument(
        "--include-fc-hin",
        action="store_true",
        default=False,
        help="Include OAS-shrunk H_in for wide fc projection",
    )
    drf.add_argument(
        "--out-scales",
        choices=("auto", "yaqa"),
        default="auto",
        help="Output channel scales (auto switches to yaqa when hout_diag is present)",
    )
    drf.add_argument(
        "--h1",
        action="store_true",
        help="Pass -h1 (--hessians_one_sided) to exllamav3 convert_model",
    )
    drf.add_argument(
        "-hreg",
        "--hreg",
        dest="hreg",
        type=float,
        default=None,
        help="Override exllamav3 -hreg (defaults to _draft_hess_meta.json recommended_hreg)",
    )
    drf.add_argument(
        "--no-bench", action="store_true", help="Skip the built-in speculative tau/tok/s benchmark"
    )
    drf.add_argument(
        "--compare-draft",
        default=None,
        help="Optional baseline EXL3 drafter to compare tau/tok/s against",
    )
    drf.add_argument(
        "--no-swap", action="store_true", help="Keep Hessians on GPU instead of swapping to CPU RAM"
    )
    drf.add_argument(
        "-r",
        "--resume",
        dest="resume",
        action="store_true",
        help="Resume an interrupted draft conversion job",
    )
    drf.add_argument(
        "--dry-run",
        action="store_true",
        help="Print draft preflight plan and exit without touching the GPU",
    )
    drf.set_defaults(fn=_cmd_draft)

    mtp = sub.add_parser(
        "mtp",
        help="Calibrate, distill, quantize, and polish an embedded MTP drafter (Qwen4Exp, DFly2/DFly2-LC, standard)",
    )
    mtp.add_argument(
        "-i",
        "--model",
        "--in-dir",
        dest="model",
        required=True,
        help="Model directory containing BF16/FP16 MTP weights",
    )
    mtp.add_argument(
        "-w",
        "--work-dir",
        dest="work_dir",
        required=True,
        help="Scratch directory for calib_state.pt and mtp_recipe.yaml",
    )
    mtp.add_argument(
        "-o",
        "--out-file",
        dest="out_file",
        required=True,
        help="Output quantized mtp.safetensors path",
    )
    mtp.add_argument(
        "--target-quant",
        dest="target_quant",
        default=None,
        help="Quantized target EXL3 checkpoint dir for target-coupled Qwen4Exp MTP distillation/quant/hot-patch",
    )
    mtp.add_argument(
        "--distill-hsm",
        dest="distill_hsm",
        action="store_true",
        help="Run decoupled 2-GPU D=3 HSM distillation before quantizing Qwen4Exp MTP",
    )
    mtp.add_argument(
        "--distilled-mtp",
        dest="distilled_mtp",
        default=None,
        help="Path to pre-distilled BF16 mtp.safetensors for Qwen4Exp MTP quantization",
    )
    mtp.add_argument(
        "-cd",
        "--cal-data",
        dest="cal_data",
        default=None,
        help="Optional calibration token file (.safetensors or .pt) for non-repeating Qwen4Exp HSM distillation windows",
    )
    mtp.add_argument(
        "--hot-patch",
        dest="hot_patch",
        action="store_true",
        help="Hot-patch quantized mtp.safetensors into --target-quant with A/B gate and rollback",
    )
    mtp.add_argument(
        "-b",
        "--bits",
        dest="bits",
        type=float,
        default=4.0,
        help="Target linear average bitrate (default: 4.0)",
    )
    mtp.add_argument(
        "--min-k",
        dest="min_k",
        type=int,
        default=3,
        help="Minimum integer bitrate per tensor (default: 3)",
    )
    mtp.add_argument(
        "--max-k",
        dest="max_k",
        type=int,
        default=8,
        help="Maximum integer bitrate per tensor (default: 8)",
    )
    mtp.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=96,
        help="Max generated tokens per calibration prompt (default: 96)",
    )
    mtp.add_argument(
        "--no-polish", action="store_true", help="Skip held-out zero-regression .svh ridge polish"
    )
    mtp.add_argument(
        "--dry-run",
        action="store_true",
        help="Print MTP preflight plan and exit without touching the GPU",
    )
    mtp.set_defaults(fn=_cmd_mtp)

    yqa = sub.add_parser(
        "yaqa",
        help="Collect RAM-auto-batched 2-sided YAQA Hout Hessians or blend two Hessian directories",
    )
    yqa_sub = yqa.add_subparsers(dest="yaqa_cmd", required=True)
    ycol = yqa_sub.add_parser(
        "collect", help="Collect unweighted Hout Hessians with host-RAM auto-batching"
    )
    ycol.add_argument(
        "-i",
        "-m",
        "--model",
        "--model-dir",
        dest="model",
        required=True,
        help="BF16/FP16 model directory",
    )
    ycol.add_argument(
        "-cd",
        "-c",
        "--cal-data",
        dest="cal_data",
        required=True,
        help="Calibration safetensors file",
    )
    ycol.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Output Hessian directory"
    )
    ycol.add_argument(
        "-d", "--devices", dest="devices", default="0", help="CUDA device index list (default: 0)"
    )
    ycol.add_argument(
        "-rv",
        "--reserve-vram",
        dest="reserve_vram",
        default="auto",
        help="Reserve VRAM per GPU or 'auto'",
    )
    ycol.add_argument(
        "-r",
        "--rows",
        dest="rows",
        type=int,
        default=128,
        help="Calibration row count (default: 128)",
    )
    ycol.add_argument(
        "-cc",
        "--cols",
        dest="cols",
        type=int,
        default=2048,
        help="Calibration sequence width (default: 2048)",
    )
    ycol.add_argument(
        "--flush-rows",
        dest="flush_rows",
        type=int,
        default=16,
        help="Preferred rows per GPU flush (default: 16)",
    )
    ycol.add_argument(
        "--max-ram-gb",
        dest="max_ram_gb",
        type=float,
        default=None,
        help="Override available host RAM budget in GiB",
    )
    ycol.add_argument(
        "--no-resume",
        dest="no_resume",
        action="store_true",
        help="Recompute existing Hessian files",
    )
    ycol.add_argument(
        "-n", "--samples", dest="samples", type=int, default=1, help="Samples per row (default: 1)"
    )
    ycol.add_argument(
        "-t",
        "--temperature",
        dest="temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)",
    )
    ycol.add_argument("--seed", dest="seed", type=int, default=0, help="RNG seed (default: 0)")
    ycol.add_argument(
        "--no-grad-ckpt",
        dest="no_grad_ckpt",
        action="store_true",
        help="Disable gradient checkpointing",
    )
    ycol.add_argument(
        "--logit-chunk-tokens",
        dest="logit_chunk_tokens",
        type=int,
        default=256,
        help="Token chunk width for softmax/grad (default: 256)",
    )
    yfce_grp = ycol.add_mutually_exclusive_group()
    yfce_grp.add_argument(
        "--feed-cold-experts",
        dest="feed_cold_experts",
        action="store_true",
        default=True,
        help="Synthesize boundary-normal inputs for cold MoE experts (default: on)",
    )
    yfce_grp.add_argument(
        "--no-feed-cold-experts",
        dest="feed_cold_experts",
        action="store_false",
        help="Disable synthetic cold-expert boundary feeding",
    )
    ycol.set_defaults(fn=_cmd_yaqa)

    ymix = yqa_sub.add_parser("mix", help="Linearly blend two unweighted YAQA Hessian directories")
    ymix.add_argument("--a", required=True, help="First Hessian directory")
    ymix.add_argument(
        "--wa", type=float, default=0.85, help="Weight for directory A (default: 0.85)"
    )
    ymix.add_argument("--b", required=True, help="Second Hessian directory")
    ymix.add_argument(
        "--wb", type=float, default=0.15, help="Weight for directory B (default: 0.15)"
    )
    ymix.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Output blended Hessian directory"
    )
    ymix.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (default: 8)")
    ymix.set_defaults(fn=_cmd_yaqa)

    pol = sub.add_parser(
        "polish", help="Polish an existing stock EXL3 checkpoint against its BF16 teacher"
    )
    pol.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Quantized EXL3 checkpoint directory"
    )
    pol.add_argument(
        "-b", "--bits", dest="bits", type=float, required=True, help="Checkpoint bitrate in bpw"
    )
    pol.add_argument(
        "--mode",
        choices=("auto", "ridge", "fast", "full", "deep"),
        default="auto",
        help="Polish mode (auto: fast <= 3.0, ridge < 4.0, off >= 4.0)",
    )
    pol.add_argument(
        "-i",
        "--base-model",
        dest="base_model",
        default=None,
        help="BF16/FP16 reference model directory",
    )
    pol.add_argument(
        "-cd",
        "--cal-data",
        dest="cal_data",
        default=None,
        help="Optional calibration safetensors file",
    )
    pol.add_argument(
        "-d", "--devices", dest="devices", default="0", help="CUDA device index (default: 0)"
    )
    papm_grp = pol.add_mutually_exclusive_group()
    papm_grp.add_argument(
        "--auto-polish-mix",
        dest="auto_polish_mix",
        action="store_true",
        default=True,
        help="Enable automatic Stage-5 calibration pool reweighting (default: on)",
    )
    papm_grp.add_argument(
        "--no-auto-polish-mix",
        dest="auto_polish_mix",
        action="store_false",
        help="Disable automatic Stage-5 calibration pool reweighting",
    )
    pol.add_argument(
        "--polish-onpolicy-frac",
        dest="polish_onpolicy_frac",
        type=float,
        default=None,
        help="Override OnQ student-rollout fraction during Stage-5 polish (0.0..1.0)",
    )
    pol.add_argument(
        "--no-onq",
        dest="no_onq",
        action="store_true",
        default=False,
        help="Disable OnQ student-rollout dynamic KL during Stage-5 polish",
    )
    pol.set_defaults(fn=_cmd_polish)

    cb = sub.add_parser(
        "cal-build",
        help="Build decontaminated multi-scale calibration packs with optional VJP mix solving",
    )
    cb.add_argument(
        "--arch",
        choices=("moe_hybrid", "dense"),
        default="dense",
        help="Target architecture family for VJP probe layer selection (default: dense)",
    )
    cb.add_argument(
        "--profile",
        choices=("main", "unbound", "vlm"),
        default="main",
        help="Calibration profile: main, unbound (verified-benign + creative/RP), or vlm",
    )
    cb.add_argument(
        "--lengths",
        default="2048:0.4,4096:0.4,8192:0.2",
        help="Comma-separated seq_len:fraction distribution (default: 2048:0.4,4096:0.4,8192:0.2)",
    )
    cb.add_argument(
        "--solve-mix",
        dest="solve_mix",
        action="store_true",
        help="Run activation-only VJP probe to solve optimal pool weights",
    )
    cb.add_argument(
        "-i",
        "--model-dir",
        "--model",
        dest="model_dir",
        default=None,
        help="Model directory for tokenizer and optional VJP probe",
    )
    cb.add_argument(
        "--cache-dir",
        dest="cache_dir",
        default=None,
        help="Optional local cache directory for calibration pools",
    )
    cb.add_argument(
        "--decontam-manifest",
        dest="decontam_manifest",
        default=None,
        help="Path to signed decontamination audit manifest JSON",
    )
    cb.add_argument(
        "--out-train",
        dest="out_train",
        required=True,
        help="Output Stage-1 training calibration safetensors path",
    )
    cb.add_argument(
        "--out-val",
        dest="out_val",
        required=True,
        help="Output disjoint validation calibration safetensors path",
    )
    cb.add_argument(
        "--out-polish-train",
        dest="out_polish_train",
        default=None,
        help="Optional output Stage-5 polish training safetensors path",
    )
    cb.add_argument("--n-train", dest="n_train", type=int, default=256)
    cb.add_argument("--n-val", dest="n_val", type=int, default=32)
    cb.add_argument("--n-polish-train", dest="n_polish_train", type=int, default=128)
    cb.add_argument(
        "--alpha-vis",
        dest="alpha_vis",
        type=float,
        default=0.10,
        help="Visual patch token loss/Hessian downweight factor (default: 0.10)",
    )
    cb.set_defaults(fn=_cmd_cal_build)

    bn = sub.add_parser(
        "bench",
        help="Run streamlined standard quantization benchmark suite (Wiki2, OWT, Self-Gen)",
    )
    bn.add_argument("--model-dir", dest="model_dir", required=True, help="Quantized model dir")
    bn.add_argument("--ref-dir", dest="ref_dir", required=True, help="BF16 reference model dir")
    bn.add_argument(
        "--baseline-dir",
        dest="baseline_dir",
        default=None,
        help="Optional paired stock-EXL3 baseline checkpoint dir (+-0.02 bpw parity)",
    )
    bn.add_argument(
        "--profile",
        choices=("main", "unbound"),
        default="main",
        help="Benchmark profile: main or unbound (adds 5-tier M_unbound gates)",
    )
    bn.add_argument(
        "--suites",
        default="wiki2,owt,selfgen",
        help="Comma-separated suites (default: wiki2,owt,selfgen)",
    )
    bn.add_argument(
        "--selfgen-trace",
        dest="selfgen_trace",
        default=None,
        help="Optional held-out self-gen trace JSON path",
    )
    bn.add_argument(
        "--kv-modes",
        dest="kv_modes",
        default="fp16",
        help="Comma-separated KV cache modes (default: fp16)",
    )
    bn.add_argument(
        "--manifest-path",
        dest="manifest_path",
        default=None,
        help="External M_final SHA-256 manifest JSON path (outside pack-llama)",
    )
    bn.add_argument(
        "--manifest-repo",
        dest="manifest_repo",
        default=None,
        help="Optional private HF dataset repo for external M_final manifest",
    )
    bn.add_argument(
        "--cal-path",
        dest="cal_path",
        default=None,
        help="Optional calibration safetensors path for disjointness verification",
    )
    bn.add_argument(
        "--target-bpw",
        dest="target_bpw",
        type=float,
        default=None,
        help="Target bitrate in bpw for M_unbound ship-gate thresholds",
    )
    bn.add_argument("--out-json", dest="out_json", default=None, help="Output JSON report path")
    bn.add_argument("--out-md", dest="out_md", default=None, help="Output Markdown report path")
    bn.set_defaults(fn=_cmd_bench)

    evl = sub.add_parser(
        "eval", help="Verify stock exllamav3 export contract and optional diagnostic gates"
    )
    evl.add_argument("out_dir", help="Exported EXL3 checkpoint directory")
    evl.add_argument("--base-config", default=None, help="Optional base model config.json")
    evl.add_argument("--report-json", default=None, help="Optional DiagReport JSON file")
    evl.add_argument(
        "--skip-provenance", action="store_true", help="Skip pack_llama provenance check"
    )
    evl.set_defaults(fn=_cmd_eval)

    pub = sub.add_parser(
        "publish", help="Upload a verified EXL3 checkpoint via Xet to Hugging Face"
    )
    pub.add_argument(
        "-o", "--out-dir", dest="out_dir", required=True, help="Verified EXL3 checkpoint directory"
    )
    pub.add_argument(
        "--repo-id", default=None, help="Target HF repo ID (overrides --org/--model-name/--bits)"
    )
    pub.add_argument(
        "--org", default=DEFAULT_HF_ORG, help=f"Target HF org (default: {DEFAULT_HF_ORG})"
    )
    pub.add_argument("--model-name", default=None, help="Base model name for default repo ID")
    pub.add_argument(
        "-b", "--bits", dest="bits", type=float, default=None, help="Target bpw for default repo ID"
    )
    pub.add_argument("--collection", default=None, help="Optional HF collection title")
    pub.add_argument("--namespace", default=None, help="Optional HF collection namespace")
    pub.add_argument("--note", default=None, help="Optional HF collection item note")
    pub.add_argument(
        "-m",
        "--message",
        dest="message",
        default="Upload pack-llama EXL3 checkpoint",
        help="Commit message for HF upload",
    )
    pub.set_defaults(fn=_cmd_publish)

    cm = sub.add_parser(
        "convert-mistral",
        help="Losslessly convert Mistral consolidated NemoChonk checkpoint to HF format preserving MXFP4/FP8 packing",
    )
    cm.add_argument(
        "-i", "--in-dir", dest="in_dir", required=True, help="Mistral consolidated source directory"
    )
    cm.add_argument(
        "-o",
        "--out-dir",
        dest="out_dir",
        required=True,
        help="Output HF NemoChonkForConditionalGeneration directory",
    )
    cm.add_argument(
        "--dry-run", action="store_true", help="Validate key mapping without writing shards"
    )
    cm.set_defaults(fn=_cmd_convert_mistral)

    return p


def _cmd_convert_mistral(args: argparse.Namespace) -> int:
    from .mistral_convert import convert_mistral_nemochonk_to_hf

    res = convert_mistral_nemochonk_to_hf(
        args.in_dir,
        args.out_dir,
        dry_run=bool(args.dry_run),
        log=lambda msg: print(f"[pack-llama] {msg}", file=sys.stderr, flush=True),
    )
    print(json.dumps(res, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
