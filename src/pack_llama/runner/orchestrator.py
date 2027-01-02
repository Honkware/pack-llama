"""Quantization/SC job orchestration, batching, and async layer/checkpoint I/O."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..core.config import (
    EFFORT_PRESETS,
    normalize_effort,
    resolved_job_config,
    write_run_config,
)
from ..core.contract import (
    _atomic_write_json,
    assert_export_contract,
    inspect_model_topology,
    load_shard_map,
    min_cal_seqlen,
)
from ..core.pool import probe_host
from ..core.specs import (
    POLISH_AUTO_MAX_BPW,
    POLISH_HARD_DISABLE_BPW,
    QuantJobConfig,
)
from ..encode import _ACTIVE_HOOKS, Exl3HookConfig
from ..encode.scale_meta import check_hz_blend_used
from ..exl3_adapter import (
    Exl3HookStack,
    attach_exl3_adapter,
    resolve_exl3_convert_module,
)
from .convert_args import (
    _build_resume_convert_argv,
    _cleanup_convert_work_scratch,
    _detect_existing_convert_ckpt,
    _load_auto_cal_rows,
    _resolve_cached_ngram_file,
    _store_cached_ngram_file,
    build_convert_argv,
    build_launch_recipe,
    compile_recipe_from_sc_measure,
)
from .prep import (
    _build_two_level_from_cached_prep,
    _cal_cache_key,
    _hout_cache_valid,
    _load_cal_rows_only,
    _load_cal_split_rows,
    _load_cal_tmask_tensors,
    _load_polish_bundle,
    _measure_hout_diag_with_fallback,
    _resolve_polish_auto_action_compat,
    _select_hf_device_map,
    _write_hout_meta,
    describe_polish_rows,
    estimate_model_footprint,
    format_preflight_banner,
    maybe_normalize_consolidated_input,
    parse_device_indices,
    parse_primary_device,
    plan_preflight,
    stamp_provenance,
)
from .stage_control import (
    JsonlTelemetrySink,
    build_dataclass_with_extra,
    filter_callable_kwargs,
    finish_stop_after_stage,
    prepare_polish_from_snapshot,
    write_stage_receipt,
)


def run_quant_job(
    cfg: QuantJobConfig,
    *,
    convert_mod: Any | None = None,
    exl3_quant_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
) -> dict[str, Any]:
    """Run stock exllamav3 conversion with pack-llama hooks, preflight plan, provenance, and contract check."""
    effort = normalize_effort(cfg.effort)
    preset = EFFORT_PRESETS[effort]

    eff_in_dir = maybe_normalize_consolidated_input(
        cfg.in_dir,
        cfg.work_dir,
        log=lambda m: print(f"[pack-llama] {m}", file=sys.stderr, flush=True),
    )
    if eff_in_dir != cfg.in_dir:
        cfg = replace(cfg, in_dir=eff_in_dir)
    topo = inspect_model_topology(cfg.in_dir)

    if topo.is_dflash_draft:
        from ..draft import DraftJobConfig, run_draft_job

        print(
            f"[pack-llama] auto-routing standalone DFlash draft ({topo.arch}) to draft pipeline",
            file=sys.stderr,
        )
        d_cfg = DraftJobConfig(
            draft_dir=cfg.in_dir,
            work_dir=cfg.work_dir,
            out_dir=cfg.out_dir,
            target_bpw=cfg.target_bpw,
            target_dir=None,
            no_target=bool(cfg.dry_run),
            cal_data=cfg.cal_data,
            cal_rows=cfg.cal_rows,
            cal_cols=cfg.cal_cols,
            devices=cfg.devices,
            effort=effort,
            polish_mode=cfg.polish_mode,
            run_bench=not cfg.dry_run,
            shard_size_mb=cfg.shard_size_mb,
            no_swap=cfg.no_swap,
            resume=cfg.resume,
            dry_run=cfg.dry_run,
        )
        return run_draft_job(d_cfg, convert_mod=convert_mod)

    if cfg.head_bits is not None:
        eff_hb_val = float(cfg.head_bits)
    elif topo.is_moe and cfg.target_bpw >= 3.0:
        eff_hb_val = 8.0
    else:
        eff_hb_val = 6.0
    cal_seqlen_eff = max(2048, min_cal_seqlen(topo))
    hout_min_tokens = 32 * max(int(topo.intermediate_size), int(topo.hidden_size), 2048)
    _pkg_estimate_model_footprint = sys.modules.get("pack_llama.runner")
    _fn_estimate_model_footprint = getattr(
        _pkg_estimate_model_footprint, "estimate_model_footprint", estimate_model_footprint
    )
    footprint = _fn_estimate_model_footprint(
        cfg.in_dir,
        target_bpw=cfg.target_bpw,
        head_bits=eff_hb_val,
        embed_bits=cfg.embed_bits,
        topo=topo,
    )
    has_base_weights = bool(footprint["has_weights"])
    _pkg_probe_host = sys.modules.get("pack_llama.runner")
    _fn_probe_host = getattr(_pkg_probe_host, "probe_host", probe_host)
    host = _fn_probe_host(cfg.work_dir)
    plan = plan_preflight(cfg, topo, host, footprint)
    print(format_preflight_banner(plan), file=sys.stderr)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "topology": topo.arch,
            "plan": plan,
            "argv": build_convert_argv(cfg, topo),
            "warnings": list(plan["auto_degrades"]),
        }

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Isolate per-bitrate exllamav3 scratch so reusing -w never collides on args.json,
    # while still honoring legacy root work_dir/args.json resumes.
    if has_base_weights and not (cfg.work_dir / "args.json").is_file():
        convert_work_dir = cfg.work_dir / f"convert_{cfg.target_bpw:g}bpw"
        convert_work_dir.mkdir(parents=True, exist_ok=True)
    else:
        convert_work_dir = cfg.work_dir

    warnings_list: list[str] = list(plan["auto_degrades"])

    def _warn(msg: str) -> None:
        warnings_list.append(msg)
        print(f"[pack-llama] WARNING: {msg}", file=sys.stderr)

    def _hout_tokens_ok(batches: Sequence[torch.Tensor]) -> bool:
        total_tok = sum(int(b.numel()) for b in batches)
        if total_tok < hout_min_tokens:
            _warn(
                f"auto hout_diag skipped: {total_tok} tokens < min {hout_min_tokens} "
                "(rank-deficient H_out gate)"
            )
            return False
        return True

    prep_root = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    cal_key = _cal_cache_key(cfg.cal_data)
    recipe_path = cfg.recipe_path
    eff_hessians_dir = cfg.hessians_dir
    adj_hout_dir = prep_root / "hout_diag"
    user_provided_prep_hout = (
        (cfg.prep_dir is not None or (prep_root / "block_kl.json").is_file())
        and adj_hout_dir.is_dir()
        and any(adj_hout_dir.glob("*.safetensors"))
    )
    has_valid_cached_hout = user_provided_prep_hout or _hout_cache_valid(adj_hout_dir, cal_key)
    recipe_source = "user" if recipe_path is not None else "static_fallback"
    primary_dev = parse_primary_device(cfg.devices)
    hf_device_map = _select_hf_device_map(cfg.devices)
    allow_auto_hout = cfg.enable_adjoint_alloc and effort != "fast" and bool(plan["bf16_fits"])
    use_streamed_hout = plan.get("hout_mode") == "streamed"

    if recipe_path is not None:
        if eff_hessians_dir is None:
            if has_valid_cached_hout:
                eff_hessians_dir = adj_hout_dir
            elif allow_auto_hout and has_base_weights:
                try:
                    _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                    _fn__load_auto_cal_rows = getattr(
                        _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                    )
                    batches = _fn__load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=12, max_cols=1024
                    )
                    if _hout_tokens_ok(batches):
                        _measure_hout_diag_with_fallback(
                            cfg.in_dir,
                            batches,
                            hout_dir=adj_hout_dir,
                            export_full_hout=not cfg.hessians_one_sided,
                            device=primary_dev,
                            use_streamed=use_streamed_hout,
                            hf_device_map=hf_device_map,
                        )
                        _write_hout_meta(adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)
                        eff_hessians_dir = adj_hout_dir
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
    else:
        recipe_path = convert_work_dir / "pack_llama_recipe.yaml"
        eff_hb = eff_hb_val
        built_recipe = False

        if effort == "max":
            alloc_mode = str(getattr(cfg, "alloc_mode", "auto")).lower()
            shaped_json = prep_root / "shaped_sens.json"
            if shaped_json.is_file():
                try:
                    yaml_text, _ = compile_recipe_from_sc_measure(
                        shaped_json,
                        cfg.target_bpw,
                        topo,
                        default_head_bits=int(round(eff_hb)),
                        mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                        vision_bits=cfg.vision_bits if topo.has_vision else None,
                        optimize_head_bits=(
                            cfg.head_bits is None and not (topo.is_moe and cfg.target_bpw >= 3.0)
                        ),
                    )
                    recipe_path.parent.mkdir(parents=True, exist_ok=True)
                    recipe_path.write_text(yaml_text, encoding="utf-8")
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir
                    built_recipe = True
                    recipe_source = "shaped_milp"
                except Exception as exc:
                    _warn(f"cached shaped_sens MILP failed: {exc}")

            if (
                not built_recipe
                and (prep_root / "block_kl.json").is_file()
                and (prep_root / "hout_diag").is_dir()
            ):
                try:
                    if _build_two_level_from_cached_prep(
                        prep_root,
                        footprint,
                        cfg.target_bpw,
                        head_bits=int(round(eff_hb)),
                        recipe_path=recipe_path,
                        probe_bpw=cfg.probe_bpw,
                        topo=topo,
                    ):
                        if eff_hessians_dir is None:
                            eff_hessians_dir = prep_root / "hout_diag"
                        built_recipe = True
                        recipe_source = "two_level_milp"
                except Exception as exc:
                    _warn(f"cached two-level MILP failed: {exc}")

            if (
                not built_recipe
                and bool(plan["bf16_fits"])
                and has_base_weights
                and alloc_mode in ("auto", "shaped")
                and (
                    alloc_mode == "shaped"
                    or not (prep_root / f"probe_{cfg.probe_bpw:g}bpw").is_dir()
                )
            ):
                try:
                    from ..allocate import measure_shaped_noise_sensitivities

                    # Disjoint 10-row eval + 48-row full-rank H_in capture eliminates down_proj nullspace bias.
                    _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                    _fn__load_auto_cal_rows = getattr(
                        _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                    )
                    all_s_rows = _fn__load_auto_cal_rows(
                        cfg.in_dir,
                        cfg.cal_data,
                        max_rows=64,
                        max_cols=cal_seqlen_eff,
                        exclude_random_tail=True,
                        shuffle_seed=2026,
                    )
                    if len(all_s_rows) >= 24:
                        cap_l = min(cal_seqlen_eff, 2048)
                        eval_batches_s = [r[:, :min(int(r.shape[-1]), cap_l)].contiguous() for r in all_s_rows[:16]]
                        cal_batches_s = all_s_rows[16:]
                    elif len(all_s_rows) >= 14:
                        eval_batches_s = all_s_rows[:10]
                        cal_batches_s = all_s_rows[10:]
                    else:
                        eval_batches_s = all_s_rows
                        cal_batches_s = None
                    dev_list = parse_device_indices(cfg.devices)
                    need_hout = (
                        allow_auto_hout and eff_hessians_dir is None and not has_valid_cached_hout
                    )

                    def _run_hout_task() -> bool:
                        _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                        _fn__load_auto_cal_rows = getattr(
                            _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                        )
                        h_batches_local = _fn__load_auto_cal_rows(
                            cfg.in_dir, cfg.cal_data, max_rows=12, max_cols=1024
                        )
                        if not _hout_tokens_ok(h_batches_local):
                            return False
                        hout_dev = (
                            torch.device(f"cuda:{dev_list[1]}")
                            if len(dev_list) >= 2 and torch.cuda.is_available()
                            else primary_dev
                        )
                        _measure_hout_diag_with_fallback(
                            cfg.in_dir,
                            h_batches_local,
                            hout_dir=adj_hout_dir,
                            export_full_hout=not cfg.hessians_one_sided,
                            device=hout_dev,
                            use_streamed=use_streamed_hout,
                            hf_device_map={"": str(hout_dev)}
                            if torch.cuda.is_available()
                            else hf_device_map,
                        )
                        _write_hout_meta(adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided)
                        return True

                    def _run_shaped_task() -> None:
                        s_devs = (
                            str(dev_list[0])
                            if (need_hout and len(dev_list) >= 2)
                            else str(cfg.devices)
                        )
                        measure_shaped_noise_sensitivities(
                            cfg.in_dir,
                            eval_batches_s,
                            cal_batches=cal_batches_s,
                            out_path=shaped_json,
                            devices=s_devs,
                            hessians_dir=eff_hessians_dir,
                        )

                    if need_hout and len(dev_list) >= 2:
                        with ThreadPoolExecutor(max_workers=2) as pool:
                            f_h = pool.submit(_run_hout_task)
                            f_s = pool.submit(_run_shaped_task)
                            f_s.result()
                            try:
                                if f_h.result():
                                    has_valid_cached_hout = True
                                    eff_hessians_dir = adj_hout_dir
                            except Exception as h_exc:
                                _warn(
                                    f"parallel hout_diag pass failed (keeping shaped_sens): {h_exc}"
                                )
                    else:
                        if need_hout:
                            try:
                                if _run_hout_task():
                                    has_valid_cached_hout = True
                                    eff_hessians_dir = adj_hout_dir
                            except Exception as h_exc:
                                _warn(
                                    f"hout_diag pass failed (continuing with shaped_sens): {h_exc}"
                                )
                        _run_shaped_task()

                    yaml_text, _ = compile_recipe_from_sc_measure(
                        shaped_json,
                        cfg.target_bpw,
                        topo,
                        default_head_bits=int(round(eff_hb)),
                        mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                        vision_bits=cfg.vision_bits if topo.has_vision else None,
                        optimize_head_bits=(
                            cfg.head_bits is None and not (topo.is_moe and cfg.target_bpw >= 3.0)
                        ),
                    )
                    recipe_path.parent.mkdir(parents=True, exist_ok=True)
                    recipe_path.write_text(yaml_text, encoding="utf-8")
                    built_recipe = True
                    recipe_source = "shaped_milp"
                except Exception as exc:
                    _warn(
                        f"probe-free shaped sensitivity pass failed (falling back to probe/Fisher): {exc}"
                    )

            if not built_recipe and allow_auto_hout and has_base_weights:
                try:
                    from ..allocate import measure_exact_block_kl_recipe

                    # 1. Ensure hout_diag is measured once under prep_root/hout_diag.
                    if eff_hessians_dir is None and not has_valid_cached_hout:
                        _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                        _fn__load_auto_cal_rows = getattr(
                            _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                        )
                        h_batches = _fn__load_auto_cal_rows(
                            cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                        )
                        if _hout_tokens_ok(h_batches):
                            _measure_hout_diag_with_fallback(
                                cfg.in_dir,
                                h_batches,
                                hout_dir=adj_hout_dir,
                                export_full_hout=not cfg.hessians_one_sided,
                                device=primary_dev,
                                use_streamed=use_streamed_hout,
                                hf_device_map=hf_device_map,
                            )
                            _write_hout_meta(
                                adj_hout_dir, cal_key, one_sided=cfg.hessians_one_sided
                            )
                            has_valid_cached_hout = True
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir

                    # 2. Build reusable uniform probe checkpoint once if missing.
                    probe_dir = prep_root / f"probe_{cfg.probe_bpw:g}bpw"
                    if not (probe_dir.is_dir() and any(probe_dir.glob("*.safetensors"))):
                        print(
                            f"[pack-llama] max: building reusable {cfg.probe_bpw:g} bpw probe -> {probe_dir}",
                            file=sys.stderr,
                        )
                        conv_mod_eff = convert_mod
                        if conv_mod_eff is None:
                            from exllamav3.conversion import convert_model as _conv_mod_eff

                            conv_mod_eff = _conv_mod_eff
                        probe_work = prep_root / f"probe_{cfg.probe_bpw:g}bpw_work"
                        probe_dir.mkdir(parents=True, exist_ok=True)
                        probe_work.mkdir(parents=True, exist_ok=True)
                        probe_cfg = QuantJobConfig(
                            in_dir=cfg.in_dir,
                            work_dir=probe_work,
                            out_dir=probe_dir,
                            target_bpw=cfg.probe_bpw,
                            head_bits=6.0,
                            embed_bits=cfg.embed_bits,
                            vision_bits=cfg.vision_bits,
                            mtp_bits=cfg.mtp_bits,
                            cal_rows=min(128, cfg.cal_rows),
                            cal_cols=cfg.cal_cols,
                            cal_data=cfg.cal_data,
                            devices=cfg.devices,
                            shard_size_mb=cfg.shard_size_mb,
                            moe_affinity_eps=cfg.moe_affinity_eps,
                            no_swap=cfg.no_swap,
                            effort="fast",
                            polish_mode="off",
                            enable_adjoint_alloc=False,
                        )
                        probe_argv = build_convert_argv(probe_cfg, topo)
                        probe_parsed = conv_mod_eff.parser.parse_args(probe_argv)
                        p_in, p_state, p_ok, p_err = conv_mod_eff.prepare(probe_parsed)
                        if not p_ok:
                            raise RuntimeError(f"probe prepare failed: {p_err}")
                        conv_mod_eff.main(p_in, p_state)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    # 3. Measure exact per-block E2E KL and cache block_kl.json.
                    _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                    _fn__load_auto_cal_rows = getattr(
                        _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                    )
                    eval_batches = _fn__load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=8, max_cols=1024
                    )
                    _rcp, _sol, bkl = measure_exact_block_kl_recipe(
                        cfg.in_dir,
                        probe_dir,
                        eval_batches,
                        cfg.target_bpw,
                        probe_bpw=cfg.probe_bpw,
                        head_bits=int(round(eff_hb)),
                        out_path=recipe_path,
                        device=primary_dev,
                        streaming=use_streamed_hout,
                        topo=topo,
                    )
                    prep_root.mkdir(parents=True, exist_ok=True)
                    (prep_root / "block_kl.json").write_text(
                        json.dumps({"probe_bpw": cfg.probe_bpw, "block_kl": bkl}, indent=2) + "\n",
                        encoding="utf-8",
                    )

                    # 4. Combine exact block_kl.json + per-tensor hout_diag Fisher sensitivity when available.
                    if (prep_root / "hout_diag").is_dir():
                        _build_two_level_from_cached_prep(
                            prep_root,
                            footprint,
                            cfg.target_bpw,
                            head_bits=int(round(eff_hb)),
                            recipe_path=recipe_path,
                            probe_bpw=cfg.probe_bpw,
                            topo=topo,
                        )
                    built_recipe = True
                    recipe_source = "two_level_milp"
                except Exception as exc:
                    _warn(
                        f"max auto-probe/block-KL pass failed (falling back to 1-pass Fisher MILP): {exc}"
                    )

        if not built_recipe and allow_auto_hout:
            if (
                cfg.resume
                and recipe_path.is_file()
                and (eff_hessians_dir is not None or has_valid_cached_hout)
            ):
                if eff_hessians_dir is None:
                    eff_hessians_dir = adj_hout_dir
                built_recipe = True
                recipe_source = "adjoint_milp"
            elif has_base_weights:
                hf_model = None
                try:
                    _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                    _fn__load_auto_cal_rows = getattr(
                        _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                    )
                    batches = _fn__load_auto_cal_rows(
                        cfg.in_dir, cfg.cal_data, max_rows=4, max_cols=512
                    )
                    if not _hout_tokens_ok(batches):
                        if eff_hessians_dir is None and has_valid_cached_hout:
                            eff_hessians_dir = adj_hout_dir
                    else:
                        target_hout_dir = eff_hessians_dir or adj_hout_dir
                        if use_streamed_hout:
                            from ..allocate import build_adjoint_milp_recipe_streamed

                            build_adjoint_milp_recipe_streamed(
                                cfg.in_dir,
                                batches,
                                cfg.target_bpw,
                                head_bits=int(round(eff_hb)),
                                topo=topo,
                                out_path=recipe_path,
                                hout_dir=target_hout_dir,
                                export_full_hout=not cfg.hessians_one_sided,
                                device=primary_dev,
                            )
                        else:
                            from .. import allocate as _alloc

                            try:
                                hf_model = _alloc._load_hf_model_resident(
                                    cfg.in_dir,
                                    dtype=torch.bfloat16,
                                    device_map=hf_device_map,
                                    trust_remote_code=True,
                                )
                                if hasattr(hf_model, "gradient_checkpointing_enable"):
                                    hf_model.gradient_checkpointing_enable()
                                _alloc.build_adjoint_milp_recipe(
                                    hf_model,
                                    batches,
                                    cfg.target_bpw,
                                    head_bits=int(round(eff_hb)),
                                    topo=topo,
                                    out_path=recipe_path,
                                    hout_dir=target_hout_dir,
                                    export_full_hout=not cfg.hessians_one_sided,
                                )
                            except Exception as hf_exc:
                                if not _alloc._is_hf_arch_unsupported_error(hf_exc):
                                    raise
                                if hf_model is not None:
                                    del hf_model
                                    hf_model = None
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                print(
                                    f"[pack-llama] transformers unsupported ({hf_exc}); "
                                    "falling back to native exllamav3 hout_diag",
                                    file=sys.stderr,
                                )
                                _alloc.build_adjoint_milp_recipe_streamed(
                                    cfg.in_dir,
                                    batches,
                                    cfg.target_bpw,
                                    head_bits=int(round(eff_hb)),
                                    topo=topo,
                                    out_path=recipe_path,
                                    hout_dir=target_hout_dir,
                                    export_full_hout=not cfg.hessians_one_sided,
                                    device=primary_dev,
                                )
                        if eff_hessians_dir is None:
                            _write_hout_meta(
                                target_hout_dir, cal_key, one_sided=cfg.hessians_one_sided
                            )
                            eff_hessians_dir = target_hout_dir
                        built_recipe = True
                        recipe_source = "adjoint_milp"
                except Exception as exc:
                    _warn(f"auto hout_diag skipped: {exc}")
                    if eff_hessians_dir is None and has_valid_cached_hout:
                        eff_hessians_dir = adj_hout_dir
                finally:
                    if hf_model is not None:
                        del hf_model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            elif eff_hessians_dir is None and has_valid_cached_hout:
                eff_hessians_dir = adj_hout_dir

        if not built_recipe:
            if topo.is_moe and footprint.get("tensor_numels"):
                try:
                    from ..allocate import build_moe_hybrid_recipe

                    build_moe_hybrid_recipe(
                        footprint["tensor_numels"],
                        cfg.target_bpw,
                        head_bits=int(round(eff_hb)),
                        out_path=recipe_path,
                    )
                    recipe_source = "moe_hybrid_0vram"
                    built_recipe = True
                except Exception as exc:
                    _warn(f"0-VRAM MoE hybrid recipe failed: {exc}")
            if not built_recipe:
                recipe_text = build_launch_recipe(
                    topo,
                    cfg.target_bpw,
                    head_bits=eff_hb,
                    mtp_bits=cfg.mtp_bits,
                    vision_bits=cfg.vision_bits,
                )
                recipe_path.write_text(recipe_text, encoding="utf-8")

    hout_diag_count = (
        sum(1 for _ in eff_hessians_dir.glob("*.safetensors"))
        if eff_hessians_dir is not None and eff_hessians_dir.is_dir() else 0
    )
    telemetry = JsonlTelemetrySink(cfg.telemetry_jsonl)
    if cfg.stop_after == "allocate":
        return finish_stop_after_stage(
            cfg.out_dir, "allocate", telemetry,
            {"out_dir": str(cfg.out_dir), "topology": topo.arch, "recipe_path": str(recipe_path), "recipe_source": recipe_source, "hout_diag_count": hout_diag_count},
        )

    eff_ngram_file = cfg.ngram_file or _resolve_cached_ngram_file(cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
    if cfg.ngram_file is None and eff_ngram_file is not None:
        print(f"[pack-llama] reusing cached Engram table: {eff_ngram_file}", file=sys.stderr)

    cal_mode = "stock" if cfg.stock_cal else "zero_gen_80_20_cold_supplement"
    encode_hook_status: dict[str, bool] = {}
    encode_calls: dict[str, Any] = {}
    cholesky_cache_stats: dict[str, Any] = {}
    vo_applied, fold_ud, fold_ssm, convert_ok = 0, 0, 0, False
    hook_stats: dict[str, Any] = {}
    argv: list[str] = []

    if cfg.polish_from is not None:
        prepare_polish_from_snapshot(cfg.polish_from, cfg.out_dir)
        convert_ok = True
    else:
        eff_cfg = replace(
            cfg, work_dir=convert_work_dir, ngram_file=eff_ngram_file,
            hessians_dir=eff_hessians_dir, recipe_path=recipe_path, effort=effort, dry_run=False,
        )
        has_existing_ckpt = _detect_existing_convert_ckpt(convert_work_dir)
        auto_resume = has_existing_ckpt and os.environ.get("PACK_LLAMA_NO_AUTO_RESUME") != "1"
        if eff_cfg.resume and has_existing_ckpt:
            argv = _build_resume_convert_argv(eff_cfg)
        elif auto_resume:
            print(f"[pack-llama] resuming convert.py from existing checkpoint in {convert_work_dir}", file=sys.stderr)
            argv = _build_resume_convert_argv(eff_cfg)
        else:
            argv = build_convert_argv(eff_cfg, topo)

        if convert_mod is None:
            from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]
        prev_side_cache_env = os.environ.get("EXL3_SIDE_QTENSORS_CACHE")
        resolved_quant_mod = exl3_quant_mod
        if resolved_quant_mod is None and str(getattr(convert_mod, "__name__", "")).startswith("exllamav3"):
            resolved_quant_mod = resolve_exl3_convert_module(None)

        telemetry.emit("encode_start", target_bpw=cfg.target_bpw, out_dir=str(cfg.out_dir))
        with Exl3HookStack() as hook_stack:
            if prev_side_cache_env is None and cfg.prep_dir is not None:
                os.environ["EXL3_SIDE_QTENSORS_CACHE"] = str(Path(cfg.prep_dir) / "side_qtensors_cache")
                hook_stack.push("side_qtensors_env", lambda: os.environ.pop("EXL3_SIDE_QTENSORS_CACHE", None))
            if resolved_quant_mod is not None:
                lout_cache_env = os.environ.get("PACK_LLAMA_LOUT_CACHE") or (
                    str(Path(prep_root) / "lout_cache") if prep_root is not None else None
                )
                vision_cache_env = os.environ.get("PACK_LLAMA_VISION_CACHE") or (
                    str(Path(prep_root) / "vision_head_cache") if prep_root is not None else None
                )
                cal_ids, cal_tw, cal_lens = _load_cal_tmask_tensors(cfg.cal_data)
                enc_cfg = build_dataclass_with_extra(
                    Exl3HookConfig,
                    {
                        "enable_eh14": cfg.enable_salience_suh, "enable_overflow_guard": True,
                        "enable_kron_refit": cfg.enable_two_sided_refit, "enable_gdn_out": topo.has_gdn_or_mamba,
                        "enable_sinkhorn_fisher": cfg.enable_sinkhorn_fisher, "enforce_gate_up_lockstep": True,
                        "enable_sign_search": cfg.enable_sign_search, "sign_search_trials": cfg.sign_search_trials,
                        "enable_cholesky_cache": cfg.enable_cholesky_cache, "cache_scaled_ldl": False,
                        "refit_rounds": cfg.kron_refit_rounds, "traits": topo.traits,
                        "hout_pr_target": cfg.hout_pr_target, "hout_rho_max": cfg.hout_rho_max,
                        "hout_diag_cap": cfg.hout_diag_cap, "enable_hz_weighted_hin": cfg.hz_weighted_hin,
                        "hz_hin_beta": cfg.hz_hin_beta, "hz_hessians_dir": cfg.hessians_dir or eff_hessians_dir,
                    },
                    {"hz_max_in_dim": cfg.hz_max_in_dim},
                )
                eff_sigma_reg_out_floor = (
                    min(float(cfg.sigma_reg_out_floor), float(cfg.hessians_reg))
                    if cfg.hessians_reg is not None else float(cfg.sigma_reg_out_floor)
                )
                strict_hooks = str(getattr(convert_mod, "__name__", "")).startswith("exllamav3")
                adapter_res = attach_exl3_adapter(
                    hook_stack, exl3_quant_mod=resolved_quant_mod, convert_mod=convert_mod,
                    exl3_linear_mod=exl3_linear_mod, exl3_moe_aff_mod=exl3_moe_aff_mod,
                    encode_config=enc_cfg, traits=topo.traits,
                    ribbon_width=int(os.environ.get("PACK_LLAMA_RIBBON_M", "16")),
                    lout_cache_dir=lout_cache_env, vision_cache_dir=vision_cache_env,
                    hout_pr_target=cfg.hout_pr_target, hout_rho_max=cfg.hout_rho_max,
                    hout_diag_cap=cfg.hout_diag_cap, enable_block_vo=True,
                    enable_up_down_fold=cfg.enable_up_down_fold, enable_ssm_norm_fold=cfg.enable_ssm_norm_fold,
                    enable_rms_norm_fold=cfg.enable_rms_norm_fold, enable_moe_batch=True, enable_ptq_hooks=True,
                    ptq_kwargs={
                        "enable_salience_suh": False, "enable_slab_out_scales": cfg.enable_slab_out_scales,
                        "enable_quadratic_moe_h": cfg.enable_quadratic_moe_h, "enable_hot_first": cfg.enable_hot_first,
                        "enable_two_sided_refit": False, "enable_fp16_gauge_balance": cfg.enable_fp16_gauge_balance,
                        "enable_viterbi_v2": cfg.enable_viterbi_v2, "enable_ungated_moe_affinity": cfg.enable_ungated_moe_affinity,
                        "sigma_reg_out_floor": eff_sigma_reg_out_floor, "cal_input_ids": cal_ids,
                        "cal_token_weights": cal_tw, "cal_lengths": cal_lens, "hout_diag_cap": cfg.hout_diag_cap,
                    },
                    strict=strict_hooks,
                )
                encode_hook_status = dict(adapter_res.get("encode") or {})
            else:
                adapter_res = {}

            assert convert_mod is not None
            parsed = convert_mod.parser.parse_args(argv)
            in_args, job_state, ok, err = convert_mod.prepare(parsed)
            if not ok:
                raise RuntimeError(f"exllamav3 prepare failed: {err}")
            try:
                convert_mod.main(in_args, job_state)
                convert_ok = True
            finally:
                if resolved_quant_mod is not None:
                    entry = _ACTIVE_HOOKS.get(id(resolved_quant_mod))
                    if isinstance(entry, dict):
                        encode_calls = dict(entry.get("calls") or {})
                        ccache = entry.get("cholesky_cache")
                        if ccache is not None and hasattr(ccache, "stats"):
                            cholesky_cache_stats = dict(ccache.stats())
                hook_stats = dict(adapter_res.get("ptq") or {})
                bvo_h = adapter_res.get("block_vo")
                if isinstance(bvo_h, dict):
                    vo_applied = int(bvo_h.get("stats", {}).get("vo_applied", 0))
                fold_h = adapter_res.get("algebraic_fold")
                if isinstance(fold_h, dict):
                    f_st = fold_h.get("stats", {})
                    fold_ud = int(f_st.get("up_down_applied", 0))
                    fold_ssm = int(f_st.get("ssm_norm_applied", 0))

        if convert_ok:
            hz_cfg = build_dataclass_with_extra(
                Exl3HookConfig,
                {
                    "enable_hz_weighted_hin": cfg.hz_weighted_hin, "hz_hin_beta": cfg.hz_hin_beta,
                    "hz_hessians_dir": cfg.hessians_dir or eff_hessians_dir,
                },
                {"hz_max_in_dim": cfg.hz_max_in_dim},
            )
            hz_line = check_hz_blend_used(encode_calls, hz_cfg, resumed="-r" in argv)
            if hz_line is not None:
                print(hz_line, file=sys.stderr)
            _store_cached_ngram_file(cfg.out_dir, cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
            if os.environ.get("PACK_LLAMA_KEEP_WORK") != "1":
                _cleanup_convert_work_scratch(convert_work_dir, cfg.out_dir)
        telemetry.emit("encode_done", ok=convert_ok, out_dir=str(cfg.out_dir), target_bpw=cfg.target_bpw)
        if cfg.stop_after == "encode":
            return finish_stop_after_stage(
                cfg.out_dir, "encode", telemetry,
                {"out_dir": str(cfg.out_dir), "topology": topo.arch, "recipe_path": str(recipe_path), "recipe_source": recipe_source, "hout_diag_count": hout_diag_count, "encode_calls": encode_calls, "argv": argv, "hook_stats": hook_stats},
            )

    def _load_polish_split(
        *, max_rows: int | None = None
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if (
            cfg.polish_val_data is not None
            and Path(cfg.polish_val_data).is_file()
            and cfg.cal_data
            and Path(cfg.cal_data).is_file()
        ):
            tr_rows = _load_cal_rows_only(
                Path(cfg.cal_data), max_len=cal_seqlen_eff, max_rows=max_rows, dedup=True
            )
            va_rows = _load_cal_rows_only(
                Path(cfg.polish_val_data), max_len=cal_seqlen_eff, max_rows=None, dedup=True
            )
            print(
                f"[pack-llama] stage5 split: train={len(tr_rows)} "
                f"disjoint_val={len(va_rows)} ({cfg.polish_val_data})",
                flush=True,
            )
            return tr_rows, va_rows
        if cfg.cal_data and Path(cfg.cal_data).is_file():
            return _load_cal_split_rows(
                Path(cfg.cal_data), max_len=cal_seqlen_eff, max_rows=max_rows
            )
        n_auto = 32 if max_rows is None else min(32, max_rows)
        _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
        _fn__load_auto_cal_rows = getattr(
            _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
        )
        rows = _fn__load_auto_cal_rows(
            cfg.in_dir,
            None,
            max_rows=n_auto,
            max_cols=cal_seqlen_eff,
            exclude_random_tail=True,
            shuffle_seed=2026,
        )
        n_rows = len(rows)
        val_n = min(8, max(1, n_rows // 4))
        train_n = max(1, n_rows - val_n)
        return rows[:train_n], rows[train_n:]

    polish_applied = False
    polish_result: dict[str, Any] = {
        "applied": False,
        "accepted": False,
        "mode": cfg.polish_mode,
        "reason": "disabled",
    }
    stage5_result: dict[str, Any] | None = None
    polish_max_len = min(max(2048, cfg.cal_cols), 8192)
    if cfg.polish_mode != "off":
        from .. import polish as polish_mod
        from ..polish.teacher_cache import find_out_of_memory, oom_failure_receipt

        def _run_ridge(mode_label: str) -> dict[str, Any]:
            if polish_mod is None or not hasattr(polish_mod, "run_exl3_block_ridge_polish"):
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "ridge_unavailable",
                }
            if not has_base_weights:
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "skipped_no_base_weights",
                }
            try:
                tr_b, va_b = _load_polish_split(max_rows=32)
                res = polish_mod.run_exl3_block_ridge_polish(
                    cfg.out_dir,
                    cfg.in_dir,
                    batches=tr_b + va_b,
                    num_train=len(tr_b),
                    align_routers=(topo.is_moe and cfg.target_bpw < 3.25),
                    device=primary_dev,
                )
                res.setdefault("mode", mode_label)
                return res
            except Exception as exc:
                _warn(f"{mode_label} polish skipped: {exc}")
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": f"error: {exc}",
                }

        def _run_stage5(mode_label: str, *, force: bool) -> dict[str, Any]:
            if polish_mod is None or not hasattr(polish_mod, "run_exl3_torch_polish"):
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "stage5_unavailable",
                }
            if not has_base_weights:
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": "skipped_no_base_weights",
                }
            try:
                tr_b, va_b, tr_w, tr_lbl, gva_b = _load_polish_bundle(
                    cfg,
                    max_len=polish_max_len,
                    load_auto_fn=getattr(
                        sys.modules.get("pack_llama.runner"),
                        "_load_auto_cal_rows",
                        _load_auto_cal_rows,
                    ),
                )
                want_stream = not bool(plan["gpu_only_fits"])
                polish_kwargs: dict[str, Any] = {
                    "bits": cfg.target_bpw,
                    "train_batches": tr_b,
                    "val_batches": va_b,
                    "mode": mode_label,
                    "polish_suh": True,
                    "polish_norms": cfg.polish_norms,
                    "polish_bias": True,
                    "grad_accum": 8,
                    "alpha": 0.1,
                    "shuffle_seed": 42,
                    "force": force,
                    "bitrate_lr_scale": True,
                    "huber_delta": cfg.polish_huber_delta,
                    "conf_gamma": cfg.polish_conf_gamma,
                    "ulp_snap": cfg.polish_ulp_snap,
                    "use_compressed_exl3": True,
                    "stream_layers": want_stream,
                    "auto_teacher": "layer_offload" if want_stream else None,
                    "device": primary_dev,
                }
                phase4_kwargs: dict[str, Any] = {
                    "cal_data_path": cfg.polish_train_data or cfg.cal_data,
                    "token_weights": tr_w,
                    "row_pool_labels": tr_lbl,
                    "general_val_batches": gva_b,
                    "max_general_regress": cfg.polish_max_general_regress,
                    "auto_polish_mix": bool(cfg.auto_polish_mix),
                    "polish_onpolicy_frac": cfg.polish_onpolicy_frac,
                    "disable_onq": bool(cfg.disable_onq),
                    "polish_ckpt_path": cfg.work_dir / "polish_ckpt.pt",
                    "polish_resume": bool(cfg.polish_resume),
                    "polish_ckpt_every": int(cfg.polish_ckpt_every),
                    "telemetry_cb": telemetry,
                }
                polish_kwargs.update(
                    filter_callable_kwargs(polish_mod.run_exl3_torch_polish, phase4_kwargs)
                )
                res = polish_mod.run_polish(cfg.out_dir, cfg.in_dir, **polish_kwargs)
                res.setdefault("mode", mode_label)
                telemetry.emit(
                    "polish_done",
                    mode=mode_label,
                    applied=bool(res.get("applied", False)),
                    accepted=bool(res.get("accepted", False)),
                    reason=str(res.get("reason", "")),
                )
                return res
            except Exception as exc:
                oom = find_out_of_memory(exc)
                if oom is not None:
                    failure = oom_failure_receipt(oom, primary_dev)
                    telemetry.emit("polish_oom_step", mode=mode_label, **failure)
                    qcfg_path = cfg.out_dir / "quantization_config.json"
                    qcfg = (
                        json.loads(qcfg_path.read_text(encoding="utf-8"))
                        if qcfg_path.is_file()
                        else {"quant_method": "exl3"}
                    )
                    qcfg["pack_llama_stage5"] = {"requested": True, "status": "failed", **failure}
                    _atomic_write_json(qcfg_path, qcfg)
                    raise RuntimeError(
                        f"stage5 polish ran out of memory in {failure['phase']} "
                        f"(teacher={failure['teacher_mode']}); recorded in {qcfg_path}: "
                        f"{failure['exception_message']}"
                    ) from exc
                _warn(f"stage5 polish skipped: {exc}")
                return {
                    "applied": False,
                    "accepted": False,
                    "mode": mode_label,
                    "reason": f"error: {exc}",
                }

        if cfg.polish_mode == "auto":
            auto_act, auto_rsn = _resolve_polish_auto_action_compat(
                cfg.target_bpw,
                gpu_only_fits=bool(plan["gpu_only_fits"]),
                compressed_exl3_fits=bool(plan.get("compressed_exl3_fits", plan["gpu_only_fits"])),
                stage5_mode=str(preset["polish_stage5_mode"]),
            )
            if auto_act == "off":
                polish_result = {
                    "applied": False,
                    "accepted": False,
                    "mode": "auto",
                    "reason": auto_rsn,
                }
                polish_applied = False
            elif auto_act == "ridge":
                polish_result = _run_ridge("ridge")
                polish_applied = bool(polish_result.get("accepted", False))
            else:
                polish_result = stage5_result = _run_stage5(auto_act, force=False)
                polish_applied = bool(polish_result.get("accepted", False))
                if not polish_applied and has_base_weights:
                    ridge_res = _run_ridge("ridge_fallback")
                    if ridge_res.get("accepted") or not str(
                        polish_result.get("reason", "")
                    ).startswith("error:"):
                        polish_result = {**ridge_res, "stage5": polish_result}
                        polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.polish_mode == "ridge":
            polish_result = _run_ridge("ridge")
            polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.target_bpw < POLISH_HARD_DISABLE_BPW:
            polish_result = stage5_result = _run_stage5(
                cfg.polish_mode,
                force=cfg.target_bpw > POLISH_AUTO_MAX_BPW,
            )
            polish_applied = bool(polish_result.get("accepted", False))
        else:
            polish_result = {
                "applied": False,
                "accepted": False,
                "mode": cfg.polish_mode,
                "reason": f"skipped_ge_{POLISH_HARD_DISABLE_BPW:g}_bpw",
            }
    if cfg.stop_after == "polish":
        write_stage_receipt(
            cfg.out_dir,
            {"stage": "polish", "status": "completed", "stopped_after": "polish", "polish_applied": polish_applied, "polish_result": polish_result},
        )

    # Stage-5.5: Post-polish selective EPTP re-packing (lm_head + top-K sensitivity projections).
    eptp_result: dict[str, Any] = {"applied": False, "accepted_keys": [], "reason": "disabled"}
    if cfg.enable_eptp:
        if cfg.stop_after == "polish":
            eptp_result["reason"] = "stopped_after_polish"
        else:
            from ..allocate import eptp as eptp_mod

            eptp_data: dict[str, Any] = {}
            try:
                train_batches, val_batches, _, _, eptp_gva = _load_polish_bundle(
                    cfg,
                    max_len=polish_max_len,
                    load_auto_fn=getattr(
                        sys.modules.get("pack_llama.runner"), "_load_auto_cal_rows", _load_auto_cal_rows
                    ),
                )
                eptp_data = describe_polish_rows(cfg, train_batches, val_batches, eptp_gva)
                s2_eptp_kw: dict[str, Any] = {
                    "general_val_batches": eptp_gva,
                    "min_kl_share": cfg.eptp_min_kl_share,
                    "zero_step": cfg.eptp_zero_step,
                    "clip_ratio": float(getattr(cfg, "eptp_clip_ratio", 0.75)),
                    "patience": int(getattr(cfg, "eptp_patience", 8)),
                    "use_tile_cd": bool(getattr(cfg, "eptp_use_tile_cd", False)),
                    "general_val_guard": bool(getattr(cfg, "eptp_general_val_guard", True)),
                }
                eptp_extra = filter_callable_kwargs(eptp_mod.run_exl3_eptp_job, s2_eptp_kw)
                eptp_result = eptp_mod.run_exl3_eptp_job(
                    cfg.out_dir, cfg.in_dir, train_batches=train_batches, val_batches=val_batches,
                    hessians_dir=eff_hessians_dir, max_tensors=cfg.eptp_max_tensors, **eptp_extra,
                )
            except Exception as exc:
                _warn(f"eptp skipped: {exc}")
                eptp_result = {"applied": False, "accepted_keys": [], "reason": f"error: {exc}"}
            eptp_result["data"] = eptp_data

    stage5_receipt: dict[str, Any] = {"requested": False}
    if stage5_result is not None and has_base_weights:
        stage5_receipt["requested"] = True
        # applied marks a run that reached its acceptance test, whatever the verdict.
        verdict = "accepted" if stage5_result.get("accepted") else "rejected"
        stage5_receipt["status"] = verdict if stage5_result.get("applied") else "not_completed"
        stage5_receipt["reason"] = str(stage5_result.get("reason", ""))
        stage5_receipt["teacher_mode"] = stage5_result.get("teacher_mode")
        stage5_receipt["teacher_oom_retry"] = bool(stage5_result.get("teacher_oom_retry"))

    eh14_calls = int(encode_calls.get("regularize_eh14", 0))
    kron_single = int(encode_calls.get("kron_refit", encode_calls.get("kron_refit_pos", 0)))
    kron_batch = int(encode_calls.get("kron_refit_batch", 0))
    receipt = (
        f"[pack-llama] receipt: recipe={recipe_source} hout_diag={hout_diag_count} "
        f"eh14={eh14_calls} kron={kron_single}+{kron_batch} vo={vo_applied} fold={fold_ud}+{fold_ssm} "
        f"polish={polish_result.get('mode', cfg.polish_mode)}({polish_result.get('reason', 'none')}) "
        f"warnings={len(warnings_list)}"
    )
    print(receipt, file=sys.stderr)

    run_yaml_path = write_run_config(
        cfg.out_dir,
        resolved_job_config(cfg, effort=effort, hessians_dir=eff_hessians_dir),
        receipt={
            "recipe": recipe_source,
            "hout_diag": hout_diag_count,
            "eh14": eh14_calls,
            "kron": f"{kron_single}+{kron_batch}",
            "vo": vo_applied,
            "fold": f"{fold_ud}+{fold_ssm}",
            "polish": polish_result.get("mode", cfg.polish_mode),
        },
    )

    stamp_provenance(
        cfg.out_dir,
        extra={
            "pack_llama_target_bpw": cfg.target_bpw,
            "pack_llama_calibration": cal_mode,
            "pack_llama_effort": effort,
            "pack_llama_recipe_source": recipe_source,
            "pack_llama_hout_diag_count": hout_diag_count,
            "pack_llama_vo_applied": vo_applied,
            "pack_llama_fold_applied": f"{fold_ud}+{fold_ssm}",
            "pack_llama_encode_calls": encode_calls,
            "pack_llama_cholesky_cache_stats": cholesky_cache_stats,
            "pack_llama_warnings": warnings_list,
            "pack_llama_run_config": str(run_yaml_path),
            "pack_llama_polish_applied": polish_applied,
            "pack_llama_polish_reason": polish_result.get("reason", ""),
            "pack_llama_stage5": stage5_receipt,
            "pack_llama_stage5_oom": {
                k: v for k, v in polish_result.get("stage5", polish_result).items()
                if k.startswith("oom_") or k in ("final_mbs", "final_ckpt_stride", "final_max_row_len", "final_row_len_hist", "lm_head_device")
            },
            "pack_llama_auto_polish_mix": bool(cfg.auto_polish_mix),
            "pack_llama_feed_cold_experts": bool(cfg.feed_cold_experts),
            "pack_llama_polish_onpolicy_frac": cfg.polish_onpolicy_frac,
            "pack_llama_disable_onq": bool(cfg.disable_onq),
            "pack_llama_sinkhorn_fisher": bool(encode_calls.get("sinkhorn_fisher", 0) > 0),
            "pack_llama_eptp_enabled": cfg.enable_eptp,
            "pack_llama_eptp_applied": bool(eptp_result.get("applied", False)),
            "pack_llama_eptp_accepted": len(eptp_result.get("accepted_keys", [])),
            "pack_llama_eptp_reason": eptp_result.get("reason", ""),
            "pack_llama_eptp_max_tensors": cfg.eptp_max_tensors,
            "pack_llama_eptp_min_kl_share": cfg.eptp_min_kl_share,
            "pack_llama_eptp_zero_step": cfg.eptp_zero_step,
            "pack_llama_eptp_data": eptp_result.get("data", {}),
            "pack_llama_hooks": hook_stats,
            "pack_llama_encode_hooks": encode_hook_status,
        },
    )
    base_bias_keys = frozenset(k for k in load_shard_map(cfg.in_dir) if k.endswith(".bias"))
    assert_export_contract(
        cfg.out_dir, topo=topo, base_bias_keys=base_bias_keys, require_provenance=True
    )
    return {
        "out_dir": str(cfg.out_dir),
        "topology": topo.arch,
        "recipe_path": str(recipe_path),
        "recipe_source": recipe_source,
        "run_config_path": str(run_yaml_path),
        "hout_diag_count": hout_diag_count,
        "vo_applied": vo_applied,
        "encode_calls": encode_calls,
        "cholesky_cache_stats": cholesky_cache_stats,
        "warnings": warnings_list,
        "calibration": cal_mode,
        "eptp_result": eptp_result,
        "polish_applied": polish_applied,
        "polish_result": polish_result,
        "argv": argv,
        "hook_stats": hook_stats,
    }
