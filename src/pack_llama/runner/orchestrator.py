"""Quantization/SC job orchestration, batching, and async layer/checkpoint I/O."""

from __future__ import annotations

import inspect
import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..config import EFFORT_PRESETS, normalize_effort, write_run_config
from ..contract import (
    assert_export_contract,
    inspect_model_topology,
    min_cal_seqlen,
)
from ..hooks import Exl3HookStack
from ..pool import probe_host
from ..specs import (
    POLISH_AUTO_MAX_BPW,
)
from .convert_args import (
    _build_mixed_sc_cal_pack,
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
from .hooks import (
    POLISH_MAX_BPW,
    QuantJobConfig,
    _optional_import,
    install_pack_llama_hooks,
    partition_gpu_pairs,
)
from .prep import (
    _build_two_level_from_cached_prep,
    _cal_cache_key,
    _hout_cache_valid,
    _load_cal_rows_only,
    _load_cal_split_rows,
    _measure_hout_diag_with_fallback,
    _resolve_polish_auto_action_compat,
    _select_hf_device_map,
    _write_hout_meta,
    estimate_model_footprint,
    format_preflight_banner,
    parse_device_indices,
    parse_primary_device,
    plan_preflight,
    stamp_provenance,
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

    traits_mod = _optional_import("traits")
    if traits_mod is not None and hasattr(traits_mod, "inspect_topology"):
        try:
            topo = traits_mod.inspect_topology(cfg.in_dir)
        except Exception:
            topo = inspect_model_topology(cfg.in_dir)
    else:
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
                        max_rows=58,
                        max_cols=cal_seqlen_eff,
                        exclude_random_tail=True,
                        shuffle_seed=2026,
                    )
                    if len(all_s_rows) >= 14:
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
        if eff_hessians_dir is not None and eff_hessians_dir.is_dir()
        else 0
    )

    eff_ngram_file = cfg.ngram_file
    if eff_ngram_file is None:
        eff_ngram_file = _resolve_cached_ngram_file(cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
        if eff_ngram_file is not None:
            print(f"[pack-llama] reusing cached Engram table: {eff_ngram_file}", file=sys.stderr)

    cal_mode = "stock" if cfg.stock_cal else "zero_gen_80_20_cold_supplement"
    eff_cfg = replace(
        cfg,
        work_dir=convert_work_dir,
        ngram_file=eff_ngram_file,
        hessians_dir=eff_hessians_dir,
        recipe_path=recipe_path,
        effort=effort,
        dry_run=False,
    )
    has_existing_ckpt = _detect_existing_convert_ckpt(convert_work_dir)
    auto_resume = has_existing_ckpt and os.environ.get("PACK_LLAMA_NO_AUTO_RESUME") != "1"
    if eff_cfg.resume and has_existing_ckpt:
        argv = _build_resume_convert_argv(eff_cfg)
    elif auto_resume:
        print(
            f"[pack-llama] resuming convert.py from existing checkpoint in {convert_work_dir}",
            file=sys.stderr,
        )
        argv = _build_resume_convert_argv(eff_cfg)
    else:
        argv = build_convert_argv(eff_cfg, topo)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    prev_side_cache_env = os.environ.get("EXL3_SIDE_QTENSORS_CACHE")
    encode_mod = _optional_import("encode")
    resolved_quant_mod = exl3_quant_mod
    if resolved_quant_mod is None:
        resolver_fn = getattr(encode_mod, "_resolve_exl3_convert_module", None)
        if resolver_fn is None:
            try:
                from ..encode.hooks import _resolve_exl3_convert_module as _fallback_resolver

                resolver_fn = _fallback_resolver
            except Exception:
                resolver_fn = None
        if callable(resolver_fn):
            try:
                resolved_quant_mod = resolver_fn(None)
            except ModuleNotFoundError:
                resolved_quant_mod = None
    if resolved_quant_mod is None and str(getattr(convert_mod, "__name__", "")).startswith(
        "exllamav3"
    ):
        print(
            "[pack-llama] WARNING: could not resolve exllamav3 quantize module; "
            "fast_2sided, encode, and moe_batch hooks are disabled",
            file=sys.stderr,
        )

    fast_2sided_mod = _optional_import("fast_2sided")
    moe_batch_mod = _optional_import("moe_batch")
    disable_fast_2sided = os.environ.get("PACK_LLAMA_DISABLE_FAST_2SIDED") == "1"
    encode_hook_status: dict[str, bool] = {}
    encode_calls: dict[str, Any] = {}
    cholesky_cache_stats: dict[str, Any] = {}
    vo_applied = 0
    convert_ok = False
    hook_stats: dict[str, Any] = {}

    with Exl3HookStack() as hook_stack:
        if prev_side_cache_env is None and cfg.prep_dir is not None:
            os.environ["EXL3_SIDE_QTENSORS_CACHE"] = str(Path(cfg.prep_dir) / "side_qtensors_cache")
            hook_stack.push(
                "side_qtensors_env", lambda: os.environ.pop("EXL3_SIDE_QTENSORS_CACHE", None)
            )

        if disable_fast_2sided and fast_2sided_mod is not None and resolved_quant_mod is not None:
            print(
                "[pack-llama] fast_2sided disabled via PACK_LLAMA_DISABLE_FAST_2SIDED=1",
                file=sys.stderr,
            )

        if (
            fast_2sided_mod is not None
            and resolved_quant_mod is not None
            and not disable_fast_2sided
        ):
            lout_cache_env = os.environ.get("PACK_LLAMA_LOUT_CACHE") or None
            if lout_cache_env is None and prep_root is not None:
                lout_cache_env = str(Path(prep_root) / "lout_cache")
            vision_cache_env = os.environ.get("PACK_LLAMA_VISION_CACHE") or None
            if vision_cache_env is None and prep_root is not None:
                vision_cache_env = str(Path(prep_root) / "vision_head_cache")
            hook_stack.install(
                "fast_2sided",
                lambda: fast_2sided_mod.install_fast_2sided_hooks(
                    resolved_quant_mod,
                    convert_mod,
                    ribbon_width=int(os.environ.get("PACK_LLAMA_RIBBON_M", "16")),
                    lout_cache_dir=lout_cache_env,
                    vision_cache_dir=vision_cache_env,
                ),
                lambda handle: (
                    fast_2sided_mod.remove_fast_2sided_hooks(handle) if handle is not None else None
                ),
            )

        if (
            encode_mod is not None
            and hasattr(encode_mod, "install_exl3_hooks")
            and resolved_quant_mod is not None
        ):
            try:
                enc_cfg = encode_mod.Exl3HookConfig(
                    enable_eh14=cfg.enable_salience_suh,
                    enable_overflow_guard=True,
                    enable_kron_refit=cfg.enable_two_sided_refit,
                    enable_gdn_out=topo.has_gdn_or_mamba,
                    enable_sinkhorn_fisher=cfg.enable_sinkhorn_fisher,
                    enforce_gate_up_lockstep=True,
                    enable_sign_search=cfg.enable_sign_search,
                    sign_search_trials=cfg.sign_search_trials,
                    enable_cholesky_cache=cfg.enable_cholesky_cache,
                    cache_scaled_ldl=False,
                    refit_rounds=cfg.kron_refit_rounds,
                    traits=topo.traits,
                )
                from ..geometry import classify_tensor_role as _classify_role

                encode_hook_status = encode_mod.install_exl3_hooks(
                    enc_cfg,
                    target_module=resolved_quant_mod,
                    role_resolver=lambda k: _classify_role(k)[0],
                )
            except ModuleNotFoundError:
                encode_hook_status = {}
            if encode_hook_status and hasattr(encode_mod, "remove_exl3_hooks"):

                def _teardown_encode() -> None:
                    nonlocal encode_calls, cholesky_cache_stats
                    active_hooks = getattr(encode_mod, "_ACTIVE_HOOKS", None)
                    if isinstance(active_hooks, dict):
                        entry = active_hooks.get(id(resolved_quant_mod))
                        if entry is not None:
                            encode_calls = dict(entry.get("calls", {}))
                            cache = entry.get("cholesky_cache")
                            if cache is not None and hasattr(cache, "stats"):
                                cholesky_cache_stats = dict(cache.stats())
                    encode_mod.remove_exl3_hooks(target_module=resolved_quant_mod)

                hook_stack.push("encode_exl3", _teardown_encode)

        if encode_mod is not None and hasattr(encode_mod, "install_block_vo_hooks"):
            vo_handle = encode_mod.install_block_vo_hooks(convert_mod, traits=topo.traits)
            if vo_handle is not None:

                def _teardown_vo(handle: dict[str, Any] = vo_handle) -> None:
                    nonlocal vo_applied
                    vo_applied = int(handle.get("stats", {}).get("vo_applied", 0))
                    if hasattr(encode_mod, "remove_block_vo_hooks"):
                        encode_mod.remove_block_vo_hooks(convert_mod, handle)

                hook_stack.push("encode_block_vo", _teardown_vo)

        # Avoid double-wrapping regularize or refit_scales when encode hooks already handle them.
        runner_enable_salience = cfg.enable_salience_suh and not bool(
            encode_hook_status.get("regularize")
        )
        runner_enable_two_sided = cfg.enable_two_sided_refit and not bool(
            encode_hook_status.get("refit_scales")
        )
        moe_batch_ctx = (
            moe_batch_mod.install_moe_batch_hooks(
                exl3_quant_mod=resolved_quant_mod,
                convert_mod=convert_mod,
            )
            if moe_batch_mod is not None and hasattr(moe_batch_mod, "install_moe_batch_hooks")
            else nullcontext()
        )
        hook_stack.enter_context("moe_batch", moe_batch_ctx)
        eff_sigma_reg_out_floor = (
            min(float(cfg.sigma_reg_out_floor), float(cfg.hessians_reg))
            if cfg.hessians_reg is not None
            else float(cfg.sigma_reg_out_floor)
        )
        hook_stats = hook_stack.enter_context(
            "pack_llama_runner",
            install_pack_llama_hooks(
                exl3_quant_mod=resolved_quant_mod,
                exl3_linear_mod=exl3_linear_mod,
                exl3_moe_aff_mod=exl3_moe_aff_mod,
                enable_salience_suh=runner_enable_salience,
                enable_slab_out_scales=cfg.enable_slab_out_scales,
                enable_quadratic_moe_h=cfg.enable_quadratic_moe_h,
                enable_hot_first=cfg.enable_hot_first,
                enable_two_sided_refit=runner_enable_two_sided,
                enable_fp16_gauge_balance=cfg.enable_fp16_gauge_balance,
                enable_viterbi_v2=cfg.enable_viterbi_v2,
                enable_ungated_moe_affinity=cfg.enable_ungated_moe_affinity,
                sigma_reg_out_floor=eff_sigma_reg_out_floor,
            ),
        )

        assert convert_mod is not None
        parsed = convert_mod.parser.parse_args(argv)
        in_args, job_state, ok, err = convert_mod.prepare(parsed)
        if not ok:
            raise RuntimeError(f"exllamav3 prepare failed: {err}")
        convert_mod.main(in_args, job_state)
        convert_ok = True

    if convert_ok:
        _store_cached_ngram_file(cfg.out_dir, cfg.prep_dir, cfg.target_bpw, cfg.ngram_bits)
        if os.environ.get("PACK_LLAMA_KEEP_WORK") != "1":
            _cleanup_convert_work_scratch(convert_work_dir, cfg.out_dir)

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

    eptp_result: dict[str, Any] = {"applied": False, "accepted_keys": [], "reason": "disabled"}
    if cfg.enable_eptp:
        eptp_mod = _optional_import("eptp")
        if eptp_mod is not None and hasattr(eptp_mod, "run_exl3_eptp_job"):
            try:
                train_batches, val_batches = _load_polish_split()
                eptp_result = eptp_mod.run_exl3_eptp_job(
                    cfg.out_dir,
                    cfg.in_dir,
                    train_batches=train_batches,
                    val_batches=val_batches,
                    hessians_dir=eff_hessians_dir,
                    max_tensors=cfg.eptp_max_tensors,
                )
            except Exception as exc:
                _warn(f"eptp skipped: {exc}")
                eptp_result = {"applied": False, "accepted_keys": [], "reason": f"error: {exc}"}

    polish_applied = False
    polish_result: dict[str, Any] = {
        "applied": False,
        "accepted": False,
        "mode": cfg.polish_mode,
        "reason": "disabled",
    }
    if cfg.polish_mode != "off":
        polish_mod = _optional_import("polish")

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
                tr_b, va_b = _load_polish_split()
                steps = 64 if mode_label == "fast" else (256 if mode_label == "deep" else 128)
                want_stream = not bool(plan["gpu_only_fits"])
                polish_kwargs: dict[str, Any] = {
                    "bits": cfg.target_bpw,
                    "train_batches": tr_b,
                    "val_batches": va_b,
                    "mode": mode_label,
                    "polish_suh": True,
                    "polish_norms": cfg.polish_norms,
                    "polish_bias": True,
                    "steps": steps,
                    "warmup_steps": 8,
                    "grad_accum": 8,
                    "lr": 1.0e-3,
                    "anchor_wd": 1.0e-3,
                    "eval_every": max(8, steps // 8),
                    "alpha": 0.1,
                    "shuffle_seed": 42,
                    "force": force,
                    "bitrate_lr_scale": True,
                    "huber_delta": cfg.polish_huber_delta,
                    "conf_gamma": cfg.polish_conf_gamma,
                    "ulp_snap": cfg.polish_ulp_snap,
                    "use_compressed_exl3": True,
                    "stream_layers": want_stream,
                    "device": primary_dev,
                }
                phase4_kwargs: dict[str, Any] = {
                    "cal_data_path": cfg.cal_data,
                    "auto_polish_mix": bool(cfg.auto_polish_mix),
                    "polish_onpolicy_frac": cfg.polish_onpolicy_frac,
                    "disable_onq": bool(cfg.disable_onq),
                }
                try:
                    sig = inspect.signature(polish_mod.run_exl3_torch_polish)
                    has_var_kw = any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    for k, v in phase4_kwargs.items():
                        if has_var_kw or k in sig.parameters:
                            polish_kwargs[k] = v
                except (TypeError, ValueError):
                    polish_kwargs.update(phase4_kwargs)
                res = polish_mod.run_exl3_torch_polish(
                    cfg.out_dir,
                    cfg.in_dir,
                    **polish_kwargs,
                )
                res.setdefault("mode", mode_label)
                return res
            except Exception as exc:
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
                polish_result = _run_stage5(auto_act, force=False)
                polish_applied = bool(polish_result.get("accepted", False))
                if not polish_applied and has_base_weights:
                    ridge_res = _run_ridge("ridge_fallback")
                    if ridge_res.get("accepted") or not str(
                        polish_result.get("reason", "")
                    ).startswith("error:"):
                        polish_result = ridge_res
                        polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.polish_mode == "ridge":
            polish_result = _run_ridge("ridge")
            polish_applied = bool(polish_result.get("accepted", False))
        elif cfg.target_bpw <= POLISH_MAX_BPW:
            polish_result = _run_stage5(
                cfg.polish_mode,
                force=cfg.target_bpw > POLISH_AUTO_MAX_BPW,
            )
            polish_applied = bool(polish_result.get("accepted", False))
        else:
            polish_result = {
                "applied": False,
                "accepted": False,
                "mode": cfg.polish_mode,
                "reason": f"skipped_above_{POLISH_MAX_BPW:g}_bpw",
            }

    eh14_calls = int(encode_calls.get("regularize_eh14", 0))
    kron_single = int(encode_calls.get("kron_refit", encode_calls.get("kron_refit_pos", 0)))
    kron_batch = int(encode_calls.get("kron_refit_batch", 0))
    receipt = (
        f"[pack-llama] receipt: recipe={recipe_source} hout_diag={hout_diag_count} "
        f"eh14={eh14_calls} kron={kron_single}+{kron_batch} vo={vo_applied} "
        f"polish={polish_result.get('mode', cfg.polish_mode)}({polish_result.get('reason', 'none')}) "
        f"warnings={len(warnings_list)}"
    )
    print(receipt, file=sys.stderr)

    run_yaml_path = write_run_config(
        cfg.out_dir,
        {
            "effort": effort,
            "model": cfg.in_dir,
            "work_dir": cfg.work_dir,
            "out_dir": cfg.out_dir,
            "devices": cfg.devices,
            "bits": cfg.target_bpw,
            "head_bits": cfg.head_bits,
            "embed_bits": cfg.embed_bits,
            "vision_bits": cfg.vision_bits,
            "mtp_bits": cfg.mtp_bits,
            "ngram_bits": cfg.ngram_bits,
            "ngram_file": cfg.ngram_file,
            "shard_size_mb": cfg.shard_size_mb,
            "prep_dir": cfg.prep_dir,
            "cal_rows": cfg.cal_rows,
            "cal_cols": cfg.cal_cols,
            "cal_data": cfg.cal_data,
            "stock_cal": cfg.stock_cal,
            "feed_cold_experts": cfg.feed_cold_experts,
            "recipe": cfg.recipe_path,
            "hessians_dir": eff_hessians_dir or cfg.hessians_dir,
            "one_sided_hout": cfg.hessians_one_sided,
            "out_scales": cfg.out_scales,
            "hessians_reg": cfg.hessians_reg,
            "auto_hout": cfg.enable_adjoint_alloc,
            "probe_bpw": cfg.probe_bpw,
            "alloc_mode": cfg.alloc_mode,
            "salience_suh": cfg.enable_salience_suh,
            "sinkhorn_fisher": cfg.enable_sinkhorn_fisher,
            "slab_out_scales": cfg.enable_slab_out_scales,
            "kron_refit": cfg.enable_two_sided_refit,
            "kron_refit_rounds": cfg.kron_refit_rounds,
            "sign_search": cfg.enable_sign_search,
            "sign_search_trials": cfg.sign_search_trials,
            "cholesky_cache": cfg.enable_cholesky_cache,
            "hot_first": cfg.enable_hot_first,
            "fp16_gauge_balance": cfg.enable_fp16_gauge_balance,
            "moe_affinity_eps": cfg.moe_affinity_eps,
            "sigma_reg_out_floor": cfg.sigma_reg_out_floor,
            "polish_mode": cfg.polish_mode,
            "polish_norms": cfg.polish_norms,
            "polish_ulp_snap": cfg.polish_ulp_snap,
            "polish_huber_delta": cfg.polish_huber_delta,
            "polish_conf_gamma": cfg.polish_conf_gamma,
            "auto_polish_mix": cfg.auto_polish_mix,
            "polish_onpolicy_frac": cfg.polish_onpolicy_frac,
            "disable_onq": cfg.disable_onq,
            "eptp_enabled": cfg.enable_eptp,
            "eptp_max_tensors": cfg.eptp_max_tensors,
            "no_swap": cfg.no_swap,
            "checkpoint_interval": cfg.checkpoint_interval,
            "resume": cfg.resume,
        },
        receipt={
            "recipe": recipe_source,
            "hout_diag": hout_diag_count,
            "eh14": eh14_calls,
            "kron": f"{kron_single}+{kron_batch}",
            "vo": vo_applied,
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
            "pack_llama_encode_calls": encode_calls,
            "pack_llama_cholesky_cache_stats": cholesky_cache_stats,
            "pack_llama_warnings": warnings_list,
            "pack_llama_run_config": str(run_yaml_path),
            "pack_llama_polish_applied": polish_applied,
            "pack_llama_polish_reason": polish_result.get("reason", ""),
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
            "pack_llama_hooks": hook_stats,
            "pack_llama_encode_hooks": encode_hook_status,
        },
    )
    assert_export_contract(cfg.out_dir, topo=topo, require_provenance=True)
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


def _discover_exllamav3_root(explicit_dir: Path | str | None = None) -> Path | None:
    """Locate an exllamav3 checkout containing sc_trace.py, sc_measure.py, and sc_optimize.py."""
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    try:
        import exllamav3

        pkg_root = Path(exllamav3.__file__).resolve().parents[1]
        candidates.append(pkg_root)
    except (OSError, ValueError, ImportError) as exc:
        print(f"[pack-llama] warn: exllamav3 root lookup failed: {exc}", file=sys.stderr)
    for cand in candidates:
        if all(
            (cand / name).is_file() for name in ("sc_trace.py", "sc_measure.py", "sc_optimize.py")
        ):
            return cand
    return None


def _build_sc_measure_cmd(
    exl3_root: Path,
    in_dir: Path,
    trace_st: Path,
    meas_json: Path,
    devices: str,
    *,
    streaming: bool,
    max_sys_gb: int | None = None,
    rfn_probe: Path | None = None,
) -> list[str]:
    """Build sc_measure.py argv using comma-separated GPU indices and optional streaming mode."""
    dev_str = ",".join(str(i) for i in parse_device_indices(devices))
    cmd = [
        sys.executable,
        str(exl3_root / "sc_measure.py"),
        "-m",
        str(in_dir),
        "-d",
        dev_str,
        "--shaped",
        "-tr",
        str(trace_st),
        "-o",
        str(meas_json),
    ]
    if streaming:
        cmd.extend(["--load-mode", "streaming"])
        if max_sys_gb is not None:
            cmd.extend(["-ms", str(int(max_sys_gb))])
    if rfn_probe is not None:
        cmd.extend(["-rr", str(rfn_probe), "-rs", "1.0,0.5"])
    return cmd


def run_sc_job(
    cfg: QuantJobConfig,
    *,
    sc_dir: Path | None = None,
    trace_model: Path | None = None,
    rfn_probe: Path | None = None,
    exllamav3_dir: Path | None = None,
    remeasure: bool = False,
) -> dict[str, Any]:
    """Orchestrate exllamav3 SC (trace -> measure -> optimize) with caching, then run pack-llama quant."""
    topo = inspect_model_topology(cfg.in_dir)
    effort = normalize_effort(cfg.effort)
    _pkg_probe_host = sys.modules.get("pack_llama.runner")
    _fn_probe_host = getattr(_pkg_probe_host, "probe_host", probe_host)
    host = _fn_probe_host(cfg.work_dir)
    _pkg_estimate_model_footprint = sys.modules.get("pack_llama.runner")
    _fn_estimate_model_footprint = getattr(
        _pkg_estimate_model_footprint, "estimate_model_footprint", estimate_model_footprint
    )
    footprint = _fn_estimate_model_footprint(cfg.in_dir, target_bpw=cfg.target_bpw, topo=topo)
    cache_dir = (sc_dir or (cfg.work_dir / "sc")).resolve()
    trace_json = cache_dir / "cal_trace.json"
    trace_st = (
        Path(cfg.cal_data).resolve() if cfg.cal_data else (cache_dir / "cal_trace.safetensors")
    )
    meas_json = cache_dir / "noise_attrib.json"
    recipe_yaml = cache_dir / f"recipe_{cfg.target_bpw:g}bpw.yaml"
    exl3_root = _discover_exllamav3_root(exllamav3_dir)
    hb_opt = (
        int(round(cfg.head_bits))
        if cfg.head_bits is not None
        else (8 if (topo.is_moe and cfg.target_bpw >= 3.0) else 6)
    )
    trace_cc = max(int(cfg.cal_cols), min_cal_seqlen(topo))

    dev_idxs = parse_device_indices(cfg.devices)
    primary_idx = dev_idxs[0]
    gpu_by_idx = {g.index: g for g in host.gpus}
    primary_gpu = gpu_by_idx.get(primary_idx)
    primary_vram_gb = (
        (primary_gpu.vram_free_gb if primary_gpu.vram_free_gb > 0.0 else primary_gpu.vram_gb)
        if primary_gpu is not None
        else 0.0
    )
    bf16_gb = float(footprint.get("bf16_gb", 0.0))
    use_streaming = (
        bf16_gb > 0.0 and primary_vram_gb > 0.0 and primary_vram_gb < (1.15 * bf16_gb + 4.0)
    )

    trace_cached = bool(cfg.cal_data and Path(cfg.cal_data).is_file()) or trace_st.is_file()
    meas_cached = meas_json.is_file() and not remeasure
    stream_lbl = " --load-mode streaming" if use_streaming else ""
    opt_lbl = (
        f"pack-llama HiGHS MILP (EB alpha_t, NoPE floors) -> {recipe_yaml}"
        if (effort == "max" and rfn_probe is None)
        else f"sc_optimize.py -b {cfg.target_bpw:g} -hb {hb_opt} -al 2.0 -ks 0.5 -> {recipe_yaml}"
    )

    steps = [
        f"[1/4] trace    : {'[cached] ' + str(trace_st) if trace_cached else f'sc_trace.py -cc {trace_cc} -> {trace_st}'}",
        f"[2/4] measure  : {'[cached] ' + str(meas_json) if meas_cached else f'sc_measure.py -d {cfg.devices} --shaped{stream_lbl} -> {meas_json}'}",
        f"[3/4] optimize : {opt_lbl}",
        f"[4/4] quant    : pack-llama quant -rcp {recipe_yaml} -cd {trace_st} -> {cfg.out_dir}",
    ]
    print(f"[pack-llama] SC pipeline ({topo.arch}, cache={cache_dir}):", file=sys.stderr)
    for line in steps:
        print(f"  {line}", file=sys.stderr)

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "sc",
            "topology": topo.arch,
            "sc_dir": str(cache_dir),
            "trace_path": str(trace_st),
            "measurement_path": str(meas_json),
            "recipe_path": str(recipe_yaml),
            "exllamav3_root": str(exl3_root) if exl3_root else None,
            "sc_measure_device": primary_idx,
            "sc_measure_streaming": use_streaming,
            "steps": steps,
        }

    if exl3_root is None and (not trace_cached or not meas_cached or not recipe_yaml.is_file()):
        raise FileNotFoundError(
            "Could not locate exllamav3 SC scripts (sc_trace.py, sc_measure.py, sc_optimize.py); "
            "pass --exllamav3-dir /path/to/exllamav3."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if exl3_root is not None:
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{exl3_root}:{prev_pp}" if prev_pp else str(exl3_root)

    # Overlap independent hout_diag on GPU 1 while GPU 0 runs sc_trace + sc_measure.
    prep_root_sc = cfg.prep_dir or (cfg.work_dir / "prep" if effort == "max" else cfg.work_dir)
    adj_hout_sc = prep_root_sc / "hout_diag"
    need_overlap_hout = (
        len(dev_idxs) >= 2
        and cfg.hessians_dir is None
        and cfg.enable_adjoint_alloc
        and effort != "fast"
        and (not trace_cached or not meas_cached)
        and not (adj_hout_sc.is_dir() and any(adj_hout_sc.glob("*.safetensors")))
        and bool(footprint.get("has_weights"))
    )

    def _run_trace_and_measure() -> None:
        env_m = dict(env)
        if use_streaming:
            env_m.setdefault("EXL3_CAL_BATCH", "16")
        if need_overlap_hout:
            env_m["CUDA_VISIBLE_DEVICES"] = str(primary_idx)
        meas_dev_arg = "0" if need_overlap_hout else cfg.devices
        if not trace_cached:
            assert exl3_root is not None
            cmd_trace = [
                sys.executable,
                str(exl3_root / "sc_trace.py"),
                "-m",
                str(trace_model or cfg.in_dir),
                "-o",
                str(trace_json),
                "-co",
                str(trace_st),
                "-cr",
                str(cfg.cal_rows),
                "-cc",
                str(trace_cc),
            ]
            subprocess.run(cmd_trace, check=True, env=env_m, cwd=str(exl3_root))

        meas_cal_st = trace_st
        if cfg.sc_general_mix > 0.0 and trace_st.is_file():
            mix_tag = int(round(cfg.sc_general_mix * 100))
            mix_path = cache_dir / f"cal_trace_mix{mix_tag}.safetensors"
            try:
                meas_cal_st = _build_mixed_sc_cal_pack(
                    cfg.in_dir, trace_st, mix_path, general_fraction=cfg.sc_general_mix
                )
            except Exception:
                meas_cal_st = trace_st

        if not meas_cached:
            assert exl3_root is not None
            cmd_meas = _build_sc_measure_cmd(
                exl3_root,
                cfg.in_dir,
                meas_cal_st,
                meas_json,
                meas_dev_arg,
                streaming=use_streaming,
                max_sys_gb=24 if need_overlap_hout else None,
                rfn_probe=rfn_probe,
            )
            subprocess.run(cmd_meas, check=True, env=env_m, cwd=str(exl3_root))

    sc_warnings: list[str] = []

    def _warn(msg: str) -> None:
        sc_warnings.append(msg)
        print(f"[pack-llama] warn: {msg}", file=sys.stderr)

    def _run_sc_hout_bg() -> None:
        try:
            sc_src = trace_st if trace_st.is_file() else cfg.cal_data
            if cfg.sc_general_mix > 0.0 and sc_src is not None:
                _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                _fn__load_auto_cal_rows = getattr(
                    _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                )
                sc_rows = _fn__load_auto_cal_rows(cfg.in_dir, sc_src, max_rows=6, max_cols=1024)
                _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                _fn__load_auto_cal_rows = getattr(
                    _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                )
                gen_rows = _fn__load_auto_cal_rows(cfg.in_dir, None, max_rows=6, max_cols=1024)
                h_batches = sc_rows + gen_rows
            else:
                _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
                _fn__load_auto_cal_rows = getattr(
                    _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
                )
                h_batches = _fn__load_auto_cal_rows(
                    cfg.in_dir,
                    sc_src,
                    max_rows=12,
                    max_cols=1024,
                )
            _measure_hout_diag_with_fallback(
                cfg.in_dir,
                h_batches,
                hout_dir=adj_hout_sc,
                export_full_hout=not cfg.hessians_one_sided,
                device=torch.device(f"cuda:{dev_idxs[1]}"),
                use_streamed=True,
            )
            cal_k = _cal_cache_key(sc_src)
            _write_hout_meta(adj_hout_sc, cal_k, one_sided=cfg.hessians_one_sided)
        except Exception as exc:
            _warn(f"overlapped SC hout_diag skipped: {exc}")

    if need_overlap_hout:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tm = pool.submit(_run_trace_and_measure)
            f_h = pool.submit(_run_sc_hout_bg)
            f_tm.result()
            f_h.result()
    else:
        _run_trace_and_measure()

    compiled_with_pl = False
    if effort == "max":
        try:
            yaml_text, _ = compile_recipe_from_sc_measure(
                meas_json,
                cfg.target_bpw,
                topo,
                default_head_bits=hb_opt,
                mtp_bits=cfg.mtp_bits if topo.has_mtp else None,
                vision_bits=cfg.vision_bits if topo.has_vision else None,
                rfn_probe=rfn_probe,
                optimize_head_bits=(
                    cfg.head_bits is None and not (topo.is_moe and cfg.target_bpw >= 3.0)
                ),
            )
            recipe_yaml.write_text(yaml_text, encoding="utf-8")
            compiled_with_pl = True
        except Exception as exc:
            _warn(f"pack-llama SC MILP compile failed (falling back to sc_optimize.py): {exc}")

    if not compiled_with_pl:
        assert exl3_root is not None
        cmd_opt = [
            sys.executable,
            str(exl3_root / "sc_optimize.py"),
            "-m",
            str(meas_json),
            "-b",
            f"{cfg.target_bpw:g}",
            "-hb",
            str(hb_opt),
            "-al",
            "2.0",
            "-ks",
            "0.5",
            "-o",
            str(recipe_yaml),
        ]
        if rfn_probe is not None:
            cmd_opt.extend(["-rr", str(rfn_probe)])
        subprocess.run(cmd_opt, check=True, env=env, cwd=str(exl3_root))

    eff_cal_st = trace_st
    if cfg.sc_general_mix > 0.0 and trace_st.is_file():
        mix_tag = int(round(cfg.sc_general_mix * 100))
        mix_path = cache_dir / f"cal_trace_mix{mix_tag}.safetensors"
        try:
            eff_cal_st = _build_mixed_sc_cal_pack(
                cfg.in_dir, trace_st, mix_path, general_fraction=cfg.sc_general_mix
            )
        except Exception as exc:
            _warn(f"mixed SC/general cal pack skipped (using pure SC trace): {exc}")
            eff_cal_st = trace_st

    quant_cfg = replace(
        cfg,
        cal_cols=trace_cc,
        cal_data=eff_cal_st,
        recipe_path=recipe_yaml,
        dry_run=False,
        explicit_bits=False,
    )
    res = run_quant_job(quant_cfg)
    res["sc_dir"] = str(cache_dir)
    res["trace_path"] = str(trace_st)
    res["measurement_path"] = str(meas_json)
    res["recipe_optimizer"] = "pack_llama_milp" if compiled_with_pl else "sc_optimize"
    return res


def run_quant_batch(
    cfg: QuantJobConfig,
    bitrates: Sequence[float],
    *,
    job_fn: Callable[[QuantJobConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run multiple target bitrates sharing one cached prep directory.

    When >= 4 GPUs are passed, splits them into non-overlapping pairs and executes bitrates
    in parallel across GPU pairs; otherwise runs sequentially reusing cached prep.
    """
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    run_one = job_fn or run_quant_job
    prep_root = cfg.prep_dir or (
        cfg.work_dir / "prep" if normalize_effort(cfg.effort) == "max" else cfg.work_dir
    )
    gpu_groups = partition_gpu_pairs(cfg.devices, pair_size=2)
    jobs: list[QuantJobConfig] = [
        replace(
            cfg,
            target_bpw=b,
            out_dir=cfg.out_dir / f"{b:g}bpw",
            prep_dir=prep_root,
            devices=gpu_groups[idx % len(gpu_groups)] if len(gpu_groups) > 1 else cfg.devices,
        )
        for idx, b in enumerate(rates)
    ]

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_quant",
            "bitrates": rates,
            "prep_dir": str(prep_root),
            "gpu_groups": gpu_groups,
            "jobs": [run_one(j) for j in jobs],
        }

    # Prime shared prep on the first bitrate so subsequent parallel workers hit cache cleanly.
    results: list[dict[str, Any]] = [run_one(replace(jobs[0], devices=cfg.devices))]
    rest = jobs[1:]
    if not rest:
        return {
            "mode": "batch_quant",
            "bitrates": rates,
            "gpu_groups": gpu_groups,
            "results": results,
        }

    if len(gpu_groups) > 1:
        with ThreadPoolExecutor(max_workers=min(len(gpu_groups), len(rest))) as pool:
            futs = [pool.submit(run_one, j) for j in rest]
            results.extend(f.result() for f in futs)
    else:
        for j in rest:
            results.append(run_one(j))
    return {"mode": "batch_quant", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}


def run_sc_batch(
    cfg: QuantJobConfig,
    bitrates: Sequence[float],
    *,
    sc_dir: Path | None = None,
    trace_model: Path | None = None,
    rfn_probe: Path | None = None,
    exllamav3_dir: Path | None = None,
    remeasure: bool = False,
    sc_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run multiple SC target bitrates sharing one cached trace + measurement directory."""
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    cache_dir = (sc_dir or (cfg.work_dir / "sc")).resolve()
    prep_root = cfg.prep_dir or (
        cfg.work_dir / "prep" if normalize_effort(cfg.effort) == "max" else cfg.work_dir
    )
    gpu_groups = partition_gpu_pairs(cfg.devices, pair_size=2)
    run_one = sc_fn or run_sc_job
    jobs: list[QuantJobConfig] = [
        replace(
            cfg,
            target_bpw=b,
            out_dir=cfg.out_dir / f"sc-{b:g}bpw",
            prep_dir=prep_root,
            devices=gpu_groups[idx % len(gpu_groups)] if len(gpu_groups) > 1 else cfg.devices,
        )
        for idx, b in enumerate(rates)
    ]

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_sc",
            "bitrates": rates,
            "sc_dir": str(cache_dir),
            "gpu_groups": gpu_groups,
            "jobs": [
                run_one(
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=remeasure,
                )
                for j in jobs
            ],
        }

    first = run_one(
        replace(jobs[0], devices=cfg.devices),
        sc_dir=cache_dir,
        trace_model=trace_model,
        rfn_probe=rfn_probe,
        exllamav3_dir=exllamav3_dir,
        remeasure=remeasure,
    )
    results: list[dict[str, Any]] = [first]
    rest = jobs[1:]
    if not rest:
        return {"mode": "batch_sc", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}

    if len(gpu_groups) > 1:
        with ThreadPoolExecutor(max_workers=min(len(gpu_groups), len(rest))) as pool:
            futs = [
                pool.submit(
                    run_one,
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=False,
                )
                for j in rest
            ]
            results.extend(f.result() for f in futs)
    else:
        for j in rest:
            results.append(
                run_one(
                    j,
                    sc_dir=cache_dir,
                    trace_model=trace_model,
                    rfn_probe=rfn_probe,
                    exllamav3_dir=exllamav3_dir,
                    remeasure=False,
                )
            )
    return {"mode": "batch_sc", "bitrates": rates, "gpu_groups": gpu_groups, "results": results}


def pack_upper_triangle(mat: torch.Tensor) -> torch.Tensor:
    """Pack symmetric [N, N] matrix into row-major 1D upper triangle [N*(N+1)//2] for exllamav3 --hessians."""
    from ..sym_ops import pack_upper_tri

    return pack_upper_tri(mat)


def export_shared_moe_yaqa_hessians(
    hess_dir: Path | str,
    layer_hout_by_name: dict[str, torch.Tensor],
    expert_keys_by_layer: dict[str, list[str]],
) -> dict[str, int]:
    """Export Shared-Output YAQA H_out for MoE experts in stock exllamav3 --hessians format."""
    from safetensors.torch import save_file

    root = Path(hess_dir)
    root.mkdir(parents=True, exist_ok=True)
    shared_dir = root / "_shared_moe_hout"
    shared_dir.mkdir(parents=True, exist_ok=True)

    layers_written = 0
    expert_links = 0
    for layer_name, hout in layer_hout_by_name.items():
        packed = pack_upper_triangle(hout).cpu()
        diag = torch.diagonal(hout.detach().to(torch.float32)).clamp(min=1e-12).contiguous().cpu()
        master_path = shared_dir / f"{layer_name}.safetensors"
        save_file({"hout": packed, "hout_diag": diag}, str(master_path))
        layers_written += 1

        for exp_key in expert_keys_by_layer.get(layer_name, ()):
            dst = root / f"{exp_key}.safetensors"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(master_path, dst)
            except OSError:
                os.symlink(master_path, dst)
            expert_links += 1

    return {"layers_written": layers_written, "expert_links": expert_links}


def batched_cholesky_ex(
    h_stack: torch.Tensor,
    *,
    sigma_reg: float = 0.025,
    rank_guard: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Cholesky factorization for [B, K, K] Hessians with escalating damping fallback."""
    from ..sym_ops import batched_cholesky_ex as _batched_cholesky_ex

    return _batched_cholesky_ex(h_stack, sigma_reg=sigma_reg, rank_guard=rank_guard)


def quantize_moe_experts_parallel[TOut](
    expert_items: Sequence[tuple[int, Any]],
    quantize_one_fn: Callable[[int, Any, Any], TOut],
    *,
    devices: Sequence[Any] | None = None,
    max_workers: int | None = None,
) -> list[TOut]:
    """Shard independent MoE experts round-robin across devices while preserving input order."""
    if not expert_items:
        return []
    dev_list = list(devices) if devices else ["cpu"]
    n_workers = max(1, len(dev_list)) if max_workers is None else max(1, int(max_workers))
    if len(dev_list) <= 1 and n_workers == 1:
        return [quantize_one_fn(e_id, payload, dev_list[0]) for e_id, payload in expert_items]

    results: list[Any] = [None] * len(expert_items)

    def _run(pos: int, e_id: int, payload: Any, dev: Any) -> tuple[int, TOut]:
        return pos, quantize_one_fn(e_id, payload, dev)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [
            pool.submit(_run, pos, e_id, payload, dev_list[pos % len(dev_list)])
            for pos, (e_id, payload) in enumerate(expert_items)
        ]
        for fut in futs:
            pos, val = fut.result()
            results[pos] = val
    return results


class AsyncLayerPrefetcher[TItem, TOut]:
    """Prefetch layer i+1 on a background thread while layer i is quantized."""

    def __init__(self, items: Iterable[TItem], load_fn: Callable[[TItem], TOut]) -> None:
        self._items = list(items)
        self._load_fn = load_fn
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1)
        self._idx = 0
        self._pending: Future[TOut] | None = None
        if self._items:
            self._pending = self._pool.submit(self._load_fn, self._items[0])

    def __iter__(self) -> Iterator[tuple[TItem, TOut]]:
        return self

    def __next__(self) -> tuple[TItem, TOut]:
        if self._idx >= len(self._items) or self._pending is None or self._pool is None:
            self.close()
            raise StopIteration
        cur_item = self._items[self._idx]
        cur_fut = self._pending
        self._idx += 1
        if self._idx < len(self._items):
            self._pending = self._pool.submit(self._load_fn, self._items[self._idx])
        else:
            self._pending = None
        return cur_item, cur_fut.result()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
            self._pending = None

    def __enter__(self) -> AsyncLayerPrefetcher[TItem, TOut]:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class AsyncCheckpointWriter:
    """Bounded single-thread background writer that propagates exceptions on submit/flush/exit."""

    def __init__(self, write_fn: Callable[..., Any], max_pending: int = 2) -> None:
        self._write_fn = write_fn
        self._queue: queue.Queue[tuple[tuple[Any, ...], dict[str, Any]] | None] = queue.Queue(
            maxsize=max(1, int(max_pending))
        )
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                args, kwargs = item
                self._write_fn(*args, **kwargs)
            except BaseException as exc:
                with self._error_lock:
                    if self._error is None:
                        self._error = exc
            finally:
                self._queue.task_done()

    def _raise_if_error(self) -> None:
        with self._error_lock:
            if self._error is not None:
                err = self._error
                self._error = None
                raise err

    def submit(self, *args: Any, **kwargs: Any) -> None:
        self._raise_if_error()
        if self._closed:
            raise RuntimeError("AsyncCheckpointWriter is already closed")
        self._queue.put((args, kwargs))
        self._raise_if_error()

    def flush(self) -> None:
        self._queue.join()
        self._raise_if_error()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()
        self._raise_if_error()

    def __enter__(self) -> AsyncCheckpointWriter:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
