"""Drafter tau benchmarking, live evaluation, and job/batch orchestration."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..config import write_run_config
from ..contract import (
    assert_export_contract,
    inspect_model_topology,
)
from ..draft_opt import (
    compute_survival_weighted_token_weights,
    recommend_hreg,
)
from .dfly import (
    _hess_dir_has_hout_diag,
    _load_hess_meta,
    capture_draft_hessians_prefill,
)
from .polish import (
    build_or_load_target_cache,
    run_draft_dpal_e2e_polish,
    run_draft_weighted_ridge_polish,
)
from .recipe import (
    DRAFT_EVAL_SUITE_50,
    DRAFT_PROMPT_SUITE,
    DraftJobConfig,
    DraftTargetCache,
    _is_exl3_dir,
    build_draft_recipe,
    resolve_drafter_profile,
)

_DEFAULT_CAPTURE_HESS_FN = capture_draft_hessians_prefill


def summarize_tau_stats(
    accepted_per_step: Sequence[int],
    wall_times_s: Sequence[float],
    generated_tokens: Sequence[int],
    *,
    bf16_tau: float | None = None,
    bf16_tps: float | None = None,
    baseline_tau: float | None = None,
    baseline_tps: float | None = None,
) -> dict[str, Any]:
    """Summarize speculative decoding tau (mean accepted tokens per step) and tok/s."""
    n_steps = len(accepted_per_step)
    mean_acc_draft = (sum(int(x) for x in accepted_per_step) / n_steps) if n_steps else 0.0
    # Speculative tau = 1 verified target token + accepted draft tokens per step.
    tau = 1.0 + mean_acc_draft
    tot_time = sum(max(0.0, float(t)) for t in wall_times_s)
    tot_tok = sum(max(0, int(g)) for g in generated_tokens)
    tps = (tot_tok / tot_time) if tot_time > 0.0 else 0.0

    summary: dict[str, Any] = {
        "steps": n_steps,
        "generated_tokens": tot_tok,
        "wall_time_s": round(tot_time, 4),
        "tau": round(tau, 4),
        "mean_accepted_draft": round(mean_acc_draft, 4),
        "tok_per_s": round(tps, 2),
    }
    if bf16_tau is not None and bf16_tau > 0.0:
        summary["tau_ratio_vs_bf16"] = round(tau / bf16_tau, 4)
        summary["delta_tau_vs_bf16"] = round(tau - bf16_tau, 4)
    if bf16_tps is not None and bf16_tps > 0.0:
        summary["speedup_vs_bf16"] = round(tps / bf16_tps, 4)
    if baseline_tau is not None and baseline_tps is not None:
        summary["beats_baseline_tau"] = tau > baseline_tau + 1e-3
        summary["beats_baseline_tps"] = tps > baseline_tps * 1.005
        summary["beats_baseline"] = bool(
            summary["beats_baseline_tau"] or summary["beats_baseline_tps"]
        )
    return summary


def _resolve_eval_prompts(
    prompts: Sequence[dict[str, str]] | None,
    eval_suite: str,
) -> tuple[dict[str, str], ...]:
    if prompts is not None:
        return tuple(prompts)
    if str(eval_suite) == "50":
        return DRAFT_EVAL_SUITE_50
    return DRAFT_PROMPT_SUITE


def benchmark_draft_tau(
    draft_dir: Path | str,
    target_dir: Path | str,
    *,
    bf16_draft_dir: Path | str | None = None,
    compare_draft_dir: Path | str | None = None,
    prompts: Sequence[dict[str, str]] | None = None,
    eval_suite: str = "quick",
    max_new_tokens: int = 256,
    device: str = "cuda:0",
    out_json: Path | None = None,
    eval_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the speculative tau and tok/s benchmark (greedy + sampled temp=0.6).

    Use ``eval_suite="quick"`` (default 8-prompt suite) or ``eval_suite="50"``
    (disjoint 50-prompt no-regression suite).
    """
    resolved_prompts = _resolve_eval_prompts(prompts, eval_suite)
    if eval_fn is not None:
        payload = eval_fn(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=list(resolved_prompts),
            max_new_tokens=max_new_tokens,
            device=device,
        )
    else:
        payload = _run_live_draft_bench(
            draft_dir=Path(draft_dir),
            target_dir=Path(target_dir),
            bf16_draft_dir=Path(bf16_draft_dir) if bf16_draft_dir else None,
            compare_draft_dir=Path(compare_draft_dir) if compare_draft_dir else None,
            prompts=resolved_prompts,
            max_new_tokens=max_new_tokens,
            device=device,
        )

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _eval_single_drafter_live(
    target_dir: Path,
    draft_dir: Path,
    prompts: Sequence[dict[str, str]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: str = "cuda:0",
    seed_base: int = 42,
) -> dict[str, Any]:
    """Evaluate a drafter using exact exllamav3 v1.7.5 Generator + Cache APIs.

    Constructs both caches with ``max_history=block_size - 1`` BEFORE ``.load()``, runs a
    warmup pass, synchronizes CUDA around timed regions, uses deterministic per-prompt
    seeds for ``sampled_t0.6``, reads ``job.draft_stats`` tuples ``(pos, window, accepted)``,
    and records ``per_prompt`` metrics for paired bootstrap hot-patch gating.
    """
    import gc

    from exllamav3 import Cache, Config, Generator, Job, Model, Tokenizer
    from exllamav3.generator.sampler import ArgmaxSampler, ComboSampler

    d_cfg = Config.from_directory(str(draft_dir))
    d_model = Model.from_config(d_cfg)
    block_size = int(getattr(d_cfg, "block_size", 16))
    max_history = int(d_model.caps.get("default_draft_size", max(0, block_size - 1)))
    cache_size = max(2048, int(max_new_tokens) + 1024)
    draft_cache = Cache(d_model, max_num_tokens=cache_size, max_batch_size=1)
    d_model.load(device=device)

    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    t_cache = Cache(
        t_model,
        max_num_tokens=cache_size,
        max_batch_size=1,
        max_history=max_history,
    )
    t_model.load(device=device)
    tok = Tokenizer.from_config(t_cfg)
    gen = Generator(
        model=t_model,
        cache=t_cache,
        tokenizer=tok,
        draft_model=d_model,
        draft_cache=draft_cache,
        max_batch_size=1,
        record_draft_stats=True,
    )

    accepted_steps: list[int] = []
    wall_times: list[float] = []
    gen_tokens: list[int] = []
    per_prompt: list[dict[str, Any]] = []
    try:
        sampler = (
            ComboSampler(temperature=float(temperature), top_p=float(top_p))
            if temperature > 0.0
            else ArgmaxSampler()
        )
        # Warmup pass so CUDA kernels and Triton autotuners do not skew prompt 0 timing.
        if prompts:
            warm_ids = tok.encode(prompts[0]["prompt"]).reshape(1, -1).to("cpu")
            warm_job = Job(input_ids=warm_ids, max_new_tokens=16, sampler=ArgmaxSampler())
            gen.enqueue(warm_job)
            while gen.num_remaining_jobs():
                gen.iterate()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        for idx, item in enumerate(prompts):
            ids = tok.encode(item["prompt"]).reshape(1, -1).to("cpu")
            prompt_seed = (int(seed_base) + idx) if temperature > 0.0 else None
            job = Job(
                input_ids=ids,
                max_new_tokens=int(max_new_tokens),
                sampler=sampler,
                seed=prompt_seed,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen.enqueue(job)
            tok_count = 0
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    t_ids = res.get("token_ids")
                    if t_ids is not None:
                        tok_count += int(t_ids.numel()) if torch.is_tensor(t_ids) else len(t_ids)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            p_acc = [int(tup[2]) for tup in getattr(job, "draft_stats", ())]
            accepted_steps.extend(p_acc)
            wall_times.append(elapsed)
            n_tok = max(1, tok_count)
            gen_tokens.append(n_tok)
            p_tau = 1.0 + (sum(p_acc) / len(p_acc) if p_acc else 0.0)
            per_prompt.append(
                {
                    "id": item.get("id", f"p_{idx}"),
                    "category": item.get("category", "unknown"),
                    "steps": len(p_acc),
                    "generated_tokens": n_tok,
                    "wall_time_s": round(elapsed, 4),
                    "tau": round(p_tau, 4),
                    "tok_per_s": round(n_tok / max(elapsed, 1e-6), 2),
                }
            )
    finally:
        del gen, t_cache, draft_cache
        d_model.unload()
        t_model.unload()
        del d_model, t_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = summarize_tau_stats(accepted_steps, wall_times, gen_tokens)
    summary["per_prompt"] = per_prompt
    return summary


def _run_live_draft_bench(
    *,
    draft_dir: Path,
    target_dir: Path,
    bf16_draft_dir: Path | None,
    compare_draft_dir: Path | None,
    prompts: Sequence[dict[str, str]],
    max_new_tokens: int,
    device: str,
) -> dict[str, Any]:
    modes = (("greedy", 0.0, 1.0), ("sampled_t0.6", 0.6, 0.95))
    results: dict[str, Any] = {
        "target_dir": str(target_dir),
        "draft_dir": str(draft_dir),
        "prompt_count": len(prompts),
        "max_new_tokens": int(max_new_tokens),
        "modes": {},
    }
    bf16_stats: dict[str, dict[str, Any]] = {}
    base_stats: dict[str, dict[str, Any]] = {}
    for m_name, temp, top_p in modes:
        if bf16_draft_dir and bf16_draft_dir.is_dir():
            bf16_stats[m_name] = _eval_single_drafter_live(
                target_dir,
                bf16_draft_dir,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                device=device,
            )
        if compare_draft_dir and compare_draft_dir.is_dir():
            base_stats[m_name] = _eval_single_drafter_live(
                target_dir,
                compare_draft_dir,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=top_p,
                device=device,
            )
        raw = _eval_single_drafter_live(
            target_dir,
            draft_dir,
            prompts,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_p=top_p,
            device=device,
        )
        bf_s = bf16_stats.get(m_name)
        bs_s = base_stats.get(m_name)
        entry: dict[str, Any] = dict(raw)
        if bf_s:
            entry["bf16_tau"] = bf_s["tau"]
            entry["bf16_tok_per_s"] = bf_s["tok_per_s"]
            entry["tau_ratio_vs_bf16"] = round(raw["tau"] / max(bf_s["tau"], 1e-6), 4)
            entry["speedup_vs_bf16"] = round(raw["tok_per_s"] / max(bf_s["tok_per_s"], 1e-6), 4)
        if bs_s:
            entry["baseline_tau"] = bs_s["tau"]
            entry["baseline_tok_per_s"] = bs_s["tok_per_s"]
            entry["beats_baseline"] = bool(
                raw["tau"] > bs_s["tau"] + 1e-3 or raw["tok_per_s"] > bs_s["tok_per_s"] * 1.005
            )
        results["modes"][m_name] = entry
    return results


def _build_draft_convert_argv(
    cfg: DraftJobConfig,
    recipe_path: Path,
    work_dir: Path,
) -> list[str]:
    out_scales = str(cfg.out_scales or "auto")
    has_hout_diag = _hess_dir_has_hout_diag(cfg.hess_dir)
    if out_scales == "auto" and has_hout_diag:
        out_scales = "yaqa"

    argv = [
        "-i",
        str(cfg.draft_dir),
        "-w",
        str(work_dir),
        "-o",
        str(cfg.out_dir),
        "-b",
        f"{float(cfg.target_bpw):g}",
        "-hb",
        "16",
        "-cb",
        "mul1",
        "--out_scales",
        out_scales,
        "-rcp",
        str(recipe_path),
        "-ss",
        str(cfg.shard_size_mb),
        "-d",
        str(cfg.devices),
    ]
    if cfg.hess_dir is not None:
        argv.extend(["-hess", str(cfg.hess_dir)])
        if cfg.h1:
            argv.append("-h1")
        hreg_val = cfg.hreg
        if hreg_val is None:
            meta = _load_hess_meta(cfg.hess_dir)
            summary = meta.get("_summary") if isinstance(meta.get("_summary"), dict) else {}
            if (summary or {}).get("recommended_hreg") is not None:
                hreg_val = float((summary or {})["recommended_hreg"])
            elif meta:
                hreg_val = recommend_hreg(meta)
        if hreg_val is not None:
            argv.extend(["-hreg", f"{float(hreg_val):g}"])
    if cfg.cal_data is not None:
        argv.extend(["-cd", str(cfg.cal_data)])
    if cfg.no_swap:
        argv.append("--no_swap")
    if cfg.resume:
        argv.append("-r")
    return argv


def run_draft_job(
    cfg: DraftJobConfig,
    *,
    convert_mod: Any | None = None,
    capture_fn: Callable[..., dict[str, torch.Tensor]] | None = None,
    hess_capture_fn: Callable[..., dict[str, Any]] | None = None,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
    bench_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the DFlash-2 drafter quantization pipeline (cache -> hess -> recipe -> encode -> polish -> tau bench)."""
    if cfg.target_dir is None and not cfg.no_target:
        raise ValueError(
            "pack-llama draft requires --target <bf16_or_exl3_dir> for target-coupled calibration "
            "(or pass --no-target for uncalibrated fallback with lower low-bit tau)."
        )
    if cfg.no_target and cfg.target_dir is None:
        print(
            "[pack-llama] warn: running draft quantization with --no-target "
            "(uncalibrated fallback; acceptance rate at 3.0-4.0 bpw may drop sharply).",
            file=sys.stderr,
        )

    topo = inspect_model_topology(cfg.draft_dir)
    profile = resolve_drafter_profile(cfg.draft_dir, topo=topo)
    cache_dir = cfg.work_dir / "draft_cache"
    effective_cfg = cfg
    hess_meta = _load_hess_meta(cfg.hess_dir) if cfg.hess_dir is not None else None
    recipe_yaml, bits_map = build_draft_recipe(
        cfg.draft_dir,
        cfg.target_bpw,
        profile,
        hess_meta=hess_meta,
    )

    pinned_16 = sorted(k for k, v in bits_map.items() if v >= 16.0)
    plan = {
        "mode": "draft",
        "family": profile.family,
        "arch": profile.arch,
        "num_layers": profile.num_layers,
        "target_layer_ids": list(profile.target_layer_ids),
        "block_size": profile.block_size,
        "target_bpw": float(cfg.target_bpw),
        "target_dir": str(cfg.target_dir) if cfg.target_dir else None,
        "target_mode": (
            "uncalibrated_no_target"
            if cfg.target_dir is None
            else ("exl3" if _is_exl3_dir(cfg.target_dir) else "bf16")
        ),
        "hess_dir": str(cfg.hess_dir) if cfg.hess_dir else None,
        "auto_hess_dir": (
            str(cfg.work_dir / "draft_hess")
            if (cfg.target_dir is not None and cfg.hess_dir is None)
            else None
        ),
        "eval_suite": str(cfg.eval_suite),
        "skip_fc_hin": bool(cfg.skip_fc_hin),
        "out_scales": str(cfg.out_scales),
        "h1": bool(cfg.h1),
        "cache_dir": str(cache_dir),
        "cache_max_bytes": int(cfg.cache_max_bytes),
        "pinned_16bit": pinned_16,
        "polish_mode": "off" if (cfg.no_target or cfg.target_dir is None) else cfg.polish_mode,
        "run_bench": bool(cfg.run_bench and cfg.target_dir is not None),
        "spinquant_r1_allowed": False,
    }

    print(
        f"[pack-llama] draft {profile.arch} ({profile.family}, {profile.num_layers} layers) "
        f"-> {cfg.target_bpw:g} bpw | target={plan['target_mode']} | pinned16={len(pinned_16)}",
        file=sys.stderr,
    )

    if cfg.dry_run:
        return {"dry_run": True, **plan, "recipe_bits": bits_map}

    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = cfg.work_dir / f"draft_recipe_{cfg.target_bpw:g}bpw.yaml"
    recipe_path.write_text(recipe_yaml, encoding="utf-8")

    dev_str = f"cuda:{cfg.devices.split(',')[0].strip()}" if torch.cuda.is_available() else "cpu"
    target_cache: DraftTargetCache | None = None
    if cfg.target_dir is not None:
        target_cache = build_or_load_target_cache(
            cfg.target_dir,
            profile,
            cache_dir,
            cal_data=cfg.cal_data,
            max_rows=cfg.cal_rows,
            max_cols=cfg.cal_cols,
            max_bytes=cfg.cache_max_bytes,
            device=dev_str,
            draft_dir=cfg.draft_dir,
            capture_fn=capture_fn,
        )

    # Auto-capture target-coupled Hessians when target_dir is provided without --hess,
    # so DFlash2Model never silently quantizes uncalibrated.
    if cfg.target_dir is not None and effective_cfg.hess_dir is None:
        auto_hess_fn = hess_capture_fn
        if auto_hess_fn is None and (
            capture_fn is None or capture_draft_hessians_prefill is not _DEFAULT_CAPTURE_HESS_FN
        ):
            auto_hess_fn = capture_draft_hessians_prefill

        if auto_hess_fn is not None:
            from safetensors import safe_open

            auto_hess_dir = cfg.work_dir / "draft_hess"
            meta_file = auto_hess_dir / "_draft_hess_meta.json"
            if not meta_file.is_file():
                assert target_cache is not None
                with safe_open(str(target_cache.input_ids_path), framework="pt", device="cpu") as f:
                    inp_ids = f.get_tensor("input_ids")
                token_rows = [inp_ids[i] for i in range(int(inp_ids.shape[0]))]
                row_weights: list[torch.Tensor] | None = None
                if target_cache.target_probs_path.is_file():
                    with safe_open(
                        str(target_cache.target_probs_path), framework="pt", device="cpu"
                    ) as f:
                        t_probs = f.get_tensor("target_probs")
                    if int(inp_ids.shape[0]) > 0 and t_probs.ndim >= 2:
                        w_flat = compute_survival_weighted_token_weights(
                            t_probs, block_size=profile.block_size
                        )
                        assert isinstance(w_flat, torch.Tensor)
                        n_rows_i = int(inp_ids.shape[0])
                        seq_len_i = int(inp_ids.shape[1]) if inp_ids.ndim >= 2 else 0
                        if seq_len_i > 0 and int(w_flat.numel()) == n_rows_i * seq_len_i:
                            w_2d = w_flat.reshape(n_rows_i, seq_len_i)
                            row_weights = [w_2d[i] for i in range(n_rows_i)]
                auto_hess_fn(
                    cfg.target_dir,
                    cfg.draft_dir,
                    auto_hess_dir,
                    token_rows,
                    target_layer_ids=profile.target_layer_ids,
                    block_size=profile.block_size,
                    skip_fc_hin=cfg.skip_fc_hin,
                    token_weights=row_weights,
                    device=dev_str,
                )
            effective_cfg = replace(cfg, hess_dir=auto_hess_dir)
            hess_meta = _load_hess_meta(auto_hess_dir)
            recipe_yaml, bits_map = build_draft_recipe(
                cfg.draft_dir,
                cfg.target_bpw,
                profile,
                hess_meta=hess_meta,
            )
            recipe_path.write_text(recipe_yaml, encoding="utf-8")
            pinned_16 = sorted(k for k, v in bits_map.items() if v >= 16.0)
            plan["hess_dir"] = str(auto_hess_dir)
            plan["pinned_16bit"] = pinned_16

    conv_dir = cfg.work_dir / f"draft_convert_{cfg.target_bpw:g}bpw"
    conv_dir.mkdir(parents=True, exist_ok=True)
    argv = _build_draft_convert_argv(effective_cfg, recipe_path, conv_dir)

    if convert_mod is None:
        from exllamav3.conversion import convert_model as convert_mod  # type: ignore[no-redef]

    assert convert_mod is not None
    parsed = convert_mod.parser.parse_args(argv)
    in_args, job_state, ok, err = convert_mod.prepare(parsed)
    if not ok:
        raise RuntimeError(f"exllamav3 draft prepare failed: {err}")
    convert_mod.main(in_args, job_state)

    polish_res: dict[str, Any]
    if target_cache is not None and cfg.polish_mode != "off":
        p_mode = str(cfg.polish_mode).lower()
        if p_mode in ("dpal", "e2e"):
            polish_res = run_draft_dpal_e2e_polish(
                cfg.out_dir,
                cfg.draft_dir,
                target_cache,
                device=dev_str,
                block_size=profile.block_size,
                polish_fn=polish_fn,
            )
        elif p_mode in ("dpal_e2e", "ridge+dpal"):
            ridge_res = run_draft_weighted_ridge_polish(
                cfg.out_dir,
                cfg.draft_dir,
                target_cache,
                device=dev_str,
                block_size=profile.block_size,
                polish_fn=polish_fn,
            )
            e2e_res = run_draft_dpal_e2e_polish(
                cfg.out_dir,
                cfg.draft_dir,
                target_cache,
                device=dev_str,
                block_size=profile.block_size,
                polish_fn=polish_fn,
            )
            polish_res = {
                "applied": bool(ridge_res.get("applied") or e2e_res.get("applied")),
                "accepted": bool(ridge_res.get("accepted") or e2e_res.get("accepted")),
                "mode": p_mode,
                "ridge": ridge_res,
                "dpal_e2e": e2e_res,
            }
        else:
            polish_res = run_draft_weighted_ridge_polish(
                cfg.out_dir,
                cfg.draft_dir,
                target_cache,
                device=dev_str,
                block_size=profile.block_size,
                polish_fn=polish_fn,
            )
    else:
        polish_res = {
            "applied": False,
            "accepted": False,
            "mode": cfg.polish_mode,
            "reason": "no_target_or_disabled",
        }

    bench_res: dict[str, Any] | None = None
    bench_path: Path | None = None
    if cfg.run_bench and cfg.target_dir is not None:
        bench_path = cfg.out_dir / "draft_bench.json"
        bench_res = benchmark_draft_tau(
            cfg.out_dir,
            cfg.target_dir,
            bf16_draft_dir=cfg.draft_dir,
            compare_draft_dir=cfg.compare_draft,
            eval_suite=cfg.eval_suite,
            device=dev_str,
            out_json=bench_path,
            eval_fn=bench_fn,
        )

    run_yaml_path = write_run_config(
        cfg.out_dir,
        {
            "effort": cfg.effort,
            "model": cfg.draft_dir,
            "work_dir": cfg.work_dir,
            "out_dir": cfg.out_dir,
            "devices": cfg.devices,
            "bits": cfg.target_bpw,
            "head_bits": 16,
            "cal_rows": cfg.cal_rows,
            "cal_cols": cfg.cal_cols,
            "cal_data": cfg.cal_data,
            "recipe": recipe_path,
            "polish_mode": plan["polish_mode"],
            "no_swap": cfg.no_swap,
            "resume": cfg.resume,
        },
        receipt={
            "mode": "draft",
            "family": profile.family,
            "target": plan["target_mode"],
            "pinned16": len(pinned_16),
            "polish": polish_res.get("mode", plan["polish_mode"]),
        },
    )

    from ..contract import stamp_provenance

    stamp_provenance(
        cfg.out_dir,
        extra={
            "pack_llama_mode": "draft",
            "pack_llama_draft_family": profile.family,
            "pack_llama_target_bpw": cfg.target_bpw,
            "pack_llama_target_mode": plan["target_mode"],
            "pack_llama_draft_target": str(cfg.target_dir) if cfg.target_dir else None,
            "pack_llama_draft_pinned16": pinned_16,
            "pack_llama_draft_hess_dir": (
                str(effective_cfg.hess_dir) if effective_cfg.hess_dir else None
            ),
            "pack_llama_draft_eval_suite": str(cfg.eval_suite),
            "pack_llama_draft_polish": polish_res,
            "pack_llama_draft_bench": str(bench_path) if bench_path else None,
            "pack_llama_run_config": str(run_yaml_path),
            "spinquant_r1_applied": False,
        },
    )
    assert_export_contract(cfg.out_dir, topo=topo, require_provenance=True)

    return {
        "out_dir": str(cfg.out_dir),
        "mode": "draft",
        "family": profile.family,
        "arch": profile.arch,
        "target_bpw": float(cfg.target_bpw),
        "target_mode": plan["target_mode"],
        "hess_dir": str(effective_cfg.hess_dir) if effective_cfg.hess_dir else None,
        "recipe_path": str(recipe_path),
        "run_config_path": str(run_yaml_path),
        "cache_reused": bool(target_cache.reused_cache) if target_cache else False,
        "cache_bytes": int(target_cache.bytes_used) if target_cache else 0,
        "pinned_16bit": pinned_16,
        "polish_result": polish_res,
        "bench_path": str(bench_path) if bench_path else None,
        "bench_result": bench_res,
        "argv": argv,
    }


def run_draft_batch(
    cfg: DraftJobConfig,
    bitrates: Sequence[float],
    *,
    job_fn: Callable[[DraftJobConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a batch ladder of draft bitrates (e.g. 3.0,4.0,6.0,8.0) sharing one target cache."""
    rates = [float(b) for b in bitrates]
    if not rates:
        raise ValueError("bitrates must be non-empty")
    run_one = job_fn or run_draft_job
    jobs = [replace(cfg, target_bpw=b, out_dir=cfg.out_dir / f"{b:g}bpw") for b in rates]
    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "batch_draft",
            "bitrates": rates,
            "cache_dir": str(cfg.work_dir / "draft_cache"),
            "jobs": [run_one(j) for j in jobs],
        }
    results = [run_one(j) for j in jobs]
    return {
        "mode": "batch_draft",
        "bitrates": rates,
        "cache_dir": str(cfg.work_dir / "draft_cache"),
        "results": results,
    }
