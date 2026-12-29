"""SC pipeline helpers, batch runners, MoE parallel quantizer, and async I/O workers."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from ..core.config import normalize_effort
from ..core.contract import inspect_model_topology, min_cal_seqlen
from ..core.pool import probe_host
from ..core.specs import QuantJobConfig
from ..exl3_adapter import partition_gpu_pairs
from .convert_args import (
    _build_mixed_sc_cal_pack,
    _load_auto_cal_rows,
    compile_recipe_from_sc_measure,
)
from .orchestrator import run_quant_job
from .prep import (
    _cal_cache_key,
    _measure_hout_diag_with_fallback,
    _write_hout_meta,
    estimate_model_footprint,
    parse_device_indices,
)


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
    from ..core.sym_ops import pack_upper_tri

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
    from ..core.sym_ops import batched_cholesky_ex as _batched_cholesky_ex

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
