"""RAM batch planning, pinned CPU slab pool, and calibration token-weight helpers."""

from __future__ import annotations

import json
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any

import torch

from .hz_gram import should_collect_hz_for_dim

_MIN_RAM_BUDGET_BYTES = 2 * 1024**3


def _read_cgroup_v2_available_ram_bytes(cgroup_dir: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Read available container RAM from cgroup v2 (`memory.max - memory.current`), if bounded."""
    max_p = cgroup_dir / "memory.max"
    cur_p = cgroup_dir / "memory.current"
    if not (max_p.is_file() and cur_p.is_file()):
        return None
    try:
        raw_max = max_p.read_text(encoding="utf-8").strip()
        if not raw_max or raw_max == "max":
            return None
        mem_max = int(raw_max)
        mem_cur = int(cur_p.read_text(encoding="utf-8").strip())
        if mem_max <= 0:
            return None
        return max(0, mem_max - max(0, mem_cur))
    except (OSError, ValueError):
        return None


def _detect_available_ram_bytes(
    *,
    cgroup_dir: Path = Path("/sys/fs/cgroup"),
    meminfo_path: Path = Path("/proc/meminfo"),
) -> int:
    """Detect available host/container RAM in bytes via cgroup v2, /proc/meminfo, or sysconf."""
    cgroup_avail = _read_cgroup_v2_available_ram_bytes(cgroup_dir)
    meminfo_avail: int | None = None
    if meminfo_path.is_file():
        try:
            for line in meminfo_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        meminfo_avail = int(parts[1]) * 1024
                        break
        except OSError as exc:
            print(f"[yaqa_fast] /proc/meminfo read failed: {exc}", file=sys.stderr)
    if cgroup_avail is not None and meminfo_avail is not None:
        return min(cgroup_avail, meminfo_avail)
    if cgroup_avail is not None:
        return cgroup_avail
    if meminfo_avail is not None:
        return meminfo_avail
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError) as exc:
        print(f"[yaqa_fast] sysconf RAM query failed: {exc}", file=sys.stderr)
    return 64 * 1024**3


def _packed_accum_bytes(n: int) -> int:
    """Return FP32 bytes of one packed upper-tri + diag accumulator of width `n`."""
    return (n * (n + 1) // 2 + n) * 4


def _split_ram_batches(
    costs: list[tuple[str, int, int]],
    *,
    budget: int,
    req_flush: int,
    lo_flush: int,
    gpu_accum_bytes: int = 0,
) -> tuple[list[list[str]], int]:
    """Split `(name, accum_bytes, staged_bytes_per_row)` into passes that fit `budget`."""
    host_acc_total = max(0, sum(acc for _, acc, _ in costs) - gpu_accum_bytes)
    tot_stage = sum(stage for _, _, stage in costs)
    for f in range(req_flush, lo_flush - 1, -1):
        if host_acc_total + f * tot_stage <= budget:
            return [[name for name, _, _ in costs]], f

    batches: list[list[str]] = []
    cur_names: list[str] = []
    cur_bytes = 0
    gpu_credit_left = gpu_accum_bytes
    for name, acc_cost, stage in costs:
        saved = min(acc_cost, gpu_credit_left)
        gpu_credit_left -= saved
        cost = acc_cost - saved + lo_flush * stage
        if cur_names and cur_bytes + cost > budget:
            batches.append(cur_names)
            cur_names = []
            cur_bytes = 0
        cur_names.append(name)
        cur_bytes += cost
    if cur_names:
        batches.append(cur_names)
    return batches, lo_flush


def plan_yaqa_ram_batches(
    target_dims: list[tuple[str, int]],
    *,
    seq_len: int,
    avail_ram_bytes: int,
    requested_flush_rows: int = 16,
    min_flush_rows: int = 2,
    ram_utilization: float = 0.65,
    gpu_accum_bytes: int = 0,
    samples: int = 1,
    hz_dims: dict[str, int] | None = None,
    hz_elem_bytes: int = 2,
    hz_accum_on_gpu: bool = False,
    hz_max_in_dim: int = 0,
    hz_immediate_gram: bool = False,
) -> tuple[list[list[str]], int]:
    """Plan 1-pass or multi-pass YAQA target batches fitting host RAM.

    `hz_dims` maps target name to `in_features` when HZ input Hessians are collected.
    Targets with `in_features > hz_max_in_dim` (when `hz_max_in_dim > 0`) are skipped from
    HZ accounting. When `hz_immediate_gram=True`, staged HZ row bytes are 0 because Gram
    accumulation runs immediately during backward.
    """
    req_flush = max(1, int(requested_flush_rows))
    if not target_dims:
        return [], req_flush

    row_tokens = max(1, int(seq_len)) * max(1, int(samples))
    budget = max(_MIN_RAM_BUDGET_BYTES, int(avail_ram_bytes * ram_utilization))
    lo_flush = min(max(1, int(min_flush_rows)), req_flush)
    gpu_credit = max(0, int(gpu_accum_bytes))
    costs = [
        (name, _packed_accum_bytes(int(n)), int(n) * row_tokens * 2) for name, n in target_dims
    ]
    plan, flush = _split_ram_batches(
        costs, budget=budget, req_flush=req_flush, lo_flush=lo_flush, gpu_accum_bytes=gpu_credit
    )
    if not hz_dims:
        return plan, flush

    eff_hz_elem = 0 if hz_immediate_gram else max(0, int(hz_elem_bytes))
    hz_costs: list[tuple[str, int, int]] = []
    for name, acc, stage in costs:
        k_raw = int(hz_dims.get(name, 0))
        k_in = k_raw if (k_raw > 0 and should_collect_hz_for_dim(k_raw, hz_max_in_dim)) else 0
        hz_acc = _packed_accum_bytes(k_in) if k_in > 0 else 0
        hz_costs.append((name, acc + hz_acc, stage + k_in * row_tokens * eff_hz_elem))

    # Keep the output-only plan whenever it also holds the HZ bytes: a different flush
    # window changes FP32 summation order, so a fitting run must not be re-planned.
    by_name = {name: (acc, stage) for name, acc, stage in hz_costs}
    acc_in_vram = hz_accum_on_gpu and len(plan) == 1
    if all(
        sum((0 if acc_in_vram else by_name[n][0]) + flush * by_name[n][1] for n in batch) <= budget
        for batch in plan
    ):
        return plan, flush

    name, acc, stage = max(hz_costs, key=lambda c: c[1] + c[2])
    if acc + stage > budget:
        k_raw = int(hz_dims.get(name, 0))
        hz_acc = (
            _packed_accum_bytes(k_raw)
            if (k_raw > 0 and should_collect_hz_for_dim(k_raw, hz_max_in_dim))
            else 0
        )
        raise RuntimeError(
            f"HZ Hessian collection cannot fit tensor {name!r} (in_features={hz_dims.get(name, 0)}) "
            f"in host RAM: HZ accumulator {hz_acc} bytes, all accumulators {acc} bytes, one staged "
            f"row {stage} bytes, budget {budget} bytes. Raise max_ram_gb, shorten the calibration "
            "rows, or disable hz_weighted_hin."
        )
    while lo_flush > 1 and any(a + lo_flush * s > budget for _, a, s in hz_costs):
        lo_flush -= 1
    hz_plan, hz_flush = _split_ram_batches(
        hz_costs, budget=budget, req_flush=req_flush, lo_flush=lo_flush, gpu_accum_bytes=gpu_credit
    )
    print(
        f" -- [yaqa_fast] HZ input Hessians need {sum(c[1] for c in hz_costs) / 1024**3:.1f} GiB of "
        f"accumulators plus {sum(c[2] for c in hz_costs) / 1024**3:.1f} GiB per staged row: "
        f"re-planned {len(plan)} pass(es) at flush_rows={flush} to {len(hz_plan)} pass(es) "
        f"at flush_rows={hz_flush}",
        file=sys.stderr,
        flush=True,
    )
    return hz_plan, hz_flush


def estimate_hessian_accum_bytes(target_dims: list[tuple[str, int]]) -> int:
    """Return total FP32 bytes required for packed upper-tri + diag Hessian accumulators."""
    return sum(_packed_accum_bytes(int(n)) for _name, n in target_dims if int(n) > 0)


def can_accumulate_on_gpu(
    target_dims: list[tuple[str, int]],
    *,
    free_vram_bytes: int,
    headroom_bytes: int = 4 * 1024**3,
    token_chunk: int = 2048,
    hz_dims: list[tuple[str, int]] | None = None,
    hz_snapshot_bytes: int = 0,
) -> bool:
    """Return True when persistent FP32 Hessian accumulators and flush scratch fit VRAM.

    `hz_dims` lists `(name, in_features)` of HZ input accumulators, and `hz_snapshot_bytes`
    is the VRAM held by module inputs that the HZ hooks keep until backward reaches them.
    """
    if not target_dims:
        return False
    if os.environ.get("PACK_LLAMA_YAQA_CPU_ACCUM", "0") == "1":
        return False
    all_dims = [*target_dims, *(hz_dims or [])]
    acc_bytes = estimate_hessian_accum_bytes(all_dims)
    max_n = max(int(n) for _, n in all_dims)
    scratch_bytes = max_n * max_n * 4
    stage_bytes = max(0, int(token_chunk)) * max_n * 4
    needed = acc_bytes + scratch_bytes + stage_bytes + max(0, int(headroom_bytes))
    return int(free_vram_bytes) >= needed + max(0, int(hz_snapshot_bytes))


def group_targets_by_device(
    targets: dict[str, tuple[str, Any]], devices: list[int]
) -> dict[int, list[tuple[str, str, Any]]]:
    """Group `{name: (key, module)}` by the CUDA index holding the weight (-1 when CPU only)."""
    by_dev: dict[int, list[tuple[str, str, Any]]] = {d: [] for d in devices}
    for name, (key, mod) in targets.items():
        w_dev = mod.weight.device
        if w_dev.type == "cuda":
            dev_idx = int(w_dev.index) if w_dev.index is not None else 0
        else:
            dev_idx = int(devices[0]) if devices else -1
        by_dev.setdefault(dev_idx, []).append((name, key, mod))
    return by_dev


def select_gpu_accum_devs(
    by_dev: dict[int, list[tuple[str, str, Any]]],
    cuda_devs: list[int],
    diag_only_keys: set[str],
    *,
    hz_seq_len: int = 0,
    hz_max_in_dim: int = 8192,
) -> set[int]:
    """Return CUDA devices whose free VRAM holds all their accumulators (`hz_seq_len` > 0: HZ on)."""
    selected: set[int] = set()
    for d in cuda_devs:
        items = by_dev.get(d, [])
        dev_dims = [(key, int(m.out_features)) for _n, key, m in items if key not in diag_only_keys]
        if not dev_dims:
            continue
        hz_dims: list[tuple[str, int]] = []
        snapshot_bytes = 0
        if hz_seq_len > 0:
            hz_items = [
                (key, int(m.in_features), m)
                for _n, key, m in items
                if should_collect_hz_for_dim(int(m.in_features), hz_max_in_dim)
            ]
            hz_dims = [(key, k_in) for key, k_in, _m in hz_items]
            # Upper bound: modules fed by one tensor (q/k/v) share its storage.
            snapshot_bytes = sum(
                k_in * hz_seq_len * int(m.weight.element_size()) for _k, k_in, m in hz_items
            )
        try:
            free_vram, _tot_vram = torch.cuda.mem_get_info(torch.device(f"cuda:{d}"))
        except Exception as exc:
            print(f"[yaqa_fast] free VRAM query failed on cuda:{d}: {exc}", file=sys.stderr)
            free_vram = 0
        if can_accumulate_on_gpu(
            dev_dims,
            free_vram_bytes=int(free_vram),
            token_chunk=2048,
            hz_dims=hz_dims,
            hz_snapshot_bytes=snapshot_bytes,
        ):
            selected.add(d)
        else:
            print(
                f" -- [yaqa_fast] VRAM tight on cuda:{d}; using CPU Hessian accumulation fallback",
                file=sys.stderr,
                flush=True,
            )
    return selected


def plan_collection_passes(
    targets: dict[str, tuple[str, Any]],
    *,
    devices: list[int],
    diag_only_suffixes: tuple[str, ...],
    seq_len: int,
    avail_ram_bytes: int,
    requested_flush_rows: int,
    samples: int,
    hz_weighted_hin: bool,
    hz_max_in_dim: int = 8192,
    hz_immediate_gram: bool = True,
) -> tuple[list[list[str]], int]:
    """Plan collector passes for `{name: (key, module)}`, counting HZ bytes when HZ is on."""
    diag_keys = {key for key, _m in targets.values() if key.endswith(diag_only_suffixes)}
    dims = [
        (name, 1 if key in diag_keys else int(mod.out_features))
        for name, (key, mod) in targets.items()
    ]
    hz_dims: dict[str, int] | None = None
    elem_bytes = 0 if hz_immediate_gram else 2
    on_gpu = False
    if hz_weighted_hin:
        hz_dims = {
            name: int(mod.in_features)
            for name, (_key, mod) in targets.items()
            if should_collect_hz_for_dim(int(mod.in_features), hz_max_in_dim)
        }
        if not hz_immediate_gram and any(
            mod.weight.device.type != "cuda" for _key, mod in targets.values()
        ):
            elem_bytes = 4
        by_dev = {
            d: items for d, items in group_targets_by_device(targets, devices).items() if items
        }
        if by_dev and min(by_dev) >= 0 and torch.cuda.is_available():
            selected = select_gpu_accum_devs(
                by_dev,
                list(by_dev),
                diag_keys,
                hz_seq_len=seq_len,
                hz_max_in_dim=hz_max_in_dim,
            )
            on_gpu = selected == set(by_dev)
    return plan_yaqa_ram_batches(
        dims,
        seq_len=seq_len,
        avail_ram_bytes=avail_ram_bytes,
        requested_flush_rows=requested_flush_rows,
        samples=samples,
        hz_dims=hz_dims,
        hz_elem_bytes=elem_bytes,
        hz_accum_on_gpu=on_gpu,
        hz_max_in_dim=hz_max_in_dim,
        hz_immediate_gram=hz_immediate_gram,
    )


def async_ckpt_snapshots_fit(
    accumulators: list[torch.Tensor], *, staging_bytes: int, avail_ram_bytes: int
) -> bool:
    """Return True when the async checkpoint writer's two CPU snapshots fit beside the live state."""
    acc_bytes = sum(t.numel() * t.element_size() for t in accumulators)
    live_bytes = sum(t.numel() * t.element_size() for t in accumulators if t.device.type == "cpu")
    return live_bytes + 2 * acc_bytes + int(staging_bytes) <= int(avail_ram_bytes)


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


class _PinnedSlabPool:
    """Thread-safe reusable bump-allocated slab pool for pinned host gradient buffers.

    Replaces per-hook `torch.empty(..., pin_memory=True)` churn with contiguous
    aligned slices out of reusable 1D `uint8` slabs. Call `reset()` after each
    flush's H2D sync completes so the same backing slabs are reused across flushes
    without releasing/re-pinning OS pages.
    """

    def __init__(
        self,
        *,
        slab_bytes: int = 256 * 1024**2,
        max_total_bytes: int | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        if slab_bytes <= 0:
            raise ValueError(f"slab_bytes must be positive, got {slab_bytes}")
        if max_total_bytes is not None and max_total_bytes < 0:
            raise ValueError(f"max_total_bytes must be non-negative, got {max_total_bytes}")
        self._slab_bytes = int(slab_bytes)
        self._max_total_bytes = int(max_total_bytes) if max_total_bytes is not None else None
        self._pin_memory = (
            bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
        )
        self._lock = threading.Lock()
        self._slabs: list[tuple[torch.Tensor, int]] = []
        self._total_bytes = 0
        self._used_bytes = 0
        self._peak_used_bytes = 0
        self._allocs = 0
        self._pool_hits = 0
        self._slab_allocs = 0
        self._overflow_allocs = 0
        self._resets = 0

    def _make_slab(self, nbytes: int) -> torch.Tensor:
        if self._pin_memory:
            try:
                return torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
            except RuntimeError:
                self._pin_memory = False
        return torch.empty((nbytes,), dtype=torch.uint8)

    def alloc(
        self, shape: tuple[int, ...] | torch.Size, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        """Allocate a contiguous tensor view of `(shape, dtype)` from the reusable slab pool."""
        shape_t = tuple(int(s) for s in shape)
        numel = math.prod(shape_t) if shape_t else 1
        if numel == 0:
            return torch.empty(shape_t, dtype=dtype)
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        align = max(16, elem_size)
        raw_bytes = numel * elem_size
        aligned_bytes = _align_up(raw_bytes, align)

        with self._lock:
            self._allocs += 1
            for idx, (slab, off) in enumerate(self._slabs):
                start = _align_up(off, align)
                end = start + raw_bytes
                if end <= slab.numel():
                    self._slabs[idx] = (slab, _align_up(end, align))
                    self._used_bytes += end - off
                    if self._used_bytes > self._peak_used_bytes:
                        self._peak_used_bytes = self._used_bytes
                    self._pool_hits += 1
                    return slab[start:end].view(dtype).view(shape_t)

            # Need a new slab; respect max_total_bytes strictly by overflowing to pageable CPU.
            new_size = max(self._slab_bytes, aligned_bytes)
            if self._max_total_bytes is not None:
                rem = self._max_total_bytes - self._total_bytes
                if new_size > rem:
                    if aligned_bytes <= rem:
                        new_size = aligned_bytes
                    else:
                        self._overflow_allocs += 1
                        return torch.empty(shape_t, dtype=dtype, pin_memory=False)

            slab = self._make_slab(new_size)
            self._slabs.append((slab, aligned_bytes))
            self._total_bytes += int(slab.numel())
            self._used_bytes += raw_bytes
            if self._used_bytes > self._peak_used_bytes:
                self._peak_used_bytes = self._used_bytes
            self._slab_allocs += 1
            return slab[:raw_bytes].view(dtype).view(shape_t)

    def reset(self) -> None:
        """Reset all slab bump cursors to 0 so backing memory is reused without re-pinning."""
        with self._lock:
            for idx, (slab, _off) in enumerate(self._slabs):
                self._slabs[idx] = (slab, 0)
            self._used_bytes = 0
            self._resets += 1

    def close(self) -> None:
        """Release all pooled slabs."""
        with self._lock:
            self._slabs.clear()
            self._total_bytes = 0
            self._used_bytes = 0

    def stats(self) -> dict[str, int]:
        """Return pool telemetry counters."""
        with self._lock:
            return {
                "allocs": self._allocs,
                "pool_hits": self._pool_hits,
                "slab_allocs": self._slab_allocs,
                "overflow_allocs": self._overflow_allocs,
                "resets": self._resets,
                "num_slabs": len(self._slabs),
                "total_bytes": self._total_bytes,
                "used_bytes": self._used_bytes,
                "peak_used_bytes": self._peak_used_bytes,
                "max_total_bytes": -1 if self._max_total_bytes is None else self._max_total_bytes,
            }


def _load_cal_token_weights_and_multimodal(
    cal_data: str | Path | None,
    cal_rows: list[torch.Tensor],
    *,
    image_token_id: int | None = None,
    alpha_vis: float = 0.10,
    multimodal_batches: Any = None,
    processor: Any = None,
) -> tuple[list[torch.Tensor] | None, dict[str, Any]]:
    """Load optional per-token weights from cal.safetensors and/or multimodal sidecar.

    Reads:
    1. Optional ``token_weights`` tensor inside ``cal_data`` (when ``.safetensors``).
    2. Optional sidecar JSON at ``<cal_path>.multimodal.json`` (or stem + ``.multimodal.json``)
       with ``image_token_id``, ``alpha_vis``, ``visual_masks`` / ``rows``.
    3. Optional ``image_token_id`` token matching on ``cal_rows``.
    4. Optional ``multimodal_batches`` (with optional ``processor``).

    Returns ``(row_weights_list_or_None, meta_dict)``.
    """
    n_rows = len(cal_rows)
    if n_rows == 0:
        return None, {}

    row_lens = [int(r.numel()) for r in cal_rows]
    weights: list[torch.Tensor] = [torch.ones((ln,), dtype=torch.float32) for ln in row_lens]
    any_modified = False
    meta: dict[str, Any] = {
        "has_token_weights": False,
        "sidecar_path": None,
        "visual_tokens": 0,
        "alpha_vis": float(alpha_vis),
    }

    eff_alpha = float(alpha_vis)
    eff_img_tok_id = image_token_id

    if cal_data is not None:
        cp = Path(cal_data)
        if cp.is_file() and cp.suffix == ".safetensors":
            try:
                from safetensors import safe_open

                with safe_open(str(cp), framework="pt", device="cpu") as f:
                    if "token_weights" in set(f.keys()):
                        tw_raw = f.get_tensor("token_weights").detach().to(torch.float32)
                        if tw_raw.ndim == 2:
                            for i in range(min(n_rows, int(tw_raw.shape[0]))):
                                ln = row_lens[i]
                                sl = tw_raw[i, :ln].clamp(min=0.0)
                                weights[i][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
                        elif tw_raw.ndim == 1 and n_rows == 1:
                            sl = tw_raw[: row_lens[0]].clamp(min=0.0)
                            weights[0][: sl.numel()].copy_(sl)
                            any_modified = True
                            meta["has_token_weights"] = True
            except Exception as exc:
                # Dummy/non-safetensors files in offline unit tests fall back cleanly.
                if exc.__class__.__name__ != "SafetensorError" and not isinstance(
                    exc, (OSError, ValueError, RuntimeError, KeyError, TypeError)
                ):
                    raise

        sidecar_candidates = [
            Path(f"{cp}.multimodal.json"),
            cp.with_suffix(".multimodal.json"),
        ]
        sidecar_path = next((p for p in sidecar_candidates if p.is_file()), None)
        if sidecar_path is not None:
            meta["sidecar_path"] = str(sidecar_path)
            data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if "alpha_vis" in data and data["alpha_vis"] is not None:
                    eff_alpha = float(data["alpha_vis"])
                    meta["alpha_vis"] = eff_alpha
                if eff_img_tok_id is None and data.get("image_token_id") is not None:
                    eff_img_tok_id = int(data["image_token_id"])
                vm_list = data.get("visual_masks")
                if isinstance(vm_list, list):
                    for i in range(min(n_rows, len(vm_list))):
                        entry = vm_list[i]
                        if not entry:
                            continue
                        ln = row_lens[i]
                        mask = torch.zeros((ln,), dtype=torch.bool)
                        if isinstance(entry, list) and entry and isinstance(entry[0], list):
                            for span in entry:
                                if len(span) == 2:
                                    s0 = max(0, int(span[0]))
                                    s1 = min(ln, int(span[1]))
                                    if s1 > s0:
                                        mask[s0:s1] = True
                        else:
                            mv = torch.as_tensor(entry, dtype=torch.bool).reshape(-1)[:ln]
                            mask[: mv.numel()] = mv
                        if bool(mask.any()):
                            weights[i] = torch.where(mask, weights[i] * eff_alpha, weights[i])
                            meta["visual_tokens"] += int(mask.sum().item())
                            any_modified = True
                rows_info = data.get("rows")
                if isinstance(rows_info, list):
                    for i in range(min(n_rows, len(rows_info))):
                        ri = rows_info[i]
                        if not isinstance(ri, dict):
                            continue
                        ln = row_lens[i]
                        if ri.get("token_weights") is not None:
                            rw = torch.as_tensor(ri["token_weights"], dtype=torch.float32).reshape(
                                -1
                            )[:ln]
                            weights[i][: rw.numel()].copy_(rw.clamp(min=0.0))
                            any_modified = True
                            meta["has_token_weights"] = True
                        if ri.get("visual_mask") is not None:
                            mv = torch.as_tensor(ri["visual_mask"], dtype=torch.bool).reshape(-1)[
                                :ln
                            ]
                            if bool(mv.any()):
                                weights[i][: mv.numel()] = torch.where(
                                    mv,
                                    weights[i][: mv.numel()] * eff_alpha,
                                    weights[i][: mv.numel()],
                                )
                                meta["visual_tokens"] += int(mv.sum().item())
                                any_modified = True

    if eff_img_tok_id is not None:
        tid = int(eff_img_tok_id)
        for i, row in enumerate(cal_rows):
            flat = row.reshape(-1)
            vis = flat == tid
            if bool(vis.any()):
                weights[i] = torch.where(vis, weights[i] * eff_alpha, weights[i])
                meta["visual_tokens"] += int(vis.sum().item())
                any_modified = True

    if multimodal_batches is not None:
        mm_seq = list(multimodal_batches)
        for i in range(min(n_rows, len(mm_seq))):
            raw = mm_seq[i]
            if processor is not None and not isinstance(raw, dict) and callable(processor):
                raw = processor(raw, return_tensors="pt")
            if isinstance(raw, dict):
                ln = row_lens[i]
                for vm_key in ("visual_mask", "image_mask", "vision_mask"):
                    if vm_key in raw and raw[vm_key] is not None:
                        mv = torch.as_tensor(raw[vm_key], dtype=torch.bool).reshape(-1)[:ln]
                        if bool(mv.any()):
                            weights[i][: mv.numel()] = torch.where(
                                mv, weights[i][: mv.numel()] * eff_alpha, weights[i][: mv.numel()]
                            )
                            meta["visual_tokens"] += int(mv.sum().item())
                            any_modified = True
                        break

    if not any_modified:
        return None, {}
    return weights, meta


def _apply_row_token_weight_scale(
    grad_2d: torch.Tensor,
    row_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Scale 2D token vectors ``[T, D]`` by ``sqrt(w_t)`` so ``g.T @ g`` scales linearly by ``w_t``."""
    if row_weight is None:
        return grad_2d
    n_tok = int(grad_2d.shape[0])
    w = row_weight.detach().to(device=grad_2d.device, dtype=torch.float32).reshape(-1)
    if w.numel() == 0:
        return grad_2d
    if w.numel() != n_tok:
        if w.numel() > n_tok:
            w = w[:n_tok]
        else:
            pad = torch.ones((n_tok - w.numel(),), device=w.device, dtype=w.dtype)
            w = torch.cat([w, pad], dim=0)
    scale = torch.sqrt(w.clamp(min=0.0)).to(dtype=grad_2d.dtype).unsqueeze(-1)
    return grad_2d * scale


def _fallback_slice_8k_rows(
    cal_rows: list[torch.Tensor],
    row_weights: list[torch.Tensor] | None = None,
    *,
    split_threshold: int = 4096,
    start_idx: int = 0,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, int]:
    """Slice rows longer than ``split_threshold`` into 50% 2K (2048) / 50% 4K (4096) chunks."""
    out_rows: list[torch.Tensor] = list(cal_rows[:start_idx])
    out_w: list[torch.Tensor] | None = (
        list(row_weights[:start_idx]) if row_weights is not None else None
    )
    long_seen = 0
    for idx in range(start_idx, len(cal_rows)):
        row = cal_rows[idx]
        rw = row_weights[idx] if (row_weights is not None and idx < len(row_weights)) else None
        seq_len = int(row.shape[-1])
        if seq_len <= int(split_threshold):
            out_rows.append(row)
            if out_w is not None and rw is not None:
                out_w.append(rw)
            continue
        # Alternate 2048 and 4096 across long rows for deterministic 50% 2K / 50% 4K split.
        chunk_len = 2048 if (long_seen % 2 == 0) else 4096
        long_seen += 1
        for s0 in range(0, seq_len, chunk_len):
            s1 = min(seq_len, s0 + chunk_len)
            if s1 - s0 < 16 and s0 > 0:
                continue
            out_rows.append(row[..., s0:s1].contiguous())
            if out_w is not None and rw is not None:
                out_w.append(rw[s0:s1].contiguous())
    return out_rows, out_w, long_seen


def _detect_total_ram_bytes() -> int:
    """Detect total physical host RAM in bytes from /proc/meminfo or sysconf."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
        except OSError:
            pass  # ignore: optional OS memory info probe fallback
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        pass  # ignore: optional OS memory info probe fallback
    return _detect_available_ram_bytes()
