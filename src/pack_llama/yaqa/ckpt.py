"""Atomic raw-safetensors partial checkpoints with blake2b verification and async writer."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

_PARTIAL_CKPT_VERSION = 1


def _yaqa_partial_ckpt_path(out_path: Path, pass_idx: int) -> Path:
    """Return the per-pass partial checkpoint path inside `out_path`."""
    return out_path / f"_yaqa_partial_pass{int(pass_idx)}.pt"


def _hash_cal_rows(cal_rows: list[torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest of calibration row shapes, dtypes, and token IDs."""
    h = hashlib.sha256()
    h.update(f"count={len(cal_rows)}|".encode("ascii"))
    for row in cal_rows:
        t = row.detach().cpu().contiguous()
        h.update(f"{tuple(t.shape)}:{t.dtype}:".encode("ascii"))
        if t.numel() > 0:
            try:
                raw = t.view(torch.uint8).numpy().tobytes()
            except Exception:
                raw = bytes(t.reshape(-1).view(torch.uint8).tolist())
            h.update(raw)
        h.update(b";")
    return h.hexdigest()


def _hash_targets(target_dims: dict[str, int]) -> str:
    """Compute a deterministic SHA-256 digest of sorted `(key, out_features)` targets."""
    h = hashlib.sha256()
    for key in sorted(target_dims.keys()):
        h.update(f"{key}:{int(target_dims[key])}\n".encode())
    return h.hexdigest()


def _hash_moe_blocks(moe_blocks: list[tuple[str, int, Any]]) -> str:
    """Compute a deterministic SHA-256 digest of active MoE `(prefix, layer_idx)` blocks."""
    if not moe_blocks:
        return ""
    h = hashlib.sha256()
    for pref, l_idx, _mod in sorted(moe_blocks, key=lambda item: (int(item[1]), str(item[0]))):
        h.update(f"{pref}:{int(l_idx)}\n".encode())
    return h.hexdigest()


def _build_partial_ckpt_meta(
    *,
    model_dir: str | Path,
    rows: int,
    seqlen: int,
    cal_hash: str,
    samples: int,
    temperature: float,
    seed: int,
    tf32: bool,
    targets_hash: str,
    moe_layers_hash: str,
    expert_gateup_full_hout: bool,
    pass_index: int,
    total_passes: int,
) -> dict[str, Any]:
    """Build the validation metadata dictionary stored alongside a partial checkpoint."""
    try:
        resolved_model_dir = str(Path(model_dir).resolve())
    except OSError:
        resolved_model_dir = str(model_dir)
    return {
        "version": _PARTIAL_CKPT_VERSION,
        "model_dir": resolved_model_dir,
        "rows": int(rows),
        "seqlen": int(seqlen),
        "cal_hash": str(cal_hash),
        "samples": int(samples),
        "temperature": float(temperature),
        "seed": int(seed),
        "tf32": bool(tf32),
        "targets_hash": str(targets_hash),
        "moe_layers_hash": str(moe_layers_hash),
        "expert_gateup_full_hout": bool(expert_gateup_full_hout),
        "pass_index": int(pass_index),
        "total_passes": int(total_passes),
    }


def _cleanup_partial_ckpt(ckpt_path: Path) -> None:
    """Best-effort removal of a partial checkpoint file."""
    try:
        if ckpt_path.exists():
            ckpt_path.unlink()
    except OSError as exc:
        print(
            f" -- [yaqa_fast] Warning: failed to remove partial checkpoint {ckpt_path}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_tensor(
    t: Any,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    nonneg: bool = False,
) -> bool:
    if not (isinstance(t, torch.Tensor) and t.dtype == dtype and tuple(t.shape) == shape):
        return False
    return bool((t >= 0).all().item()) if nonneg else bool(torch.isfinite(t).all().item())


def _should_save_partial_ckpt(
    rows_done: int,
    total_rows: int,
    last_ckpt_rows: int,
    elapsed_since_ckpt_s: float,
    *,
    ckpt_every_rows: int = 32,
    ckpt_min_interval_s: float = 300.0,
) -> bool:
    """Decide whether to write `_yaqa_partial_pass{N}.pt` after a flush."""
    if rows_done >= total_rows:
        return False
    if total_rows <= 16:
        return True
    if rows_done - last_ckpt_rows >= max(1, int(ckpt_every_rows)):
        return True
    return elapsed_since_ckpt_s >= max(0.0, float(ckpt_min_interval_s))


_PARTIAL_CKPT_RAW_VERSION = 2
_PARTIAL_CKPT_FORMAT = "raw_safetensors"


def _sync_ckpt_enabled() -> bool:
    """Return True when legacy synchronous torch.save partial checkpoints are requested."""
    return os.environ.get("PACK_LLAMA_YAQA_SYNC_CKPT", "0") == "1"


def _tensor_blake2b_hex(t: torch.Tensor) -> str:
    """Compute a deterministic 16-byte blake2b hex digest over a CPU tensor's raw bytes."""
    tc = t.detach().cpu().contiguous()
    if tc.numel() == 0:
        return hashlib.blake2b(b"", digest_size=16).hexdigest()
    u8 = tc.view(torch.uint8)
    try:
        mv = memoryview(u8.numpy())
        return hashlib.blake2b(mv, digest_size=16).hexdigest()
    except Exception:
        return hashlib.blake2b(bytes(u8.reshape(-1).tolist()), digest_size=16).hexdigest()


def _save_partial_ckpt_legacy(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Legacy synchronous pickle checkpoint writer (rollback via PACK_LLAMA_YAQA_SYNC_CKPT=1)."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.parent / f"{ckpt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, ckpt_path)
        return True
    except BaseException as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            print(
                f" -- [yaqa_fast] Warning: failed to save partial checkpoint {ckpt_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        raise


def _save_partial_ckpt_raw(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Atomically write a raw safetensors partial checkpoint with blake2b integrity metadata."""
    from safetensors.torch import save_file

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.parent / f"{ckpt_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        hp = payload.get("hout_packed") or {}
        hd = payload.get("hout_diag") or {}
        tc = payload.get("tok_counts") or {}
        tws = payload.get("tok_weight_sums") or {}
        meta = payload.get("meta") or {}
        moe_raw = payload.get("moe_accum")

        tensors: dict[str, torch.Tensor] = {}
        digests: dict[str, str] = {}
        key_list = sorted(hp.keys())
        key_index: dict[str, str] = {}

        for idx, key in enumerate(key_list):
            sid = str(idx)
            key_index[key] = sid
            hp_t = hp[key].detach().cpu().contiguous()
            hp_name = f"hp.{sid}"
            tensors[hp_name] = hp_t
            digests[hp_name] = _tensor_blake2b_hex(hp_t)
            if key in hd:
                hd_t = hd[key].detach().cpu().contiguous()
                hd_name = f"hd.{sid}"
                tensors[hd_name] = hd_t
                digests[hd_name] = _tensor_blake2b_hex(hd_t)

        # Preserve any extra keys present only in hd (so loader validation catches mismatch cleanly).
        extra_hd_keys: dict[str, str] = {}
        for idx, key in enumerate(sorted(set(hd.keys()) - set(hp.keys()))):
            hd_name = f"hd_extra.{idx}"
            hd_t = hd[key].detach().cpu().contiguous()
            tensors[hd_name] = hd_t
            digests[hd_name] = _tensor_blake2b_hex(hd_t)
            extra_hd_keys[key] = hd_name

        moe_manifest: dict[str, Any] | None = None
        if moe_raw is not None and isinstance(moe_raw, dict):
            moe_manifest = {}
            for l_idx, (pref, st) in sorted(moe_raw.items(), key=lambda kv: int(kv[0])):
                l_str = str(int(l_idx))
                entry_meta: dict[str, Any] = {
                    "prefix": str(pref),
                    "num_experts": int(st["num_experts"]),
                    "hidden_size": int(st["hidden_size"]),
                    "intermediate_size": int(st["intermediate_size"]),
                    "full_gateup": bool(st["full_gateup"]),
                    "down_tokens": int(st["down_tokens"]),
                    "tensors": {},
                }
                for tk_name in ("down_packed", "down_diag", "gate_diag", "up_diag", "counts"):
                    t_val = st.get(tk_name)
                    if isinstance(t_val, torch.Tensor):
                        s_key = f"moe.{l_str}.{tk_name}"
                        t_cpu = t_val.detach().cpu().contiguous()
                        tensors[s_key] = t_cpu
                        digests[s_key] = _tensor_blake2b_hex(t_cpu)
                        entry_meta["tensors"][tk_name] = s_key
                for opt_name in ("gate_hout", "up_hout"):
                    t_val = st.get(opt_name)
                    if isinstance(t_val, torch.Tensor):
                        s_key = f"moe.{l_str}.{opt_name}"
                        t_cpu = t_val.detach().cpu().contiguous()
                        tensors[s_key] = t_cpu
                        digests[s_key] = _tensor_blake2b_hex(t_cpu)
                        entry_meta["tensors"][opt_name] = s_key
                moe_manifest[l_str] = entry_meta

        lm_head_diag_t = payload.get("lm_head_diag")
        lm_head_w_sum = payload.get("lm_head_w_sum")
        if isinstance(lm_head_diag_t, torch.Tensor):
            lm_cpu = lm_head_diag_t.detach().cpu().contiguous()
            tensors["lm_head_diag"] = lm_cpu
            digests["lm_head_diag"] = _tensor_blake2b_hex(lm_cpu)

        hhz_raw = payload.get("hin_hz_packed") or {}
        hhz_index: dict[str, str] = {}
        if isinstance(hhz_raw, dict):
            for idx, key in enumerate(sorted(hhz_raw.keys())):
                t_val = hhz_raw[key]
                if isinstance(t_val, torch.Tensor) and t_val.numel() > 0:
                    hhz_name = f"hhz.{idx}"
                    t_cpu = t_val.detach().cpu().contiguous()
                    tensors[hhz_name] = t_cpu
                    digests[hhz_name] = _tensor_blake2b_hex(t_cpu)
                    hhz_index[str(key)] = hhz_name

        hhzd_raw = payload.get("hin_hz_diag") or {}
        hhzd_index: dict[str, str] = {}
        if isinstance(hhzd_raw, dict):
            for idx, key in enumerate(sorted(hhzd_raw.keys())):
                t_val = hhzd_raw[key]
                if isinstance(t_val, torch.Tensor) and t_val.numel() > 0:
                    hhzd_name = f"hhzd.{idx}"
                    t_cpu = t_val.detach().cpu().contiguous()
                    tensors[hhzd_name] = t_cpu
                    digests[hhzd_name] = _tensor_blake2b_hex(t_cpu)
                    hhzd_index[str(key)] = hhzd_name

        # Ensure safetensors always has a valid metadata manifest even when target dict is empty.
        manifest: dict[str, Any] = {
            "version": _PARTIAL_CKPT_RAW_VERSION,
            "meta": meta,
            "key_index": key_index,
            "extra_hd_keys": extra_hd_keys,
            "hhz_index": hhz_index,
            "hhzd_index": hhzd_index,
            "tok_counts": {str(k): tc[k] for k in sorted(tc.keys())},
            "tok_weight_sums": {str(k): float(tws[k]) for k in sorted(tws.keys())},
            "moe_accum": moe_manifest,
            "lm_head_w_sum": float(lm_head_w_sum) if lm_head_w_sum is not None else None,
            "digests": digests,
        }
        manifest_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
        manifest_digest = hashlib.blake2b(manifest_json.encode("utf-8"), digest_size=16).hexdigest()
        sf_meta = {
            "yaqa_partial_format": _PARTIAL_CKPT_FORMAT,
            "yaqa_partial_version": str(_PARTIAL_CKPT_RAW_VERSION),
            "yaqa_partial_manifest": manifest_json,
            "yaqa_partial_manifest_digest": manifest_digest,
        }
        save_file(tensors, str(tmp), metadata=sf_meta)
        os.replace(tmp, ckpt_path)
        return True
    except BaseException as exc:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            print(
                f" -- [yaqa_fast] Warning: failed to save partial checkpoint {ckpt_path}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        raise


def _save_partial_ckpt(ckpt_path: Path, payload: dict[str, Any]) -> bool:
    """Atomically write a partial checkpoint (raw safetensors default; legacy pickle on rollback)."""
    if _sync_ckpt_enabled():
        return _save_partial_ckpt_legacy(ckpt_path, payload)
    return _save_partial_ckpt_raw(ckpt_path, payload)


_DEFAULT_SAVE_PARTIAL_CKPT = _save_partial_ckpt


class _AsyncPartialCkptWriter:
    """Background double-buffered partial checkpoint writer with atomic os.replace semantics.

    Alternates between two pre-allocated CPU snapshot slots so copying the next snapshot
    overlaps with background disk I/O without mutating in-flight tensors. Falls back to
    synchronous writes when `PACK_LLAMA_YAQA_SYNC_CKPT=1` or when `force_sync=True`.
    """

    def __init__(
        self,
        save_fn: Callable[[Path, dict[str, Any]], bool] | None = None,
        *,
        force_sync: bool = False,
    ) -> None:
        self._save_fn = _save_partial_ckpt if save_fn is None else save_fn
        self._force_sync = bool(force_sync)
        self._slots: list[dict[str, Any]] = [{}, {}]
        self._slot_idx = 0
        self._executor: ThreadPoolExecutor | None = None
        self._in_flight: Future[bool] | None = None
        self._lock = threading.Lock()
        self._submitted = 0
        self._completed = 0
        self._failed = 0
        self._sync_writes = 0
        self._slot_allocs = 0
        self._slot_reuses = 0

    def _copy_tensor_into(
        self, cache: dict[str, torch.Tensor], key: str, src: torch.Tensor
    ) -> torch.Tensor:
        dst = cache.get(key)
        if (
            dst is not None
            and dst.device.type == "cpu"
            and dst.dtype == src.dtype
            and dst.shape == src.shape
        ):
            dst.copy_(src, non_blocking=False)
            self._slot_reuses += 1
            return dst
        new_buf = torch.empty(src.shape, dtype=src.dtype, device="cpu")
        new_buf.copy_(src, non_blocking=False)
        cache[key] = new_buf
        self._slot_allocs += 1
        return new_buf

    def _snapshot_payload(self, slot: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        hp_cache: dict[str, torch.Tensor] = slot.setdefault("hp", {})
        hd_cache: dict[str, torch.Tensor] = slot.setdefault("hd", {})
        moe_cache: dict[str, torch.Tensor] = slot.setdefault("moe", {})

        hp_snap = {
            k: self._copy_tensor_into(hp_cache, k, v)
            for k, v in (payload.get("hout_packed") or {}).items()
        }
        hd_snap = {
            k: self._copy_tensor_into(hd_cache, k, v)
            for k, v in (payload.get("hout_diag") or {}).items()
        }
        tc_snap = dict(payload.get("tok_counts") or {})
        tws_snap = dict(payload.get("tok_weight_sums") or {})
        meta_snap = dict(payload.get("meta") or {})
        snap: dict[str, Any] = {
            "meta": meta_snap,
            "hout_packed": hp_snap,
            "hout_diag": hd_snap,
            "tok_counts": tc_snap,
            "tok_weight_sums": tws_snap,
        }
        moe_raw = payload.get("moe_accum")
        if moe_raw is not None:
            moe_snap: dict[int, tuple[str, dict[str, Any]]] = {}
            for l_idx, (pref, st) in moe_raw.items():
                st_copy: dict[str, Any] = {}
                for sk, sv in st.items():
                    if isinstance(sv, torch.Tensor):
                        st_copy[sk] = self._copy_tensor_into(moe_cache, f"{l_idx}.{sk}", sv)
                    else:
                        st_copy[sk] = sv
                moe_snap[int(l_idx)] = (str(pref), st_copy)
            snap["moe_accum"] = moe_snap
        lm_diag_raw = payload.get("lm_head_diag")
        if isinstance(lm_diag_raw, torch.Tensor):
            snap["lm_head_diag"] = self._copy_tensor_into(hd_cache, "__lm_head_diag__", lm_diag_raw)
        if payload.get("lm_head_w_sum") is not None:
            snap["lm_head_w_sum"] = float(payload["lm_head_w_sum"])
        hhz_raw = payload.get("hin_hz_packed")
        if isinstance(hhz_raw, dict) and hhz_raw:
            snap["hin_hz_packed"] = {
                k: self._copy_tensor_into(hp_cache, f"__hhz__.{k}", v)
                for k, v in hhz_raw.items()
                if isinstance(v, torch.Tensor) and v.numel() > 0
            }
        hhzd_raw = payload.get("hin_hz_diag")
        if isinstance(hhzd_raw, dict) and hhzd_raw:
            snap["hin_hz_diag"] = {
                k: self._copy_tensor_into(hd_cache, f"__hhzd__.{k}", v)
                for k, v in hhzd_raw.items()
                if isinstance(v, torch.Tensor) and v.numel() > 0
            }
        return snap

    def _reap_locked(self) -> bool:
        if self._in_flight is None:
            return True
        fut = self._in_flight
        self._in_flight = None
        try:
            ok = bool(fut.result())
        except Exception as exc:
            self._failed += 1
            print(
                f" -- [yaqa_fast] Warning: async partial checkpoint failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False
        if ok:
            self._completed += 1
        else:
            self._failed += 1
        return ok

    def submit(self, ckpt_path: Path, payload: dict[str, Any]) -> bool:
        """Enqueue a double-buffered background checkpoint write (or run synchronously if configured)."""
        if self._force_sync or _sync_ckpt_enabled():
            self.wait()
            with self._lock:
                self._submitted += 1
                self._sync_writes += 1
            ok = bool(self._save_fn(ckpt_path, payload))
            with self._lock:
                if ok:
                    self._completed += 1
                else:
                    self._failed += 1
            return ok

        # Snapshot into the currently inactive slot BEFORE waiting on the prior in-flight write,
        # overlapping memory copy with disk I/O while keeping both slots race-free.
        with self._lock:
            slot = self._slots[self._slot_idx]
            self._slot_idx = 1 - self._slot_idx
            snap = self._snapshot_payload(slot, payload)
            self._reap_locked()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yaqa-ckpt")
            self._submitted += 1
            self._in_flight = self._executor.submit(self._save_fn, ckpt_path, snap)
        return True

    def wait(self) -> bool:
        """Wait for any in-flight background checkpoint write to complete."""
        with self._lock:
            return self._reap_locked()

    def close(self) -> bool:
        """Flush any in-flight write, shut down the worker thread, and release double buffers."""
        ok = self.wait()
        with self._lock:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            self._slots = [{}, {}]
        return ok

    def stats(self) -> dict[str, int]:
        """Return writer counters."""
        with self._lock:
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "failed": self._failed,
                "sync_writes": self._sync_writes,
                "slot_allocs": self._slot_allocs,
                "slot_reuses": self._slot_reuses,
            }


def _validate_moe_accum_payload(
    moe_raw: Any,
    *,
    expected_moe_layers: set[int],
    expert_gateup_full_hout: bool,
) -> dict[int, tuple[str, dict[str, Any]]] | None:
    """Validate deserialized `moe_accum` payload before resuming."""
    if not isinstance(moe_raw, dict):
        return None
    validated: dict[int, tuple[str, dict[str, Any]]] = {}
    for l_idx_raw, entry in moe_raw.items():
        if not _is_strict_int(l_idx_raw) or l_idx_raw not in expected_moe_layers:
            return None
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            return None
        pref, state = entry
        if not isinstance(pref, str) or not isinstance(state, dict):
            return None
        try:
            n_exp = int(state["num_experts"])
            hidden = int(state["hidden_size"])
            inter = int(state["intermediate_size"])
            full_gu = bool(state["full_gateup"])
            down_tokens = int(state["down_tokens"])
        except (KeyError, TypeError, ValueError):
            return None
        if n_exp <= 0 or hidden <= 0 or inter <= 0 or down_tokens < 0:
            return None
        if full_gu != bool(expert_gateup_full_hout and inter <= 512):
            return None
        specs = (
            ("down_packed", torch.float32, (hidden * (hidden + 1) // 2,), False),
            ("down_diag", torch.float32, (hidden,), False),
            ("gate_diag", torch.float32, (n_exp, inter), False),
            ("up_diag", torch.float32, (n_exp, inter), False),
            ("counts", torch.long, (n_exp,), True),
        )
        if not all(_is_valid_tensor(state.get(k), dt, shp, nonneg=nn) for k, dt, shp, nn in specs):
            return None
        gh, uh = state.get("gate_hout"), state.get("up_hout")
        if full_gu:
            if not all(
                _is_valid_tensor(mat, torch.float32, (n_exp, inter, inter)) for mat in (gh, uh)
            ):
                return None
        elif gh is not None or uh is not None:
            return None
        validated[l_idx_raw] = (pref, state)
    return validated


def _sniff_ckpt_format(ckpt_path: Path) -> str:
    """Sniff whether `ckpt_path` is raw safetensors, legacy torch/pickle, or corrupt."""
    try:
        file_size = ckpt_path.stat().st_size
        if file_size < 2:
            return "corrupt"
        with open(ckpt_path, "rb") as f:
            head = f.read(16)
    except OSError:
        return "corrupt"
    if len(head) >= 9:
        hdr_len = struct.unpack("<Q", head[:8])[0]
        if 2 <= hdr_len < file_size and head[8:9] == b"{":
            return "raw_safetensors"
    if head.startswith(b"PK\x03\x04") or head[:1] == b"\x80":
        return "legacy_pt"
    return "corrupt"


def _load_partial_ckpt_raw(ckpt_path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Load and blake2b-verify a raw safetensors partial checkpoint."""
    from safetensors import safe_open

    try:
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            sf_meta = f.metadata() or {}
            if sf_meta.get("yaqa_partial_format") != _PARTIAL_CKPT_FORMAT:
                return None, "invalid raw checkpoint format tag"
            manifest_json = sf_meta.get("yaqa_partial_manifest", "")
            manifest_digest = sf_meta.get("yaqa_partial_manifest_digest", "")
            if not manifest_json or not manifest_digest:
                return None, "missing manifest or manifest digest"
            actual_md = hashlib.blake2b(manifest_json.encode("utf-8"), digest_size=16).hexdigest()
            if actual_md != manifest_digest:
                return None, "manifest integrity digest mismatch"
            manifest = json.loads(manifest_json)
            if not isinstance(manifest, dict):
                return None, "manifest is not a dict"
            digests = manifest.get("digests")
            if not isinstance(digests, dict):
                return None, "missing tensor digests map"

            file_keys = set(f.keys())
            if file_keys != set(digests.keys()):
                return None, "tensor key set does not match manifest digests"

            loaded_tensors: dict[str, torch.Tensor] = {}
            for t_name in file_keys:
                t_val = f.get_tensor(t_name)
                if _tensor_blake2b_hex(t_val) != digests[t_name]:
                    return None, f"integrity digest mismatch for tensor {t_name}"
                loaded_tensors[t_name] = t_val

        key_index = manifest.get("key_index")
        extra_hd_keys = manifest.get("extra_hd_keys") or {}
        tok_counts = manifest.get("tok_counts")
        tok_weight_sums = manifest.get("tok_weight_sums") or {}
        meta = manifest.get("meta")
        if not (
            isinstance(key_index, dict)
            and isinstance(tok_counts, dict)
            and isinstance(tok_weight_sums, dict)
            and isinstance(meta, dict)
        ):
            return None, "incomplete manifest fields"

        hp: dict[str, torch.Tensor] = {}
        hd: dict[str, torch.Tensor] = {}
        for orig_key, sid in key_index.items():
            hp_name = f"hp.{sid}"
            if hp_name in loaded_tensors:
                hp[orig_key] = loaded_tensors[hp_name]
            hd_name = f"hd.{sid}"
            if hd_name in loaded_tensors:
                hd[orig_key] = loaded_tensors[hd_name]
        for orig_key, hd_name in extra_hd_keys.items():
            if hd_name in loaded_tensors:
                hd[orig_key] = loaded_tensors[hd_name]

        hhz_index = manifest.get("hhz_index") or {}
        hhz: dict[str, torch.Tensor] = {}
        if isinstance(hhz_index, dict):
            for orig_key, hhz_name in hhz_index.items():
                if hhz_name in loaded_tensors:
                    hhz[orig_key] = loaded_tensors[hhz_name]

        hhzd_index = manifest.get("hhzd_index") or {}
        hhzd: dict[str, torch.Tensor] = {}
        if isinstance(hhzd_index, dict):
            for orig_key, hhzd_name in hhzd_index.items():
                if hhzd_name in loaded_tensors:
                    hhzd[orig_key] = loaded_tensors[hhzd_name]

        payload: dict[str, Any] = {
            "meta": meta,
            "hout_packed": hp,
            "hout_diag": hd,
            "tok_counts": tok_counts,
            "tok_weight_sums": tok_weight_sums,
            "moe_accum": None,
            "lm_head_diag": loaded_tensors.get("lm_head_diag"),
            "lm_head_w_sum": manifest.get("lm_head_w_sum"),
            "hin_hz_packed": hhz,
            "hin_hz_diag": hhzd,
        }
        moe_manifest = manifest.get("moe_accum")
        if moe_manifest is not None:
            if not isinstance(moe_manifest, dict):
                return None, "invalid moe_accum manifest"
            moe_out: dict[int, tuple[str, dict[str, Any]]] = {}
            for l_str, entry in moe_manifest.items():
                l_idx = int(l_str)
                t_map = entry.get("tensors") or {}
                st: dict[str, Any] = {
                    "num_experts": int(entry["num_experts"]),
                    "hidden_size": int(entry["hidden_size"]),
                    "intermediate_size": int(entry["intermediate_size"]),
                    "full_gateup": bool(entry["full_gateup"]),
                    "down_tokens": int(entry["down_tokens"]),
                    "gate_hout": None,
                    "up_hout": None,
                }
                for st_key, s_key in t_map.items():
                    st[st_key] = loaded_tensors[s_key]
                moe_out[l_idx] = (str(entry["prefix"]), st)
            payload["moe_accum"] = moe_out
        return payload, None
    except Exception as exc:
        return None, f"raw load error: {type(exc).__name__}: {exc}"


def _load_partial_ckpt(
    ckpt_path: Path,
    expected_meta: dict[str, Any],
    expected_dims: dict[str, int],
    *,
    expected_moe_layers: set[int] | None = None,
) -> dict[str, Any] | None:
    """Load and validate a partial checkpoint, discarding corrupted or mismatched files with a warning."""
    if not ckpt_path.is_file():
        return None

    def _discard(reason: str) -> None:
        print(
            f" -- [yaqa_fast] Warning: ignoring partial checkpoint {ckpt_path.name} ({reason}); "
            "starting pass from row 0",
            file=sys.stderr,
            flush=True,
        )
        _cleanup_partial_ckpt(ckpt_path)

    fmt = _sniff_ckpt_format(ckpt_path)
    if fmt == "raw_safetensors":
        payload, err = _load_partial_ckpt_raw(ckpt_path)
        if err is not None or payload is None:
            _discard(err or "raw checkpoint integrity failure")
            return None
    elif fmt == "legacy_pt":
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            _discard(f"load error: {type(exc).__name__}: {exc}")
            return None
    else:
        _discard("load error: unrecognized or corrupt checkpoint header")
        return None

    if not isinstance(payload, dict):
        _discard("payload is not a dict")
        return None
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        _discard("missing metadata dict")
        return None

    for field, exp_val in expected_meta.items():
        if field not in meta or meta[field] != exp_val:
            _discard(f"mismatch on {field}: ckpt={meta.get(field)!r} expected={exp_val!r}")
            return None

    completed_rows = meta.get("completed_rows")
    if (
        not _is_strict_int(completed_rows)
        or not isinstance(completed_rows, int)
        or completed_rows <= 0
        or completed_rows >= int(expected_meta["rows"])
    ):
        _discard(f"invalid completed_rows={completed_rows!r} for rows={expected_meta['rows']!r}")
        return None

    hp, hd, tc = payload.get("hout_packed"), payload.get("hout_diag"), payload.get("tok_counts")
    tws_raw = payload.get("tok_weight_sums")
    if not (isinstance(hp, dict) and isinstance(hd, dict) and isinstance(tc, dict)):
        _discard("missing accumulator dicts")
        return None
    if tws_raw is None:
        tws: dict[str, float] = {}
    elif isinstance(tws_raw, dict):
        tws = {}
        for k, v in tws_raw.items():
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(float(v))
                or float(v) < 0.0
            ):
                _discard(f"invalid tok_weight_sums value for {k}: {v!r}")
                return None
            tws[str(k)] = float(v)
    else:
        _discard("invalid tok_weight_sums container")
        return None

    exp_keys = set(expected_dims.keys())
    if set(hp.keys()) != exp_keys or set(hd.keys()) != exp_keys or set(tc.keys()) != exp_keys:
        _discard("accumulator key set mismatch")
        return None

    for key, n in expected_dims.items():
        if not _is_valid_tensor(hp[key], torch.float32, (n * (n + 1) // 2,)):
            _discard(f"invalid hout_packed tensor for {key}")
            return None
        if not _is_valid_tensor(hd[key], torch.float32, (n,)):
            _discard(f"invalid hout_diag tensor for {key}")
            return None
        if not _is_strict_int(tc[key]) or tc[key] < 0:
            _discard(f"invalid tok_counts value for {key}: {tc[key]!r}")
            return None

    result: dict[str, Any] = {
        "meta": meta,
        "completed_rows": completed_rows,
        "hout_packed": hp,
        "hout_diag": hd,
        "tok_counts": tc,
        "tok_weight_sums": tws,
        "moe_accum": None,
        "lm_head_diag": payload.get("lm_head_diag"),
        "lm_head_w_sum": payload.get("lm_head_w_sum"),
        "hin_hz_packed": payload.get("hin_hz_packed") or {},
        "hin_hz_diag": payload.get("hin_hz_diag") or {},
    }
    if expected_moe_layers:
        if payload.get("moe_accum") is None:
            _discard("missing moe_accum payload for active MoE layers")
            return None
        moe_valid = _validate_moe_accum_payload(
            payload["moe_accum"],
            expected_moe_layers=expected_moe_layers,
            expert_gateup_full_hout=bool(expected_meta["expert_gateup_full_hout"]),
        )
        if moe_valid is None:
            _discard("invalid moe_accum payload")
            return None
        result["moe_accum"] = moe_valid
    return result
