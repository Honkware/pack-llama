"""Resumable stage boundaries, immutable snapshot handoff, receipts, and JSONL telemetry."""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_COPY_ALWAYS_NAMES = frozenset(
    {
        "config.json",
        "quantization_config.json",
        "stage_receipt.json",
        "pack_llama_config.yaml",
        "SHA256.json",
    }
)


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class JsonlTelemetrySink:
    """Thread-safe atomic line writer emitting JSONL telemetry records."""

    def __init__(self, path: Path | str | None) -> None:
        self.path: Path | None = Path(path).expanduser() if path is not None else None
        self._lock = threading.Lock()

    def _write_record(self, record: dict[str, Any]) -> dict[str, Any]:
        payload = dict(record)
        payload.setdefault("ts", _utc_iso_now())
        if self.path is None:
            return payload
        line = (json.dumps(payload, default=str, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        return payload

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Emit one structured telemetry event with UTC ISO timestamp."""
        return self._write_record({"ts": _utc_iso_now(), "event": str(event), **fields})

    def __call__(self, record: dict[str, Any]) -> dict[str, Any]:
        """Allow passing this sink directly as `telemetry_cb(record)`."""
        if not isinstance(record, dict):
            return self.emit("event", value=record)
        ev = str(record.get("event", "event"))
        rest = {k: v for k, v in record.items() if k not in ("event", "ts")}
        ts = str(record["ts"]) if "ts" in record else _utc_iso_now()
        return self._write_record({"ts": ts, "event": ev, **rest})


def write_stage_receipt(out_dir: Path | str, data: dict[str, Any]) -> Path:
    """Atomically write `stage_receipt.json` inside `out_dir`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    receipt_path = out_p / "stage_receipt.json"
    payload = dict(data)
    payload.setdefault("ts", _utc_iso_now())
    tmp = receipt_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, receipt_path)
    return receipt_path


def _verify_snapshot_sha256(snapshot_dir: Path) -> int:
    sha_file = snapshot_dir / "SHA256.json"
    if not sha_file.is_file():
        return 0
    raw = json.loads(sha_file.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("files"), dict):
        entries = raw["files"]
    elif isinstance(raw, dict):
        entries = {k: v for k, v in raw.items() if isinstance(v, str)}
    else:
        raise ValueError(f"Invalid SHA256.json format in {snapshot_dir}")
    verified = 0
    for rel_name, expected in entries.items():
        if not isinstance(expected, str):
            continue
        target = snapshot_dir / str(rel_name)
        if not target.is_file():
            raise FileNotFoundError(
                f"Snapshot file listed in SHA256.json is missing: {target}"
            )
        actual = _file_sha256(target)
        if actual.lower() != expected.strip().lower():
            raise ValueError(
                f"Snapshot SHA256 mismatch for {rel_name}: "
                f"expected {expected.strip().lower()}, got {actual.lower()}"
            )
        verified += 1
    return verified


def prepare_polish_from_snapshot(
    snapshot_dir: Path | str,
    out_dir: Path | str,
) -> dict[str, Any]:
    """Validate immutable encode snapshot and stage into `out_dir` via hardlinks (copy fallback)."""
    src = Path(snapshot_dir).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Encode snapshot directory not found: {src}")
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"Encode snapshot missing config.json: {src}")
    if src == dst:
        raise ValueError(
            f"polish_from snapshot_dir and out_dir must be distinct so snapshot stays immutable: {src}"
        )

    verified = _verify_snapshot_sha256(src)
    dst.mkdir(parents=True, exist_ok=True)
    hardlinked = 0
    copied = 0
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        if item.name in _COPY_ALWAYS_NAMES:
            shutil.copy2(item, target)
            copied += 1
            continue
        try:
            os.link(item, target)
            hardlinked += 1
        except OSError:
            shutil.copy2(item, target)
            copied += 1

    return {
        "snapshot_dir": str(src),
        "out_dir": str(dst),
        "hardlinked": hardlinked,
        "copied": copied,
        "sha256_verified": verified,
    }


def filter_callable_kwargs(fn: Any, extra: dict[str, Any]) -> dict[str, Any]:
    """Return subset of `extra` accepted by `fn` (or all if `fn` takes `**kwargs`)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(extra)
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(extra)
    return {k: v for k, v in extra.items() if k in params}


def build_dataclass_with_extra(
    cls: Any,
    base_kwargs: dict[str, Any],
    optional_kwargs: dict[str, Any],
) -> Any:
    """Construct dataclass `cls` with `base_kwargs` plus any `optional_kwargs` fields it defines."""
    valid = {f.name for f in dataclasses.fields(cls)}
    merged = dict(base_kwargs)
    for k, v in optional_kwargs.items():
        if k in valid:
            merged[k] = v
    return cls(**merged)


def finish_stop_after_stage(
    out_dir: Path,
    stage: str,
    telemetry: JsonlTelemetrySink,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Emit telemetry + atomic `stage_receipt.json` when exiting early at a stage boundary."""
    receipt_data = {"stage": stage, "status": "completed", "stopped_after": stage, **summary}
    receipt_path = write_stage_receipt(out_dir, receipt_data)
    telemetry.emit(f"{stage}_stopped", stage=stage, out_dir=str(out_dir), receipt=str(receipt_path))
    return {**summary, "stopped_after": stage, "stage_receipt_path": str(receipt_path)}


__all__ = [
    "JsonlTelemetrySink",
    "build_dataclass_with_extra",
    "filter_callable_kwargs",
    "finish_stop_after_stage",
    "prepare_polish_from_snapshot",
    "write_stage_receipt",
]
