"""Guards that stop a collection which would drop the requested HZ input Hessians (`hin_hz`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NoReturn

from .hz_gram import should_collect_hz_for_dim

_DISABLE = "disable hz_weighted_hin"


def _no_hin_hz(path_name: str, remedy: str) -> RuntimeError:
    return RuntimeError(
        f"hz_weighted_hin=True, but {path_name} cannot produce hin_hz. Remedy: {remedy}."
    )


def reject_exl3_path(hz_weighted_hin: bool) -> None:
    """Raise when HZ is on and collection runs on the exllamav3 backend."""
    if hz_weighted_hin:
        raise _no_hin_hz(
            "the exllamav3 fallback collector",
            f"{_DISABLE}, or use the 1-pass collector with a model that transformers can load "
            "(backend='hf' shows the load error)",
        )


def reject_stream_path() -> NoReturn:
    """Raise for an HZ collection that would be routed to batch-over-layer streaming."""
    raise _no_hin_hz(
        "the batch-over-layer streaming collector (model shards exceed 0.8 * host RAM, or "
        "PACK_LLAMA_YAQA_STREAM_LAYERS=1)",
        f"{_DISABLE}, or use the 1-pass collector: run on a host with more memory, or set "
        "PACK_LLAMA_YAQA_STREAM_LAYERS=0 to force it",
    )


def reject_moe_and_stale_shards(
    hz_weighted_hin: bool,
    moe_blocks: list[Any],
    out_path: Path,
    resume_keys: Iterable[str],
    *,
    in_dims: Mapping[str, int] | None = None,
    hz_max_in_dim: int = 8192,
) -> None:
    """Raise when HZ is on and routed MoE experts or already saved shards would lack `hin_hz`.

    `resume_keys` names the dense targets whose existing shards a resumed run would keep.
    When `in_dims` is supplied, targets with `in_features > hz_max_in_dim` are intentionally
    skipped from full 2D `hin_hz` and do not trip the stale-shard guard.
    """
    if not hz_weighted_hin:
        return
    if moe_blocks:
        raise _no_hin_hz(
            f"the routed MoE expert collector ({len(moe_blocks)} MoE blocks found)",
            f"{_DISABLE}, or pass collect_moe_experts=False so the 1-pass collector handles "
            "experts that are plain Linear modules",
        )
    from safetensors import safe_open

    stale: list[str] = []
    for key in resume_keys:
        if (
            in_dims is not None
            and key in in_dims
            and not should_collect_hz_for_dim(in_dims[key], hz_max_in_dim)
        ):
            continue
        shard = out_path / f"{key}.safetensors"
        if not shard.is_file() or shard.stat().st_size <= 64:
            continue
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            if "hin_hz" not in set(f.keys()):
                stale.append(key)
    if stale:
        raise _no_hin_hz(
            f"resume from {len(stale)} existing shard(s) in {out_path} saved without HZ "
            f"(first: {stale[0]})",
            f"{_DISABLE}, or collect into an empty directory or with resume=False",
        )


def reject_partial_ckpt(
    hz_weighted_hin: bool,
    keys: Iterable[str],
    loaded_hz: Mapping[str, Any],
    ckpt_path: Path,
    *,
    in_dims: Mapping[str, int] | None = None,
    hz_max_in_dim: int = 8192,
) -> None:
    """Raise when HZ is on and a partial checkpoint lacks the HZ sums of its finished rows."""
    if not hz_weighted_hin:
        return
    missing = [
        key
        for key in keys
        if key not in loaded_hz
        and (in_dims is None or key not in in_dims or should_collect_hz_for_dim(in_dims[key], hz_max_in_dim))
    ]
    if missing:
        raise _no_hin_hz(
            f"resume from partial checkpoint {ckpt_path} saved without HZ",
            f"{_DISABLE}, or delete that checkpoint or use resume=False",
        )
