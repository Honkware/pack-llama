"""Multi-rung bitrate ladder and SC recipe stack orchestrator sharing one work_dir."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..core.specs import QuantJobConfig, parse_bits_spec
from .job_stages import run_quant_batch, run_sc_batch


def run_ladder_job(
    cfg: QuantJobConfig,
    bits_spec: str | Sequence[float],
    *,
    sc_recipe: bool = False,
    sc_dir: Path | str | None = None,
    trace_model: Path | None = None,
    rfn_probe: Path | None = None,
    exllamav3_dir: Path | None = None,
    remeasure: bool = False,
    job_fn: Callable[[QuantJobConfig], dict[str, Any]] | None = None,
    sc_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a multi-rung bitrate ladder reusing shared prep, YAQA Hessians, and teacher caches."""
    rungs = parse_bits_spec(bits_spec)
    shared_prep = cfg.prep_dir or (Path(cfg.work_dir) / "prep")
    eff_cfg = replace(cfg, prep_dir=shared_prep)
    if sc_recipe:
        return run_sc_batch(
            eff_cfg,
            rungs,
            sc_dir=Path(sc_dir) if sc_dir is not None else None,
            trace_model=trace_model,
            rfn_probe=rfn_probe,
            exllamav3_dir=exllamav3_dir,
            remeasure=remeasure,
            sc_fn=sc_fn,
        )
    return run_quant_batch(eff_cfg, rungs, job_fn=job_fn)


__all__ = ["run_ladder_job"]
