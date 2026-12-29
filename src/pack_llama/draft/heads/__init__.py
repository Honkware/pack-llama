"""Speculative head adapters routed into polish.engine.PolishEngine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ...core.specs import ArchTrait, ModelTopology
from .dflash import run_draft_dpal_e2e_polish
from .dflash_ridge import run_draft_weighted_ridge_polish


class DFlashHeadAdapter:
    """PolishEngine adapter for standalone DFlash-1 and DFlash-2 draft models."""

    name = "dflash"

    def run(self, out_dir: Path | str, ref_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("e2e_dpal", False):
            return run_draft_dpal_e2e_polish(out_dir, ref_dir, **kwargs)
        return run_draft_weighted_ridge_polish(out_dir, ref_dir, **kwargs)


class DFlyHeadAdapter:
    """PolishEngine adapter for embedded DFly / DFly2-LC speculative heads."""

    name = "dfly"

    def run(self, out_dir: Path | str, ref_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        from .mtp import run_mtp_job

        return run_mtp_job(out_dir=out_dir, target_dir=ref_dir, **kwargs)


class MtpHeadAdapter:
    """PolishEngine adapter for embedded multi-token prediction heads."""

    name = "mtp"

    def run(self, out_dir: Path | str, ref_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        from ..quant import quantize_qwen4_mtp

        return quantize_qwen4_mtp(out_dir=out_dir, target_dir=ref_dir, **kwargs)


def select_head_adapter(topo: ModelTopology) -> DFlashHeadAdapter | DFlyHeadAdapter | MtpHeadAdapter:
    """Select the speculative head adapter strictly from inspected ModelTopology traits."""
    if topo.is_dflash_draft or topo.has_dflash2:
        return DFlashHeadAdapter()
    if topo.has_dfly_mtp:
        return DFlyHeadAdapter()
    if topo.has_mtp or (topo.traits & ArchTrait.SPECULATIVE_HEAD):
        return MtpHeadAdapter()
    raise ValueError(
        f"model architecture {topo.arch!r} exposes no speculative head trait (DFlash, DFly, or MTP)"
    )


__all__ = [
    "DFlashHeadAdapter",
    "DFlyHeadAdapter",
    "MtpHeadAdapter",
    "select_head_adapter",
]
