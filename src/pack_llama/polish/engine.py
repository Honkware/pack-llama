"""Unified PolishEngine orchestrating HF AutoModel surgery, trait-composed fallback, and head adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from .blocks import is_trait_trunk_architecture, run_trait_trunk_polish
from .trunk_engine import run_exl3_torch_polish


class PolishTargetAdapter(Protocol):
    """Adapter contract allowing speculative heads and custom trunks to share PolishEngine."""

    name: str

    def run(
        self,
        out_dir: Path | str,
        ref_dir: Path | str,
        **kwargs: Any,
    ) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class PolishEngineConfig:
    """Shared execution configuration for trunk and speculative-head scale polish."""

    bits: float
    mode: str = "auto"
    polish_suh: bool = True
    polish_norms: bool = True
    polish_bias: bool = True
    steps: int = 64
    lr: float = 1e-3
    warmup_steps: int = 8
    grad_accum: int = 8
    anchor_wd: float = 5e-4
    eval_every: int = 8
    alpha: float = 0.1
    chunk_size: int = 8192
    micro_batch_size: int = 1
    max_p99_regress: float = 0.03
    force: bool = False
    use_compressed_exl3: bool = True
    stream_layers: bool = False
    auto_polish_mix: bool = True
    disable_onq: bool = False
    polish_ckpt_path: Path | str | None = None
    polish_resume: bool = False
    polish_ckpt_every: int = 16


class PolishEngine:
    """Single generalized polish driver: HF surgery first, trait blocks second, head adapters via protocol."""

    def __init__(self, *, prefer_hf_surgery: bool = True) -> None:
        self.prefer_hf_surgery = bool(prefer_hf_surgery)

    def polish_trunk(
        self,
        out_dir: Path | str,
        ref_dir: Path | str,
        *,
        bits: float,
        train_batches: list[torch.Tensor],
        val_batches: list[torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run trunk polish preferring HF AutoModel submodule surgery before trait-composed fallback."""
        ref_path = Path(ref_dir)
        use_trait_fallback = not self.prefer_hf_surgery and is_trait_trunk_architecture(ref_path)
        if not use_trait_fallback:
            res = run_exl3_torch_polish(
                out_dir,
                ref_dir,
                bits=bits,
                train_batches=train_batches,
                val_batches=val_batches,
                **kwargs,
            )
            reason = str(res.get("reason", ""))
            # Fall back to trait-composed trunk strictly when HF AutoModel cannot load the architecture.
            if (
                res.get("applied")
                or not is_trait_trunk_architecture(ref_path)
                or not any(
                    tok in reason.lower()
                    for tok in ("unrecognized", "not found", "unsupported", "automodel")
                )
            ):
                return res
        return run_trait_trunk_polish(
            out_dir,
            ref_dir,
            bits=bits,
            train_batches=train_batches,
            val_batches=val_batches,
            **kwargs,
        )

    def polish_target(
        self,
        adapter: PolishTargetAdapter,
        out_dir: Path | str,
        ref_dir: Path | str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Dispatch speculative head or custom target optimization through the shared engine."""
        return adapter.run(out_dir, ref_dir, **kwargs)


def resolve_polish_backend(
    ref_dir: Path | str,
    *,
    has_hf_class: bool = True,
    head_kind: str | None = None,
) -> str:
    """Select backend label ('head:<kind>', 'hf_surgery', or 'trait_blocks')."""
    if head_kind:
        return f"head:{head_kind}"
    if has_hf_class:
        return "hf_surgery"
    if is_trait_trunk_architecture(Path(ref_dir)):
        return "trait_blocks"
    return "hf_surgery"


def run_polish(
    out_dir: Path | str,
    ref_dir: Path | str,
    *,
    bits: float,
    train_batches: Sequence[torch.Tensor],
    val_batches: Sequence[torch.Tensor],
    adapter: PolishTargetAdapter | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience entrypoint delegating all polish requests to PolishEngine."""
    engine = PolishEngine()
    if adapter is not None:
        return engine.polish_target(
            adapter,
            out_dir,
            ref_dir,
            bits=bits,
            train_batches=list(train_batches),
            val_batches=list(val_batches),
            **kwargs,
        )
    return engine.polish_trunk(
        out_dir,
        ref_dir,
        bits=bits,
        train_batches=list(train_batches),
        val_batches=list(val_batches),
        **kwargs,
    )


__all__ = [
    "PolishEngine",
    "PolishEngineConfig",
    "PolishTargetAdapter",
    "resolve_polish_backend",
    "run_polish",
]
