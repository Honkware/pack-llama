"""Tier 0 core primitives: lean schema types, traits, contract, config, and symmetric ops."""

from __future__ import annotations

from .specs import (
    POLISH_AUTO_MAX_BPW,
    POLISH_HARD_DISABLE_BPW,
    ArchTrait,
    BenchRecord,
    ConvertConfig,
    DiagReport,
    GpuInfo,
    HostProfile,
    LayerGeometry,
    ModelTopology,
    QuantJobConfig,
    RungPlan,
    Stage0Artifacts,
    parse_bits_spec,
    resolve_polish_auto_action,
)

__all__ = [
    "ArchTrait",
    "BenchRecord",
    "ConvertConfig",
    "DiagReport",
    "GpuInfo",
    "HostProfile",
    "LayerGeometry",
    "ModelTopology",
    "POLISH_AUTO_MAX_BPW",
    "POLISH_HARD_DISABLE_BPW",
    "QuantJobConfig",
    "RungPlan",
    "Stage0Artifacts",
    "parse_bits_spec",
    "resolve_polish_auto_action",
]
