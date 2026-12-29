"""Fallback trait-composed trunk blocks used only when no HF AutoModel class is registered."""

from __future__ import annotations

from .hyper_residual import (
    DenseSwiGLUMLP,
    GatedResidualConnection,
    PerLayerEmbeddingBlock,
    TraitDecoderBlock,
    _FallbackCompressedLinear,
    _FrozenCastLinear,
)
from .linear_attn import (
    GatedDeltaNetLayer,
    chunk_gated_delta_rule_differentiable,
)
from .moe import (
    EXL3GroupedLinearAutograd,
    EXL3GroupedProjection,
    GroupedMoEExperts,
    MoEMLPBlock,
    grouped_mm_dispatch,
)
from .sparse_attn import (
    QuerySparseAttentionLayer,
    SparseIndexerLite,
)
from .trunk_builder import (
    TraitTrunkConfig,
    evaluate_engine_gate,
    evaluate_step0_parity,
    is_trait_trunk_architecture,
    parse_trait_trunk_config,
)
from .trunk_polish import run_trait_trunk_polish

__all__ = [
    "DenseSwiGLUMLP",
    "EXL3GroupedLinearAutograd",
    "EXL3GroupedProjection",
    "GatedDeltaNetLayer",
    "GatedResidualConnection",
    "GroupedMoEExperts",
    "MoEMLPBlock",
    "PerLayerEmbeddingBlock",
    "QuerySparseAttentionLayer",
    "SparseIndexerLite",
    "TraitDecoderBlock",
    "TraitTrunkConfig",
    "_FallbackCompressedLinear",
    "_FrozenCastLinear",
    "chunk_gated_delta_rule_differentiable",
    "evaluate_engine_gate",
    "evaluate_step0_parity",
    "grouped_mm_dispatch",
    "is_trait_trunk_architecture",
    "parse_trait_trunk_config",
    "run_trait_trunk_polish",
]
