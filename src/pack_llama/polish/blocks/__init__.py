"""Fallback trait-composed trunk blocks used only when no HF AutoModel class is registered."""

from __future__ import annotations

from .hyper_residual import (
    Qwen4DecoderBlock as TraitDecoderBlock,
)
from .hyper_residual import (
    Qwen4DenseMLP as DenseSwiGLUMLP,
)
from .hyper_residual import (
    Qwen4GatedResidual as GatedResidualConnection,
)
from .hyper_residual import (
    Qwen4PLELayer as PerLayerEmbeddingBlock,
)
from .hyper_residual import (
    _FrozenCastLinear,
    _Qwen4FallbackCompressedLinear,
)
from .linear_attn import (
    Qwen4GDNLayer as GatedDeltaNetLayer,
)
from .linear_attn import (
    chunk_gated_delta_rule_differentiable,
)
from .moe import (
    EXL3GroupedLinearAutograd,
    EXL3GroupedProjection,
    grouped_mm_dispatch,
)
from .moe import (
    Qwen4GroupedMoEExperts as GroupedMoEExperts,
)
from .moe import (
    Qwen4MoEMLP as MoEMLPBlock,
)
from .sparse_attn import (
    Qwen4QSAAttentionLayer as QuerySparseAttentionLayer,
)
from .sparse_attn import (
    Qwen4QSAIndexerLite as SparseIndexerLite,
)
from .trunk_builder import (
    Qwen4PolishConfig as TraitTrunkConfig,
)
from .trunk_builder import (
    evaluate_engine_gate,
    evaluate_step0_parity,
)
from .trunk_builder import (
    is_qwen4_architecture as is_trait_trunk_architecture,
)
from .trunk_builder import (
    parse_qwen4_config as parse_trait_trunk_config,
)
from .trunk_polish import run_qwen4_exl3_polish as run_trait_trunk_polish

is_qwen4_architecture = is_trait_trunk_architecture
run_qwen4_exl3_polish = run_trait_trunk_polish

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
    "_FrozenCastLinear",
    "_Qwen4FallbackCompressedLinear",
    "chunk_gated_delta_rule_differentiable",
    "evaluate_engine_gate",
    "evaluate_step0_parity",
    "grouped_mm_dispatch",
    "is_qwen4_architecture",
    "is_trait_trunk_architecture",
    "parse_trait_trunk_config",
    "run_qwen4_exl3_polish",
    "run_trait_trunk_polish",
]
