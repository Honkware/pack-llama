"""Tier 1 LDLQ solvers, Hessian utilities, pinned state pool, and CUDA encoder patches."""

from __future__ import annotations

from .fast_ops import (
    StreamingYaqaSyrkAccumulator,
    estimate_tiled_fkl_vram_bytes,
    hgemm_ex,
    pack_upper_tri_f32,
    prepare_fp16_pow2_scale_async,
    syrk_upper_bf16_f32_add_,
    tiled_skewed_fkl_lm_head,
)
from .fastkron import (
    ENV_FASTKRON,
    FastKronStats,
    fastkron_env_enabled,
    fastkron_ldlq_2hess_blocked,
    fastkron_ldlq_2sided,
    naive_kron_ldlq_2sided,
)
from .hessian import (
    apply_gdn_diag_damping,
    compute_kronecker_coreq,
)
from .push_2d import _ldlq_2hess_2d_push, ldlq_2hess_jagged
from .ribbon_2s import ldlq_2hess_fast, ribbon_ldlq_2hess
from .state_pool import _PinnedStateSlabPool, _should_keep_state_on_gpu
from .tile_cd import ENV_TILE_CD, tile_cd_requant
from .viterbi_ext import (
    CSRC_DIR,
    ENV_PTXAS_VERBOSE,
    build_cuda_cflags,
    codebook_table_f32,
    decode_codebook_numpy,
    detect_cuda_arch,
    load_v3_cuda_ext,
    parse_ptxas_spills,
    quantize_tiles_v3,
    quantize_tiles_weighted,
    search_hadamard_sign_scale,
)

__all__ = [
    "CSRC_DIR",
    "ENV_FASTKRON",
    "ENV_PTXAS_VERBOSE",
    "ENV_TILE_CD",
    "FastKronStats",
    "StreamingYaqaSyrkAccumulator",
    "_PinnedStateSlabPool",
    "_ldlq_2hess_2d_push",
    "_should_keep_state_on_gpu",
    "apply_gdn_diag_damping",
    "build_cuda_cflags",
    "codebook_table_f32",
    "compute_kronecker_coreq",
    "decode_codebook_numpy",
    "detect_cuda_arch",
    "estimate_tiled_fkl_vram_bytes",
    "fastkron_env_enabled",
    "fastkron_ldlq_2hess_blocked",
    "fastkron_ldlq_2sided",
    "hgemm_ex",
    "ldlq_2hess_fast",
    "ldlq_2hess_jagged",
    "load_v3_cuda_ext",
    "naive_kron_ldlq_2sided",
    "pack_upper_tri_f32",
    "parse_ptxas_spills",
    "prepare_fp16_pow2_scale_async",
    "quantize_tiles_v3",
    "quantize_tiles_weighted",
    "ribbon_ldlq_2hess",
    "search_hadamard_sign_scale",
    "syrk_upper_bf16_f32_add_",
    "tile_cd_requant",
    "tiled_skewed_fkl_lm_head",
]
