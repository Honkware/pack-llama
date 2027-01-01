"""Tier 2 YAQA 1-pass Hessian collector, DMA slab pool, async ckpt, and streaming."""

from __future__ import annotations

from .blend import blend_yaqa_hessian_dirs
from .ckpt import (
    _AsyncPartialCkptWriter,
    _load_partial_ckpt,
    _save_partial_ckpt,
    _save_partial_ckpt_raw,
)
from .collector import collect_yaqa_1pass, run_fast_yaqa_hessians
from .dma import (
    _PinnedSlabPool,
    can_accumulate_on_gpu,
    estimate_hessian_accum_bytes,
    plan_yaqa_ram_batches,
)
from .hz_gram import (
    SharedInputSnapshotCache,
    accumulate_hz_diag_inplace,
    accumulate_hz_gram_inplace,
    should_collect_hz_for_dim,
)
from .moe_hout import collect_routed_moe_hout, is_gdn_recurrent_in_key
from .shrinkage import (
    accumulate_lm_head_exact_diag,
    compute_hz_token_weights,
    detect_dead_neurons,
    harvest_dead_neuron_nullspace,
    ledoit_wolf_shrink_dense,
    ledoit_wolf_shrink_packed,
)
from .stream_layers import (
    collect_yaqa_batch_over_layer,
    estimate_model_safetensors_bytes,
    should_stream_yaqa_layers,
)
from .syrk import (
    _syrk_upper_bf16_to_f32_add_,
    accumulate_hessian_from_buffers,
    get_bf16_syrk_kernel,
    mix_hessians,
    pack_sym_gpu,
    register_bf16_syrk_kernel,
    syrk_upper_cublas_add_,
)

__all__ = [
    "SharedInputSnapshotCache",
    "_AsyncPartialCkptWriter",
    "_PinnedSlabPool",
    "_load_partial_ckpt",
    "_save_partial_ckpt",
    "_save_partial_ckpt_raw",
    "_syrk_upper_bf16_to_f32_add_",
    "accumulate_hessian_from_buffers",
    "accumulate_hz_diag_inplace",
    "accumulate_hz_gram_inplace",
    "accumulate_lm_head_exact_diag",
    "blend_yaqa_hessian_dirs",
    "can_accumulate_on_gpu",
    "collect_routed_moe_hout",
    "collect_yaqa_1pass",
    "collect_yaqa_batch_over_layer",
    "compute_hz_token_weights",
    "detect_dead_neurons",
    "estimate_hessian_accum_bytes",
    "estimate_model_safetensors_bytes",
    "get_bf16_syrk_kernel",
    "harvest_dead_neuron_nullspace",
    "is_gdn_recurrent_in_key",
    "ledoit_wolf_shrink_dense",
    "ledoit_wolf_shrink_packed",
    "mix_hessians",
    "pack_sym_gpu",
    "plan_yaqa_ram_batches",
    "register_bf16_syrk_kernel",
    "run_fast_yaqa_hessians",
    "should_collect_hz_for_dim",
    "should_stream_yaqa_layers",
    "syrk_upper_cublas_add_",
]
