"""Tier 2 YAQA 1-pass Hessian collector, DMA slab pool, async ckpt, and streaming."""

from __future__ import annotations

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
from .moe_hout import collect_routed_moe_hout, is_gdn_recurrent_in_key
from .stream_layers import (
    collect_yaqa_batch_over_layer,
    estimate_model_safetensors_bytes,
    should_stream_yaqa_layers,
)
from .syrk import (
    _syrk_upper_bf16_to_f32_add_,
    accumulate_hessian_from_buffers,
    mix_hessians,
    pack_sym_gpu,
    syrk_upper_cublas_add_,
)

__all__ = [
    "_AsyncPartialCkptWriter",
    "_PinnedSlabPool",
    "_load_partial_ckpt",
    "_save_partial_ckpt",
    "_save_partial_ckpt_raw",
    "_syrk_upper_bf16_to_f32_add_",
    "accumulate_hessian_from_buffers",
    "can_accumulate_on_gpu",
    "collect_routed_moe_hout",
    "collect_yaqa_1pass",
    "collect_yaqa_batch_over_layer",
    "estimate_hessian_accum_bytes",
    "estimate_model_safetensors_bytes",
    "is_gdn_recurrent_in_key",
    "mix_hessians",
    "pack_sym_gpu",
    "plan_yaqa_ram_batches",
    "run_fast_yaqa_hessians",
    "should_stream_yaqa_layers",
    "syrk_upper_cublas_add_",
]
