"""Tier 2 EXL3 pre-gauges, scale init, Kronecker refit, block V/O, and refit helpers."""

from __future__ import annotations

from ..ldlq.hessian import compute_kronecker_coreq
from .block_vo import (
    _load_o_hin,
    _load_o_hout_diag,
    _unpack_sym_triu,
    apply_block_vo_diagonal_transform,
)
from .kron import (
    _kronecker_loss,
    compute_block16_hot_first_order,
    compute_eh14_scales_with_guards,
    refit_scales_kronecker_batch_fp16,
    refit_scales_kronecker_fp16,
)
from .refit_helpers import (
    _ACTIVE_HOOKS,
    _HOOK_LOCK,
    _TLS,
    Exl3HookConfig,
    _coerce_hout_tensor,
    _enforce_gate_up_lockstep,
    _extract_role_and_name,
    _is_gdn_in_role,
    _maybe_apply_qep_weight,
    _pop_su_meta,
    _pop_su_meta_ex,
    _record_su_meta,
    _resolve_exl3_convert_module,
    _select_qep_alpha,
    _try_kron_refit_single,
)
from .scales import (
    FP16_OVERFLOW_LIMIT,
    CholeskyCache,
    _block_fwht,
    cached_cholesky_ex,
    compute_joint_sinkhorn_fisher_scales,
    compute_lpt_permutation,
    compute_vo_equivalence_transform,
    select_low_kurtosis_hadamard_signs,
)

__all__ = [
    "CholeskyCache",
    "Exl3HookConfig",
    "FP16_OVERFLOW_LIMIT",
    "_ACTIVE_HOOKS",
    "_HOOK_LOCK",
    "_TLS",
    "_block_fwht",
    "_coerce_hout_tensor",
    "_enforce_gate_up_lockstep",
    "_extract_role_and_name",
    "_is_gdn_in_role",
    "_kronecker_loss",
    "_load_o_hin",
    "_load_o_hout_diag",
    "_maybe_apply_qep_weight",
    "_pop_su_meta",
    "_pop_su_meta_ex",
    "_record_su_meta",
    "_resolve_exl3_convert_module",
    "_select_qep_alpha",
    "_try_kron_refit_single",
    "_unpack_sym_triu",
    "apply_block_vo_diagonal_transform",
    "cached_cholesky_ex",
    "compute_block16_hot_first_order",
    "compute_eh14_scales_with_guards",
    "compute_joint_sinkhorn_fisher_scales",
    "compute_kronecker_coreq",
    "compute_lpt_permutation",
    "compute_vo_equivalence_transform",
    "refit_scales_kronecker_batch_fp16",
    "refit_scales_kronecker_fp16",
    "select_low_kurtosis_hadamard_signs",
]
