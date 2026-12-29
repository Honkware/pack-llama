"""Stage 4: Non-conflicting EXL3 pre-gauges, (e/h)^(1/4) scale init, hot-first, KronRefit, and hooks."""

from __future__ import annotations

from ..hessian import compute_kronecker_coreq
from .block_vo import (
    _load_o_hin,
    _load_o_hout_diag,
    _unpack_sym_triu,
    apply_block_vo_diagonal_transform,
    install_block_vo_hooks,
    remove_block_vo_hooks,
)
from .hooks import (
    _ACTIVE_HOOKS,
    _HOOK_LOCK,
    _TLS,
    Exl3HookConfig,
    _coerce_hout_tensor,
    _enforce_gate_up_lockstep,
    _record_su_meta,
    _resolve_exl3_convert_module,
    _try_kron_refit_single,
    install_exl3_hooks,
    remove_exl3_hooks,
)
from .kron import (
    _kronecker_loss,
    compute_block16_hot_first_order,
    compute_eh14_scales_with_guards,
    refit_scales_kronecker_batch_fp16,
    refit_scales_kronecker_fp16,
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
    "_kronecker_loss",
    "_load_o_hin",
    "_load_o_hout_diag",
    "_record_su_meta",
    "_resolve_exl3_convert_module",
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
    "install_block_vo_hooks",
    "install_exl3_hooks",
    "refit_scales_kronecker_batch_fp16",
    "refit_scales_kronecker_fp16",
    "remove_block_vo_hooks",
    "remove_exl3_hooks",
    "select_low_kurtosis_hadamard_signs",
]
