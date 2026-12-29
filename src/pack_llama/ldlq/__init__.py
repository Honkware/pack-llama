"""Tier 1 LDLQ solvers, Hessian utilities, pinned state pool, and CUDA encoder patches."""

from __future__ import annotations

from .hessian import (
    apply_gdn_diag_damping,
    compute_kronecker_coreq,
)
from .push_2d import _ldlq_2hess_2d_push, ldlq_2hess_jagged
from .ribbon_2s import ldlq_2hess_fast, ribbon_ldlq_2hess
from .state_pool import _PinnedStateSlabPool, _should_keep_state_on_gpu

__all__ = [
    "_PinnedStateSlabPool",
    "_ldlq_2hess_2d_push",
    "_should_keep_state_on_gpu",
    "apply_gdn_diag_damping",
    "compute_kronecker_coreq",
    "ldlq_2hess_fast",
    "ldlq_2hess_jagged",
    "ribbon_ldlq_2hess",
]
