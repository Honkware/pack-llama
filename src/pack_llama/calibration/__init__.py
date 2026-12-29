"""Tier 3 calibration pools, prompts, decontamination, adaptive packs, solvers, and probes."""

from __future__ import annotations

from .adaptive import (
    build_from_solver_weights,
    build_model_adapted_cal_pack,
    interleave_stratified_rows,
    load_auto_cal_rows,
    load_balanced_anchor_rows,
    resolve_effective_cal_rows,
    verify_cal_disjointness,
)
from .builder import (
    DEFAULT_MULTI_DOMAIN_PROMPTS,
    CandidateRow,
    build_boundary_token_weights,
    build_default_calibration_tokens,
    build_vlm_token_weights,
    pack_dual_tau_teacher,
    pack_sign_masks,
    select_dopt_cover,
    unpack_sign_masks,
    write_multiscale_cal,
)
from .packing import (
    build_assistant_token_weights,
    build_template_boilerplate_ngrams,
    detect_recurring_boilerplate_ngrams,
    detect_shared_prefix_len,
    interleave_length_blocked,
    iter_clean_ngrams,
    pack_pool_documents,
)
from .solver import solve_optimal_cal_mix, solve_polish_cal_mix

__all__ = [
    "CandidateRow",
    "DEFAULT_MULTI_DOMAIN_PROMPTS",
    "build_assistant_token_weights",
    "build_boundary_token_weights",
    "build_default_calibration_tokens",
    "build_from_solver_weights",
    "build_model_adapted_cal_pack",
    "build_template_boilerplate_ngrams",
    "build_vlm_token_weights",
    "detect_recurring_boilerplate_ngrams",
    "detect_shared_prefix_len",
    "interleave_length_blocked",
    "interleave_stratified_rows",
    "iter_clean_ngrams",
    "load_auto_cal_rows",
    "load_balanced_anchor_rows",
    "pack_dual_tau_teacher",
    "pack_pool_documents",
    "pack_sign_masks",
    "resolve_effective_cal_rows",
    "select_dopt_cover",
    "solve_optimal_cal_mix",
    "solve_polish_cal_mix",
    "unpack_sign_masks",
    "verify_cal_disjointness",
    "write_multiscale_cal",
]
