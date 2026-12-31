"""Tier 3 fail-loud exllamav3 runtime adapter boundary.

Replaces stacked hook modules with one LIFO Exl3HookStack, one symbol/signature
contract verifier, and explicit PACK_LLAMA_DISABLE_* opt-out env flags.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.geometry import classify_tensor_role
from ..core.specs import ArchTrait
from ..encode.scale_meta import Exl3HookConfig
from .contract_check import (
    Exl3AdapterDriftError,
    env_disabled,
    require_symbols,
    resolve_exl3_convert_module,
)
from .patches_2sided import install_fast_2sided_hooks, remove_fast_2sided_hooks
from .patches_block_vo import install_block_vo_hooks, remove_block_vo_hooks
from .patches_encode import install_exl3_hooks, remove_exl3_hooks
from .patches_fold import install_algebraic_fold_hooks, remove_algebraic_fold_hooks
from .patches_kernels import (
    KernelHookHandle,
    _ExtDispatchProxy,
    attach_kernel_hooks,
    curvature_weight_context,
    install_kernel_hooks,
    remove_kernel_hooks,
)
from .patches_moe import (
    DISABLE_MOE_BATCH_ENV,
    adaptive_batch_chunk_elems,
    adaptive_frac_wave,
    adaptive_max_stack,
    build_ungated_moe_affinity_hook,
    install_moe_batch_hooks,
)
from .patches_ptq import (
    DISABLE_PTQ_HOOKS_ENV,
    clamp_slab_scales,
    install_ptq_hooks,
    partition_gpu_pairs,
    winsorized_quadratic_weights,
)
from .stack import Exl3HookStack


def attach_exl3_adapter(
    stack: Exl3HookStack,
    *,
    exl3_quant_mod: Any | None = None,
    convert_mod: Any | None = None,
    exl3_linear_mod: Any | None = None,
    exl3_moe_aff_mod: Any | None = None,
    encode_config: Exl3HookConfig | None = None,
    traits: ArchTrait = ArchTrait.NONE,
    ribbon_width: int = 16,
    lout_cache_dir: str | Path | None = None,
    vision_cache_dir: str | Path | None = None,
    refit_chunk: int = 32768,
    hout_pr_target: float = 0.05,
    hout_rho_max: float = 0.95,
    hout_diag_cap: float = 16.0,
    enable_block_vo: bool = True,
    enable_up_down_fold: bool = False,
    enable_ssm_norm_fold: bool = True,
    enable_rms_norm_fold: bool = False,
    enable_moe_batch: bool = True,
    enable_ptq_hooks: bool = True,
    enable_kernel_hooks: bool = True,
    ptq_kwargs: dict[str, Any] | None = None,
    kernel_kwargs: dict[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify upstream exllamav3 contracts and attach all active hooks to stack (LIFO)."""
    qmod = resolve_exl3_convert_module(exl3_quant_mod)
    if strict:
        if not env_disabled("PACK_LLAMA_DISABLE_ENCODE_HOOKS"):
            require_symbols(
                qmod,
                "exl3_quant_mod",
                ("regularize", "refit_scales"),
                disable_env="PACK_LLAMA_DISABLE_ENCODE_HOOKS",
            )
        if not env_disabled("PACK_LLAMA_DISABLE_FAST_2SIDED"):
            require_symbols(
                qmod,
                "exl3_quant_mod",
                ("ldlq_2hess", "prepare_H_out"),
                disable_env="PACK_LLAMA_DISABLE_FAST_2SIDED",
            )
        if enable_moe_batch and not env_disabled(DISABLE_MOE_BATCH_ENV):
            require_symbols(
                qmod,
                "exl3_quant_mod",
                ("get_temp_buffers_frac",),
                disable_env=DISABLE_MOE_BATCH_ENV,
            )
            if convert_mod is not None:
                require_symbols(
                    convert_mod,
                    "convert_mod",
                    ("group_quant_linears",),
                    disable_env=DISABLE_MOE_BATCH_ENV,
                )

    summary: dict[str, Any] = {
        "fast_2sided": None,
        "encode": None,
        "block_vo": None,
        "algebraic_fold": None,
        "moe_batch": None,
        "ptq": None,
        "kernels": None,
    }
    if env_disabled("PACK_LLAMA_DISABLE_FAST_2SIDED"):
        summary["fast_2sided"] = {"gpu_state_stats": {"disabled": True}}
    else:
        summary["fast_2sided"] = stack.install(
            "fast_2sided",
            lambda: install_fast_2sided_hooks(
                qmod,
                convert_mod,
                ribbon_width=ribbon_width,
                lout_cache_dir=lout_cache_dir,
                vision_cache_dir=vision_cache_dir,
                refit_chunk=refit_chunk,
                hout_pr_target=hout_pr_target,
                hout_rho_max=hout_rho_max,
                hout_diag_cap=hout_diag_cap,
            ),
            remove_fast_2sided_hooks,
        )
    summary["encode"] = stack.install(
        "encode_hooks",
        lambda: install_exl3_hooks(
            encode_config,
            role_resolver=lambda k: classify_tensor_role(k)[0],
            target_module=qmod,
        ),
        lambda _h: remove_exl3_hooks(target_module=qmod),
    )
    if enable_block_vo and convert_mod is not None:
        summary["block_vo"] = stack.install(
            "block_vo",
            lambda: install_block_vo_hooks(convert_mod, traits=traits),
            lambda h: remove_block_vo_hooks(convert_mod, h),
        )
    if (
        enable_up_down_fold or enable_ssm_norm_fold or enable_rms_norm_fold
    ) and convert_mod is not None:
        summary["algebraic_fold"] = stack.install(
            "algebraic_fold",
            lambda: install_algebraic_fold_hooks(
                convert_mod,
                enable_up_down_fold=enable_up_down_fold,
                enable_ssm_norm_fold=enable_ssm_norm_fold,
                enable_rms_norm_fold=enable_rms_norm_fold,
                traits=traits,
            ),
            lambda h: remove_algebraic_fold_hooks(convert_mod, h),
        )
    if enable_moe_batch:
        summary["moe_batch"] = stack.enter_context(
            "moe_batch",
            install_moe_batch_hooks(qmod, convert_mod, strict=strict),
        )
    if enable_ptq_hooks:
        opts = dict(ptq_kwargs or {})
        opts.setdefault("hout_diag_cap", hout_diag_cap)
        summary["ptq"] = stack.enter_context(
            "ptq_hooks",
            install_ptq_hooks(
                qmod,
                exl3_linear_mod,
                exl3_moe_aff_mod,
                convert_mod,
                strict=strict,
                **opts,
            ),
        )
    if enable_kernel_hooks and hasattr(qmod, "ext"):
        summary["kernels"] = attach_kernel_hooks(
            stack,
            qmod,
            **dict(kernel_kwargs or {}),
        )
    return summary


__all__ = [
    "DISABLE_MOE_BATCH_ENV",
    "DISABLE_PTQ_HOOKS_ENV",
    "Exl3AdapterDriftError",
    "Exl3HookStack",
    "KernelHookHandle",
    "_ExtDispatchProxy",
    "adaptive_batch_chunk_elems",
    "adaptive_frac_wave",
    "adaptive_max_stack",
    "attach_exl3_adapter",
    "attach_kernel_hooks",
    "build_ungated_moe_affinity_hook",
    "clamp_slab_scales",
    "curvature_weight_context",
    "env_disabled",
    "install_algebraic_fold_hooks",
    "install_block_vo_hooks",
    "install_exl3_hooks",
    "install_fast_2sided_hooks",
    "install_kernel_hooks",
    "install_moe_batch_hooks",
    "install_ptq_hooks",
    "partition_gpu_pairs",
    "remove_algebraic_fold_hooks",
    "remove_block_vo_hooks",
    "remove_exl3_hooks",
    "remove_fast_2sided_hooks",
    "remove_kernel_hooks",
    "require_symbols",
    "resolve_exl3_convert_module",
    "winsorized_quadratic_weights",
]
