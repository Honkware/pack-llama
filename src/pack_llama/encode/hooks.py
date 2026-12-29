"""Reversible exllamav3 encode hooks, metadata registry, and Kronecker refit dispatch."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ..cuda_patch import PATCH_MARKER
from ..hessian import apply_gdn_diag_damping, compute_kronecker_coreq
from ..specs import ArchTrait
from .kron import (
    compute_eh14_scales_with_guards,
    refit_scales_kronecker_batch_fp16,
    refit_scales_kronecker_fp16,
)
from .scales import (
    FP16_OVERFLOW_LIMIT,
    CholeskyCache,
    _is_gdn_out_role,
    select_low_kurtosis_hadamard_signs,
)

_HOOK_LOCK = threading.RLock()
_ACTIVE_HOOKS: dict[int, dict[str, Any]] = {}
_TLS = threading.local()


@dataclass(frozen=True, slots=True)
class Exl3HookConfig:
    """Configuration for stock exllamav3 runtime encode hooks."""

    enable_eh14: bool = True
    enable_overflow_guard: bool = True
    enable_kron_refit: bool = True
    enable_gdn_out: bool = True
    enable_gdn_in_guard: bool = True
    enable_sinkhorn_fisher: bool = True
    enforce_gate_up_lockstep: bool = True
    enable_sign_search: bool = True
    sign_search_trials: int = 6
    enable_cholesky_cache: bool = True
    cache_scaled_ldl: bool = True
    enable_qep: bool = False
    qep_alpha_attn: float = 0.5
    qep_alpha_mlp: float = 0.15
    traits: ArchTrait = ArchTrait.NONE
    refit_rounds: int = 2
    overflow_limit: float = FP16_OVERFLOW_LIMIT
    eh14_cond_threshold: float = 1000.0


def _resolve_exl3_convert_module(target_module: Any) -> Any:
    if target_module is not None:
        return target_module
    for mod_name in (
        "exllamav3.modules.quant.exl3_lib.quantize",
        "exllamav3.conversion.convert",
        "exllamav3.conversion.quantize",
    ):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        "exllamav3 conversion module not found; pass `target_module` explicitly or install exllamav3."
    )


def _enforce_gate_up_lockstep(bpw_map: dict[str, float]) -> dict[str, float]:
    """Enforce K_gate == K_up hard constraint (exllamav3 Issue #502), including .w1/.w3."""
    out = dict(bpw_map)
    for key, val in list(out.items()):
        if "gate_proj" in key:
            up_key = key.replace("gate_proj", "up_proj")
            if up_key in out and out[up_key] != val:
                locked = max(float(val), float(out[up_key]))
                out[key] = locked
                out[up_key] = locked
        elif key.endswith(".w1") or ".w1." in key:
            up_key = key.replace(".w1", ".w3", 1) if ".w1." in key else f"{key[:-3]}.w3"
            if up_key in out and out[up_key] != val:
                locked = max(float(val), float(out[up_key]))
                out[key] = locked
                out[up_key] = locked
    return out


def _coerce_hout_tensor(ho: Any) -> torch.Tensor | None:
    """Coerce packed 2-sided Hessian handles or oversized 2D H_out into a torch.Tensor for kron_refit."""
    if ho is None:
        return None
    if not isinstance(ho, torch.Tensor):
        diag_fn = getattr(ho, "diag", None)
        if callable(diag_fn):
            ho = diag_fn()
        else:
            return None
    if not isinstance(ho, torch.Tensor):
        return None
    if ho.ndim == 2 and ho.shape[0] > 4096:
        return torch.diagonal(ho).detach().to(torch.float32).contiguous()
    return ho


def _is_gdn_in_role(role_or_name: str) -> bool:
    """Return True for GDN recurrent input projections (`in_proj_qkv`, `in_proj_z`, `gdn_in`)."""
    r = role_or_name.strip().lower()
    if not r:
        return False
    if r == "gdn_in" or "gdn_in" in r:
        return True
    return "in_proj_qkv" in r or "in_proj_z" in r


def _extract_role_and_name(
    kwargs: dict[str, Any],
    quant_args: dict[str, Any] | None,
    role_resolver: Callable[[str], str] | None,
) -> tuple[str, str]:
    """Extract normalized `(role, name)` hints from call kwargs and `quant_args`."""
    role = str(kwargs.get("role", "") or "")
    name = str(kwargs.get("name", "") or "")
    if quant_args is not None:
        if not role:
            role = str(quant_args.get("role", "") or "")
        if not name:
            name = str(
                quant_args.get("name")
                or quant_args.get("key")
                or quant_args.get("layer_name")
                or ""
            )
    if not role and role_resolver is not None and name:
        role = str(role_resolver(name) or "")
    return role, name


def _select_qep_alpha(role_or_name: str, cfg: Exl3HookConfig) -> float:
    """Select QEP correction scaling factor for attention vs MLP/MoE roles."""
    low = role_or_name.strip().lower()
    if any(
        tok in low
        for tok in (
            "attn",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv",
            "gdn",
            "linear_attn",
            "out_proj",
            "in_proj",
        )
    ):
        return max(0.0, min(1.0, float(cfg.qep_alpha_attn)))
    return max(0.0, min(1.0, float(cfg.qep_alpha_mlp)))


def _maybe_apply_qep_weight(
    weight: torch.Tensor,
    quant_args: dict[str, Any] | None,
    *,
    role: str,
    name: str,
    is_gdn_in: bool,
    active_cfg: Exl3HookConfig,
    kwargs: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    """Optionally apply Kronecker-CoreQ (GPTAQ/QEP) when dual `(X_q, X_bf16)` buffers exist."""
    if not active_cfg.enable_qep or weight.ndim != 2:
        return weight, None

    qa = quant_args or {}
    kw = kwargs or {}
    x_q = qa.get("X_q")
    if x_q is None:
        x_q = qa.get("x_q", qa.get("X_q_cal"))
    if x_q is None:
        x_q = kw.get("X_q", kw.get("x_q", kw.get("X_q_cal")))

    x_bf16 = qa.get("X_bf16")
    if x_bf16 is None:
        x_bf16 = qa.get("x_bf16", qa.get("X_n_cal"))
    if x_bf16 is None:
        x_bf16 = kw.get("X_bf16", kw.get("x_bf16", kw.get("X_n_cal")))

    if not (isinstance(x_q, torch.Tensor) and isinstance(x_bf16, torch.Tensor)):
        return weight, None
    if x_q.shape != x_bf16.shape or x_q.shape[-1] != weight.shape[0]:
        return weight, None

    ho_raw = (
        None if is_gdn_in else (qa.get("H_out") if qa.get("H_out") is not None else kw.get("H_out"))
    )
    if not is_gdn_in and ho_raw is None:
        ho_raw = qa.get("out_hessian_diag", kw.get("out_hessian_diag"))
    ho_t = None if is_gdn_in else _coerce_hout_tensor(ho_raw)
    if ho_t is not None and ho_t.shape[0] != weight.shape[1]:
        ho_t = None

    sigma_reg = float(qa.get("sigma_reg", kw.get("sigma_reg", 0.025)))
    w_corr, alpha_kl, h_qq = compute_kronecker_coreq(
        x_q.to(device=weight.device),
        x_bf16.to(device=weight.device),
        weight,
        ho_t.to(device=weight.device) if ho_t is not None else None,
        sigma_reg=sigma_reg,
    )
    alpha_role = _select_qep_alpha(role or name, active_cfg)
    w_base = weight.detach().to(torch.float32)
    w_qep = (w_base + alpha_role * (w_corr.to(torch.float32) - w_base)).to(weight.dtype)
    return w_qep, {"alpha_kl": float(alpha_kl), "alpha_role": alpha_role, "h_qq": h_qq}


def _record_su_meta(
    su_t: torch.Tensor,
    quant_args: dict[str, Any],
    *,
    k_dim: int,
    n_dim: int,
    force_h_out_none: bool = False,
) -> None:
    """Stash per-tensor H_out / out_hessian_diag / x_max_abs keyed by su data_ptr for batched refit."""
    x_max = quant_args.get("x_max_abs")
    if force_h_out_none:
        h_out = None
        ho_diag = None
    else:
        h_out = _coerce_hout_tensor(quant_args.get("H_out"))
        ho_diag = _coerce_hout_tensor(quant_args.get("out_hessian_diag"))
        if h_out is None and ho_diag is None:
            h_out = _coerce_hout_tensor(getattr(_TLS, "H_out", None))
        if h_out is None and ho_diag is None and x_max is None:
            return
    store: dict[int, tuple[Any, Any, Any, int, int, bool]] | None = getattr(_TLS, "su_meta", None)
    if store is None:
        store = {}
        _TLS.su_meta = store
    ptr = int(su_t.data_ptr())
    store.pop(ptr, None)
    store[ptr] = (h_out, ho_diag, x_max, int(k_dim), int(n_dim), bool(force_h_out_none))
    while len(store) > 32768:
        oldest = next(iter(store))
        store.pop(oldest, None)


def _pop_su_meta_ex(su_t: torch.Tensor, k_dim: int, n_dim: int) -> tuple[bool, Any, Any, bool]:
    """Pop matching `(found, ho, x_max_abs, force_h_out_none)` for `su_t`."""
    store: dict[int, tuple[Any, ...]] | None = getattr(_TLS, "su_meta", None)
    if not store:
        return False, None, None, False
    rec = store.pop(int(su_t.data_ptr()), None)
    if rec is None:
        return False, None, None, False
    if len(rec) >= 6:
        h_out, ho_diag, x_max, rec_k, rec_n, force_none = rec[:6]
    else:
        h_out, ho_diag, x_max, rec_k, rec_n = rec
        force_none = False
    if rec_k != int(k_dim) or rec_n != int(n_dim):
        return False, None, None, False
    if force_none:
        return True, None, x_max, True
    ho = h_out if h_out is not None else ho_diag
    return True, _coerce_hout_tensor(ho), x_max, False


def _pop_su_meta(su_t: torch.Tensor, k_dim: int, n_dim: int) -> tuple[Any, Any]:
    """Pop matching (ho, x_max_abs) for su_t if recorded by _wrapped_regularize."""
    _found, ho, x_max, _force_none = _pop_su_meta_ex(su_t, k_dim, n_dim)
    return ho, x_max


def _try_kron_refit_single(
    w_t: torch.Tensor,
    q_t: torch.Tensor,
    h_t: torch.Tensor,
    su_t: torch.Tensor,
    sv_t: torch.Tensor,
    ho: Any,
    x_max: Any,
    *,
    rounds: int,
    active_cfg: Exl3HookConfig,
    return_weight_q: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, float, float] | None:
    """Try multiplicative Kronecker FP16 scale refit on one tensor; `ho=None` uses `H_out = I`."""
    if w_t.numel() * 4 > 1_500_000_000:
        return None
    ho_t = _coerce_hout_tensor(ho)
    if ho_t is not None and ho_t.shape[0] != w_t.shape[1]:
        return None
    ho = ho_t
    k_dim, n_dim = w_t.shape
    work_dt = (
        torch.float32 if (q_t.device.type == "cuda" and max(k_dim, n_dim) > 512) else torch.float64
    )
    su_max_abs: torch.Tensor | None = None
    if (
        active_cfg.enable_overflow_guard
        and isinstance(x_max, torch.Tensor)
        and x_max.numel() == k_dim
    ):
        xmax_f = x_max.detach().to(device=q_t.device, dtype=work_dt).reshape(k_dim).abs()
        su_abs = (
            su_t.detach().to(device=q_t.device, dtype=work_dt).reshape(k_dim).abs().clamp(min=1e-12)
        )
        su_max_abs = ((active_cfg.overflow_limit * 0.995) / xmax_f.clamp(min=1e-12)) / su_abs
    r_ones = torch.ones((k_dim,), dtype=work_dt, device=q_t.device)
    c_ones = torch.ones((n_dim,), dtype=work_dt, device=q_t.device)
    try:
        res_refit = refit_scales_kronecker_fp16(
            w_t,
            q_t,
            h_t,
            ho,
            r_ones,
            c_ones,
            rounds=rounds,
            su_max_abs=su_max_abs,
            return_losses=True,
        )
        r_16, c_16, e_before, e_after, den_raw = res_refit  # type: ignore[misc]
        if e_after <= e_before and bool((r_16 > 0).all()) and bool((c_16 > 0).all()):
            den_e = max(den_raw, 1e-30)
            su_f = su_t.detach().to(device=q_t.device, dtype=torch.float32).reshape(k_dim)
            sv_f = sv_t.detach().to(device=q_t.device, dtype=torch.float32).reshape(n_dim)
            r_f = r_16.to(device=q_t.device, dtype=torch.float32).reshape(k_dim)
            c_f = c_16.to(device=q_t.device, dtype=torch.float32).reshape(n_dim)
            # Snap stored suh/svh directly to FP16 so quantized scales match the effective multiplier.
            su_16 = (su_f * r_f).to(torch.float16).to(torch.float32)
            sv_16 = (sv_f * c_f).to(torch.float16).to(torch.float32)
            r_eff = torch.where(
                su_f.abs() > 1e-12, su_16 / su_f.abs().clamp(min=1e-12).copysign(su_f), r_f
            )
            c_eff = torch.where(
                sv_f.abs() > 1e-12, sv_16 / sv_f.abs().clamp(min=1e-12).copysign(sv_f), c_f
            )
            if not (bool((r_eff > 0).all()) and bool((c_eff > 0).all())):
                r_eff, c_eff = r_f, c_f
                su_16, sv_16 = su_f * r_f, sv_f * c_f
            q_new: torch.Tensor | None = None
            if return_weight_q:
                q_new = (
                    q_t
                    * r_eff.to(device=q_t.device, dtype=q_t.dtype).view(k_dim, 1)
                    * c_eff.to(device=q_t.device, dtype=q_t.dtype).view(1, n_dim)
                )
            su_new = su_16.to(device=su_t.device, dtype=su_t.dtype).view(su_t.shape)
            sv_new = sv_16.to(device=sv_t.device, dtype=sv_t.dtype).view(sv_t.shape)
            return q_new, su_new, sv_new, float(e_before / den_e), float(e_after / den_e)
    except RuntimeError:
        return None
    return None


def install_exl3_hooks(
    config: Exl3HookConfig | None = None,
    *,
    target_module: Any = None,
    role_resolver: Callable[[str], str] | None = None,
) -> dict[str, bool]:
    """Thread-safely install pack-llama v2 runtime hooks onto stock exllamav3 convert module.

    Hooks `regularize`, `refit_scales`, `refit_scales_batch`, `quantize_tiles`, and
    Cholesky/LDL caches when present on `target_module`.
    Idempotent: re-installing updates configuration without double-wrapping original functions.
    """
    cfg = config or Exl3HookConfig()
    mod = _resolve_exl3_convert_module(target_module)
    mod_id = id(mod)

    with _HOOK_LOCK:
        entry = _ACTIVE_HOOKS.get(mod_id)
        if entry is None:
            originals: dict[str, Any] = {}
            for name in (
                "regularize",
                "refit_scales",
                "refit_scales_batch",
                "quantize_tiles",
                "cholesky_H",
                "prepare_H",
                "scaled_ldl",
            ):
                if hasattr(mod, name):
                    originals[name] = getattr(mod, name)
            entry = {
                "module": mod,
                "originals": originals,
                "config": cfg,
                "cholesky_cache": CholeskyCache(),
                "calls": {
                    "regularize_eh14": 0,
                    "regularize_orig": 0,
                    "refit_kron": 0,
                    "kron_refit_batch": 0,
                    "sign_search": 0,
                },
            }
            _ACTIVE_HOOKS[mod_id] = entry
        else:
            entry["config"] = cfg
            originals = entry["originals"]

        hooked: dict[str, bool] = {
            "regularize": False,
            "refit_scales": False,
            "refit_scales_batch": False,
            "quantize_tiles": False,
            "cholesky_cache": False,
            "cuda_patch_marker": bool(PATCH_MARKER),
        }

        if "regularize" in originals:
            orig_regularize = originals["regularize"]

            def _wrapped_regularize(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                # Real stock exllamav3 v1.7.5 positional signature:
                # regularize(weight, su, sv, quant_args, verbose, H_diag, pb, skip_g_scale=False, q_fallback=False)
                is_pos_exl3 = (
                    len(args) >= 6
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[3], dict)
                    and isinstance(args[5], torch.Tensor)
                )
                qa_hint = args[3] if is_pos_exl3 else None
                role, mod_name = _extract_role_and_name(kwargs, qa_hint, role_resolver)
                is_gdn_in = active_cfg.enable_gdn_in_guard and (
                    _is_gdn_in_role(role) or _is_gdn_in_role(mod_name)
                )

                if is_pos_exl3:
                    weight = args[0]
                    su_in = args[1]
                    sv_in = args[2]
                    quant_args = args[3]

                    if active_cfg.enable_qep:
                        weight, qep_meta = _maybe_apply_qep_weight(
                            weight,
                            quant_args,
                            role=role,
                            name=mod_name,
                            is_gdn_in=is_gdn_in,
                            active_cfg=active_cfg,
                            kwargs=kwargs,
                        )
                        if qep_meta is not None:
                            args = (weight, *args[1:])
                            entry["calls"]["qep_coreq"] = entry["calls"].get("qep_coreq", 0) + 1

                    if is_gdn_in:
                        # Skip off-diagonal 2-sided hout on GDN recurrent inputs while preserving
                        # online scaled_hessian + H_out=I Kronecker refit.
                        _TLS.out_hessian_diag = None
                        _TLS.H_out = None
                        if quant_args.get("x_max_abs") is not None:
                            _TLS.x_max_abs = quant_args.get("x_max_abs")
                        entry["calls"]["gdn_in_guarded"] = (
                            entry["calls"].get("gdn_in_guarded", 0) + 1
                        )
                    else:
                        _TLS.out_hessian_diag = quant_args.get("out_hessian_diag")
                        _TLS.H_out = quant_args.get("H_out")
                        _TLS.x_max_abs = quant_args.get("x_max_abs")

                    had_k = int(getattr(mod, "had_k", 128))
                    had_n = int(getattr(mod, "had_n", 128))
                    if (
                        active_cfg.enable_sign_search
                        and active_cfg.sign_search_trials > 1
                        and weight.ndim == 2
                        and weight.shape[0] % had_k == 0
                        and weight.shape[1] % had_n == 0
                    ):
                        # Evaluate kurtosis on row/col-normalized weights so sign search reflects post-scale geometry.
                        w_ss = weight.detach().to(torch.float32)
                        r_sc = w_ss.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-6)
                        c_sc = (
                            (w_ss / r_sc).square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-6)
                        )
                        w_norm = w_ss / (r_sc * c_sc)
                        su_cand, sv_cand, _ss_meta = select_low_kurtosis_hadamard_signs(
                            w_norm,
                            su_in,
                            sv_in,
                            had_k=had_k,
                            had_n=had_n,
                            num_trials=int(active_cfg.sign_search_trials),
                            seed=int(quant_args.get("seed", 0)),
                        )
                        if bool(quant_args.get("scaled_hessian", True)):
                            su_in = su_cand
                        sv_in = sv_cand
                        # Propagate sign-searched su_in/sv_in even if falling through to orig_regularize.
                        args = (weight, su_in, sv_in, *args[3:])
                        entry["calls"]["sign_search"] = entry["calls"].get("sign_search", 0) + 1

                if (
                    active_cfg.enable_eh14
                    and is_pos_exl3
                    and hasattr(mod, "block_rms")
                    and hasattr(mod, "blockwise_preapply_had_r_")
                    and hasattr(mod, "blockwise_preapply_had_l_")
                ):
                    weight = args[0]
                    su_in = args[1]
                    sv_in = args[2]
                    quant_args = args[3]
                    verbose = bool(args[4])
                    H_diag = args[5]
                    pb = args[6] if len(args) >= 7 else kwargs.get("pb")
                    skip_g_scale = (
                        bool(args[7]) if len(args) >= 8 else bool(kwargs.get("skip_g_scale", False))
                    )
                    q_fallback = (
                        bool(args[8]) if len(args) >= 9 else bool(kwargs.get("q_fallback", False))
                    )
                    had_k = int(getattr(mod, "had_k", 128))
                    had_n = int(getattr(mod, "had_n", 128))

                    if not q_fallback and H_diag.numel() == weight.shape[0]:
                        hc_cache: dict[tuple[Any, ...], float] = entry.setdefault(
                            "h_cond_cache", {}
                        )
                        hc_ver = -1 if H_diag.is_inference() else int(H_diag._version)
                        hc_key = (
                            int(H_diag.data_ptr()),
                            tuple(H_diag.shape),
                            str(H_diag.device),
                            hc_ver,
                            id(H_diag),
                        )
                        h_cond = hc_cache.get(hc_key)
                        if h_cond is None:
                            h_chk = H_diag.detach().to(torch.float32).clamp(min=1e-12)
                            h_cond = float((h_chk.max() / h_chk.median().clamp(min=1e-12)).item())
                            if len(hc_cache) >= 64:
                                hc_cache.clear()
                            hc_cache[hc_key] = h_cond
                        use_eh14 = _is_gdn_out_role(role) or (
                            h_cond >= active_cfg.eh14_cond_threshold
                        )
                        if not use_eh14 and weight.ndim == 2:
                            # Cauchy-Schwarz optimality ratio: (mean(sqrt(e*h)))^2 / mean(e*h) <= 0.92.
                            e_chk = (
                                weight.detach()
                                .to(torch.float32)
                                .square()
                                .mean(dim=1)
                                .clamp(min=1e-12)
                            )
                            h_chk = (
                                H_diag.detach()
                                .to(device=weight.device, dtype=torch.float32)
                                .clamp(min=1e-12)
                            )
                            eh = e_chk * h_chk
                            cs_ratio = float(
                                ((eh.sqrt().mean().square()) / eh.mean().clamp(min=1e-30)).item()
                            )
                            if cs_ratio <= 0.92:
                                use_eh14 = True
                    else:
                        use_eh14 = False

                    if use_eh14:
                        codebook_scale = float(getattr(mod, "codebook_scale", 1.00031))
                        force_out_scales = quant_args.get("apply_out_scales")
                        quant_args["out_scales_hessian"] = False
                        apply_out_scales = (
                            True if force_out_scales is None else bool(force_out_scales)
                        )

                        out_channel_scales = mod.block_rms(weight, dim=0, keepdim=True)
                        mean_out = float(out_channel_scales.mean().item())
                        if mean_out > 1e-30:
                            out_channel_scales = out_channel_scales / mean_out
                            quant_args["zeros"] = False
                            out_hessian_diag = quant_args.get("out_hessian_diag")
                            out_sensitivity = quant_args.get("out_sensitivity")
                            if (
                                out_hessian_diag is not None
                                and force_out_scales is None
                                and hasattr(mod, "sensitivity_out_scales")
                            ):
                                h_scales = mod.sensitivity_out_scales(
                                    out_channel_scales, out_hessian_diag
                                )
                                if h_scales is not None:
                                    out_channel_scales = h_scales
                                    quant_args["out_scales_hessian"] = True
                            elif (
                                out_sensitivity is not None
                                and force_out_scales is None
                                and hasattr(mod, "out_scales_ratio")
                            ):
                                ratio = mod.out_scales_ratio(out_channel_scales, out_sensitivity)
                                max_ratio = float(getattr(mod, "out_scales_max_ratio", 1.05))
                                if ratio is not None:
                                    apply_out_scales = ratio <= max_ratio
                        else:
                            quant_args["zeros"] = True
                            if force_out_scales is not None:
                                apply_out_scales = True

                        zero_out_scales = out_channel_scales.abs() < 1e-30
                        sv = sv_in
                        if apply_out_scales:
                            out_channel_scales = out_channel_scales.clone()
                            out_channel_scales[zero_out_scales] = 0.1
                            sv = (sv * out_channel_scales + 1e-10).to(torch.float16).float()
                            sv = torch.where(zero_out_scales, torch.ones_like(sv), sv)

                        weight /= sv
                        if apply_out_scales:
                            sv = sv.clone()
                            sv[zero_out_scales] = 0.0

                        # After dividing by YAQA sv, right-Hadamard mixes columns uniformly, so
                        # row energy e_u is unweighted post-sv mean square (do not double-count ho_w).
                        e_u = weight.float().square().mean(dim=1, keepdim=True)

                        mod.blockwise_preapply_had_r_(weight, had_n)

                        rms_ref = mod.block_rms(weight, dim=1, keepdim=True)
                        h_d = (
                            H_diag.detach()
                            .to(device=weight.device, dtype=torch.float32)
                            .clamp(min=1e-12)
                        )
                        h_norm = (h_d / h_d.mean().clamp(min=1e-12) + 0.02).view(-1, 1)
                        in_channel_scales = (e_u.clamp(min=1e-30) / h_norm).pow(0.25)
                        # Match global mean magnitude to block_rms and bound relative ratio to [0.4, 2.5].
                        valid_rows = e_u >= 1e-30
                        if bool(valid_rows.any()):
                            scale_match = rms_ref[valid_rows].mean().clamp(
                                min=1e-12
                            ) / in_channel_scales[valid_rows].mean().clamp(min=1e-12)
                            in_channel_scales = in_channel_scales * scale_match
                            rel = (in_channel_scales / rms_ref.clamp(min=1e-12)).clamp(
                                min=0.4, max=2.5
                            )
                            in_channel_scales = rel * rms_ref
                        in_channel_scales[~valid_rows] = 0.1

                        su = (su_in * in_channel_scales / (-codebook_scale) + 1e-10).float()
                        if active_cfg.enable_overflow_guard:
                            x_max_abs = quant_args.get("x_max_abs")
                            if isinstance(x_max_abs, torch.Tensor):
                                xmax = (
                                    x_max_abs.detach()
                                    .to(device=su.device, dtype=torch.float32)
                                    .abs()
                                    .view(-1, 1)
                                )
                            else:
                                # Conservative 12-sigma upper bound from H_diag when x_max_abs is absent
                                xmax = (h_d.sqrt() * 12.0).view(-1, 1)
                            su_lim = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                            su = torch.clamp(su, min=-su_lim, max=su_lim)
                        su = su.to(torch.float16).float()
                        su = torch.where(su.abs() < 1e-12, torch.full_like(su, 1e-4), su)

                        weight /= su
                        mod.blockwise_preapply_had_l_(weight, had_k)

                        if not skip_g_scale and hasattr(mod, "g_scale_gss"):
                            g_scale, mse_scale = mod.g_scale_gss(weight, False, quant_args, pb=pb)
                        else:
                            g_scale = 1.0
                            mse_scale = None
                        weight *= g_scale
                        su = (su / g_scale).to(torch.float16).float()

                        if verbose:
                            print(
                                f"     - [pack-llama (e/h)^1/4] su/sv std: {su.std().item():.6f}   {sv.std().item():.6f}"
                            )
                            print(f"     - global scale: {g_scale:.6f}")
                            if mse_scale is not None:
                                print(f"     - sample mse: {mse_scale.item():.6f}")
                            print(f"     - apply_out_scales: {apply_out_scales}")

                        _record_su_meta(
                            su,
                            quant_args,
                            k_dim=weight.shape[0],
                            n_dim=weight.shape[1],
                            force_h_out_none=is_gdn_in,
                        )
                        entry["calls"]["regularize_eh14"] += 1
                        return apply_out_scales, weight, g_scale, su, sv

                # GDN out_proj multiplicative diagonal damping hook.
                if (
                    active_cfg.enable_gdn_out
                    and _is_gdn_out_role(role)
                    and "H" in kwargs
                    and isinstance(kwargs["H"], torch.Tensor)
                ):
                    kwargs["H"] = apply_gdn_diag_damping(kwargs["H"])

                if (
                    active_cfg.enable_eh14
                    and "W" in kwargs
                    and "H" in kwargs
                    and "su_sign" in kwargs
                    and "sv_sign" in kwargs
                ):
                    w_kw = kwargs["W"]
                    if active_cfg.enable_qep:
                        w_kw, qep_meta_kw = _maybe_apply_qep_weight(
                            w_kw,
                            None,
                            role=role,
                            name=mod_name,
                            is_gdn_in=is_gdn_in,
                            active_cfg=active_cfg,
                            kwargs=kwargs,
                        )
                        if qep_meta_kw is not None:
                            kwargs["W"] = w_kw
                            entry["calls"]["qep_coreq"] = entry["calls"].get("qep_coreq", 0) + 1
                    ho_kw = None if is_gdn_in else kwargs.get("H_out")
                    x_max = kwargs.get("x_max_abs") if active_cfg.enable_overflow_guard else None
                    su, sv, meta = compute_eh14_scales_with_guards(
                        w_kw,
                        kwargs["H"],
                        ho_kw,
                        kwargs["su_sign"],
                        kwargs["sv_sign"],
                        kwargs.get("had_r_fn"),
                        x_max_abs=x_max,
                        role=role,
                        traits=active_cfg.traits,
                        block_energy_ratio=float(kwargs.get("block_energy_ratio", 1.0)),
                    )
                    entry["calls"]["regularize_eh14"] += 1
                    return su, sv, meta

                entry["calls"]["regularize_orig"] += 1
                res = orig_regularize(*args, **kwargs)
                if (
                    isinstance(res, tuple)
                    and len(res) >= 4
                    and isinstance(res[3], torch.Tensor)
                    and len(args) >= 4
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[3], dict)
                    and args[0].ndim == 2
                ):
                    _record_su_meta(
                        res[3],
                        args[3],
                        k_dim=args[0].shape[0],
                        n_dim=args[0].shape[1],
                        force_h_out_none=is_gdn_in,
                    )
                if (
                    active_cfg.enable_overflow_guard
                    and isinstance(res, tuple)
                    and len(res) >= 2
                    and isinstance(res[0], torch.Tensor)
                    and "x_max_abs" in kwargs
                    and kwargs["x_max_abs"] is not None
                ):
                    su_t = res[0]
                    xmax = (
                        kwargs["x_max_abs"]
                        .detach()
                        .to(device=su_t.device, dtype=torch.float32)
                        .abs()
                    )
                    limit = (active_cfg.overflow_limit * 0.995) / xmax.clamp(min=1e-12)
                    su_clamped = torch.clamp(su_t.to(torch.float32), min=-limit, max=limit).to(
                        su_t.dtype
                    )
                    return (su_clamped, *res[1:])
                return res

            mod.regularize = _wrapped_regularize
            hooked["regularize"] = True

        if "refit_scales" in originals:
            orig_refit = originals["refit_scales"]

            def _wrapped_refit_scales(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                rf_role, rf_name = _extract_role_and_name(kwargs, None, role_resolver)
                rf_gdn_in = active_cfg.enable_gdn_in_guard and (
                    _is_gdn_in_role(rf_role) or _is_gdn_in_role(rf_name)
                )
                if active_cfg.enable_kron_refit and all(
                    k in kwargs for k in ("W_tgt", "Q", "H_in", "su", "sv")
                ):
                    entry["calls"]["kron_refit"] = entry["calls"].get("kron_refit", 0) + 1
                    ho_kw = None if rf_gdn_in else kwargs.get("H_out")
                    return refit_scales_kronecker_fp16(
                        kwargs["W_tgt"],
                        kwargs["Q"],
                        kwargs["H_in"],
                        ho_kw,
                        kwargs["su"],
                        kwargs["sv"],
                        rounds=int(kwargs.get("rounds", active_cfg.refit_rounds)),
                        su_max_abs=kwargs.get("su_max_abs"),
                        zero_v=kwargs.get("zero_v"),
                    )
                ho = getattr(_TLS, "H_out", None)
                if ho is None:
                    ho = getattr(_TLS, "out_hessian_diag", None)
                x_max_tls = getattr(_TLS, "x_max_abs", None)
                _TLS.H_out = None
                _TLS.out_hessian_diag = None
                _TLS.x_max_abs = None
                if (
                    active_cfg.enable_kron_refit
                    and len(args) >= 5
                    and isinstance(args[0], torch.Tensor)
                    and isinstance(args[1], torch.Tensor)
                    and isinstance(args[2], torch.Tensor)
                    and isinstance(args[3], torch.Tensor)
                    and isinstance(args[4], torch.Tensor)
                ):
                    w_t, q_t, h_t, su_t, sv_t = args[0], args[1], args[2], args[3], args[4]
                    _found, ho_meta, xm_meta, force_none = _pop_su_meta_ex(
                        su_t, w_t.shape[0], w_t.shape[1]
                    )
                    if rf_gdn_in or force_none:
                        ho_eff: Any = None
                    else:
                        ho_eff = ho_meta if ho_meta is not None else ho
                        ho_chk = _coerce_hout_tensor(ho_eff)
                        if (
                            ho_meta is None
                            and ho_chk is not None
                            and ho_chk.shape[0] != w_t.shape[1]
                        ):
                            # Ignore stale TLS H_out from a differently shaped layer; run H_out = I.
                            ho_eff = None
                    xm_eff = xm_meta if xm_meta is not None else x_max_tls
                    rounds = (
                        int(args[5])
                        if len(args) >= 6
                        else int(kwargs.get("rounds", active_cfg.refit_rounds))
                    )
                    kron_res = _try_kron_refit_single(
                        w_t,
                        q_t,
                        h_t,
                        su_t,
                        sv_t,
                        ho_eff,
                        xm_eff,
                        rounds=rounds,
                        active_cfg=active_cfg,
                    )
                    if kron_res is not None:
                        entry["calls"]["kron_refit_pos"] = (
                            entry["calls"].get("kron_refit_pos", 0) + 1
                        )
                        entry["calls"]["kron_refit"] = entry["calls"].get("kron_refit", 0) + 1
                        if ho_eff is None:
                            entry["calls"]["kron_refit_identity"] = (
                                entry["calls"].get("kron_refit_identity", 0) + 1
                            )
                        return kron_res
                return orig_refit(*args, **kwargs)

            mod.refit_scales = _wrapped_refit_scales
            hooked["refit_scales"] = True

        if "refit_scales_batch" in originals:
            orig_refit_batch = originals["refit_scales_batch"]

            def _wrapped_refit_scales_batch(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                # Stock exllamav3 v1.7.5 signature:
                # refit_scales_batch(W_list, Q_list, H_list, su_list, sv_list, shared_H, rounds=2, damping=0.0)
                if not active_cfg.enable_kron_refit or len(args) < 5:
                    return orig_refit_batch(*args, **kwargs)
                w_list, q_list, h_list, su_list, sv_list = (
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                )
                if not (
                    isinstance(w_list, list)
                    and isinstance(q_list, list)
                    and isinstance(h_list, list)
                    and isinstance(su_list, list)
                    and isinstance(sv_list, list)
                    and len(w_list) > 0
                ):
                    return orig_refit_batch(*args, **kwargs)

                shared_H = bool(args[5]) if len(args) >= 6 else bool(kwargs.get("shared_H", False))
                rounds = (
                    int(args[6])
                    if len(args) >= 7
                    else int(kwargs.get("rounds", active_cfg.refit_rounds))
                )
                n_tot = len(w_list)

                kron_1d_groups: dict[tuple[Any, ...], list[tuple[int, torch.Tensor, Any]]] = {}
                kron_single: list[tuple[int, Any, Any]] = []
                plain_idx: list[int] = []

                for idx in range(n_tot):
                    w_t = w_list[idx]
                    q_t = q_list[idx]
                    su_t = su_list[idx]
                    sv_t = sv_list[idx]
                    h_t = h_list[0] if shared_H else (h_list[idx] if idx < len(h_list) else None)
                    if not all(isinstance(t, torch.Tensor) for t in (w_t, q_t, su_t, sv_t, h_t)):
                        plain_idx.append(idx)
                        continue
                    _found, ho_i, x_max_i, force_none = _pop_su_meta_ex(
                        su_t, w_t.shape[0], w_t.shape[1]
                    )
                    if force_none and w_t.numel() * 4 <= 1_500_000_000:
                        # GDN recurrent input projection: apply H_out = I Kronecker refit.
                        kron_single.append((idx, None, x_max_i))
                        continue
                    if (
                        not isinstance(ho_i, torch.Tensor)
                        or ho_i.shape[0] != w_t.shape[1]
                        or w_t.numel() * 4 > 1_500_000_000
                    ):
                        plain_idx.append(idx)
                        continue
                    if ho_i.ndim == 1:
                        has_xm = (
                            active_cfg.enable_overflow_guard
                            and isinstance(x_max_i, torch.Tensor)
                            and x_max_i.numel() == w_t.shape[0]
                        )
                        gkey = (tuple(w_t.shape), str(q_t.device), has_xm)
                        kron_1d_groups.setdefault(gkey, []).append(
                            (idx, ho_i, x_max_i if has_xm else None)
                        )
                    else:
                        kron_single.append((idx, ho_i, x_max_i))

                if not kron_1d_groups and not kron_single:
                    return orig_refit_batch(*args, **kwargs)

                su_out: list[Any] = [None] * n_tot
                sv_out: list[Any] = [None] * n_tot
                err_out: list[Any] = [0.0] * n_tot
                replaced = 0

                # Fast batched Kronecker refit for same-shape 1D out_hessian_diag tensors (e.g. MoE expert batches).
                for (_shape, _dev_s, has_xm), items in kron_1d_groups.items():
                    if len(items) == 1:
                        kron_single.append(items[0])
                        continue
                    g_idxs = [it[0] for it in items]
                    dev_g = q_list[g_idxs[0]].device
                    k_dim, n_dim = w_list[g_idxs[0]].shape
                    work_dt = (
                        torch.float32
                        if (dev_g.type == "cuda" and max(k_dim, n_dim) > 512)
                        else torch.float64
                    )
                    try:
                        w_b = torch.stack(
                            [w_list[i].detach().to(device=dev_g, dtype=work_dt) for i in g_idxs],
                            dim=0,
                        )
                        q_b = torch.stack(
                            [q_list[i].detach().to(device=dev_g, dtype=work_dt) for i in g_idxs],
                            dim=0,
                        )
                        if shared_H:
                            h_b = h_list[0].detach().to(device=dev_g, dtype=work_dt).unsqueeze(0)
                        else:
                            h_b = torch.stack(
                                [
                                    h_list[i].detach().to(device=dev_g, dtype=work_dt)
                                    for i in g_idxs
                                ],
                                dim=0,
                            )
                        ho_b = torch.stack(
                            [
                                it[1].detach().to(device=dev_g, dtype=work_dt).reshape(n_dim)
                                for it in items
                            ],
                            dim=0,
                        )
                        su_cap_b: torch.Tensor | None = None
                        if has_xm:
                            caps = []
                            for i, _ho, xm in items:
                                xmax_f = (
                                    xm.detach().to(device=dev_g, dtype=work_dt).reshape(k_dim).abs()
                                )
                                su_abs = (
                                    su_list[i]
                                    .detach()
                                    .to(device=dev_g, dtype=work_dt)
                                    .reshape(k_dim)
                                    .abs()
                                    .clamp(min=1e-12)
                                )
                                caps.append(
                                    ((active_cfg.overflow_limit * 0.995) / xmax_f.clamp(min=1e-12))
                                    / su_abs
                                )
                            su_cap_b = torch.stack(caps, dim=0)
                        r_ones_b = torch.ones((len(g_idxs), k_dim), dtype=work_dt, device=dev_g)
                        c_ones_b = torch.ones((len(g_idxs), n_dim), dtype=work_dt, device=dev_g)
                        r16_b, c16_b, e_bef_l, e_aft_l, den_l = refit_scales_kronecker_batch_fp16(
                            w_b,
                            q_b,
                            h_b,
                            ho_b,
                            r_ones_b,
                            c_ones_b,
                            rounds=rounds,
                            su_max_abs_batch=su_cap_b,
                        )
                        for bi, idx in enumerate(g_idxs):
                            if (
                                e_aft_l[bi] <= e_bef_l[bi]
                                and bool((r16_b[bi] > 0).all())
                                and bool((c16_b[bi] > 0).all())
                            ):
                                den_e = max(den_l[bi], 1e-30)
                                su_t = su_list[idx]
                                sv_t = sv_list[idx]
                                su_out[idx] = (
                                    (
                                        su_t.float().reshape(-1)
                                        * r16_b[bi].to(device=su_t.device, dtype=torch.float32)
                                    )
                                    .to(su_t.dtype)
                                    .view(su_t.shape)
                                )
                                sv_out[idx] = (
                                    (
                                        sv_t.float().reshape(-1)
                                        * c16_b[bi].to(device=sv_t.device, dtype=torch.float32)
                                    )
                                    .to(sv_t.dtype)
                                    .view(sv_t.shape)
                                )
                                err_out[idx] = float(e_aft_l[bi] / den_e)
                                replaced += 1
                            else:
                                plain_idx.append(idx)
                    except RuntimeError:
                        kron_single.extend(items)

                for idx, ho_i, x_max_i in kron_single:
                    h_t = h_list[0] if shared_H else h_list[idx]
                    kron_res = _try_kron_refit_single(
                        w_list[idx],
                        q_list[idx],
                        h_t,
                        su_list[idx],
                        sv_list[idx],
                        ho_i,
                        x_max_i,
                        rounds=rounds,
                        active_cfg=active_cfg,
                        return_weight_q=False,
                    )
                    if kron_res is not None:
                        _q_new, su_new, sv_new, _e_bef, e_aft = kron_res
                        su_out[idx] = su_new
                        sv_out[idx] = sv_new
                        err_out[idx] = e_aft
                        replaced += 1
                    else:
                        plain_idx.append(idx)

                if plain_idx:
                    plain_idx.sort()
                    p_w = [w_list[i] for i in plain_idx]
                    p_q = [q_list[i] for i in plain_idx]
                    p_h = [h_list[0]] if shared_H else [h_list[i] for i in plain_idx]
                    p_su = [su_list[i] for i in plain_idx]
                    p_sv = [sv_list[i] for i in plain_idx]
                    plain_res = orig_refit_batch(p_w, p_q, p_h, p_su, p_sv, *args[5:], **kwargs)
                    if isinstance(plain_res, tuple) and len(plain_res) == 3:
                        r_su, r_sv, r_err = plain_res
                        if len(r_su) == len(plain_idx):
                            for k_i, idx in enumerate(plain_idx):
                                su_out[idx] = r_su[k_i]
                                sv_out[idx] = r_sv[k_i]
                                err_out[idx] = r_err[k_i]
                        elif len(r_su) == n_tot:
                            for idx in plain_idx:
                                su_out[idx] = r_su[idx]
                                sv_out[idx] = r_sv[idx]
                                err_out[idx] = r_err[idx]
                        else:
                            for idx in plain_idx:
                                su_out[idx] = su_list[idx]
                                sv_out[idx] = sv_list[idx]
                                err_out[idx] = 0.0
                    else:
                        for idx in plain_idx:
                            su_out[idx] = su_list[idx]
                            sv_out[idx] = sv_list[idx]
                            err_out[idx] = 0.0

                if replaced > 0:
                    entry["calls"]["kron_refit_batch"] = (
                        entry["calls"].get("kron_refit_batch", 0) + replaced
                    )
                return su_out, sv_out, err_out

            mod.refit_scales_batch = _wrapped_refit_scales_batch
            hooked["refit_scales_batch"] = True

        if "quantize_tiles" in originals:
            orig_qt = originals["quantize_tiles"]

            def _wrapped_quantize_tiles(*args: Any, **kwargs: Any) -> Any:
                active_cfg: Exl3HookConfig = entry["config"]
                if active_cfg.enforce_gate_up_lockstep and isinstance(kwargs.get("bpw_map"), dict):
                    kwargs["bpw_map"] = _enforce_gate_up_lockstep(kwargs["bpw_map"])
                return orig_qt(*args, **kwargs)

            mod.quantize_tiles = _wrapped_quantize_tiles
            hooked["quantize_tiles"] = True

        for chol_name in ("cholesky_H", "prepare_H", "scaled_ldl"):
            if chol_name == "scaled_ldl" and not entry["config"].cache_scaled_ldl:
                continue
            if chol_name in originals:
                orig_chol = originals[chol_name]
                chol_cache: CholeskyCache = entry["cholesky_cache"]

                def _make_chol_wrapper(
                    fn: Any, c_obj: CholeskyCache, fn_name: str
                ) -> Callable[..., Any]:
                    def _wrapped_chol(*args: Any, **kwargs: Any) -> Any:
                        active_cfg: Exl3HookConfig = entry["config"]
                        h_arg = args[0] if args else kwargs.get("H", kwargs.get("H_orig"))
                        if (
                            active_cfg.enable_cholesky_cache
                            and (fn_name != "scaled_ldl" or active_cfg.cache_scaled_ldl)
                            and isinstance(h_arg, torch.Tensor)
                            and h_arg.ndim == 2
                            and h_arg.shape[0] == h_arg.shape[1]
                        ):
                            sig = float(kwargs.get("sigma_reg", 0.0))
                            extra_key: Any = None
                            if fn_name == "scaled_ldl":
                                su_arg = args[1] if len(args) >= 2 else kwargs.get("su")
                                qa_arg = args[2] if len(args) >= 3 else kwargs.get("quant_args")
                                if isinstance(qa_arg, dict) and "sigma_reg" in qa_arg:
                                    sig = float(qa_arg["sigma_reg"])
                                if isinstance(su_arg, torch.Tensor) and su_arg.numel() > 0:
                                    su_f = su_arg.detach().reshape(-1)
                                    # Pack all su stats into 1 GPU-CPU sync; bypass cache when su is non-constant
                                    # (per-tensor in_channel_scales have ~0% hit rate and would pin dead VRAM).
                                    su_stats = (
                                        torch.stack(
                                            (
                                                su_f.min(),
                                                su_f.max(),
                                                su_f.sum(),
                                                su_f.square().sum(),
                                                su_f[0],
                                                su_f[-1],
                                            )
                                        )
                                        .to(torch.float64)
                                        .tolist()
                                    )
                                    if abs(float(su_stats[1]) - float(su_stats[0])) > 1e-6:
                                        return fn(*args, **kwargs)
                                    extra_key = (
                                        fn_name,
                                        su_f.data_ptr(),
                                        tuple(su_f.shape),
                                        str(su_f.dtype),
                                        float(su_stats[2]),
                                        float(su_stats[3]),
                                        float(su_stats[4]),
                                        float(su_stats[5]),
                                    )
                                else:
                                    return fn(*args, **kwargs)
                            return c_obj.get_or_compute(
                                h_arg, sig, lambda: fn(*args, **kwargs), extra_key=extra_key
                            )
                        return fn(*args, **kwargs)

                    return _wrapped_chol

                setattr(mod, chol_name, _make_chol_wrapper(orig_chol, chol_cache, chol_name))
                hooked["cholesky_cache"] = True

        return hooked


def remove_exl3_hooks(*, target_module: Any = None) -> bool:
    """Thread-safely restore all original exllamav3 functions hooked by `install_exl3_hooks`."""
    with _HOOK_LOCK:
        if target_module is not None:
            entry = _ACTIVE_HOOKS.pop(id(target_module), None)
            if entry is None:
                return False
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
            if "cholesky_cache" in entry:
                entry["cholesky_cache"].clear()
            return True

        if not _ACTIVE_HOOKS:
            return False
        for entry in list(_ACTIVE_HOOKS.values()):
            for name, orig_fn in entry["originals"].items():
                setattr(entry["module"], name, orig_fn)
            if "cholesky_cache" in entry:
                entry["cholesky_cache"].clear()
        _ACTIVE_HOOKS.clear()
        return True
