"""Pure EXL3 encode configuration, metadata registry, QEP, and Kronecker refit helpers."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..core.specs import ArchTrait
from ..ldlq.hessian import compute_kronecker_coreq
from .kron import refit_scales_kronecker_fp16
from .scales import FP16_OVERFLOW_LIMIT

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
    enable_sinkhorn_fisher: bool = False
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
    hout_pr_target: float = 0.05
    hout_rho_max: float = 0.95
    hout_diag_cap: float = 16.0
    hout_max_2d_dim: int = 4096
    enable_hz_weighted_hin: bool = False
    hz_hin_beta: float = 0.5
    hz_hessians_dir: Path | None = None
    hz_max_in_dim: int = 8192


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


def _coerce_hout_tensor(
    ho: Any,
    *,
    pr_target: float = 0.0,
    rho_max: float = 0.95,
    diag_cap: float = 0.0,
    max_2d_dim: int = 4096,
) -> torch.Tensor | None:
    """Coerce packed 2-sided Hessian handles or 2D H_out into a torch.Tensor for kron_refit."""
    if ho is None:
        return None
    lim_2d = max(1, int(max_2d_dim))
    if not isinstance(ho, torch.Tensor):
        shape = tuple(int(x) for x in getattr(ho, "shape", ()))
        n_dim = shape[0] if shape else 0
        if 0 < n_dim <= lim_2d:
            unpack_fn = getattr(ho, "unpack_scaled", None)
            to_fn = getattr(ho, "to", None)
            if callable(unpack_fn):
                ones = torch.ones((n_dim,), dtype=torch.float32, device="cpu")
                ho = unpack_fn(torch.device("cpu"), ones)
            elif callable(to_fn):
                ho = to_fn(torch.device("cpu"))
            else:
                diag_fn = getattr(ho, "diag", None)
                ho = diag_fn() if callable(diag_fn) else None
        else:
            diag_fn = getattr(ho, "diag", None)
            ho = diag_fn() if callable(diag_fn) else None
    if not isinstance(ho, torch.Tensor):
        return None
    if ho.ndim == 2 and ho.shape[0] > lim_2d:
        d_vec = torch.diagonal(ho).detach().to(torch.float32).contiguous()
        if diag_cap > 0.0:
            from ..ldlq.hessian import cap_hout_diag

            d_vec = cap_hout_diag(d_vec, max_ratio=diag_cap)
        return d_vec
    if ho.ndim == 2 and pr_target > 0.0:
        from ..ldlq.hessian import pr_targeted_shrink_hout

        shrunk, _rho, _pb, _pa = pr_targeted_shrink_hout(
            ho, pr_target=pr_target, rho_max=rho_max, in_place=False
        )
        return shrunk
    if ho.ndim == 1 and diag_cap > 0.0:
        from ..ldlq.hessian import cap_hout_diag

        return cap_hout_diag(ho, max_ratio=diag_cap)
    return ho


def blend_hin_trace_matched(
    h_std: torch.Tensor,
    h_hz: torch.Tensor | None,
    *,
    beta: float = 0.5,
) -> torch.Tensor:
    """Trace-matched convex blend `(1 - beta) * H_in_std + beta * (tr(H_std)/tr(H_hz)) * H_in_hz`.

    Accepts 2D `(K, K)` `h_std` and either 2D `(K, K)` `h_hz`, 1D packed upper-tri `K*(K+1)//2`
    `h_hz`, or 1D diagonal `(K,)` `hin_hz_diag` (applied via in-place symmetric PSD congruence
    scaling `D^{1/2} H_std D^{1/2}` preserving correlations and trace with zero extra `(K, K)`
    allocation). Gracefully returns `h_std` when `h_hz` is absent or zero.
    """
    b = max(0.0, min(1.0, float(beta)))
    if h_hz is None or b <= 0.0 or h_std.ndim != 2 or h_std.shape[0] != h_std.shape[1]:
        return h_std
    k_dim = int(h_std.shape[0])
    if k_dim <= 0:
        return h_std

    work_dt = torch.float32 if h_std.is_cuda else torch.float64
    if h_hz.ndim == 1 and h_hz.numel() == k_dim:
        s_std = h_std.detach().to(dtype=work_dt)
        s_std = 0.5 * (s_std + s_std.T)
        d_std = torch.diagonal(s_std)
        d_hz = h_hz.detach().to(device=h_std.device, dtype=work_dt).clamp(min=0.0)
        tr_std = float(d_std.sum().item())
        tr_hz = float(d_hz.sum().item())
        if tr_hz <= 1e-30 or tr_std <= 0.0:
            return h_std
        d_tgt = (1.0 - b) * d_std + b * (tr_std / tr_hz) * d_hz
        eps = max(1e-30, 1e-12 * (tr_std / max(1, k_dim)))
        ratio = torch.where(
            d_std > eps, d_tgt / d_std.clamp(min=eps), torch.ones_like(d_std)
        ).clamp(min=0.0, max=64.0)
        scale = torch.sqrt(ratio)
        s_std.mul_(scale[:, None]).mul_(scale[None, :])
        tr_after = float(torch.diagonal(s_std).sum().item())
        if tr_after > 1e-30 and abs(tr_after - tr_std) > 1e-6 * tr_std:
            s_std.mul_(tr_std / tr_after)
        return s_std.to(dtype=h_std.dtype).contiguous()

    if h_hz.ndim == 1:
        if h_hz.numel() != k_dim * (k_dim + 1) // 2:
            return h_std
        from ..core.sym_ops import unpack_sym_fast

        hz_2d = unpack_sym_fast(h_hz, k_dim, h_std.device)
    elif h_hz.ndim == 2 and h_hz.shape == (k_dim, k_dim):
        hz_2d = h_hz.detach().to(device=h_std.device)
    else:
        return h_std

    s_std = h_std.detach().to(dtype=work_dt)
    s_std = 0.5 * (s_std + s_std.T)
    s_hz = hz_2d.detach().to(device=h_std.device, dtype=work_dt)
    s_hz = 0.5 * (s_hz + s_hz.T)

    tr_std = float(torch.diagonal(s_std).sum().item())
    tr_hz = float(torch.diagonal(s_hz).sum().item())
    if tr_hz <= 1e-30 or tr_std <= 0.0:
        return h_std
    s_hz_matched = s_hz * (tr_std / tr_hz)
    blended = (1.0 - b) * s_std + b * s_hz_matched
    return blended.to(dtype=h_std.dtype).contiguous()


def _load_hin_hz_for_quant_args(
    quant_args: dict[str, Any] | None,
    k_dim: int,
    device: torch.device,
    default_dir: Path | None = None,
) -> torch.Tensor | None:
    """Resolve `hin_hz` (or 1D `hin_hz_diag`) from `quant_args` or `{hessians_dir}/{key}.safetensors`.

    Stock exllamav3 quant_args carry `key` only, so `default_dir` names the shard directory.
    Returns None when the shard or its `hin_hz`/`hin_hz_diag` entry is missing (lm_head, GDN
    inputs and MoE experts have none). Raises RuntimeError when the data is there but cannot be used.
    """
    if not isinstance(quant_args, dict):
        return None
    key = quant_args.get("key") or quant_args.get("name") or quant_args.get("layer_name")

    def _checked(t: torch.Tensor, source: str, *, allow_1d_diag: bool = False) -> torch.Tensor:
        is_full_2d = t.ndim == 2 and t.shape == (k_dim, k_dim)
        is_packed = t.ndim == 1 and t.numel() == k_dim * (k_dim + 1) // 2
        is_diag = allow_1d_diag and t.ndim == 1 and t.numel() == k_dim
        if is_full_2d or is_packed or is_diag:
            return t.detach().to(device=device)
        exp = (
            f"({k_dim},)"
            if allow_1d_diag
            else f"({k_dim}, {k_dim}) or packed ({k_dim * (k_dim + 1) // 2},)"
        )
        raise RuntimeError(
            f"hin_hz for {key or 'unnamed tensor'} in {source} has shape {tuple(t.shape)}, "
            f"expected {exp}"
        )

    direct = quant_args.get("H_in_hz")
    if direct is None:
        direct = quant_args.get("hin_hz")
    if isinstance(direct, torch.Tensor):
        return _checked(direct, "quant_args", allow_1d_diag=False)
    direct_diag = quant_args.get("H_in_hz_diag")
    if direct_diag is None:
        direct_diag = quant_args.get("hin_hz_diag")
    if isinstance(direct_diag, torch.Tensor):
        return _checked(direct_diag, "quant_args", allow_1d_diag=True)

    hess_dir = quant_args.get("hessians_dir") or quant_args.get("hessians") or default_dir
    if not hess_dir or not key:
        return None
    from safetensors import SafetensorError, safe_open

    cand = Path(str(hess_dir)) / f"{key}.safetensors"
    if not cand.is_file():
        return None
    is_diag_entry = False
    try:
        with safe_open(str(cand), framework="pt", device="cpu") as f:
            fkeys = set(f.keys())
            if "hin_hz" in fkeys:
                t = f.get_tensor("hin_hz")
            elif "hin_hz_diag" in fkeys:
                t = f.get_tensor("hin_hz_diag")
                is_diag_entry = True
            else:
                return None
    except (OSError, RuntimeError, ValueError, SafetensorError) as exc:
        raise RuntimeError(f"cannot read hin_hz for {key} from {cand}: {exc}") from exc
    return _checked(t, str(cand), allow_1d_diag=is_diag_entry)


def _any_hin_hz_shard(hessians_dir: Path | None) -> bool:
    """Return True if any shard in `hessians_dir` holds a `hin_hz` or `hin_hz_diag` entry."""
    if hessians_dir is None:
        return False
    from safetensors import safe_open

    for shard in sorted(Path(hessians_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            fkeys = set(f.keys())
            if "hin_hz" in fkeys or "hin_hz_diag" in fkeys:
                return True
    return False


def check_hz_blend_used(
    calls: dict[str, Any], cfg: Exl3HookConfig, *, resumed: bool = False
) -> str | None:
    """Return the HZ blend count line for a finished encode, or None when HZ is off.

    Raises RuntimeError when HZ was requested and no tensor used it. `beta <= 0` asks for the plain
    Hessian, so it never raises. The counters of a resumed job miss the tensors done before the
    restart, so there zero blends only raise when no shard holds `hin_hz` or `hin_hz_diag`.
    """
    if not cfg.enable_hz_weighted_hin:
        return None
    blended = int(calls.get("hz_hin_blend", 0))
    diag_blended = int(calls.get("hz_hin_diag_blend", 0))
    total = int(calls.get("hz_hin_tensors", 0))
    skipped_max_dim = int(calls.get("hz_hin_skipped_max_dim", 0))
    line = f"[pack-llama] HZ input Hessian: blended {blended} of {total} quantized tensors"
    if diag_blended > 0:
        line += f" ({diag_blended} diag-scaled)"
    if skipped_max_dim > 0:
        line += f", skipped {skipped_max_dim} with in_features > {cfg.hz_max_in_dim}"
    if resumed:
        line += " (since resume)"
    all_skipped = total > 0 and skipped_max_dim >= total
    unused = blended == 0 and cfg.hz_hin_beta > 0.0 and not all_skipped
    if unused and not (resumed and _any_hin_hz_shard(cfg.hz_hessians_dir)):
        raise RuntimeError(
            "HZ-weighted input Hessians were requested but no tensor used one "
            f"(hessians dir: {cfg.hz_hessians_dir}). The Hessians were likely collected "
            "without hz_weighted_hin. Collect them again with it and encode in a new "
            "work dir, or disable hz_weighted_hin."
        )
    return line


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
    ho_t = _coerce_hout_tensor(ho, max_2d_dim=active_cfg.hout_max_2d_dim)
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
