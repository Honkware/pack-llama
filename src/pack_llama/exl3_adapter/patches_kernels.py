"""Zero-fork `_ExtDispatchProxy` on `qmod.ext` + `Exl3HookStack` integration.

Intercepts stock `exllamav3` extension calls (`quantize_tiles`, `quantize_tiles_scratch`,
`hgemm`) in-process without modifying a single byte of `exllamav3`, emitting 100% stock
`exllamav3` wire-format outputs (`float32` tiles + `int16` 16-bit trellis state indices).
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

from ..ldlq.fast_ops import hgemm_ex
from ..ldlq.fastkron import (
    ENV_FASTKRON,
    fastkron_env_enabled,
    fastkron_ldlq_2hess_blocked,
)
from ..ldlq.viterbi_ext import (
    ENV_VITERBI_CURV,
    ENV_VITERBI_RADIX4,
    ENV_VITERBI_V3,
    ENV_VITERBI_WAVA,
    quantize_tiles_v3,
)
from .stack import Exl3HookStack

DISABLE_KERNEL_HOOKS_ENV = "PACK_LLAMA_DISABLE_KERNEL_HOOKS"
ENV_HGEMM_EX = "PACK_LLAMA_HGEMM_EX"

_TLS = threading.local()


def _env_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _disabled_global() -> bool:
    raw = os.environ.get(DISABLE_KERNEL_HOOKS_ENV, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def curvature_weight_context(tile_weights: torch.Tensor | None):
    """Thread-local context passing `[N, L]` curvature weights through stock `ext.quantize_tiles`."""
    prev = getattr(_TLS, "tile_weights", None)
    _TLS.tile_weights = tile_weights
    try:
        yield
    finally:
        _TLS.tile_weights = prev


def active_curvature_weights() -> torch.Tensor | None:
    """Return active thread-local curvature weights, if any."""
    w = getattr(_TLS, "tile_weights", None)
    return w if isinstance(w, torch.Tensor) else None


@dataclass
class KernelProxyStats:
    """Runtime dispatch counters for `_ExtDispatchProxy`."""

    viterbi_v3_calls: int = 0
    viterbi_fallback_calls: int = 0
    curvature_weighted_calls: int = 0
    hgemm_ex_calls: int = 0
    passthrough_calls: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "viterbi_v3_calls": self.viterbi_v3_calls,
            "viterbi_fallback_calls": self.viterbi_fallback_calls,
            "curvature_weighted_calls": self.curvature_weighted_calls,
            "hgemm_ex_calls": self.hgemm_ex_calls,
            "passthrough_calls": self.passthrough_calls,
        }


class _ExtDispatchProxy:
    """Zero-fork transparent dispatch proxy wrapping `qmod.ext`.

    Forwards every non-intercepted attribute to `_orig_ext` so stock `exllamav3` code
    runs identically while routing `quantize_tiles` and `hgemm` to our Tier-1 v3 kernels.
    """

    def __init__(
        self,
        orig_ext: Any,
        *,
        enable_viterbi_v3: bool = True,
        enable_wava: bool = True,
        enable_radix4: bool = True,
        enable_curvature: bool = True,
        enable_hgemm_ex: bool = True,
        batch_b: int = 2,
        force_fallback: bool = False,
    ) -> None:
        object.__setattr__(self, "_orig_ext", orig_ext)
        object.__setattr__(self, "_enable_viterbi_v3", bool(enable_viterbi_v3))
        object.__setattr__(self, "_enable_wava", bool(enable_wava))
        object.__setattr__(self, "_enable_radix4", bool(enable_radix4))
        object.__setattr__(self, "_enable_curvature", bool(enable_curvature))
        object.__setattr__(self, "_enable_hgemm_ex", bool(enable_hgemm_ex))
        object.__setattr__(self, "_batch_b", max(1, min(int(batch_b), 4)))
        object.__setattr__(self, "_force_fallback", bool(force_fallback))
        object.__setattr__(self, "_stats", KernelProxyStats())

    @property
    def orig_ext(self) -> Any:
        return object.__getattribute__(self, "_orig_ext")

    @property
    def stats(self) -> KernelProxyStats:
        return object.__getattribute__(self, "_stats")

    def quantize_tiles(
        self,
        input_tiles: torch.Tensor,
        output_tiles: torch.Tensor,
        output_indices: torch.Tensor,
        temp_costs: torch.Tensor,
        temp_edges: torch.Tensor,
        K: int,
        mcg: bool,
        mul1: bool,
    ) -> None:
        """Stock `exllamav3_ext.quantize_tiles` signature routed to FP32-SMEM `quantize_tiles_v3`."""
        stats: KernelProxyStats = object.__getattribute__(self, "_stats")
        use_v3 = (
            object.__getattribute__(self, "_enable_viterbi_v3")
            and not _disabled_global()
            and _env_enabled(ENV_VITERBI_V3, True)
            and 1 <= int(K) <= 8
        )
        if not use_v3:
            stats.passthrough_calls += 1
            object.__getattribute__(self, "_orig_ext").quantize_tiles(
                input_tiles, output_tiles, output_indices, temp_costs, temp_edges, K, mcg, mul1
            )
            return

        weights: torch.Tensor | None = None
        if object.__getattribute__(self, "_enable_curvature") and _env_enabled(
            ENV_VITERBI_CURV, True
        ):
            cand_w = active_curvature_weights()
            if cand_w is not None and tuple(cand_w.shape) == tuple(input_tiles.shape):
                weights = cand_w
                stats.curvature_weighted_calls += 1

        try:
            quantize_tiles_v3(
                input_tiles,
                int(K),
                mcg=bool(mcg),
                mul1=bool(mul1),
                tile_weights=weights,
                use_wava=object.__getattribute__(self, "_enable_wava")
                and _env_enabled(ENV_VITERBI_WAVA, True),
                use_radix4=object.__getattribute__(self, "_enable_radix4")
                and _env_enabled(ENV_VITERBI_RADIX4, True),
                batch_b=object.__getattribute__(self, "_batch_b"),
                out_tiles=output_tiles,
                out_indices=output_indices,
                force_fallback=object.__getattribute__(self, "_force_fallback"),
            )
            stats.viterbi_v3_calls += 1
        except Exception:
            # Never break conversion: fall back cleanly to stock ext on unexpected device/SMEM edge.
            stats.viterbi_fallback_calls += 1
            object.__getattribute__(self, "_orig_ext").quantize_tiles(
                input_tiles, output_tiles, output_indices, temp_costs, temp_edges, K, mcg, mul1
            )

    def hgemm(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
        """Stock `exllamav3_ext.hgemm(a, b, c)` routed to zero-sync `hgemm_ex`."""
        stats: KernelProxyStats = object.__getattribute__(self, "_stats")
        use_ex = (
            object.__getattribute__(self, "_enable_hgemm_ex")
            and not _disabled_global()
            and _env_enabled(ENV_HGEMM_EX, True)
            and a.ndim == 2
            and b.ndim == 2
            and c.ndim == 2
        )
        if not use_ex:
            stats.passthrough_calls += 1
            object.__getattribute__(self, "_orig_ext").hgemm(a, b, c)
            return

        hgemm_ex(
            a,
            b,
            c,
            trans_a=False,
            trans_b=False,
            alpha=1.0,
            beta=0.0,
            force_fallback=object.__getattribute__(self, "_force_fallback"),
        )
        stats.hgemm_ex_calls += 1

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_orig_ext"), name)

    def __dir__(self) -> list[str]:
        base = set(dir(object.__getattribute__(self, "_orig_ext")))
        base.update({"quantize_tiles", "hgemm", "orig_ext", "stats"})
        return sorted(base)

    def __repr__(self) -> str:
        orig = object.__getattribute__(self, "_orig_ext")
        return f"_ExtDispatchProxy(orig_ext={orig!r})"


@dataclass
class KernelHookHandle:
    """Reversible handle returned by `install_kernel_hooks`."""

    target_module: Any
    orig_ext: Any
    proxy: _ExtDispatchProxy | None
    disabled: bool = False
    orig_ldlq_2hess: Any = None
    fastkron_active: bool = False
    fastkron_calls: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def install_kernel_hooks(
    qmod: Any,
    *,
    enable_viterbi_v3: bool = True,
    enable_wava: bool = True,
    enable_radix4: bool = True,
    enable_curvature: bool = True,
    enable_hgemm_ex: bool = True,
    enable_fastkron: bool | None = None,
    batch_b: int = 2,
    force_fallback: bool = False,
) -> KernelHookHandle:
    """Install `_ExtDispatchProxy` on `qmod.ext` and optional FastKron `ldlq_2hess` (reversible)."""
    if qmod is None or not hasattr(qmod, "ext"):
        raise AttributeError("install_kernel_hooks requires a target module with `.ext`")

    orig_ext = qmod.ext
    if isinstance(orig_ext, _ExtDispatchProxy):
        orig_ext = orig_ext.orig_ext

    if _disabled_global():
        return KernelHookHandle(
            target_module=qmod,
            orig_ext=orig_ext,
            proxy=None,
            disabled=True,
            meta={"disabled": True},
        )

    proxy = _ExtDispatchProxy(
        orig_ext,
        enable_viterbi_v3=enable_viterbi_v3,
        enable_wava=enable_wava,
        enable_radix4=enable_radix4,
        enable_curvature=enable_curvature,
        enable_hgemm_ex=enable_hgemm_ex,
        batch_b=batch_b,
        force_fallback=force_fallback,
    )
    qmod.ext = proxy

    # FastKron two-sided LDLQ dispatch is default OFF unless explicitly enabled via arg or env.
    eff_fastkron = fastkron_env_enabled(False) if enable_fastkron is None else bool(enable_fastkron)
    orig_ldlq = getattr(qmod, "ldlq_2hess", None)
    handle = KernelHookHandle(
        target_module=qmod,
        orig_ext=orig_ext,
        proxy=proxy,
        disabled=False,
        orig_ldlq_2hess=orig_ldlq,
        fastkron_active=False,
        meta={
            "enable_viterbi_v3": enable_viterbi_v3,
            "enable_wava": enable_wava,
            "enable_radix4": enable_radix4,
            "enable_curvature": enable_curvature,
            "enable_hgemm_ex": enable_hgemm_ex,
            "enable_fastkron": eff_fastkron,
            "batch_b": batch_b,
        },
    )
    if eff_fastkron and orig_ldlq is not None:

        def _fastkron_ldlq_2hess(
            weight: torch.Tensor,
            L_in: torch.Tensor,
            L_out: torch.Tensor,
            quant_args: dict[str, Any],
            pb: Any = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            handle.fastkron_calls += 1
            return fastkron_ldlq_2hess_blocked(
                weight, L_in, L_out, quant_args, pb, quant_mod=qmod
            )

        qmod.ldlq_2hess = _fastkron_ldlq_2hess
        handle.fastkron_active = True

    return handle


def remove_kernel_hooks(handle: KernelHookHandle | None) -> None:
    """Restore original `qmod.ext` (and `qmod.ldlq_2hess` if FastKron was active) cleanly."""
    if handle is None or handle.disabled:
        return
    if handle.target_module is not None:
        if hasattr(handle.target_module, "ext"):
            handle.target_module.ext = handle.orig_ext
        if handle.fastkron_active and handle.orig_ldlq_2hess is not None:
            handle.target_module.ldlq_2hess = handle.orig_ldlq_2hess


def attach_kernel_hooks(
    stack: Exl3HookStack,
    qmod: Any,
    *,
    name: str = "kernel_dispatch_proxy",
    enable_viterbi_v3: bool = True,
    enable_wava: bool = True,
    enable_radix4: bool = True,
    enable_curvature: bool = True,
    enable_hgemm_ex: bool = True,
    enable_fastkron: bool | None = None,
    batch_b: int = 2,
    force_fallback: bool = False,
) -> KernelHookHandle:
    """Attach `_ExtDispatchProxy` (+ optional FastKron) to an `Exl3HookStack` with LIFO teardown."""
    handle: KernelHookHandle = stack.install(
        name,
        lambda: install_kernel_hooks(
            qmod,
            enable_viterbi_v3=enable_viterbi_v3,
            enable_wava=enable_wava,
            enable_radix4=enable_radix4,
            enable_curvature=enable_curvature,
            enable_hgemm_ex=enable_hgemm_ex,
            enable_fastkron=enable_fastkron,
            batch_b=batch_b,
            force_fallback=force_fallback,
        ),
        remove_kernel_hooks,
    )
    return handle


_RTC_SHIM_LOCK = threading.RLock()
_ACTIVE_RTC_SHIMS: dict[int, tuple[Any, Any]] = {}


def _is_rocm_rtc_mod(mod: Any) -> bool:
    fn = getattr(mod, "is_rocm", None)
    return bool(fn()) if callable(fn) else False


def _with_default_device(opts: Any) -> tuple[str, ...]:
    lst = list(opts) if opts else []
    if "-default-device" not in lst and "--device-as-default-execution-space" not in lst:
        lst.append("-default-device")
    return tuple(lst)


def install_nvrtc_default_device_shim(*, rtc_module: Any = None) -> bool:
    """Wrap `exllamav3.util.rtc.compile_image` to pass `-default-device` for quantize_tiles.cuh.

    Stock exllamav3 v1.8.0 defines a generic lambda inside `rtc_kernels/quantize_tiles.cuh`
    without passing `-default-device`, which CUDA 12.8 NVRTC rejects. This in-process shim
    leaves the stock checkout untouched and is safely reversible.
    """
    rtc_mod = rtc_module
    if rtc_mod is None:
        try:
            import exllamav3.util.rtc as _exl3_rtc

            rtc_mod = _exl3_rtc
        except ImportError:
            return False
    if not hasattr(rtc_mod, "compile_image"):
        return False

    mod_id = id(rtc_mod)
    with _RTC_SHIM_LOCK:
        if mod_id in _ACTIVE_RTC_SHIMS:
            return True
        orig_compile_image = rtc_mod.compile_image

        def _wrapped_compile_image(source: Any, *args: Any, **kwargs: Any) -> Any:
            if not _is_rocm_rtc_mod(rtc_mod):
                name = str(kwargs.get("name", ""))
                if name.endswith("quantize_tiles.cuh"):
                    kwargs["options"] = _with_default_device(kwargs.get("options"))
                    return orig_compile_image(source, *args, **kwargs)
                try:
                    return orig_compile_image(source, *args, **kwargs)
                except RuntimeError as exc:
                    if "-default-device" in str(exc):
                        kwargs["options"] = _with_default_device(kwargs.get("options"))
                        return orig_compile_image(source, *args, **kwargs)
                    raise
            return orig_compile_image(source, *args, **kwargs)

        rtc_mod.compile_image = _wrapped_compile_image
        _ACTIVE_RTC_SHIMS[mod_id] = (rtc_mod, orig_compile_image)
        return True


def remove_nvrtc_default_device_shim(*, rtc_module: Any = None) -> bool:
    """Restore original `exllamav3.util.rtc.compile_image` installed by the shim."""
    with _RTC_SHIM_LOCK:
        if rtc_module is not None:
            entry = _ACTIVE_RTC_SHIMS.pop(id(rtc_module), None)
            if entry is None:
                return False
            mod, orig = entry
            mod.compile_image = orig
            return True
        if not _ACTIVE_RTC_SHIMS:
            return False
        for mod, orig in list(_ACTIVE_RTC_SHIMS.values()):
            mod.compile_image = orig
        _ACTIVE_RTC_SHIMS.clear()
        return True


__all__ = [
    "DISABLE_KERNEL_HOOKS_ENV",
    "ENV_FASTKRON",
    "ENV_HGEMM_EX",
    "KernelHookHandle",
    "KernelProxyStats",
    "_ExtDispatchProxy",
    "active_curvature_weights",
    "attach_kernel_hooks",
    "curvature_weight_context",
    "install_kernel_hooks",
    "install_nvrtc_default_device_shim",
    "remove_kernel_hooks",
    "remove_nvrtc_default_device_shim",
]
