"""Fail-loud upstream exllamav3 symbol and signature contract verifier."""

from __future__ import annotations

import importlib
import inspect
import os
from collections.abc import Mapping, Sequence
from typing import Any


class Exl3AdapterDriftError(RuntimeError):
    """Raised when an expected upstream exllamav3 hook symbol or signature drifts."""


def env_disabled(var_name: str) -> bool:
    """Return True when an explicit PACK_LLAMA_DISABLE_* env flag is enabled."""
    return os.environ.get(var_name, "").strip().lower() in ("1", "true", "yes", "on")


def resolve_exl3_convert_module(target_module: Any = None) -> Any:
    """Resolve the active exllamav3 quantization/conversion module or fail loudly."""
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
    raise Exl3AdapterDriftError(
        "exllamav3 conversion module not found; install exllamav3 or pass target_module explicitly"
    )


def require_symbols(
    mod: Any,
    module_label: str,
    symbols: Sequence[str],
    *,
    disable_env: str | None = None,
    required_params: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Verify every required symbol exists and accepts expected parameter names.

    Raises Exl3AdapterDriftError immediately on drift instead of silently falling back
    to unaccelerated stock code or duplicate math implementations.
    """
    if mod is None:
        hint = f" (or set {disable_env}=1 to disable)" if disable_env else ""
        raise Exl3AdapterDriftError(
            f"{module_label} is unavailable; required {list(symbols)}{hint}"
        )

    missing: list[str] = []
    for sym in symbols:
        attr = getattr(mod, sym, None)
        if attr is None or not callable(attr):
            missing.append(sym)
    if missing:
        hint = f"; set {disable_env}=1 to opt out explicitly" if disable_env else ""
        raise Exl3AdapterDriftError(
            f"{module_label} drifted: missing callable symbol(s) {missing}{hint}"
        )

    if required_params:
        bad_sigs: list[str] = []
        for sym, expected_params in required_params.items():
            fn = getattr(mod, sym, None)
            if not callable(fn):
                continue
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                continue
            params = sig.parameters
            has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params.values())
            has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            if has_var_pos or has_var_kw:
                continue
            param_names = list(params.keys())
            missing_params = [p for p in expected_params if p not in params]
            if missing_params:
                bad_sigs.append(
                    f"{sym} accepts {param_names}, missing expected parameter(s) {missing_params}"
                )
        if bad_sigs:
            hint = f"; set {disable_env}=1 to opt out explicitly" if disable_env else ""
            raise Exl3AdapterDriftError(
                f"{module_label} signature drift: {'; '.join(bad_sigs)}{hint}"
            )


__all__ = [
    "Exl3AdapterDriftError",
    "env_disabled",
    "require_symbols",
    "resolve_exl3_convert_module",
]
