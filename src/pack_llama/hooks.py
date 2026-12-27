"""Unified Exl3HookStack context manager for reversible in-process exllamav3 monkey-patching."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any


class Exl3HookStack:
    """Re-entrant LIFO hook stack owning install, teardown, and cache clearing for exllamav3 hooks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stack: list[tuple[str, Callable[[], Any]]] = []

    def push(self, name: str, teardown: Callable[[], Any]) -> None:
        """Register a teardown callback to run in strict reverse (LIFO) order on exit."""
        with self._lock:
            self._stack.append((name, teardown))

    def install(
        self,
        name: str,
        install_fn: Callable[[], Any],
        remove_fn: Callable[[Any], Any],
    ) -> Any:
        """Install a hook via install_fn and register remove_fn(handle) for LIFO teardown."""
        with self._lock:
            handle = install_fn()

            def _teardown_hook(h: Any = handle) -> Any:
                return remove_fn(h)

            self._stack.append((name, _teardown_hook))
            return handle

    def enter_context(self, name: str, cm: Any) -> Any:
        """Enter a context manager and register its __exit__ for LIFO teardown."""
        with self._lock:
            value = cm.__enter__()

            def _teardown_cm(c: Any = cm) -> Any:
                return c.__exit__(None, None, None)

            self._stack.append((name, _teardown_cm))
            return value

    @property
    def active_names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(name for name, _ in self._stack)

    def close(self) -> list[tuple[str, Exception]]:
        """Tear down all registered hooks in strict LIFO order; returns any teardown errors."""
        errors: list[tuple[str, Exception]] = []
        with self._lock:
            while self._stack:
                name, teardown = self._stack.pop()
                try:
                    teardown()
                except Exception as exc:
                    errors.append((name, exc))
        return errors

    def __enter__(self) -> Exl3HookStack:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


__all__ = ["Exl3HookStack"]
