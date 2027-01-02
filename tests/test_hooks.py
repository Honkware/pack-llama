"""Unit tests for Exl3HookStack LIFO teardown, exception resilience, and re-entrancy."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from pack_llama.exl3_adapter.stack import Exl3HookStack


def test_hook_stack_lifo_order_and_active_names() -> None:
    events: list[str] = []

    with Exl3HookStack() as stack:
        stack.push("env", lambda: events.append("teardown:env"))
        handle = stack.install(
            "fast_2sided",
            lambda: (events.append("install:fast_2sided"), {"id": 1})[1],
            lambda h: events.append(f"remove:fast_2sided:{h['id']}"),
        )
        assert handle == {"id": 1}

        @contextmanager
        def _cm():
            events.append("enter:moe_batch")
            try:
                yield "ctx"
            finally:
                events.append("exit:moe_batch")

        assert stack.enter_context("moe_batch", _cm()) == "ctx"
        assert stack.active_names == ("env", "fast_2sided", "moe_batch")

    assert stack.active_names == ()
    assert events == [
        "install:fast_2sided",
        "enter:moe_batch",
        "exit:moe_batch",
        "remove:fast_2sided:1",
        "teardown:env",
    ]


def test_hook_stack_teardown_runs_all_callbacks_on_body_and_teardown_errors() -> None:
    events: list[str] = []

    def _boom_teardown() -> None:
        events.append("teardown:middle:boom")
        raise RuntimeError("middle failed")

    with pytest.raises(ValueError, match="body failed"), Exl3HookStack() as stack:
        stack.push("first", lambda: events.append("teardown:first"))
        stack.push("middle", _boom_teardown)
        stack.push("last", lambda: events.append("teardown:last"))
        raise ValueError("body failed")

    assert events == ["teardown:last", "teardown:middle:boom", "teardown:first"]
    assert stack.active_names == ()


def test_hook_stack_close_returns_errors_and_is_idempotent() -> None:
    stack = Exl3HookStack()
    calls = 0

    def _ok() -> None:
        nonlocal calls
        calls += 1

    def _bad() -> None:
        raise RuntimeError("teardown error")

    stack.push("ok", _ok)
    stack.push("bad", _bad)

    errs = stack.close()
    assert len(errs) == 1
    assert errs[0][0] == "bad"
    assert isinstance(errs[0][1], RuntimeError)
    assert calls == 1

    assert stack.close() == []
    assert calls == 1


def test_nvrtc_default_device_shim_lifecycle_and_rocm() -> None:
    from types import SimpleNamespace

    from pack_llama.exl3_adapter.patches_kernels import (
        install_nvrtc_default_device_shim,
        remove_nvrtc_default_device_shim,
    )

    seen: list[tuple[str, tuple[str, ...]]] = []

    def _compile_image(source: str, *, name: str = "", options: tuple[str, ...] = ()) -> bytes:
        opts = tuple(options)
        seen.append((name, opts))
        if name == "needs_flag.cuh" and "-default-device" not in opts:
            raise RuntimeError("Consider using -default-device flag")
        if name == "other_fail.cuh":
            raise RuntimeError("syntax error unrelated")
        return b"cubin"

    rtc = SimpleNamespace(compile_image=_compile_image, is_rocm=lambda: False)
    assert install_nvrtc_default_device_shim(rtc_module=rtc) is True
    assert install_nvrtc_default_device_shim(rtc_module=rtc) is True

    # Proactive append for quantize_tiles.cuh without duplicating when already present
    assert rtc.compile_image("src", name="quantize_tiles.cuh", options=("-O3",)) == b"cubin"
    assert seen[-1] == ("quantize_tiles.cuh", ("-O3", "-default-device"))
    assert rtc.compile_image("src", name="quantize_tiles.cuh", options=("-default-device",)) == b"cubin"
    assert seen[-1] == ("quantize_tiles.cuh", ("-default-device",))

    # Unrelated kernel untouched on success; retries once only when error mentions -default-device
    assert rtc.compile_image("src", name="other.cuh", options=("-O2",)) == b"cubin"
    assert seen[-1] == ("other.cuh", ("-O2",))
    assert rtc.compile_image("src", name="needs_flag.cuh", options=()) == b"cubin"
    assert seen[-2:] == [("needs_flag.cuh", ()), ("needs_flag.cuh", ("-default-device",))]
    with pytest.raises(RuntimeError, match="unrelated"):
        rtc.compile_image("src", name="other_fail.cuh", options=())

    # Clean restore
    assert remove_nvrtc_default_device_shim(rtc_module=rtc) is True
    assert remove_nvrtc_default_device_shim(rtc_module=rtc) is False
    assert rtc.compile_image is _compile_image

    # ROCm untouched
    seen.clear()
    rtc_rocm = SimpleNamespace(compile_image=_compile_image, is_rocm=lambda: True)
    assert install_nvrtc_default_device_shim(rtc_module=rtc_rocm) is True
    assert rtc_rocm.compile_image("src", name="quantize_tiles.cuh", options=("-O3",)) == b"cubin"
    assert seen[-1] == ("quantize_tiles.cuh", ("-O3",))
    assert remove_nvrtc_default_device_shim(rtc_module=rtc_rocm) is True
    assert rtc_rocm.compile_image is _compile_image
