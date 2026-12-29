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
