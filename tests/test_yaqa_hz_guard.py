"""HZ input Hessians requested on a path that cannot produce them must raise, not vanish."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open

import pack_llama.yaqa.collector as collector
import pack_llama.yaqa.stream_layers as stream_layers

KEY = "model.layers.0.proj"


class _TinyLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(32, 8)
        self.proj = torch.nn.Linear(8, 10, bias=False)
        self.lm_head = torch.nn.Linear(10, 32, bias=False)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.embed

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        return types.SimpleNamespace(
            logits=self.lm_head(torch.tanh(self.proj(self.embed(input_ids))))
        )


@pytest.fixture
def fake_loader(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    torch.manual_seed(7)
    state = {k: v.clone() for k, v in _TinyLM().state_dict().items()}
    rows = [torch.randint(0, 32, (6,), dtype=torch.long) for _ in range(4)]

    def _load(_ns: Any, _devs: Any) -> _TinyLM:
        model = _TinyLM()
        model.load_state_dict(state)
        return model

    fake = types.SimpleNamespace(
        load_rows=lambda _ns: [r.clone() for r in rows],
        load_model=_load,
        find_targets=lambda _ns, m: ({"proj": (KEY, m.proj)}, m.proj, m.proj, m.lm_head),
    )
    monkeypatch.setattr(collector, "_import_yaqa_hessians", lambda: fake)
    monkeypatch.setenv("PACK_LLAMA_YAQA_STREAM_LAYERS", "0")
    return fake


def _collect(root: Path, **overrides: Any) -> int:
    kw: dict[str, Any] = {
        "devices": [],
        "flush_rows": 2,
        "tf32": False,
        "grad_ckpt": False,
        "resume": False,
        "save_workers": 1,
        "max_ram_gb": 4.0,
    }
    kw.update(overrides)
    return collector.collect_yaqa_1pass(root, root / "cal.safetensors", root / "out", **kw)


def _shard_keys(root: Path) -> set[str]:
    with safe_open(str(root / "out" / f"{KEY}.safetensors"), framework="pt") as f:
        return set(f.keys())


def _fail_load(_ns: Any, _devs: Any) -> Any:
    raise ValueError("unknown model class")


@pytest.mark.parametrize("backend", ["exl3", "auto"])
def test_exl3_fallback_rejects_hz(
    tmp_path: Path, fake_loader: Any, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    fake_loader.load_model = _fail_load
    prev = torch.backends.cuda.matmul.allow_tf32
    with pytest.raises(RuntimeError, match=r"exllamav3 fallback.*disable hz_weighted_hin"):
        _collect(tmp_path, backend=backend, hz_weighted_hin=True, tf32=not prev)
    assert torch.backends.cuda.matmul.allow_tf32 == prev

    # The real fallback body still runs with HZ off: the stub model fails its first check.
    stub = types.SimpleNamespace(modules=[], load=lambda **_kw: None, unload=lambda: None)
    fake_exl3 = types.ModuleType("exllamav3")
    fake_exl3.Config = types.SimpleNamespace(from_directory=lambda _d: None)  # type: ignore[attr-defined]
    fake_exl3.Model = types.SimpleNamespace(from_config=lambda _c: stub)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)
    with pytest.raises(RuntimeError, match="exposes no modules"):
        _collect(tmp_path, backend=backend)


@pytest.mark.parametrize("backend", ["auto", "hf"])
def test_layer_streaming_rejects_hz(
    tmp_path: Path, fake_loader: Any, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    calls: list[Any] = []
    monkeypatch.setenv("PACK_LLAMA_YAQA_STREAM_LAYERS", "1")
    monkeypatch.setattr(
        collector, "_collect_yaqa_stream_hf_model", lambda *a, **_kw: calls.append(a) or 11
    )
    with pytest.raises(RuntimeError, match=r"streaming collector.*disable hz_weighted_hin"):
        _collect(tmp_path, backend=backend, hz_weighted_hin=True)
    assert not calls
    assert not (tmp_path / "out").exists()

    assert _collect(tmp_path, backend=backend) == 11
    assert len(calls) == 1


def test_exl3_backend_is_named_even_when_streaming_would_apply(
    tmp_path: Path, fake_loader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PACK_LLAMA_YAQA_STREAM_LAYERS", "1")
    with pytest.raises(RuntimeError, match="exllamav3 fallback"):
        _collect(tmp_path, backend="exl3", hz_weighted_hin=True)


def test_routed_moe_rejects_hz(
    tmp_path: Path, fake_loader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        collector,
        "_discover_hf_moe_blocks",
        lambda _m, key_prefix=None: [("model", 0, torch.nn.Identity())],
    )
    with pytest.raises(RuntimeError, match=r"routed MoE.*collect_moe_experts=False"):
        _collect(tmp_path, collect_moe_experts=True, hz_weighted_hin=True)

    _collect(tmp_path, collect_moe_experts=True)
    assert "hin_hz" not in _shard_keys(tmp_path)
    _collect(tmp_path, collect_moe_experts=False, hz_weighted_hin=True)
    assert "hin_hz" in _shard_keys(tmp_path)


def test_resume_over_shards_without_hz(tmp_path: Path, fake_loader: Any) -> None:
    _collect(tmp_path)
    with pytest.raises(RuntimeError, match=r"existing shard.*resume=False"):
        _collect(tmp_path, resume=True, hz_weighted_hin=True)
    assert _collect(tmp_path, resume=True) == 1

    _collect(tmp_path, hz_weighted_hin=True)
    assert _collect(tmp_path, resume=True, hz_weighted_hin=True) == 1


def test_resume_from_partial_checkpoint_without_hz(
    tmp_path: Path, fake_loader: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _stop(*_a: Any, **_kw: Any) -> Any:
        raise KeyboardInterrupt

    ckpt_kw: dict[str, Any] = {"ckpt_every_rows": 2, "ckpt_min_interval_s": 0.0, "resume": True}
    with monkeypatch.context() as mp:
        mp.setattr(collector, "save_hessian_shards", _stop)
        with pytest.raises(KeyboardInterrupt):
            _collect(tmp_path, **ckpt_kw)
    with pytest.raises(RuntimeError, match=r"partial checkpoint.*delete that checkpoint"):
        _collect(tmp_path, hz_weighted_hin=True, **ckpt_kw)
    _collect(tmp_path, **ckpt_kw)
    assert "hin_hz" not in _shard_keys(tmp_path)


def test_fallback_function_rejects_hz_before_loading_a_model(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="exllamav3 fallback"):
        stream_layers._collect_yaqa_exl3_fallback(
            tmp_path, [], tmp_path, devices=[], hz_weighted_hin=True
        )
