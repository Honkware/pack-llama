"""Tests that an encode with HZ-weighted input Hessians fails when the HZ data is not used."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.encode.scale_meta import (
    Exl3HookConfig,
    _load_hin_hz_for_quant_args,
    check_hz_blend_used,
)
from pack_llama.runner import QuantJobConfig, run_quant_job

KEY = "model.layers.0.self_attn.q_proj"
CPU = torch.device("cpu")


def _load(hess_dir: Path, key: str = KEY, k_dim: int = 16) -> torch.Tensor | None:
    return _load_hin_hz_for_quant_args({"key": key}, k_dim, CPU, hess_dir)


@pytest.mark.parametrize("shape", [(8, 8), (36,), (16, 8)])
def test_wrong_shape_raises_with_tensor_and_file(tmp_path: Path, shape: tuple[int, ...]) -> None:
    shard = tmp_path / f"{KEY}.safetensors"
    save_file({"hin_hz": torch.ones(shape)}, str(shard))
    with pytest.raises(RuntimeError, match="has shape") as err:
        _load(tmp_path)
    assert KEY in str(err.value)
    assert str(shard) in str(err.value)


def test_wrong_shape_passed_in_quant_args_raises() -> None:
    with pytest.raises(RuntimeError, match=f"{KEY} in quant_args has shape"):
        _load_hin_hz_for_quant_args({"key": KEY, "H_in_hz": torch.ones(8, 8)}, 16, CPU)


def test_unreadable_shard_raises_with_tensor_and_file(tmp_path: Path) -> None:
    shard = tmp_path / f"{KEY}.safetensors"
    save_file({"hin_hz": torch.eye(16)}, str(shard))
    shard.write_bytes(shard.read_bytes()[:-64])
    with pytest.raises(RuntimeError, match="cannot read hin_hz") as err:
        _load(tmp_path)
    assert KEY in str(err.value)
    assert str(shard) in str(err.value)


def test_os_error_while_reading_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_file({"hin_hz": torch.eye(16)}, str(tmp_path / f"{KEY}.safetensors"))

    def _fail(*_a: Any, **_kw: Any) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr("safetensors.safe_open", _fail)
    with pytest.raises(RuntimeError, match="disk gone"):
        _load(tmp_path)


def test_missing_shard_or_entry_is_a_noop(tmp_path: Path) -> None:
    save_file({"hout_diag": torch.ones(16)}, str(tmp_path / "lm_head.safetensors"))
    assert _load(tmp_path) is None
    assert _load(tmp_path, key="lm_head") is None


def _run_job(tmp_path: Path, *, hz: bool, with_hin_hz: bool) -> dict[str, Any]:
    """Run a job whose mock convert quantizes q_proj and an lm_head that has no `hin_hz`."""
    in_dir, hess_dir = tmp_path / "base", tmp_path / "hess"
    in_dir.mkdir()
    hess_dir.mkdir()
    model_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 128,
        "num_hidden_layers": 1,
        "vocab_size": 256,
    }
    (in_dir / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("target_bpw: 4.0\nhead_bits: 5\n", encoding="utf-8")
    shard = {"hout_diag": torch.ones(128)}
    if with_hin_hz:
        shard["hin_hz"] = torch.diag(torch.linspace(1.0, 2.0, 128))
    save_file(shard, str(hess_dir / f"{KEY}.safetensors"))

    quant_mod = SimpleNamespace(
        regularize=lambda *a, **kw: (True, a[0], 1.0, a[1], a[2]),
        scaled_ldl=lambda H, su, qa: H,
    )

    def _main(_in_args: Any, _state: dict[str, Any]) -> None:
        out = tmp_path / "out"
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(model_cfg), encoding="utf-8")
        (out / "quantization_config.json").write_text(
            json.dumps({"quant_method": "exl3", "format": "mul1", "bits": 4.0, "head_bits": 5}),
            encoding="utf-8",
        )
        save_file(
            {
                f"{KEY}.trellis": torch.zeros((8, 8, 40), dtype=torch.int16),
                f"{KEY}.suh": torch.ones((128,), dtype=torch.float16),
                f"{KEY}.svh": torch.ones((128,), dtype=torch.float16),
                f"{KEY}.mul1": torch.tensor([1], dtype=torch.int32),
            },
            str(out / "model.safetensors"),
        )
        su, sv = torch.ones((128, 1)), torch.ones((1, 128))
        for key in (KEY, "lm_head"):
            qa = {"key": key}
            quant_mod.regularize(torch.randn(128, 128), su, sv, qa, False, torch.ones(128), None)
            quant_mod.scaled_ldl(torch.eye(128), su, qa)

    return run_quant_job(
        QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "work",
            out_dir=tmp_path / "out",
            target_bpw=4.0,
            recipe_path=recipe,
            hessians_dir=hess_dir,
            hz_weighted_hin=hz,
        ),
        convert_mod=SimpleNamespace(
            parser=SimpleNamespace(parse_args=lambda argv: argv),
            prepare=lambda a: (a, {}, True, ""),
            main=_main,
        ),
        exl3_quant_mod=quant_mod,
        exl3_linear_mod=SimpleNamespace(),
    )


def test_job_with_hz_and_no_blend_raises(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no tensor used one"):
        _run_job(tmp_path, hz=True, with_hin_hz=False)


def test_job_with_hz_logs_blend_count(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary = _run_job(tmp_path, hz=True, with_hin_hz=True)
    assert summary["encode_calls"]["hz_hin_blend"] == 1
    assert "blended 1 of 2 quantized tensors" in capsys.readouterr().err


def test_job_without_hz_does_not_raise(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary = _run_job(tmp_path, hz=False, with_hin_hz=False)
    assert "hz_hin_blend" not in summary["encode_calls"]
    assert "HZ input Hessian" not in capsys.readouterr().err


def test_resumed_job_raises_only_when_no_shard_has_hin_hz(tmp_path: Path) -> None:
    """A resume may have only lm_head left, so zero blends alone do not prove a problem."""
    cfg = Exl3HookConfig(enable_hz_weighted_hin=True, hz_hessians_dir=tmp_path)
    save_file({"hout_diag": torch.ones(16)}, str(tmp_path / "lm_head.safetensors"))
    with pytest.raises(RuntimeError, match="no tensor used one"):
        check_hz_blend_used({"hz_hin_tensors": 1}, cfg, resumed=True)

    save_file({"hin_hz": torch.eye(16)}, str(tmp_path / f"{KEY}.safetensors"))
    line = check_hz_blend_used({"hz_hin_tensors": 1}, cfg, resumed=True)
    assert line is not None and "blended 0 of 1" in line
    with pytest.raises(RuntimeError, match="no tensor used one"):
        check_hz_blend_used({"hz_hin_tensors": 1}, cfg)


def test_zero_beta_does_not_raise() -> None:
    cfg = Exl3HookConfig(enable_hz_weighted_hin=True, hz_hin_beta=0.0)
    assert check_hz_blend_used({"hz_hin_tensors": 3}, cfg) is not None
