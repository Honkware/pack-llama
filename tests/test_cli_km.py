"""Tests for cal-build/bench CLI subcommands, Phase-4 default-on flags, and config plumbing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from pack_llama.cli import build_parser
from pack_llama.cli.commands import _build_quant_cfg as _build_quant_config_from_args
from pack_llama.cli.commands import cmd_polish as _cmd_polish
from pack_llama.cli.commands import cmd_yaqa as _cmd_yaqa
from pack_llama.core.config import (
    BUILT_IN_DEFAULTS,
    flat_to_nested_config,
    format_replay_command,
    load_run_config,
    merge_config_and_cli,
    validate_and_flatten_config,
    write_run_config,
)
from pack_llama.runner import QuantJobConfig, run_quant_job


def test_cal_build_cli_parsing_and_no_custom_jsonl_hook() -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "calibrate",
            "--mode",
            "build",
            "-i",
            "/tmp/model",
            "--out-train",
            "/tmp/train.safetensors",
            "--out-val",
            "/tmp/val.safetensors",
            "--rows",
            "256",
            "--val-rows",
            "32",
            "--cols",
            "4096",
            "--is-unbound",
        ]
    )
    assert ns.command == "calibrate"
    assert ns.mode == "build"
    assert ns.model_dir == "/tmp/model"
    assert ns.out_train == "/tmp/train.safetensors"
    assert ns.out_val == "/tmp/val.safetensors"
    assert ns.rows == 256
    assert ns.val_rows == 32
    assert ns.cols == 4096
    assert ns.is_unbound is True

    ns_def = parser.parse_args(["calibrate", "--out-train", "/tmp/t.st", "--out-val", "/tmp/v.st"])
    assert ns_def.mode == "build"
    assert ns_def.is_unbound is False

    # Ensure no custom JSONL hook flag is exposed on calibrate
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "calibrate",
                "--out-train",
                "/tmp/t.st",
                "--out-val",
                "/tmp/v.st",
                "--custom-jsonl",
                "/tmp/bad.jsonl",
            ]
        )


def test_bench_cli_parsing() -> None:
    parser = build_parser()
    ns = parser.parse_args(
        [
            "bench",
            "--model-dir",
            "/tmp/q",
            "--ref-dir",
            "/tmp/ref",
            "--kv-modes",
            "fp16,q6",
            "--manifest-path",
            "/tmp/m_final.json",
            "--manifest-repo",
            "Honkware/pack-llama-checkpoints",
            "--cal-path",
            "/tmp/cal.safetensors",
            "--target-bpw",
            "3.5",
            "--out-json",
            "/tmp/bench.json",
            "--out-md",
            "/tmp/bench.md",
        ]
    )
    assert ns.command == "bench"
    assert ns.model_dir == "/tmp/q"
    assert ns.ref_dir == "/tmp/ref"
    assert ns.kv_modes == "fp16,q6"
    assert ns.manifest_path == "/tmp/m_final.json"
    assert ns.manifest_repo == "Honkware/pack-llama-checkpoints"
    assert ns.cal_path == "/tmp/cal.safetensors"
    assert ns.target_bpw == pytest.approx(3.5)
    assert ns.out_json == "/tmp/bench.json"
    assert ns.out_md == "/tmp/bench.md"

    ns_def = parser.parse_args(["bench", "--model-dir", "/tmp/q", "--ref-dir", "/tmp/ref"])
    assert ns_def.kv_modes == "fp16"


def test_phase4_default_on_flags_and_no_overrides() -> None:
    parser = build_parser()

    # Quant defaults
    ns_q = parser.parse_args(["quant", "-i", "/tmp/m", "-w", "/tmp/w", "-o", "/tmp/o", "-b", "3.0"])
    cfg_q = _build_quant_config_from_args(ns_q, require_bits_or_recipe=True)
    assert isinstance(cfg_q, QuantJobConfig)
    assert cfg_q.auto_polish_mix is True
    assert cfg_q.feed_cold_experts is True
    assert cfg_q.polish_onpolicy_frac is None
    assert cfg_q.disable_onq is False

    # Quant explicit overrides
    ns_q_off = parser.parse_args(
        [
            "quant",
            "-i",
            "/tmp/m",
            "-w",
            "/tmp/w",
            "-o",
            "/tmp/o",
            "-b",
            "3.0",
            "--no-auto-polish-mix",
            "--no-feed-cold-experts",
            "--polish-onpolicy-frac",
            "0.25",
            "--no-onq",
        ]
    )
    cfg_q_off = _build_quant_config_from_args(ns_q_off, require_bits_or_recipe=True)
    assert isinstance(cfg_q_off, QuantJobConfig)
    assert cfg_q_off.auto_polish_mix is False
    assert cfg_q_off.feed_cold_experts is False
    assert cfg_q_off.polish_onpolicy_frac == pytest.approx(0.25)
    assert cfg_q_off.disable_onq is True

    # Invalid polish-onpolicy-frac rejected
    ns_bad = parser.parse_args(
        [
            "quant",
            "-i",
            "/tmp/m",
            "-w",
            "/tmp/w",
            "-o",
            "/tmp/o",
            "-b",
            "3.0",
            "--polish-onpolicy-frac",
            "1.5",
        ]
    )
    with pytest.raises(ValueError, match="polish-onpolicy-frac"):
        _build_quant_config_from_args(ns_bad, require_bits_or_recipe=True)

    # Polish defaults and overrides
    ns_p = parser.parse_args(["polish", "-o", "/tmp/o", "-b", "3.0"])
    assert ns_p.no_auto_polish_mix is False
    assert ns_p.polish_onpolicy_frac is None
    assert ns_p.no_onq is False
    ns_p_off = parser.parse_args(
        [
            "polish",
            "-o",
            "/tmp/o",
            "-b",
            "3.0",
            "--no-auto-polish-mix",
            "--polish-onpolicy-frac",
            "0.4",
            "--no-onq",
        ]
    )
    assert ns_p_off.no_auto_polish_mix is True
    assert ns_p_off.polish_onpolicy_frac == pytest.approx(0.4)
    assert ns_p_off.no_onq is True

    # YAQA collect defaults and overrides
    ns_y = parser.parse_args(
        ["yaqa", "--mode", "collect", "-i", "/tmp/m", "-cd", "/tmp/c.st", "-o", "/tmp/h"]
    )
    assert ns_y.no_feed_cold_experts is False
    ns_y_off = parser.parse_args(
        [
            "yaqa",
            "--mode",
            "collect",
            "-i",
            "/tmp/m",
            "-cd",
            "/tmp/c.st",
            "-o",
            "/tmp/h",
            "--no-feed-cold-experts",
        ]
    )
    assert ns_y_off.no_feed_cold_experts is True


def test_config_phase4_roundtrip_and_precedence(tmp_path: Path) -> None:
    assert BUILT_IN_DEFAULTS["auto_polish_mix"] is True
    assert BUILT_IN_DEFAULTS["feed_cold_experts"] is True
    assert BUILT_IN_DEFAULTS["polish_onpolicy_frac"] is None
    assert BUILT_IN_DEFAULTS["disable_onq"] is False

    raw = {
        "schema_version": 1,
        "bits": 3.0,
        "cal": {"feed_cold_experts": False},
        "polish": {
            "mode": "fast",
            "auto_polish_mix": False,
            "onpolicy_frac": 0.35,
            "disable_onq": True,
        },
    }
    flat = validate_and_flatten_config(raw)
    assert flat["feed_cold_experts"] is False
    assert flat["auto_polish_mix"] is False
    assert flat["polish_onpolicy_frac"] == pytest.approx(0.35)
    assert flat["disable_onq"] is True

    # Out-of-range polish.onpolicy_frac rejected
    with pytest.raises(ValueError, match="polish.onpolicy_frac"):
        validate_and_flatten_config({"polish": {"onpolicy_frac": 1.2}})

    merged = merge_config_and_cli(flat, {"auto_polish_mix": True})
    assert merged["auto_polish_mix"] is True
    assert merged["feed_cold_experts"] is False
    assert merged["polish_onpolicy_frac"] == pytest.approx(0.35)
    assert merged["disable_onq"] is True

    nested = flat_to_nested_config(merged)
    assert nested["cal"]["feed_cold_experts"] is False
    assert nested["polish"]["auto_polish_mix"] is True
    assert nested["polish"]["onpolicy_frac"] == pytest.approx(0.35)
    assert nested["polish"]["disable_onq"] is True

    yaml_path = write_run_config(tmp_path, merged)
    reloaded = load_run_config(yaml_path)
    assert reloaded["feed_cold_experts"] is False
    assert reloaded["auto_polish_mix"] is True
    assert reloaded["polish_onpolicy_frac"] == pytest.approx(0.35)
    assert reloaded["disable_onq"] is True

    replay = format_replay_command(
        {
            **merged,
            "auto_polish_mix": False,
        }
    )
    assert "--no-auto-polish-mix" in replay
    assert "--no-feed-cold-experts" in replay
    assert "--polish-onpolicy-frac 0.35" in replay
    assert "--no-onq" in replay

    # Default replay omits Phase-4 override flags
    default_replay = format_replay_command(dict(BUILT_IN_DEFAULTS))
    assert "--no-auto-polish-mix" not in default_replay
    assert "--no-feed-cold-experts" not in default_replay
    assert "--polish-onpolicy-frac" not in default_replay
    assert "--no-onq" not in default_replay


def test_cmd_polish_and_yaqa_forward_phase4_kwargs_with_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    captured_yaqa: dict[str, Any] = {}

    def _fake_yaqa(
        model_dir: str,
        cal_data: str,
        out_dir: str,
        *,
        devices: list[int],
        rows: int,
        cols: int,
        feed_cold_experts: bool = True,
    ) -> dict[str, Any]:
        captured_yaqa.update({"devices": devices, "feed_cold_experts": feed_cold_experts})
        return {"ok": True}

    monkeypatch.setattr("pack_llama.yaqa.collector.run_fast_yaqa_hessians", _fake_yaqa)
    ns_y = build_parser().parse_args(
        [
            "yaqa",
            "--mode",
            "collect",
            "-i",
            str(tmp_path / "m"),
            "-cd",
            str(tmp_path / "c.st"),
            "-o",
            str(tmp_path / "h"),
            "--no-feed-cold-experts",
        ]
    )
    assert _cmd_yaqa(ns_y) == 0
    assert captured_yaqa["feed_cold_experts"] is False

    captured_polish: dict[str, Any] = {}

    def _fake_polish_trunk(self: Any, out_dir: Any, ref_dir: Any, **kw: Any) -> dict[str, Any]:
        captured_polish.update(
            {
                "cal_data_path": kw.get("cal_data_path"),
                "auto_polish_mix": kw.get("auto_polish_mix"),
                "polish_onpolicy_frac": kw.get("polish_onpolicy_frac"),
                "disable_onq": kw.get("disable_onq"),
            }
        )
        return {"applied": True, "accepted": True}

    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"placeholder")
    monkeypatch.setattr("pack_llama.polish.engine.PolishEngine.polish_trunk", _fake_polish_trunk)
    monkeypatch.setattr(
        "pack_llama.runner.prep._load_cal_split_rows",
        lambda p: (
            [torch.zeros(1, 8, dtype=torch.long)],
            [torch.zeros(1, 8, dtype=torch.long)],
        ),
    )
    ns_p = build_parser().parse_args(
        [
            "polish",
            "-o",
            str(tmp_path / "out"),
            "--base-model",
            str(tmp_path / "ref"),
            "-b",
            "3.0",
            "--mode",
            "fast",
            "-cd",
            str(cal_file),
            "--no-auto-polish-mix",
            "--polish-onpolicy-frac",
            "0.2",
            "--no-onq",
        ]
    )
    assert _cmd_polish(ns_p) == 0
    assert captured_polish == {
        "cal_data_path": str(cal_file),
        "auto_polish_mix": False,
        "polish_onpolicy_frac": pytest.approx(0.2),
        "disable_onq": True,
    }
    _ = capsys.readouterr()


@pytest.mark.parametrize("polish_mode", ["fast", "auto"])
def test_orchestrator_records_phase4_and_forwards_to_stage5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, polish_mode: str
) -> None:
    from safetensors.torch import save_file

    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 128,
            }
        ),
        encoding="utf-8",
    )
    save_file({"model.embed_tokens.weight": torch.zeros((4, 4))}, str(in_dir / "model.safetensors"))
    work_dir = tmp_path / "work"
    out_dir = tmp_path / "out"
    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"0")

    captured: dict[str, Any] = {}
    oom_receipt = {
        "oom_ladder": ["step=1 mbs 2->1"],
        "oom_capped_rows": 0,
        "final_mbs": 1,
        "final_ckpt_stride": 1,
        "final_max_row_len": 4096,
        "final_row_len_hist": {"4096": 3},
        "lm_head_device": "cpu",
    }

    def _fake_polish(out_d: Path, ref_d: Path, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        accepted = polish_mode == "fast"
        return {"applied": True, "accepted": accepted, "reason": "ok", **oom_receipt}

    class _FakeParser:
        def parse_args(self, argv: list[str]) -> SimpleNamespace:
            return SimpleNamespace(argv=argv)

    class _FakeConvertMod:
        parser = _FakeParser()

        @staticmethod
        def prepare(parsed: Any) -> tuple[Any, Any, bool, str]:
            return parsed, {}, True, ""

        @staticmethod
        def main(in_args: Any, state: Any) -> None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "config.json").write_text(
                (in_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            save_file(
                {"model.embed_tokens.weight": torch.zeros((4, 4))},
                str(out_dir / "model.safetensors"),
            )

    import pack_llama.runner.orchestrator as orch_mod

    monkeypatch.setattr("pack_llama.polish.engine.run_exl3_torch_polish", _fake_polish)
    monkeypatch.setattr("pack_llama.polish.run_exl3_torch_polish", _fake_polish)
    monkeypatch.setattr(
        "pack_llama.polish.run_exl3_block_ridge_polish",
        lambda *a, **kw: {"applied": True, "accepted": True, "reason": "ridge_ok"},
    )
    split = [torch.zeros(1, 8, dtype=torch.long)] * 2
    monkeypatch.setattr(orch_mod, "_load_cal_split_rows", lambda *a, **kw: (split, split))
    monkeypatch.setattr(
        orch_mod,
        "_load_polish_bundle",
        lambda *a, **kw: (
            [torch.zeros(1, 8, dtype=torch.long)],
            [torch.zeros(1, 8, dtype=torch.long)],
            None,
            None,
            None,
        ),
    )
    monkeypatch.setattr(orch_mod, "assert_export_contract", lambda *a, **kw: None)
    monkeypatch.setattr(
        orch_mod,
        "estimate_model_footprint",
        lambda *a, **kw: {
            "has_weights": True,
            "bf16_gb": 0.1,
            "quant_gb": 0.05,
            "tensor_numels": {},
        },
    )
    monkeypatch.setattr(
        orch_mod,
        "plan_preflight",
        lambda *a, **kw: {
            "bf16_fits": False,
            "gpu_only_fits": True,
            "compressed_exl3_fits": True,
            "hout_mode": "off",
            "auto_degrades": [],
        },
    )

    monkeypatch.setattr(orch_mod, "format_preflight_banner", lambda p: "preflight")
    monkeypatch.setattr(orch_mod, "attach_exl3_adapter", lambda *a, **kw: {})

    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=3.0,
        cal_data=cal_file,
        polish_mode=polish_mode,
        auto_polish_mix=False,
        feed_cold_experts=False,
        polish_onpolicy_frac=0.3,
        disable_onq=True,
    )
    run_quant_job(cfg, convert_mod=_FakeConvertMod())
    assert captured["cal_data_path"] == cal_file
    assert captured["auto_polish_mix"] is False
    assert captured["polish_onpolicy_frac"] == pytest.approx(0.3)
    assert captured["disable_onq"] is True

    run_yaml = yaml.safe_load((out_dir / "pack_llama_run.yaml").read_text(encoding="utf-8"))
    assert run_yaml["cal"]["feed_cold_experts"] is False
    assert run_yaml["polish"]["auto_polish_mix"] is False
    assert run_yaml["polish"]["onpolicy_frac"] == pytest.approx(0.3)
    assert run_yaml["polish"]["disable_onq"] is True

    # A rejected Stage-5 run keeps its receipt when the ridge fallback replaces the result.
    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_stage5_oom"] == oom_receipt
    assert qcfg["pack_llama_polish_reason"] == ("ok" if polish_mode == "fast" else "ridge_ok")
