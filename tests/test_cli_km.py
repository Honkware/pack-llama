"""Tests for cal-build/bench CLI subcommands, Phase-4 default-on flags, and config plumbing."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from pack_llama.cli import _build_quant_config_from_args, _cmd_polish, _cmd_yaqa, build_parser
from pack_llama.config import (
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
            "cal-build",
            "--arch",
            "dense",
            "--profile",
            "unbound",
            "--lengths",
            "2048:0.4,4096:0.4,8192:0.2",
            "--solve-mix",
            "--model-dir",
            "/tmp/model",
            "--cache-dir",
            "/tmp/cache",
            "--decontam-manifest",
            "/tmp/decontam.json",
            "--out-train",
            "/tmp/train.safetensors",
            "--out-val",
            "/tmp/val.safetensors",
            "--out-polish-train",
            "/tmp/polish_train.safetensors",
            "--n-train",
            "256",
            "--n-val",
            "32",
            "--n-polish-train",
            "128",
            "--alpha-vis",
            "0.10",
        ]
    )
    assert ns.cmd == "cal-build"
    assert ns.arch == "dense"
    assert ns.profile == "unbound"
    assert ns.lengths == "2048:0.4,4096:0.4,8192:0.2"
    assert ns.solve_mix is True
    assert ns.model_dir == "/tmp/model"
    assert ns.cache_dir == "/tmp/cache"
    assert ns.decontam_manifest == "/tmp/decontam.json"
    assert ns.out_train == "/tmp/train.safetensors"
    assert ns.out_val == "/tmp/val.safetensors"
    assert ns.out_polish_train == "/tmp/polish_train.safetensors"
    assert ns.n_train == 256
    assert ns.n_val == 32
    assert ns.n_polish_train == 128
    assert ns.alpha_vis == pytest.approx(0.10)

    # Defaults check
    ns_def = parser.parse_args(["cal-build", "--out-train", "/tmp/t.st", "--out-val", "/tmp/v.st"])
    assert ns_def.arch == "dense"
    assert ns_def.profile == "main"
    assert ns_def.lengths == "2048:0.4,4096:0.4,8192:0.2"
    assert ns_def.solve_mix is False
    assert ns_def.alpha_vis == pytest.approx(0.10)

    # Ensure no custom JSONL hook flag is exposed on cal-build
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "cal-build",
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
            "--baseline-dir",
            "/tmp/base",
            "--profile",
            "unbound",
            "--suites",
            "wiki2,owt,selfgen",
            "--selfgen-trace",
            "/tmp/trace.json",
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
    assert ns.cmd == "bench"
    assert ns.model_dir == "/tmp/q"
    assert ns.ref_dir == "/tmp/ref"
    assert ns.baseline_dir == "/tmp/base"
    assert ns.profile == "unbound"
    assert ns.suites == "wiki2,owt,selfgen"
    assert ns.selfgen_trace == "/tmp/trace.json"
    assert ns.kv_modes == "fp16,q6"
    assert ns.manifest_path == "/tmp/m_final.json"
    assert ns.manifest_repo == "Honkware/pack-llama-checkpoints"
    assert ns.cal_path == "/tmp/cal.safetensors"
    assert ns.target_bpw == pytest.approx(3.5)
    assert ns.out_json == "/tmp/bench.json"
    assert ns.out_md == "/tmp/bench.md"

    ns_def = parser.parse_args(["bench", "--model-dir", "/tmp/q", "--ref-dir", "/tmp/ref"])
    assert ns_def.profile == "main"
    assert ns_def.suites == "wiki2,owt,selfgen"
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
    assert _build_quant_config_from_args(ns_bad, require_bits_or_recipe=True) == 2

    # Polish defaults and overrides
    ns_p = parser.parse_args(["polish", "-o", "/tmp/o", "-b", "3.0"])
    assert ns_p.auto_polish_mix is True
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
    assert ns_p_off.auto_polish_mix is False
    assert ns_p_off.polish_onpolicy_frac == pytest.approx(0.4)
    assert ns_p_off.no_onq is True

    # YAQA collect defaults and overrides
    ns_y = parser.parse_args(
        ["yaqa", "collect", "-i", "/tmp/m", "-cd", "/tmp/c.st", "-o", "/tmp/h"]
    )
    assert ns_y.feed_cold_experts is True
    ns_y_off = parser.parse_args(
        [
            "yaqa",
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
    assert ns_y_off.feed_cold_experts is False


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

    def _fake_yaqa_new(
        model_dir: str,
        cal_data: str,
        out_dir: str,
        *,
        devices: list[int],
        reserve_vram: Any,
        rows: int,
        cols: int,
        flush_rows: int,
        samples: int,
        temperature: float,
        seed: int,
        grad_ckpt: bool,
        logit_chunk_tokens: int,
        max_ram_gb: Any,
        resume: bool,
        feed_cold_experts: bool = True,
    ) -> int:
        captured_yaqa["feed_cold_experts"] = feed_cold_experts
        return 4

    monkeypatch.setattr("pack_llama.yaqa_fast.collect_yaqa_1pass", _fake_yaqa_new)
    ns_y = build_parser().parse_args(
        [
            "yaqa",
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

    # Verify fallback guard skips unknown kwargs on legacy signature
    def _fake_yaqa_legacy(
        *args: Any,
        devices: Any,
        reserve_vram: Any,
        rows: int,
        cols: int,
        flush_rows: int,
        samples: int,
        temperature: float,
        seed: int,
        grad_ckpt: bool,
        logit_chunk_tokens: int,
        max_ram_gb: Any,
        resume: bool,
    ) -> int:
        captured_yaqa["legacy_called"] = True
        return 2

    monkeypatch.setattr("pack_llama.yaqa_fast.collect_yaqa_1pass", _fake_yaqa_legacy)
    assert _cmd_yaqa(ns_y) == 0
    assert captured_yaqa["legacy_called"] is True

    # Polish kwarg forwarding check
    captured_polish: dict[str, Any] = {}

    def _fake_torch_polish(
        out_dir: Path,
        ref_dir: Path,
        *,
        bits: float,
        train_batches: Any,
        val_batches: Any,
        mode: str,
        steps: int,
        force: bool,
        device: Any,
        cal_data_path: Path | None = None,
        auto_polish_mix: bool = True,
        polish_onpolicy_frac: float | None = None,
        disable_onq: bool = False,
    ) -> dict[str, Any]:
        captured_polish.update(
            {
                "cal_data_path": cal_data_path,
                "auto_polish_mix": auto_polish_mix,
                "polish_onpolicy_frac": polish_onpolicy_frac,
                "disable_onq": disable_onq,
            }
        )
        return {"applied": True, "accepted": True}

    import pack_llama.cli as cli_mod

    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"placeholder")
    fake_polish_mod = SimpleNamespace(run_exl3_torch_polish=_fake_torch_polish)
    orig_import_module = cli_mod.importlib.import_module
    monkeypatch.setattr(
        cli_mod.importlib,
        "import_module",
        lambda name, package=None: (
            fake_polish_mod if name == ".polish" else orig_import_module(name, package=package)
        ),
    )
    monkeypatch.setattr(
        cli_mod,
        "_runner_attr",
        lambda name: (
            (
                lambda p: (
                    [torch.zeros(1, 8, dtype=torch.long)],
                    [torch.zeros(1, 8, dtype=torch.long)],
                )
            )
            if name == "_load_cal_split_rows"
            else (lambda d: "cpu")
        ),
    )
    ns_p = build_parser().parse_args(
        [
            "polish",
            "-o",
            str(tmp_path / "out"),
            "-i",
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
        "cal_data_path": cal_file,
        "auto_polish_mix": False,
        "polish_onpolicy_frac": pytest.approx(0.2),
        "disable_onq": True,
    }
    _ = capsys.readouterr()


def test_orchestrator_records_phase4_and_forwards_to_stage5(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    def _fake_polish(out_d: Path, ref_d: Path, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"applied": True, "accepted": True, "reason": "ok"}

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

    fake_polish_mod = SimpleNamespace(run_exl3_torch_polish=_fake_polish)
    orig_opt_import = orch_mod._optional_import
    monkeypatch.setattr(
        orch_mod,
        "_optional_import",
        lambda name: fake_polish_mod if name == "polish" else orig_opt_import(name),
    )
    monkeypatch.setattr(
        orch_mod,
        "_load_cal_split_rows",
        lambda *a, **kw: (
            [torch.zeros(1, 8, dtype=torch.long)],
            [torch.zeros(1, 8, dtype=torch.long)],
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
    from contextlib import nullcontext

    monkeypatch.setattr(orch_mod, "format_preflight_banner", lambda p: "preflight")
    monkeypatch.setattr(orch_mod, "install_pack_llama_hooks", lambda *a, **kw: nullcontext({}))
    monkeypatch.setitem(sys.modules, "pack_llama.encode", None)

    cfg = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=out_dir,
        target_bpw=3.0,
        cal_data=cal_file,
        polish_mode="fast",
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
