"""Unit tests for resumable stage boundaries, immutable snapshots, CLI flags, and JSONL telemetry."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.cli import build_parser
from pack_llama.cli.commands import _build_quant_cfg, cmd_yaqa
from pack_llama.core.specs import QuantJobConfig
from pack_llama.runner.orchestrator import run_quant_job
from pack_llama.runner.stage_control import (
    JsonlTelemetrySink,
    prepare_polish_from_snapshot,
    write_stage_receipt,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_tiny_base_model(in_dir: Path) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 128,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros((64, 64), dtype=torch.bfloat16),
            "lm_head.weight": torch.zeros((128, 64), dtype=torch.bfloat16),
        },
        str(in_dir / "model.safetensors"),
    )


def test_jsonl_telemetry_sink_schema_and_thread_safety(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "telemetry.jsonl"
    sink = JsonlTelemetrySink(log_path)

    n_threads = 8
    per_thread = 15
    errors: list[Exception] = []

    def _worker(tid: int) -> None:
        try:
            for step in range(per_thread):
                if step % 2 == 0:
                    sink.emit("polish_step", thread_id=tid, step=step, kld=0.05)
                else:
                    sink({"event": "polish_oom_step", "thread_id": tid, "step": step})
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == n_threads * per_thread
    for line in lines:
        rec = json.loads(line)
        assert isinstance(rec["ts"], str) and rec["ts"].endswith("Z")
        assert rec["event"] in ("polish_step", "polish_oom_step")
        assert "thread_id" in rec and "step" in rec

    # None path is a safe no-op.
    noop = JsonlTelemetrySink(None)
    out = noop.emit("encode_start", bpw=3.0)
    assert out["event"] == "encode_start" and out["bpw"] == 3.0


def test_prepare_polish_from_snapshot_immutability_and_sha256(tmp_path: Path) -> None:
    snap = tmp_path / "snap_encode"
    out_dir = tmp_path / "polish_out"
    snap.mkdir(parents=True)

    cfg_path = snap / "config.json"
    qcfg_path = snap / "quantization_config.json"
    shard_path = snap / "model.safetensors"
    cfg_path.write_text('{"model_type": "llama"}\n', encoding="utf-8")
    qcfg_path.write_text('{"quant_method": "exl3", "bpw": 3.0}\n', encoding="utf-8")
    save_file({"w": torch.ones((8, 8), dtype=torch.float16)}, str(shard_path))

    sha_manifest = {
        "files": {
            "config.json": _sha256_file(cfg_path),
            "model.safetensors": _sha256_file(shard_path),
        }
    }
    (snap / "SHA256.json").write_text(json.dumps(sha_manifest), encoding="utf-8")

    info = prepare_polish_from_snapshot(snap, out_dir)
    assert info["sha256_verified"] == 2
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert info["hardlinked"] >= 1
    assert info["copied"] >= 2

    # Mutating metadata in out_dir must NEVER mutate the source snapshot.
    (out_dir / "quantization_config.json").write_text('{"mutated": true}\n', encoding="utf-8")
    assert '"mutated"' not in qcfg_path.read_text(encoding="utf-8")

    # Same-directory handoff is rejected to protect snapshot immutability.
    with pytest.raises(ValueError, match="distinct"):
        prepare_polish_from_snapshot(snap, snap)

    # Corrupted SHA256.json must be rejected.
    bad_manifest = {"files": {"model.safetensors": "0" * 64}}
    (snap / "SHA256.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        prepare_polish_from_snapshot(snap, tmp_path / "polish_out_bad")

    # write_stage_receipt writes valid atomic JSON with timestamp.
    rcp = write_stage_receipt(out_dir, {"stage": "encode", "status": "completed"})
    data = json.loads(rcp.read_text(encoding="utf-8"))
    assert data["stage"] == "encode" and data["ts"].endswith("Z")


def test_patch_tensors_in_place_breaks_hardlink_preserving_snapshot(tmp_path: Path) -> None:
    import os

    from safetensors.torch import load_file

    from pack_llama.core.contract import patch_tensors_in_place_batched

    snap = tmp_path / "snap_cow"
    out_dir = tmp_path / "polish_cow"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "llama"}\n', encoding="utf-8")
    shard = snap / "model.safetensors"
    orig_w = torch.ones((8, 8), dtype=torch.float16)
    save_file({"w": orig_w}, str(shard))
    orig_sha = _sha256_file(shard)
    (snap / "SHA256.json").write_text(
        json.dumps({"files": {"model.safetensors": orig_sha}}), encoding="utf-8"
    )

    info = prepare_polish_from_snapshot(snap, out_dir)
    assert info["hardlinked"] == 1
    out_shard = out_dir / "model.safetensors"
    assert os.stat(out_shard).st_nlink > 1

    new_w = torch.full((8, 8), 3.0, dtype=torch.float16)
    patch_tensors_in_place_batched(out_shard, {"w": new_w})

    assert torch.equal(load_file(str(out_shard))["w"], new_w)
    assert torch.equal(load_file(str(shard))["w"], orig_w)
    assert _sha256_file(shard) == orig_sha
    assert os.stat(out_shard).st_nlink == 1
    # Re-staging from snapshot must still pass SHA256 verification.
    info2 = prepare_polish_from_snapshot(snap, tmp_path / "polish_cow_2")
    assert info2["sha256_verified"] == 1


def test_stop_after_encode_to_polish_from_handoff(tmp_path: Path, monkeypatch) -> None:
    in_dir = tmp_path / "base_hf"
    _make_tiny_base_model(in_dir)
    work_dir = tmp_path / "work"
    snap_dir = tmp_path / "encode_snap"
    polish_out = tmp_path / "polish_out"
    telemetry_path = tmp_path / "events.jsonl"

    mock_parser = argparse.ArgumentParser()
    for flag, dest in (
        ("-i", "in_dir"),
        ("-w", "work_dir"),
        ("-o", "out_dir"),
        ("-b", "bits"),
        ("-hb", "head_bits"),
        ("-eb", "embed_bits"),
        ("-cr", "cal_rows"),
        ("-cc", "cal_cols"),
        ("-d", "devices"),
        ("-ss", "shard_size"),
        ("-rcp", "recipe"),
        ("-hreg", "hessians_reg"),
        ("-cb", "codebook"),
    ):
        mock_parser.add_argument(flag, dest=dest, default=None)
    mock_parser.add_argument("--out_scales", dest="out_scales", default=None)
    mock_parser.add_argument("-r", "--resume", dest="resume", action="store_true")

    encode_calls = {"count": 0}

    def _mock_convert_main(in_args: Any, _state: Any) -> None:
        encode_calls["count"] += 1
        out_p = Path(in_args.out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "config.json").write_text((in_dir / "config.json").read_text(encoding="utf-8"))
        (out_p / "quantization_config.json").write_text('{"quant_method": "exl3"}\n')
        save_file({"w": torch.ones((4, 4), dtype=torch.float16)}, str(out_p / "model.safetensors"))

    mock_conv = SimpleNamespace(
        parser=mock_parser,
        prepare=lambda a: (a, {}, True, ""),
        main=_mock_convert_main,
    )

    # Stage 1: --stop-after encode produces snapshot + stage_receipt.json without running polish.
    cfg_enc = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir,
        out_dir=snap_dir,
        target_bpw=3.0,
        polish_mode="torch",
        stop_after="encode",
        telemetry_jsonl=telemetry_path,
    )
    res_enc = run_quant_job(cfg_enc, convert_mod=mock_conv)
    assert res_enc["stopped_after"] == "encode"
    assert encode_calls["count"] == 1
    assert (snap_dir / "stage_receipt.json").is_file()
    assert (snap_dir / "config.json").is_file()

    # Stage 2: --polish-from <snap_dir> skips encode and runs polish directly on polish_out.
    seen_polish: dict[str, Any] = {}

    def _fake_torch_polish(
        out_dir: Any,
        base_dir: Any,
        *,
        polish_ckpt_path: Any = None,
        polish_resume: bool = False,
        polish_ckpt_every: int = 16,
        telemetry_cb: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        seen_polish["out_dir"] = Path(out_dir)
        seen_polish["base_dir"] = Path(base_dir)
        seen_polish["polish_ckpt_path"] = polish_ckpt_path
        seen_polish["polish_resume"] = polish_resume
        seen_polish["polish_ckpt_every"] = polish_ckpt_every
        seen_polish["has_telemetry_cb"] = callable(telemetry_cb)
        if callable(telemetry_cb):
            telemetry_cb({"event": "polish_step", "step": 1, "loss": 0.04})
        return {"applied": True, "accepted": True, "mode": "torch", "reason": "ok"}

    import pack_llama.polish as polish_pkg
    import pack_llama.runner.orchestrator as orch_mod

    monkeypatch.setattr(polish_pkg, "run_exl3_torch_polish", _fake_torch_polish)
    monkeypatch.setattr(polish_pkg, "run_polish", _fake_torch_polish)
    monkeypatch.setattr(
        orch_mod,
        "_load_polish_bundle",
        lambda *a, **kw: ([torch.ones((1, 8), dtype=torch.long)], [torch.ones((1, 8), dtype=torch.long)], None, None, None),
    )

    cfg_pol = QuantJobConfig(
        in_dir=in_dir,
        work_dir=work_dir / "pol_work",
        out_dir=polish_out,
        target_bpw=3.0,
        polish_mode="torch",
        polish_from=snap_dir,
        polish_resume=True,
        polish_ckpt_every=8,
        stop_after="polish",
        telemetry_jsonl=telemetry_path,
    )
    res_pol = run_quant_job(cfg_pol, convert_mod=mock_conv)
    # Encode must NOT have been re-run.
    assert encode_calls["count"] == 1
    assert res_pol["polish_applied"] is True
    assert seen_polish["out_dir"] == polish_out
    assert seen_polish["polish_resume"] is True
    assert seen_polish["polish_ckpt_every"] == 8
    assert seen_polish["has_telemetry_cb"] is True
    assert (polish_out / "stage_receipt.json").is_file()
    # Snapshot quantization_config.json stays immutable.
    assert json.loads((snap_dir / "quantization_config.json").read_text(encoding="utf-8")) == {
        "quant_method": "exl3"
    }

    events = [json.loads(ln)["event"] for ln in telemetry_path.read_text(encoding="utf-8").splitlines()]
    assert "encode_start" in events
    assert "encode_done" in events
    assert "polish_step" in events
    assert "polish_done" in events


def test_cli_stage_boundary_and_yaqa_flags(tmp_path: Path, monkeypatch) -> None:
    parser = build_parser()
    ns_q = parser.parse_args(
        [
            "quant",
            "-i",
            str(tmp_path / "m"),
            "-w",
            str(tmp_path / "w"),
            "-o",
            str(tmp_path / "o"),
            "-b",
            "3.0",
            "--stop-after",
            "encode",
            "--polish-from",
            str(tmp_path / "snap"),
            "--polish-resume",
            "--polish-ckpt-every",
            "12",
            "--telemetry-jsonl",
            str(tmp_path / "tel.jsonl"),
            "--hz-max-in-dim",
            "4096",
        ]
    )
    cfg = _build_quant_cfg(ns_q)
    assert cfg.stop_after == "encode"
    assert cfg.polish_from == tmp_path / "snap"
    assert cfg.polish_resume is True
    assert cfg.polish_ckpt_every == 12
    assert cfg.telemetry_jsonl == tmp_path / "tel.jsonl"
    assert cfg.hz_max_in_dim == 4096

    # Verify yaqa CLI parsing and safe forwarding of --max-ram-gb and --hz-max-in-dim.
    seen_yaqa: dict[str, Any] = {}
    fake_collector = ModuleType("pack_llama.yaqa.collector")

    def _fake_yaqa(*args: Any, max_ram_gb: float | None = None, hz_max_in_dim: int = 8192, **kw: Any) -> dict[str, Any]:
        del args
        seen_yaqa["max_ram_gb"] = max_ram_gb
        seen_yaqa["hz_max_in_dim"] = hz_max_in_dim
        seen_yaqa.update(kw)
        return {"ok": True}

    fake_collector.run_fast_yaqa_hessians = _fake_yaqa  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pack_llama.yaqa.collector", fake_collector)

    ns_y = parser.parse_args(
        [
            "yaqa",
            "-i",
            str(tmp_path / "m"),
            "-cd",
            str(tmp_path / "cal.safetensors"),
            "-o",
            str(tmp_path / "y"),
            "--hz-weighted-hin",
            "--max-ram-gb",
            "48.5",
            "--hz-max-in-dim",
            "6656",
        ]
    )
    assert cmd_yaqa(ns_y) == 0
    assert seen_yaqa["max_ram_gb"] == 48.5
    assert seen_yaqa["hz_max_in_dim"] == 6656
    assert seen_yaqa["hz_weighted_hin"] is True
