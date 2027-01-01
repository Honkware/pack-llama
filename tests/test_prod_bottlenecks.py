from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from pack_llama.polish import topk_cakld_loss
from pack_llama.runner import (
    QuantJobConfig,
    _build_resume_convert_argv,
    _build_sc_measure_cmd,
    _cleanup_convert_work_scratch,
    _detect_existing_convert_ckpt,
    _resolve_cached_ngram_file,
    _store_cached_ngram_file,
)


def test_detect_existing_convert_ckpt_and_minimal_resume_argv(tmp_path: Path) -> None:
    work = tmp_path / "convert_4bpw"
    work.mkdir()
    assert not _detect_existing_convert_ckpt(work)

    (work / "args.json").write_text("{}", encoding="utf-8")
    (work / "ckpt").mkdir()
    (work / "ckpt" / "job.json").write_text(json.dumps({"next_module_idx": 0}), encoding="utf-8")
    assert not _detect_existing_convert_ckpt(work)

    (work / "ckpt" / "job.json").write_text(json.dumps({"next_module_idx": 11}), encoding="utf-8")
    assert _detect_existing_convert_ckpt(work)

    cfg = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=work,
        out_dir=tmp_path / "out",
        target_bpw=3.5,
        devices="0,1",
        shard_size_mb=4096,
        no_swap=True,
    )
    argv = _build_resume_convert_argv(cfg)
    assert argv == ["-w", str(work), "-r", "-d", "0,1", "-ss", "4096", "--no_swap"]


def test_ngram_cache_roundtrip_and_hardlink(tmp_path: Path) -> None:
    prep = tmp_path / "prep"
    out = tmp_path / "out"
    out.mkdir()
    src = out / "ngram_embedding.safetensors"
    src.write_bytes(b"fake-engram-bytes")

    assert _resolve_cached_ngram_file(prep, 3.5, None) is None
    stored = _store_cached_ngram_file(out, prep, 3.5, None)
    assert stored is not None
    assert stored.name == "ngram_K4.safetensors"
    assert stored.stat().st_ino == src.stat().st_ino

    # Both 3.5 and 4.0 round to K=4 and share the exact cached file.
    hit = _resolve_cached_ngram_file(prep, 4.0, None)
    assert hit == stored


def test_cleanup_convert_work_scratch_requires_verified_out(tmp_path: Path) -> None:
    work = tmp_path / "work"
    out = tmp_path / "out"
    out.mkdir()
    for sub in ("qtensors", "ckpt", "ckpt_old"):
        d = work / sub
        d.mkdir(parents=True)
        (d / "dummy.bin").write_bytes(b"x")
    (work / "args.json").write_text("{}", encoding="utf-8")

    # Incomplete out_dir -> refuse to clean
    assert _cleanup_convert_work_scratch(work, out) == []
    assert (work / "qtensors").is_dir()

    # Verified out_dir -> clean scratch while preserving args.json
    (out / "config.json").write_text("{}", encoding="utf-8")
    (out / "model-00001.safetensors").write_bytes(b"ok")
    removed = _cleanup_convert_work_scratch(work, out)
    assert set(removed) == {"qtensors", "ckpt", "ckpt_old"}
    assert not (work / "qtensors").exists()
    assert (work / "args.json").is_file()


def test_sc_measure_cmd_passes_all_gpus(tmp_path: Path) -> None:
    cmd = _build_sc_measure_cmd(
        tmp_path / "exl3",
        tmp_path / "model",
        tmp_path / "trace.safetensors",
        tmp_path / "meas.json",
        "0,1",
        streaming=True,
        max_sys_gb=350,
    )
    d_idx = cmd.index("-d")
    assert cmd[d_idx + 1] == "0,1"


def test_topk_cakld_loss_matches_exact_fkl_and_backprops() -> None:
    torch.manual_seed(0)
    t_logits = torch.randn(2, 8, 32)
    s_logits = (t_logits + 0.1 * torch.randn_like(t_logits)).requires_grad_(True)

    loss_fkl = topk_cakld_loss(s_logits, t_logits, topk=32, mode="fkl")
    p = torch.softmax(t_logits, dim=-1)
    exact = (
        (p * (torch.log_softmax(t_logits, dim=-1) - torch.log_softmax(s_logits, dim=-1)))
        .sum(dim=-1)
        .mean()
    )
    assert torch.allclose(loss_fkl, exact, atol=1e-6)

    loss_cakld = topk_cakld_loss(s_logits, t_logits, topk=16, mode="cakld")
    assert loss_cakld.item() > 0.0
    loss_cakld.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()


def test_checkpoint_interval_passthrough(tmp_path: Path) -> None:
    from pack_llama.cli import build_parser
    from pack_llama.core.specs import ModelTopology
    from pack_llama.runner import build_convert_argv

    work = tmp_path / "convert_3.5bpw"
    work.mkdir()
    topo = ModelTopology(
        arch="TestCausalLM",
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        head_dim=16,
        num_q_heads=4,
        num_kv_heads=2,
    )

    cfg_default = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=work,
        out_dir=tmp_path / "out",
        target_bpw=3.5,
        devices="0",
        shard_size_mb=4096,
    )
    assert "-cpi" not in build_convert_argv(cfg_default, topo)
    assert "-cpi" not in _build_resume_convert_argv(cfg_default)

    cfg_cpi = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=work,
        out_dir=tmp_path / "out",
        target_bpw=3.5,
        devices="0",
        shard_size_mb=4096,
        checkpoint_interval=1800,
    )
    conv_argv = build_convert_argv(cfg_cpi, topo)
    res_argv = _build_resume_convert_argv(cfg_cpi)
    assert conv_argv[conv_argv.index("-cpi") + 1] == "1800"
    assert res_argv[res_argv.index("-cpi") + 1] == "1800"

    parser = build_parser()
    ns = parser.parse_args(
        [
            "quant",
            "-i",
            str(tmp_path / "in"),
            "-w",
            str(work),
            "-o",
            str(tmp_path / "out"),
            "-b",
            "3.5",
            "--checkpoint-interval",
            "1800",
        ]
    )
    assert ns.checkpoint_interval == 1800


def _stock_out_scales_state(argv: list[str]) -> dict[str, bool | None]:
    """What exllamav3 v1.7.6 prepare() derives from --out_scales on every run, resumed or not."""
    parser = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    parser.add_argument("--out_scales", default="auto", choices=["auto", "always", "never", "yaqa"])
    mode = parser.parse_known_args(argv)[0].out_scales
    return {
        "apply_out_scales": {"always": True, "never": False, "auto": None, "yaqa": None}[mode],
        "out_scales_hessian": mode == "yaqa",
    }


@pytest.mark.parametrize("hessians_on_resume", [True, False])
@pytest.mark.parametrize(
    ("out_scales", "with_hessians", "expected"),
    [
        ("auto", True, "yaqa"),
        ("yaqa", True, "yaqa"),
        ("never", True, "never"),
        ("always", True, "always"),
        ("auto", False, "auto"),
        ("never", False, "never"),
        ("always", False, "always"),
    ],
)
def test_resume_argv_keeps_out_scales_of_the_started_job(
    tmp_path: Path, out_scales: str, with_hessians: bool, expected: str, hessians_on_resume: bool
) -> None:
    from dataclasses import replace

    from pack_llama.core.specs import ModelTopology
    from pack_llama.runner import build_convert_argv

    topo = ModelTopology(
        arch="TestCausalLM",
        num_layers=2,
        hidden_size=64,
        intermediate_size=128,
        vocab_size=256,
        head_dim=16,
        num_q_heads=4,
        num_kv_heads=2,
    )
    cfg = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=tmp_path,
        out_dir=tmp_path / "out",
        target_bpw=3.5,
        out_scales=out_scales,
        hessians_dir=tmp_path / "hess" if with_hessians else None,
    )
    fresh = _stock_out_scales_state(build_convert_argv(cfg, topo))
    assert fresh == _stock_out_scales_state(["--out_scales", expected])
    (tmp_path / "args.json").write_text(json.dumps(fresh), encoding="utf-8")

    # The prep stage can resolve a different Hessian dir on resume; the started job's setting stands.
    resume_cfg = replace(cfg, hessians_dir=tmp_path / "hess" if hessians_on_resume else None)
    assert _stock_out_scales_state(_build_resume_convert_argv(resume_cfg)) == fresh
