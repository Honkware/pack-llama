"""Offline CPU tests for Stage-5 OOM failure receipts and the --gate completion check."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import pack_llama.runner.orchestrator as orch_mod
from pack_llama.cli.parser import main
from pack_llama.core.specs import QuantJobConfig
from pack_llama.polish import run_exl3_torch_polish
from pack_llama.polish import trunk_engine as engine_mod
from pack_llama.polish import trunk_surgery as surg_mod
from pack_llama.polish.teacher_cache import PolishOutOfMemoryError, find_out_of_memory
from pack_llama.polish.trunk_runtime import setup_stream_offloader
from pack_llama.runner.prep import run_verify

MODEL_CFG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
}


class _Quant:
    """run_quant_job over a fake convert module, with every ridge call counted."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.out_dir = tmp_path / "out"
        self.in_dir = tmp_path / "in"
        self.work_dir = tmp_path / "work"
        self.in_dir.mkdir()
        (self.in_dir / "config.json").write_text(json.dumps(MODEL_CFG), encoding="utf-8")
        save_file({"model.norm.weight": torch.zeros(4)}, str(self.in_dir / "model.safetensors"))
        self.cal = tmp_path / "cal.safetensors"
        self.cal.write_bytes(b"0")
        self.ridge_calls = 0
        self.gpu_only_fits = True

        def _ridge(*_a: Any, **_kw: Any) -> dict[str, Any]:
            self.ridge_calls += 1
            return {"applied": True, "accepted": True, "reason": "ridge_ok"}

        rows = [torch.zeros(1, 8, dtype=torch.long)]
        monkeypatch.delenv("PACK_LLAMA_TEACHER_CACHE", raising=False)
        monkeypatch.setattr("pack_llama.polish.run_exl3_block_ridge_polish", _ridge)
        monkeypatch.setattr(orch_mod, "_load_cal_split_rows", lambda *a, **kw: (rows, rows))
        monkeypatch.setattr(
            orch_mod, "_load_polish_bundle", lambda *a, **kw: (rows, rows, None, None, None)
        )
        monkeypatch.setattr(
            orch_mod,
            "plan_preflight",
            lambda *a, **kw: {
                "bf16_fits": False,
                "gpu_only_fits": self.gpu_only_fits,
                "compressed_exl3_fits": True,
                "hout_mode": "off",
                "auto_degrades": [],
            },
        )
        monkeypatch.setattr(orch_mod, "format_preflight_banner", lambda p: "preflight")
        monkeypatch.setattr(orch_mod, "attach_exl3_adapter", lambda *a, **kw: {})

    def _convert(self, _args: Any, _state: Any) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "config.json").write_text(json.dumps(MODEL_CFG), encoding="utf-8")
        (self.out_dir / "quantization_config.json").write_text(
            '{"quant_method": "exl3", "bits": 3.0}', encoding="utf-8"
        )
        save_file({"model.norm.weight": torch.zeros(4)}, str(self.out_dir / "model.safetensors"))

    def run(self, polish_mode: str) -> None:
        convert = types.SimpleNamespace(
            parser=types.SimpleNamespace(parse_args=lambda argv: argv),
            prepare=lambda args: (args, {}, True, ""),
            main=self._convert,
        )
        cfg = QuantJobConfig(
            in_dir=self.in_dir,
            work_dir=self.work_dir,
            out_dir=self.out_dir,
            target_bpw=3.0,
            cal_data=self.cal,
            polish_mode=polish_mode,
        )
        orch_mod.run_quant_job(cfg, convert_mod=convert)

    def qcfg(self) -> dict[str, Any]:
        return json.loads((self.out_dir / "quantization_config.json").read_text(encoding="utf-8"))


@pytest.fixture
def quant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Quant:
    return _Quant(tmp_path, monkeypatch)


def _raise(exc: Exception) -> Any:
    def _fn(*_a: Any, **_kw: Any) -> Any:
        raise exc

    return _fn


@pytest.mark.parametrize("polish_mode", ["auto", "full"])
@pytest.mark.parametrize("teacher_fits", [True, False])
def test_teacher_cache_oom_fails_quant_and_gate(
    quant: _Quant,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    polish_mode: str,
    teacher_fits: bool,
) -> None:
    quant.gpu_only_fits = teacher_fits
    hf_loads: list[bool] = []

    def _load_hf(*_a: Any, on_cpu: bool, **_kw: Any) -> Any:
        hf_loads.append(on_cpu)
        raise torch.cuda.OutOfMemoryError("CUDA out of memory: simulated")

    monkeypatch.setattr(engine_mod, "load_hf_causal_or_vlm_model", _load_hf)
    monkeypatch.setattr(
        surg_mod,
        "_collect_streamed_teacher_pre_head",
        _raise(AssertionError("quant must not use the exllamav3 teacher")),
    )

    with pytest.raises(RuntimeError, match="stage5 polish ran out of memory in teacher_cache"):
        quant.run(polish_mode)

    assert quant.ridge_calls == 0
    assert hf_loads == ([False, True] if teacher_fits else [True])
    qcfg = quant.qcfg()
    receipt = qcfg["pack_llama_stage5"]
    receipt.pop("cuda_memory_gib", None)
    assert receipt == {
        "requested": True,
        "status": "failed",
        "phase": "teacher_cache",
        "teacher_mode": "layer_offload",
        "teacher_oom_retry": teacher_fits,
        "exception_type": "OutOfMemoryError",
        "exception_message": "CUDA out of memory: simulated",
    }
    assert qcfg["bits"] == 3.0
    assert "pack_llama_method" not in qcfg
    assert not (quant.out_dir / "pack_llama_run.yaml").exists()

    capsys.readouterr()
    gate = ["bench", "--gate", "--model-dir", str(quant.out_dir), "--skip-provenance"]
    assert main(gate) == 1
    violations = json.loads(capsys.readouterr().out)["violations"]
    assert violations == [
        "stage5 polish was requested but did not complete "
        "(status=failed): CUDA out of memory: simulated"
    ]


def test_explicit_stream_layers_oom_is_tagged_streamed(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch
) -> None:
    quant._convert(None, None)
    # CUDA extensions report allocator failures as a bare RuntimeError.
    monkeypatch.setattr(
        surg_mod,
        "_collect_streamed_teacher_pre_head",
        _raise(RuntimeError("CUDA out of memory: simulated")),
    )
    rows = [torch.zeros(1, 8, dtype=torch.long)]
    with pytest.raises(PolishOutOfMemoryError) as err:
        run_exl3_torch_polish(
            quant.out_dir,
            quant.in_dir,
            bits=3.0,
            train_batches=rows,
            val_batches=rows,
            stream_layers=True,
            device="cpu",
        )
    assert (err.value.phase, err.value.teacher_mode) == ("teacher_cache", "streamed")


@pytest.mark.parametrize("teacher_fits", [True, False])
def test_quant_keeps_student_streaming_but_picks_the_hf_teacher(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch, teacher_fits: bool
) -> None:
    quant.gpu_only_fits = teacher_fits
    seen: dict[str, Any] = {}

    def _prepare(**kw: Any) -> dict[str, Any]:
        seen.update(kw)
        return {"error": "stop after teacher selection"}

    monkeypatch.setattr(engine_mod, "prepare_teacher_and_cache", _prepare)
    quant.run("full")
    assert seen["use_stream"] is (not teacher_fits)
    assert seen["auto_teacher"] == (None if teacher_fits else "layer_offload")


def test_acceptance_rejection_still_uses_ridge_and_passes_gate(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "pack_llama.polish.engine.run_exl3_torch_polish",
        lambda *_a, **_kw: {
            "applied": True,
            "accepted": False,
            "reason": "rejected: no held-out mean improvement",
            "teacher_mode": "resident",
        },
    )
    quant.run("auto")
    assert quant.ridge_calls == 1
    qcfg = quant.qcfg()
    assert qcfg["pack_llama_polish_reason"] == "ridge_ok"
    assert qcfg["pack_llama_stage5"] == {
        "requested": True,
        "status": "rejected",
        "reason": "rejected: no held-out mean improvement",
        "teacher_mode": "resident",
        "teacher_oom_retry": False,
    }
    assert run_verify(quant.out_dir)["passed"] is True


def test_short_host_ram_after_resident_oom_fails_quant_and_gate(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_loads: list[bool] = []

    def _load_hf(*_a: Any, on_cpu: bool, **_kw: Any) -> Any:
        hf_loads.append(on_cpu)
        raise torch.cuda.OutOfMemoryError("CUDA out of memory: simulated")

    monkeypatch.setattr(engine_mod, "load_hf_causal_or_vlm_model", _load_hf)
    monkeypatch.setattr("pack_llama.yaqa.dma._detect_available_ram_bytes", lambda: 2 * 1024**3)
    with pytest.raises(RuntimeError, match=r"needs 4\.0 GiB of host RAM .* 2\.0 GiB is available"):
        quant.run("auto")
    assert quant.ridge_calls == 0
    assert hf_loads == [False]
    receipt = quant.qcfg()["pack_llama_stage5"]
    assert receipt["status"] == "failed"
    assert (receipt["teacher_mode"], receipt["teacher_oom_retry"]) == ("layer_offload", True)
    assert receipt["exception_type"] == "MemoryError"
    assert run_verify(quant.out_dir)["passed"] is False


def test_resident_oom_retry_is_recorded_in_the_receipt(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "pack_llama.polish.engine.run_exl3_torch_polish",
        lambda *_a, **_kw: {
            "applied": True,
            "accepted": True,
            "reason": "accepted",
            "teacher_mode": "layer_offload",
            "teacher_oom_retry": True,
        },
    )
    quant.run("auto")
    receipt = quant.qcfg()["pack_llama_stage5"]
    assert (receipt["teacher_mode"], receipt["teacher_oom_retry"]) == ("layer_offload", True)
    assert run_verify(quant.out_dir)["passed"] is True


def test_non_oom_error_keeps_ridge_fallback_but_fails_gate(
    quant: _Quant, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "pack_llama.polish.engine.run_exl3_torch_polish", _raise(ValueError("bad rope config"))
    )
    quant.run("auto")
    assert quant.ridge_calls == 1
    qcfg = quant.qcfg()
    assert qcfg["pack_llama_polish_reason"] == "ridge_ok"
    assert qcfg["pack_llama_stage5"]["status"] == "not_completed"
    assert run_verify(quant.out_dir)["violations"] == [
        "stage5 polish was requested but did not complete "
        "(status=not_completed): error: bad rope config"
    ]


def test_train_oom_past_the_row_ladder_is_tagged_with_teacher_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Trunk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(16, 4)
            self.svh = torch.nn.Parameter(torch.full((4,), 0.9))

        def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
            return types.SimpleNamespace(hidden_states=[self.emb(input_ids) * self.svh])

    (tmp_path / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    save_file({"proj.svh": torch.ones(4)}, str(tmp_path / "model.safetensors"))
    trunk = _Trunk()
    rows = [torch.randint(0, 16, (1, 8))]
    with torch.no_grad():
        prep = {
            "train_batches": rows,
            "eff_token_weights_in": None,
            "eff_row_pool_labels": None,
            "teacher_train": [trunk.emb(b) for b in rows],
            "teacher_val": [trunk.emb(b) for b in rows],
            "lm_head_w": torch.randn(16, 4),
            "eff_out_mult": 1.0,
            "eff_softcap": 0.0,
            "teacher": trunk,
            "teacher_mode": "disk_cache",
            "reused_quant_skeleton": False,
        }
    trainable = [("proj.svh", trunk.svh, lambda: trunk.svh, torch.float32, True, 3.0, None)]
    monkeypatch.setattr(engine_mod, "prepare_teacher_and_cache", lambda **_kw: prep)
    monkeypatch.setattr(engine_mod, "apply_exl3_decoder_surgery", lambda **_kw: (trainable, 0))
    monkeypatch.setattr(
        engine_mod, "build_bucket_micro_batch", _raise(torch.cuda.OutOfMemoryError("simulated"))
    )
    with pytest.raises(PolishOutOfMemoryError) as err:
        run_exl3_torch_polish(
            tmp_path,
            tmp_path,
            bits=3.0,
            train_batches=rows,
            val_batches=rows,
            steps=1,
            disable_onq=True,
            device="cpu",
        )
    assert (err.value.phase, err.value.teacher_mode) == ("train", "disk_cache")


def test_stream_probe_oom_is_not_reported_as_unsupported() -> None:
    class _Block(torch.nn.Module):
        def forward(self, *_a: Any, **_kw: Any) -> Any:
            raise torch.cuda.OutOfMemoryError("simulated")

    trunk = torch.nn.Module()
    trunk.model = torch.nn.Module()
    trunk.model.layers = torch.nn.ModuleList([_Block(), _Block()])
    emb = torch.nn.Embedding(16, 4)
    trunk.get_input_embeddings = lambda: emb
    with pytest.raises(torch.cuda.OutOfMemoryError):
        setup_stream_offloader(trunk, [torch.zeros(1, 4, dtype=torch.long)], torch.device("cpu"))


def test_find_out_of_memory_walks_wrapped_causes() -> None:
    oom = torch.cuda.OutOfMemoryError("simulated")
    wrapped = RuntimeError("engine gate failed: CUDA out of memory")
    wrapped.__cause__ = oom
    assert find_out_of_memory(wrapped) is oom
    assert find_out_of_memory(ValueError("bad shape")) is None
    unrelated = ValueError("bad shape")
    unrelated.__context__ = oom
    unrelated.__suppress_context__ = True
    assert find_out_of_memory(unrelated) is None
