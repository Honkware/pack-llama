"""Unit tests for layer-major teacher streaming, cgroup RAM detection, and resumable Stage-5."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from pack_llama.polish import trunk_engine as engine_mod
from pack_llama.polish import trunk_surgery as surg_mod
from pack_llama.polish.layer_teacher import (
    collect_teacher_pre_head_layer_major,
    detect_container_ram_bytes,
    load_polish_checkpoint,
    save_polish_checkpoint,
)
from pack_llama.polish.teacher_cache import StreamedBlockOffloader


class _TinyBlock(torch.nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden, hidden, bias=False)
        self.gate = torch.nn.Linear(hidden, hidden, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor]:
        _ = (position_ids, use_cache)
        out = hidden_states + torch.tanh(self.proj(hidden_states)) * 0.25 + self.gate(hidden_states) * 0.1
        return (out,)


class _TinyTrunk(torch.nn.Module):
    def __init__(self, vocab: int, hidden: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList([_TinyBlock(hidden) for _ in range(n_layers)])
        self.norm = torch.nn.LayerNorm(hidden)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> Any:
        h = self.embed_tokens(input_ids)
        pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        for layer in self.layers:
            h = layer(h, position_ids=pos, use_cache=use_cache)[0]
        h = self.norm(h)
        return types.SimpleNamespace(last_hidden_state=h)


class _TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, n_layers: int = 3) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            hidden_size=hidden,
            num_hidden_layers=n_layers,
            vocab_size=vocab,
            output_multiplier=1.25,
            final_logit_softcapping=15.0,
        )
        self.model = _TinyTrunk(vocab, hidden, n_layers)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> torch.nn.Module:
        return self.lm_head


def test_collect_teacher_pre_head_layer_major_bit_identical_to_resident() -> None:
    torch.manual_seed(123)
    model = _TinyCausalLM(vocab=32, hidden=16, n_layers=4).to(torch.bfloat16)
    model.eval()
    g = torch.Generator().manual_seed(7)
    train_b = [torch.randint(0, 32, (1, n), generator=g) for n in (6, 10, 6, 14, 10, 6)]
    val_b = [torch.randint(0, 32, (1, n), generator=g) for n in (8, 12)]

    # Reference: resident forward per batch.
    with torch.no_grad():
        ref_lm = model.lm_head.weight.detach().to(torch.float16).cpu()
        ref_train = [model.model(b, use_cache=False).last_hidden_state.to(torch.float16).cpu() for b in train_b]
        ref_val = [model.model(b, use_cache=False).last_hidden_state.to(torch.float16).cpu() for b in val_b]

    # Layer-major sweep with 1 super-chunk covering all 8 rows: each layer activated ONCE.
    activations: list[int] = []

    class _CountingOffloader(StreamedBlockOffloader):
        def activate(self, idx: int) -> None:
            activations.append(idx)
            super().activate(idx)

    lm_w, groups, scaling = collect_teacher_pre_head_layer_major(
        model,
        [train_b, val_b],
        torch.device("cpu"),
        chunk_rows=16,
        offloader_cls=_CountingOffloader,
    )
    assert torch.equal(lm_w, ref_lm)
    assert scaling == (1.25, 15.0)
    assert activations == [0, 1, 2, 3], f"expected 1x layer sweep, got {activations}"
    assert len(groups) == 2 and len(groups[0]) == len(train_b) and len(groups[1]) == len(val_b)
    for got, want in zip(groups[0], ref_train, strict=True):
        assert got.dtype == torch.float16
        assert torch.equal(got, want)
    for got, want in zip(groups[1], ref_val, strict=True):
        assert got.dtype == torch.float16
        assert torch.equal(got, want)


def test_detect_container_ram_bytes_cgroup_v2_v1_and_meminfo(tmp_path: Path) -> None:
    gib = 1024**3
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {64 * 1024 * 1024} kB\nMemAvailable: {48 * 1024 * 1024} kB\n")

    # 1. cgroup v2 capped (memory.max - memory.current)
    v2 = tmp_path / "cg2"
    v2.mkdir()
    (v2 / "memory.max").write_text(str(20 * gib))
    (v2 / "memory.current").write_text(str(4 * gib))
    v1_empty = tmp_path / "cg1_empty"
    v1_empty.mkdir()
    assert detect_container_ram_bytes(
        cgroup_v2_dir=v2, cgroup_v1_dir=v1_empty, meminfo_path=meminfo
    ) == 16 * gib

    # 2. cgroup v2 "max" (unlimited) falls through to cgroup v1
    (v2 / "memory.max").write_text("max\n")
    v1 = tmp_path / "cg1"
    v1.mkdir()
    (v1 / "memory.limit_in_bytes").write_text(str(12 * gib))
    (v1 / "memory.usage_in_bytes").write_text(str(2 * gib))
    assert detect_container_ram_bytes(
        cgroup_v2_dir=v2, cgroup_v1_dir=v1, meminfo_path=meminfo
    ) == 10 * gib

    # 3. Both v2 "max" and v1 sentinel unlimited fall back to /proc/meminfo MemAvailable
    (v1 / "memory.limit_in_bytes").write_text(str(9223372036854771712))
    assert detect_container_ram_bytes(
        cgroup_v2_dir=v2, cgroup_v1_dir=v1, meminfo_path=meminfo
    ) == 48 * gib


def test_polish_checkpoint_save_load_and_interrupt_resume_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Atomic save/load round-trip
    ckpt_file = tmp_path / "sub" / "ckpt.pt"
    payload = {
        "step": 4,
        "batch_cursor": 8,
        "best_val_kld": {"mean": 0.12, "med": 0.08, "p99": 0.45},
        "oom_ladder": ["step=2 mbs 2->1"],
        "params": {"model.layers.0.proj.svh": torch.tensor([0.01, -0.02])},
    }
    save_polish_checkpoint(ckpt_file, payload)
    loaded = load_polish_checkpoint(ckpt_file)
    assert loaded is not None
    assert loaded["step"] == 4
    assert loaded["batch_cursor"] == 8
    assert loaded["oom_ladder"] == ["step=2 mbs 2->1"]
    assert torch.equal(loaded["params"]["model.layers.0.proj.svh"], payload["params"]["model.layers.0.proj.svh"])

    # 2. End-to-end interrupt + resume parity vs uninterrupted run on tiny causal LM.
    torch.manual_seed(99)
    base_model = _TinyCausalLM(vocab=32, hidden=16, n_layers=2)
    base_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    def _build_quant_dir(name: str) -> Path:
        qdir = tmp_path / name
        qdir.mkdir(parents=True, exist_ok=True)
        (qdir / "config.json").write_text(
            json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 16, "num_hidden_layers": 2}),
            encoding="utf-8",
        )
        tensors: dict[str, torch.Tensor] = {}
        for li in range(2):
            for proj in ("proj", "gate"):
                prefix = f"model.layers.{li}.{proj}"
                tensors[f"{prefix}.trellis"] = torch.zeros((1, 1, 48), dtype=torch.int16)
                tensors[f"{prefix}.suh"] = torch.ones((16,), dtype=torch.float16)
                tensors[f"{prefix}.svh"] = torch.full((16,), 0.85, dtype=torch.float16)
        save_file(tensors, str(qdir / "model.safetensors"))
        return qdir

    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    (ref_dir / "config.json").write_text(
        json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 16, "num_hidden_layers": 2}),
        encoding="utf-8",
    )

    def _fresh_model(*_a: Any, **_kw: Any) -> _TinyCausalLM:
        m = _TinyCausalLM(vocab=32, hidden=16, n_layers=2)
        m.load_state_dict(base_state)
        return m

    monkeypatch.setattr(engine_mod, "load_hf_causal_or_vlm_model", _fresh_model)
    monkeypatch.setattr(surg_mod, "_build_skeleton_from_quant_dir", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        surg_mod,
        "_reconstruct_exl3_unit_weight",
        lambda trellis, suh, **kw: torch.eye(16, dtype=torch.float16),
    )

    g = torch.Generator().manual_seed(2027)
    train_b = [torch.randint(0, 32, (1, 8), generator=g) for _ in range(8)]
    val_b = [torch.randint(0, 32, (1, 8), generator=g) for _ in range(2)]

    # Run A: uninterrupted 4 steps
    dir_full = _build_quant_dir("full")
    events_full: list[dict[str, Any]] = []
    res_full = engine_mod.run_exl3_torch_polish(
        dir_full,
        ref_dir,
        bits=3.0,
        train_batches=train_b,
        val_batches=val_b,
        steps=4,
        lr=2e-2,
        warmup_steps=1,
        grad_accum=2,
        eval_every=2,
        ulp_snap=False,
        polish_norms=False,
        polish_bias=False,
        polish_lm_head=False,
        use_compressed_exl3=False,
        device="cpu",
        telemetry_cb=events_full.append,
    )
    assert [e["step"] for e in events_full if e["event"] == "polish_step"] == [1, 2, 3, 4]

    # Run B1: interrupt right after step 2 checkpoint is saved
    dir_res = _build_quant_dir("resumed")
    step_ckpt = tmp_path / "polish_step.pt"

    class _SimulatedInterrupt(RuntimeError):
        pass

    orig_save = engine_mod.save_polish_checkpoint

    def _interrupt_after_step2(path: Path | str, state: dict[str, Any]) -> Path:
        out = orig_save(path, state)
        if int(state["step"]) == 2:
            raise _SimulatedInterrupt("simulated crash after step 2")
        return out

    monkeypatch.setattr(engine_mod, "save_polish_checkpoint", _interrupt_after_step2)
    with pytest.raises(_SimulatedInterrupt):
        engine_mod.run_exl3_torch_polish(
            dir_res,
            ref_dir,
            bits=3.0,
            train_batches=train_b,
            val_batches=val_b,
            steps=4,
            lr=2e-2,
            warmup_steps=1,
            grad_accum=2,
            eval_every=2,
            ulp_snap=False,
            polish_norms=False,
            polish_bias=False,
            polish_lm_head=False,
            use_compressed_exl3=False,
            device="cpu",
            polish_ckpt_path=step_ckpt,
            polish_resume=False,
            polish_ckpt_every=2,
        )
    assert step_ckpt.is_file()

    # Run B2: resume from step 2 checkpoint and finish steps 3..4
    monkeypatch.setattr(engine_mod, "save_polish_checkpoint", orig_save)
    events_res: list[dict[str, Any]] = []
    res_resumed = engine_mod.run_exl3_torch_polish(
        dir_res,
        ref_dir,
        bits=3.0,
        train_batches=train_b,
        val_batches=val_b,
        steps=4,
        lr=2e-2,
        warmup_steps=1,
        grad_accum=2,
        eval_every=2,
        ulp_snap=False,
        polish_norms=False,
        polish_bias=False,
        polish_lm_head=False,
        use_compressed_exl3=False,
        device="cpu",
        polish_ckpt_path=step_ckpt,
        polish_resume=True,
        polish_ckpt_every=2,
        telemetry_cb=events_res.append,
    )
    assert [e["step"] for e in events_res if e["event"] == "polish_step"] == [3, 4]
    assert res_resumed["steps"] == res_full["steps"] == 4
    assert res_resumed["loss_start"] == pytest.approx(res_full["loss_start"], abs=1e-6)
    assert res_resumed["loss_end"] == pytest.approx(res_full["loss_end"], abs=1e-6)
    assert res_resumed["after_kld"]["mean"] == pytest.approx(res_full["after_kld"]["mean"], abs=1e-6)

    # Patched weights on disk must be identical between uninterrupted and resumed runs.
    from safetensors import safe_open

    with (
        safe_open(str(dir_full / "model.safetensors"), framework="pt", device="cpu") as f1,
        safe_open(str(dir_res / "model.safetensors"), framework="pt", device="cpu") as f2,
    ):
        assert set(f1.keys()) == set(f2.keys())
        for k in f1.keys():  # noqa: SIM118
            assert torch.equal(f1.get_tensor(k), f2.get_tensor(k)), f"mismatch on {k}"
