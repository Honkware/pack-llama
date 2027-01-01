"""EPTP job tests on tiny HF checkpoints with a fake EXL3 codec, plus its orchestrator wiring."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import LlamaConfig, LlamaForCausalLM

import pack_llama.polish as polish_pkg
import pack_llama.runner.orchestrator as orch_mod
from pack_llama.allocate import eptp as eptp_mod
from pack_llama.allocate import eptp_step as step_mod
from pack_llama.calibration.builder import write_multiscale_cal
from pack_llama.core.specs import QuantJobConfig
from pack_llama.runner.prep import _load_polish_bundle

COARSE = 2.0**-5
FINE = 2.0**-8


def _codes(w_kn: torch.Tensor, delta: float) -> torch.Tensor:
    k, n = w_kn.shape
    codes = (w_kn.float() / delta).round().clamp(-127, 127).to(torch.int16)
    return codes.reshape(k // 16, n // 16, 256)


def _pack(codes: torch.Tensor, _args: Any = None) -> torch.Tensor:
    return codes.to(torch.int8).contiguous().view(torch.int16)


def _unpack_weight(trellis: torch.Tensor, suh: torch.Tensor, **_kw: Any) -> torch.Tensor:
    k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
    codes = trellis.contiguous().view(torch.int8).reshape(k, n)
    return (codes.to(torch.float16) * suh.unsqueeze(1)).T.contiguous()


class _Codec:
    """Stand-in for quantize_exl3: 8-bit codes times a per-tensor step."""

    def __init__(self) -> None:
        self.targets: list[torch.Tensor] = []
        self.delta_for_call: Callable[[int], float] = lambda _n: FINE

    def quantize_exl3(
        self, w_kn: torch.Tensor, _h: Any, args: dict[str, Any], **_kw: Any
    ) -> tuple[torch.Tensor, float, dict[str, torch.Tensor]]:
        delta = self.delta_for_call(len(self.targets))
        self.targets.append(w_kn.clone())
        codes = _codes(w_kn, delta)
        tensors = {
            "trellis": codes if args.get("no_pack") else _pack(codes),
            "suh": torch.full((w_kn.shape[0],), delta, dtype=torch.float16),
            "svh": torch.ones((w_kn.shape[1],), dtype=torch.float16),
        }
        return codes.reshape(w_kn.shape).float() * delta, 0.0, tensors


@pytest.fixture
def codec(monkeypatch: pytest.MonkeyPatch) -> _Codec:
    fake = _Codec()
    quantize = types.ModuleType("exllamav3.modules.quant.exl3_lib.quantize")
    quantize.quantize_exl3 = fake.quantize_exl3  # type: ignore[attr-defined]
    quantize.pack_trellis = _pack  # type: ignore[attr-defined]
    parents = ("exllamav3", "exllamav3.modules", "exllamav3.modules.quant")
    for name in parents:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    lib = types.ModuleType("exllamav3.modules.quant.exl3_lib")
    lib.quantize = quantize  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, lib.__name__, lib)
    monkeypatch.setitem(sys.modules, quantize.__name__, quantize)
    monkeypatch.setattr(polish_pkg, "_reconstruct_exl3_unit_weight", _unpack_weight)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # The real loader needs accelerate for its device_map.
    monkeypatch.setattr(
        eptp_mod,
        "_load_hf_model_for_eptp",
        lambda ref, _map: LlamaForCausalLM.from_pretrained(ref, dtype=torch.float16),
    )
    return fake


def _make_checkpoint(
    root: Path, *, tied: bool = False, bias: bool = False
) -> tuple[Path, Path, LlamaForCausalLM]:
    """Write a BF16-style reference and a coarse fake-EXL3 export with its dense tensors."""
    torch.manual_seed(5)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            tie_word_embeddings=tied,
            attention_bias=bias,
            initializer_range=0.08,
        )
    )
    with torch.no_grad():
        model.lm_head.weight.copy_(model.model.embed_tokens.weight)
    model = model.to(torch.float16).eval()
    ref, out = root / "ref", root / "out"
    model.save_pretrained(ref)
    out.mkdir()
    export = {
        k: v.clone() for k, v in model.state_dict().items() if "norm" in k or "embed" in k
    }
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            w_kn = mod.weight.detach().T
            export[f"{name}.trellis"] = _pack(_codes(w_kn, COARSE))
            export[f"{name}.suh"] = torch.full((w_kn.shape[0],), COARSE, dtype=torch.float16)
            export[f"{name}.svh"] = torch.ones((w_kn.shape[1],), dtype=torch.float16)
            export[f"{name}.mul1"] = torch.tensor([1], dtype=torch.int32)
            if mod.bias is not None:
                export[f"{name}.bias"] = mod.bias.detach().clone()
    save_file(export, str(out / "model.safetensors"))
    return ref, out, model


def _shipped_kld(model: LlamaForCausalLM, out: Path, batches: list[torch.Tensor]) -> float:
    """KLD of the exported checkpoint, from a student whose every tensor is read from disk."""
    disk = load_file(str(out / "model.safetensors"))
    student = LlamaForCausalLM(LlamaConfig(**{**model.config.to_dict(), "tie_word_embeddings": False}))
    student = student.to(torch.float16).eval()
    with torch.no_grad():
        for name, mod in student.named_modules():
            if f"{name}.trellis" in disk:
                assert isinstance(mod, torch.nn.Linear)
                mod.weight.copy_(_unpack_weight(disk[f"{name}.trellis"], disk[f"{name}.suh"]))
                if f"{name}.bias" in disk:
                    mod.bias = torch.nn.Parameter(disk[f"{name}.bias"])
            elif f"{name}.weight" in disk:
                mod.weight.copy_(disk[f"{name}.weight"])
        total = 0.0
        for b in batches:
            lp_t = model(input_ids=b).logits.float().log_softmax(-1)
            lp_s = student(input_ids=b).logits.float().log_softmax(-1)
            total += float((lp_t.exp() * (lp_t - lp_s)).sum(-1).mean())
    return total / len(batches)


def _rows(seed: int, n: int = 2) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 64, (1, 24), generator=g) for _ in range(n)]


def _run(ref: Path, out: Path, **kw: Any) -> dict[str, Any]:
    kw.setdefault("min_kl_share", 1.0)
    return eptp_mod.run_exl3_eptp_job(
        out, ref, train_batches=_rows(1), val_batches=_rows(2), **kw
    )


def test_tied_lm_head_swap_leaves_the_embedding_and_its_gradient_out(
    tmp_path: Path, codec: _Codec, monkeypatch: pytest.MonkeyPatch
) -> None:
    head_state: dict[str, tuple[torch.Tensor, ...]] = {}
    real = eptp_mod.run_selective_eptp_repack
    results = {}
    for label, tied in (("tied", True), ("untied", False)):
        ref, out, model = _make_checkpoint(tmp_path / label, tied=tied)
        before = load_file(str(out / "model.safetensors"))

        def _spy(selected: list[str], _label: str = label, **kw: Any) -> dict[str, Any]:
            head_state[_label] = kw["get_state_fn"]("lm_head")[:3]
            return real(selected, **kw)

        monkeypatch.setattr(eptp_mod, "run_selective_eptp_repack", _spy)
        res = results[label] = _run(ref, out, zero_step=True)
        after = load_file(str(out / "model.safetensors"))
        assert "lm_head" in res["accepted_keys"]
        assert res["lm_head_untied"] is tied
        embed = "model.embed_tokens.weight"
        assert after[embed].numpy().tobytes() == before[embed].numpy().tobytes()
        assert not torch.equal(after["lm_head.trellis"], before["lm_head.trellis"])
        assert res["final_kld"] == pytest.approx(_shipped_kld(model, out, _rows(2)), rel=1e-2)

    # The same weights without the tie have no embedding contribution to begin with.
    for got, want in zip(head_state["tied"], head_state["untied"], strict=True):
        assert torch.equal(got, want)
    assert results["tied"]["initial_kld"] == results["untied"]["initial_kld"]


@pytest.mark.parametrize(
    ("bias", "key"),
    [
        (False, "model.norm.weight"),
        (False, "model.layers.0.input_layernorm.weight"),
        (True, "model.layers.0.self_attn.q_proj.bias"),
        (False, "model.layers.0.mlp.down_proj.bias"),
    ],
)
def test_eptp_scores_the_polished_norms_and_biases_in_the_out_dir(
    tmp_path: Path, codec: _Codec, bias: bool, key: str
) -> None:
    ref, out, model = _make_checkpoint(tmp_path, bias=bias)
    shard = out / "model.safetensors"
    tensors = load_file(str(shard))
    unpolished = _shipped_kld(model, out, _rows(2))
    ramp = torch.linspace(0.5, 1.5, 32, dtype=torch.float16)
    tensors[key] = tensors[key] * ramp if key.endswith("norm.weight") else ramp
    save_file(tensors, str(shard))
    shipped = _shipped_kld(model, out, _rows(2))
    assert abs(shipped - unpolished) > 0.02 * unpolished

    res = _run(ref, out, max_tensors=0)
    assert res["initial_kld"] == pytest.approx(shipped, rel=1e-3)
    dense = [k for k in tensors if k.endswith((".weight", ".bias"))]
    assert res["dense_tensors_loaded"] == len(dense)
    assert torch.equal(load_file(str(shard))[key], tensors[key])


def test_eptp_rejects_a_dense_tensor_of_the_wrong_shape(tmp_path: Path, codec: _Codec) -> None:
    ref, out, _ = _make_checkpoint(tmp_path)
    shard = out / "model.safetensors"
    save_file(
        {**load_file(str(shard)), "model.norm.weight": torch.ones(1, dtype=torch.float16)},
        str(shard),
    )
    with pytest.raises(ValueError, match="model.norm.weight"):
        _run(ref, out)


def test_zero_step_re_encodes_the_unmodified_target_through_acceptance(
    tmp_path: Path, codec: _Codec
) -> None:
    ref, out, model = _make_checkpoint(tmp_path)
    res = _run(ref, out, zero_step=True, general_val_batches=_rows(3), patience=0)
    assert res["zero_step"] is True
    assert res["accepted_keys"]
    assert res["general_val_guard"] is True
    assert len(codec.targets) == res["selected_count"] == len(res["meta_by_key"])
    for key, target in zip(res["meta_by_key"], codec.targets, strict=True):
        assert torch.equal(target, model.get_submodule(key).weight.detach().float().T)
        (attempt,) = res["meta_by_key"][key]["attempts"]
        assert attempt["scale"] == 0.0 and attempt["step_norm_h"] == 0.0
        assert attempt["general_kld"] is not None
    assert res["final_kld"] == pytest.approx(_shipped_kld(model, out, _rows(2)), rel=1e-2)


def test_best_scale_is_what_ships_and_what_tile_cd_refines(
    tmp_path: Path, codec: _Codec, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, out, model = _make_checkpoint(tmp_path)
    deltas = (2.0**-6, FINE, 2.0**-6)
    codec.delta_for_call = lambda n: deltas[n % 3]
    monkeypatch.setattr(
        step_mod,
        "compute_eptp_target_weight",
        lambda w, *_a, step_scale, **_kw: (
            w.clone(),
            {"step_norm_h": step_scale, "clipped": False, "step_scale": step_scale},
        ),
    )
    refined: list[torch.Tensor] = []

    def _tile_cd(_w: Any, w_q: torch.Tensor, enc: torch.Tensor, _k: int, **_kw: Any) -> Any:
        refined.append(w_q.clone())
        return w_q, enc, {"accepted_tiles": 0}

    monkeypatch.setattr(eptp_mod, "run_tile_cd_post_repack", _tile_cd)
    res = _run(ref, out, max_tensors=1, use_tile_cd=True)
    (key,) = res["accepted_keys"]
    meta = res["meta_by_key"][key]
    assert meta["selected_scale"] == meta["step_scale"] == 0.5
    assert [a["scale"] for a in meta["attempts"]] == [1.0, 0.5, 0.25]
    disk = load_file(str(out / "model.safetensors"))
    shipped = _unpack_weight(disk[f"{key}.trellis"], disk[f"{key}.suh"]).T.float()
    assert torch.equal(shipped, _codes(codec.targets[1], FINE).reshape(shipped.shape) * FINE)
    assert torch.equal(refined[0], shipped)
    assert res["final_kld"] == pytest.approx(_shipped_kld(model, out, _rows(2)), rel=1e-2)


def test_receipt_lists_the_share_setting_and_the_selected_scores(
    tmp_path: Path, codec: _Codec
) -> None:
    ref, out, _ = _make_checkpoint(tmp_path)
    res = _run(ref, out, min_kl_share=0.75)
    assert res["min_kl_share"] == 0.75
    assert len(res["tensor_kl"]) == res["selected_count"]
    assert 0.0 < sum(res["tensor_kl"].values()) <= res["tensor_kl_total"]
    assert json.loads(json.dumps(res)) == res


def test_eptp_selection_and_zero_step_settings(tmp_path: Path) -> None:
    from pack_llama.cli.commands import _build_quant_cfg
    from pack_llama.cli.parser import build_parser
    from pack_llama.core.config import load_run_config, resolved_job_config, write_run_config

    base = ["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "3.0", "--eptp"]
    yml = tmp_path / "eptp.yaml"
    yml.write_text(
        "eptp:\n  max_tensors: 12\n  min_kl_share: 0.9\n  zero_step: true\n", encoding="utf-8"
    )
    flags = ["--eptp-max-tensors", "7", "--eptp-min-kl-share", "1.0"]
    for extra, want in (
        ([], (48, 0.75, False)),
        (["--config", str(yml)], (12, 0.9, True)),
        (["--config", str(yml), *flags], (7, 1.0, True)),
        ([*flags, "--eptp-zero-step"], (7, 1.0, True)),
    ):
        cfg = _build_quant_cfg(build_parser().parse_args([*base, *extra]))
        assert (cfg.eptp_max_tensors, cfg.eptp_min_kl_share, cfg.eptp_zero_step) == want
        written = write_run_config(
            tmp_path / "rt", resolved_job_config(cfg, effort="standard", hessians_dir=None)
        )
        reloaded = load_run_config(written)
        assert (
            reloaded["eptp_max_tensors"],
            reloaded["eptp_min_kl_share"],
            reloaded["eptp_zero_step"],
        ) == want


@pytest.fixture
def quant_eptp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., tuple[QuantJobConfig, dict[str, Any], dict[str, Any]]]:
    """Run run_quant_job with polish off over a fake converter, capturing the EPTP call."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    model_cfg = json.dumps(
        {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "vocab_size": 128,
        }
    )
    (in_dir / "config.json").write_text(model_cfg, encoding="utf-8")
    captured: dict[str, Any] = {}

    def _job(_out: Any, _ref: Any, **kw: Any) -> dict[str, Any]:
        captured.update(kw)
        return {"applied": False, "accepted_keys": [], "reason": "no_improvement"}

    def _convert(_args: Any, _state: Any) -> None:
        (out_dir / "config.json").write_text(model_cfg, encoding="utf-8")
        (out_dir / "quantization_config.json").write_text('{"quant_method": "exl3"}', encoding="utf-8")
        save_file({"model.norm.weight": torch.zeros(4)}, str(out_dir / "model.safetensors"))

    monkeypatch.setattr(eptp_mod, "run_exl3_eptp_job", _job)
    monkeypatch.setattr(orch_mod, "attach_exl3_adapter", lambda *a, **kw: {})
    monkeypatch.setattr(orch_mod, "assert_export_contract", lambda *a, **kw: None)
    convert = types.SimpleNamespace(
        parser=types.SimpleNamespace(parse_args=lambda argv: argv),
        prepare=lambda args: (args, {}, True, ""),
        main=_convert,
    )

    def _go(**kw: Any) -> tuple[QuantJobConfig, dict[str, Any], dict[str, Any]]:
        cfg = QuantJobConfig(
            in_dir=in_dir,
            work_dir=tmp_path / "work",
            out_dir=out_dir,
            target_bpw=3.0,
            polish_mode="off",
            enable_eptp=True,
            **kw,
        )
        return cfg, captured, orch_mod.run_quant_job(cfg, convert_mod=convert)

    return _go


def _write_pack(path: Path, lengths: list[int], labels: list[str] | None = None) -> Path:
    rows = [[(i * 7 + j) % 128 for j in range(n)] for i, n in enumerate(lengths, start=1)]
    write_multiscale_cal(path, rows, pool_labels=labels or ["on_policy"] * len(rows))
    return path


@pytest.mark.parametrize("calibration", ["stock", "cal_data"])
def test_eptp_uses_the_polish_rows_in_every_calibration_mode(
    tmp_path: Path, quant_eptp: Any, calibration: str
) -> None:
    train = _write_pack(tmp_path / "train.safetensors", [3000, 40, 50])
    val = _write_pack(tmp_path / "val.safetensors", [60, 70])
    general = _write_pack(tmp_path / "general.safetensors", [30] * 20)
    other = _write_pack(tmp_path / "cal.safetensors", [20] * 9)
    cfg, call, summary = quant_eptp(
        stock_cal=calibration == "stock",
        cal_data=None if calibration == "stock" else other,
        cal_cols=4096,
        polish_train_data=train,
        polish_val_data=val,
        polish_general_val=general,
        eptp_min_kl_share=0.9,
        eptp_zero_step=True,
    )
    tr, va, _, _, gva = _load_polish_bundle(cfg, max_len=4096)
    for name, want in (("train_batches", tr), ("val_batches", va), ("general_val_batches", gva)):
        assert [r.tolist() for r in call[name]] == [r.tolist() for r in want]
    assert call["min_kl_share"] == 0.9 and call["zero_step"] is True

    want_data = {
        "train": {"source": str(train), "rows": 3, "tokens": 3090},
        "val": {"source": str(val), "rows": 2, "tokens": 130},
        "general_val": {"source": str(general), "rows": 16, "tokens": 480},
    }
    assert summary["eptp_result"]["data"] == want_data
    qcfg = json.loads((cfg.out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_eptp_data"] == want_data
    assert qcfg["pack_llama_eptp_min_kl_share"] == 0.9
    assert qcfg["pack_llama_eptp_zero_step"] is True


def test_eptp_receipt_names_split_and_bundled_sources(
    tmp_path: Path, quant_eptp: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cal = _write_pack(tmp_path / "cal.safetensors", [20] * 20, labels=["web_prose"] * 20)
    _, _, summary = quant_eptp(cal_data=cal)
    data = summary["eptp_result"]["data"]
    assert [data[k]["source"] for k in ("train", "val", "general_val")] == [str(cal)] * 3
    assert [data[k]["rows"] for k in ("train", "val", "general_val")] == [18, 2, 2]

    rows = [torch.full((1, 10), i) for i in range(8)]
    monkeypatch.setattr("pack_llama.runner._load_auto_cal_rows", lambda *a, **kw: rows)
    _, _, summary = quant_eptp(stock_cal=True)
    assert summary["eptp_result"]["data"] == {
        "train": {"source": "bundled", "rows": 6, "tokens": 60},
        "val": {"source": "bundled", "rows": 2, "tokens": 20},
        "general_val": {"source": None, "rows": 0, "tokens": 0},
    }
