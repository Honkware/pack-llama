"""Offline CPU tests for lossless pipeline speedups (YAQA ckpt throttling, 2-sided caches, Stage-5 row budget)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

import pack_llama.exl3_adapter.patches_2sided as f2s_hooks
import pack_llama.ldlq.unrotate as f2s_unrot
import pack_llama.yaqa as yf
import pack_llama.yaqa.ckpt as yf_ckpt
import pack_llama.yaqa.collector as yf_col
from pack_llama.polish import trunk_engine as engine_mod
from pack_llama.polish import trunk_surgery as surg_mod
from pack_llama.polish.teacher_cache import (
    _load_teacher_cache,
    _save_teacher_cache,
    _teacher_cache_fingerprint,
)
from pack_llama.polish.trunk_engine import run_exl3_torch_polish


class _DummyCausalOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _DummySmallLM(torch.nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 8) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d_model)
        self.proj = torch.nn.Linear(d_model, d_model, bias=False)
        self.lm_head = torch.nn.Linear(d_model, vocab, bias=False)

    def get_input_embeddings(self) -> torch.nn.Module:
        return self.emb

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> _DummyCausalOut:
        _ = use_cache
        h = self.emb(input_ids)
        h = h + torch.tanh(self.proj(h))
        return _DummyCausalOut(self.lm_head(h))


def test_yaqa_fast_checkpoint_throttling_and_small_row_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unit cadence rules: small total_rows <= 16 saves on every flush; large runs throttle by rows or time.
    assert yf_ckpt._should_save_partial_ckpt(
        2, 6, 0, 0.1, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )
    assert not yf_ckpt._should_save_partial_ckpt(
        6, 6, 4, 999.0, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )
    assert not yf_ckpt._should_save_partial_ckpt(
        16, 128, 0, 10.0, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )
    assert yf_ckpt._should_save_partial_ckpt(
        32, 128, 0, 10.0, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )
    assert not yf_ckpt._should_save_partial_ckpt(
        48, 128, 32, 10.0, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )
    assert yf_ckpt._should_save_partial_ckpt(
        48, 128, 32, 305.0, ckpt_every_rows=32, ckpt_min_interval_s=300.0
    )

    # End-to-end 24-row collection with flush_rows=4, ckpt_every_rows=12 -> only 1 partial ckpt (at row 12)
    # instead of 5 (rows 4, 8, 12, 16, 20), and output matches unthrottled run bit-for-bit.
    torch.manual_seed(51)
    base_state = _DummySmallLM().state_dict()
    cal_rows = [torch.randint(0, 16, (4,), dtype=torch.long) for _ in range(24)]
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cal_file = tmp_path / "cal.safetensors"
    cal_file.write_bytes(b"dummy")

    def _make_fake_yh():
        def _load_model(_ns: Any, _devs: Any) -> _DummySmallLM:
            m = _DummySmallLM()
            m.load_state_dict({k: v.clone() for k, v in base_state.items()})
            return m

        def _find_targets(_ns: Any, model: _DummySmallLM):
            return (
                {"proj": ("model.layers.0.proj", model.proj)},
                model.proj,
                model.proj,
                model.lm_head,
            )

        return SimpleNamespace(
            load_rows=lambda _ns: [r.clone() for r in cal_rows],
            load_model=_load_model,
            find_targets=_find_targets,
        )

    monkeypatch.setattr(yf_col, "_import_yaqa_hessians", _make_fake_yh)

    saved_at_rows: list[int] = []
    orig_save = yf._save_partial_ckpt

    def _track_save(ckpt_path: Path, payload: dict[str, Any]) -> bool:
        saved_at_rows.append(int(payload["meta"]["completed_rows"]))
        return orig_save(ckpt_path, payload)

    monkeypatch.setattr(yf_col, "_save_partial_ckpt", _track_save)

    out_throttled = tmp_path / "out_throttled"
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        out_throttled,
        devices=[],
        rows=24,
        cols=4,
        flush_rows=4,
        ckpt_every_rows=12,
        ckpt_min_interval_s=3600.0,
        samples=1,
        seed=9,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=1,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert saved_at_rows == [12]

    saved_at_rows.clear()
    out_every = tmp_path / "out_every"
    yf.collect_yaqa_1pass(
        model_dir,
        cal_file,
        out_every,
        devices=[],
        rows=24,
        cols=4,
        flush_rows=4,
        ckpt_every_rows=4,
        ckpt_min_interval_s=3600.0,
        samples=1,
        seed=9,
        tf32=False,
        grad_ckpt=False,
        resume=False,
        save_workers=1,
        max_ram_gb=8.0,
        backend="hf",
    )
    assert saved_at_rows == [4, 8, 12, 16, 20]

    ta = load_file(str(out_throttled / "model.layers.0.proj.safetensors"), device="cpu")
    tb = load_file(str(out_every / "model.layers.0.proj.safetensors"), device="cpu")
    assert torch.equal(ta["hout"], tb["hout"])
    assert torch.equal(ta["hout_diag"], tb["hout_diag"])


def test_fast_2sided_vision_adapter_projection_and_lm_head_cache_bit_exact(
    tmp_path: Path,
) -> None:
    calls = {"ql": 0, "save": 0}
    payload_by_key = {
        "qtensors/model.vision_adapter.safetensors": b"ADAPTER_6BPW_BYTES",
        "qtensors/model.vision_projection.safetensors": b"PROJECTION_6BPW_BYTES",
        "qtensors/lm_head.safetensors": b"LM_HEAD_6BPW_BYTES",
        "qtensors/model.layers.0.safetensors": b"DECODER_LAYER_BYTES",
    }

    def orig_ql_single(
        args,
        linears,
        config,
        strategy,
        idx,
        devices,
        device_ratios,
        capture_H,
        state,
        out_sens=None,
    ):
        _ = (
            args,
            linears,
            config,
            strategy,
            idx,
            devices,
            device_ratios,
            capture_H,
            state,
            out_sens,
        )
        calls["ql"] += 1

    def orig_ql_parallel(
        args,
        linears,
        config,
        strategy,
        idx,
        devices,
        device_ratios,
        capture_H,
        state,
        out_sens=None,
    ):
        _ = (
            args,
            linears,
            config,
            strategy,
            idx,
            devices,
            device_ratios,
            capture_H,
            state,
            out_sens,
        )
        calls["ql"] += 1

    def orig_save(tensor, filename, args):
        _ = tensor
        calls["save"] += 1
        out_p = Path(args["work_dir"]) / filename
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(
            payload_by_key.get(filename, b"FALLBACK")
            + f"_b{args.get('bits')}_hb{args.get('head_bits')}".encode()
        )

    qmod = SimpleNamespace()
    cmod = SimpleNamespace(
        quantize_linears_single=orig_ql_single,
        quantize_linears_parallel=orig_ql_parallel,
        save_tensor=orig_save,
    )
    vcache = tmp_path / "vision_head_cache"
    in_a = tmp_path / "model_a"
    in_b = tmp_path / "model_b"
    in_a.mkdir()
    in_b.mkdir()
    w_adapter = torch.randn((8, 8), dtype=torch.float16)
    w_proj = torch.randn((8, 8), dtype=torch.float16)

    handle = f2s_hooks.install_fast_2sided_hooks(qmod, cmod, vision_cache_dir=vcache)
    try:
        # 1. Uncalibrated vision_adapter and vision_projection (capture_H=None, state=None):
        #    default fallback codebook must be "mcg" when "codebook" is omitted.
        w1 = tmp_path / "w1"
        args_r1 = {
            "in_dir": str(in_a),
            "work_dir": str(w1),
            "bits": 3.5,
            "vision_bits": 6,
            "head_bits": 6,
            "out_scales": "yaqa",
        }
        strat_r1 = {
            "model.vision_adapter": 6.0,
            "model.vision_projection": 6.0,
            "lm_head": 6.0,
            "model.layers.0.self_attn.q_proj": 3.5,
        }
        cmod.quantize_linears_single(
            args_r1,
            [SimpleNamespace(key="model.vision_adapter", weight=w_adapter)],
            None,
            strat_r1,
            0,
            [0],
            None,
            None,
            None,
        )
        cmod.save_tensor({}, "qtensors/model.vision_adapter.safetensors", args_r1)
        cmod.quantize_linears_single(
            args_r1,
            [SimpleNamespace(key="model.vision_projection", weight=w_proj)],
            None,
            strat_r1,
            1,
            [0],
            None,
            None,
            None,
        )
        cmod.save_tensor({}, "qtensors/model.vision_projection.safetensors", args_r1)
        assert calls == {"ql": 2, "save": 2}
        # Verify default fallback codebook is "mcg" (matching convert_model.py:2434).
        vis_subdirs = [p.name for p in vcache.iterdir() if p.is_dir()]
        assert vis_subdirs and all("_mcg_" in d for d in vis_subdirs)

        # Rung 2 (4.0 bpw, same vision_bits=6, same weights & model): 100% cache hit, bit-exact bytes!
        w2 = tmp_path / "w2"
        args_r2 = {**args_r1, "work_dir": str(w2), "bits": 4.0}
        strat_r2 = {**strat_r1, "model.layers.0.self_attn.q_proj": 4.0}
        cmod.quantize_linears_single(
            args_r2,
            [SimpleNamespace(key="model.vision_adapter", weight=w_adapter)],
            None,
            strat_r2,
            0,
            [0],
            None,
            None,
            None,
        )
        cmod.save_tensor({}, "qtensors/model.vision_adapter.safetensors", args_r2)
        cmod.quantize_linears_single(
            args_r2,
            [SimpleNamespace(key="model.vision_projection", weight=w_proj)],
            None,
            strat_r2,
            1,
            [0],
            None,
            None,
            None,
        )
        cmod.save_tensor({}, "qtensors/model.vision_projection.safetensors", args_r2)
        assert calls == {"ql": 2, "save": 2}
        for rel in (
            "qtensors/model.vision_adapter.safetensors",
            "qtensors/model.vision_projection.safetensors",
        ):
            assert (w2 / rel).read_bytes() == (w1 / rel).read_bytes()

        # 2. Calibrated lm_head (capture_H or state is NOT None) MUST NEVER be reused across rungs
        #    and MUST NEVER populate the cross-rung cache.
        cmod.quantize_linears_single(
            args_r1,
            [SimpleNamespace(key="lm_head")],
            None,
            strat_r1,
            52,
            [0],
            None,
            {"lm_head": {}},
            [0],
        )
        cmod.save_tensor({}, "qtensors/lm_head.safetensors", args_r1)
        assert calls == {"ql": 3, "save": 3}
        assert not list(vcache.rglob("lm_head.safetensors"))

        # Second rung with capture_H != None or state != None must ALSO miss and quantize fresh.
        cmod.quantize_linears_single(
            args_r2,
            [SimpleNamespace(key="lm_head")],
            None,
            strat_r2,
            52,
            [0],
            None,
            {"lm_head": {}},
            None,
        )
        cmod.save_tensor({}, "qtensors/lm_head.safetensors", args_r2)
        assert calls == {"ql": 4, "save": 4}
        assert (w2 / "qtensors/lm_head.safetensors").read_bytes() != (
            w1 / "qtensors/lm_head.safetensors"
        ).read_bytes()

        # 3. Changing a single weight element on vision_adapter invalidates blake2b cache key.
        w_adapter_mod = w_adapter.clone()
        w_adapter_mod[0, 0] = w_adapter_mod[0, 0] + 1.0
        w3 = tmp_path / "w3"
        args_r3 = {**args_r2, "work_dir": str(w3)}
        cmod.quantize_linears_single(
            args_r3,
            [SimpleNamespace(key="model.vision_adapter", weight=w_adapter_mod)],
            None,
            strat_r2,
            0,
            [0],
            None,
            None,
            None,
        )
        cmod.save_tensor({}, "qtensors/model.vision_adapter.safetensors", args_r3)
        assert calls == {"ql": 5, "save": 5}

        # 4. Changing cal_data / hess_dir / sigma_reg / hreg invalidates _reusable_fingerprint_suffix.
        fp_base = f2s_unrot._reusable_fingerprint_suffix(
            {
                "in_dir": str(in_a),
                "cal_data": "c1.st",
                "hess_dir": "h1",
                "sigma_reg": 0.025,
                "hreg": 0.1,
            }
        )
        assert fp_base != f2s_unrot._reusable_fingerprint_suffix(
            {
                "in_dir": str(in_a),
                "cal_data": "c2.st",
                "hess_dir": "h1",
                "sigma_reg": 0.025,
                "hreg": 0.1,
            }
        )
        assert fp_base != f2s_unrot._reusable_fingerprint_suffix(
            {
                "in_dir": str(in_a),
                "cal_data": "c1.st",
                "hess_dir": "h2",
                "sigma_reg": 0.025,
                "hreg": 0.1,
            }
        )
        assert fp_base != f2s_unrot._reusable_fingerprint_suffix(
            {
                "in_dir": str(in_a),
                "cal_data": "c1.st",
                "hess_dir": "h1",
                "sigma_reg": 0.05,
                "hreg": 0.1,
            }
        )
        assert fp_base != f2s_unrot._reusable_fingerprint_suffix(
            {
                "in_dir": str(in_a),
                "cal_data": "c1.st",
                "hess_dir": "h1",
                "sigma_reg": 0.025,
                "hreg": 0.2,
            }
        )

        # 5. Decoder layer is NEVER cached across rungs.
        cmod.quantize_linears_single(
            args_r2,
            [SimpleNamespace(key="model.layers.0.self_attn.q_proj")],
            None,
            strat_r2,
            2,
            [0],
            None,
            {"q": {}},
            [0],
        )
        cmod.save_tensor({}, "qtensors/model.layers.0.safetensors", args_r2)
        assert calls == {"ql": 6, "save": 6}
    finally:
        f2s_hooks.remove_fast_2sided_hooks(handle)


def test_fast_2sided_lout_cache_hit_miss_and_disk_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(17)
    n = 32
    a = torch.randn((n, n), dtype=torch.float32) * 0.2
    h_out = a @ a.T + torch.eye(n)
    sv = torch.ones((n,), dtype=torch.float32)

    # Changing a single off-diagonal entry of dense H_out MUST invalidate _lout_fingerprint.
    h_out_off = h_out.clone()
    h_out_off[3, 19] += 1e-4
    h_out_off[19, 3] += 1e-4
    fp_orig = f2s_unrot._lout_fingerprint("model.layers.0.mlp.down_proj", sv, 0.10, 16, h_out=h_out)
    fp_off = f2s_unrot._lout_fingerprint(
        "model.layers.0.mlp.down_proj", sv, 0.10, 16, h_out=h_out_off
    )
    assert fp_orig != fp_off
    # Different in_dir also invalidates _lout_fingerprint.
    assert fp_orig != f2s_unrot._lout_fingerprint(
        "model.layers.0.mlp.down_proj", sv, 0.10, 16, h_out=h_out, in_dir=tmp_path / "m_other"
    )

    ldl_calls = {"n": 0}

    def _fake_had(_x: torch.Tensor, _had_dim: int) -> None:
        return None

    def _fake_block_ldl(Ho, block_size, quant_args, verbose, debug_info=None, keep_H=False):
        _ = (block_size, quant_args, verbose, debug_info)
        ldl_calls["n"] += 1
        L = torch.linalg.cholesky(Ho)
        return L, (Ho.clone() if keep_H else None)

    qmod = SimpleNamespace(
        had_n=16,
        prepare_H_out=lambda *a, **kw: None,
        blockwise_preapply_had_r_=_fake_had,
        blockwise_preapply_had_l_=_fake_had,
        block_ldl=_fake_block_ldl,
    )
    lout_dir = tmp_path / "lout_cache"
    monkeypatch.setattr(f2s_hooks, "_free_disk_gb", lambda _p: 120.0)
    handle = f2s_hooks.install_fast_2sided_hooks(
        qmod, lout_cache_dir=lout_dir, lout_cache_min_free_gb=50.0
    )
    try:
        qa_a = {"key": "model.layers.0.mlp.down_proj", "sigma_reg_out": 0.10, "K": 3.5}
        L1, H1 = qmod.prepare_H_out(h_out, sv, qa_a, False, torch.device("cpu"))
        assert H1 is None
        assert ldl_calls["n"] == 1
        assert len(list(lout_dir.glob("*.safetensors"))) == 1

        # Same key + hreg + exact H_out: cache HIT, zero block_ldl calls, bit-exact L_out!
        L2, H2 = qmod.prepare_H_out(h_out, sv, qa_a, False, torch.device("cpu"))
        assert H2 is None
        assert ldl_calls["n"] == 1
        assert torch.equal(L1, L2)

        # Perturbed off-diagonal entry in H_out: cache MISS!
        L_off, _ = qmod.prepare_H_out(h_out_off, sv, qa_a, False, torch.device("cpu"))
        assert ldl_calls["n"] == 2
        assert not torch.equal(L1, L_off)
        assert len(list(lout_dir.glob("*.safetensors"))) == 2

        # Different hreg: cache MISS!
        qa_b = {"key": "model.layers.0.mlp.down_proj", "sigma_reg_out": 0.05, "K": 3.5}
        L3, _ = qmod.prepare_H_out(h_out, sv, qa_b, False, torch.device("cpu"))
        assert ldl_calls["n"] == 3
        assert not torch.equal(L1, L3)
        assert len(list(lout_dir.glob("*.safetensors"))) == 3

        # Low free disk (< 50 GB): skips saving to disk but still returns exact L_out.
        monkeypatch.setattr(f2s_hooks, "_free_disk_gb", lambda _p: 25.0)
        qa_c = {"key": "model.layers.1.mlp.down_proj", "sigma_reg_out": 0.10, "K": 3.5}
        L4, _ = qmod.prepare_H_out(h_out, sv, qa_c, False, torch.device("cpu"))
        assert ldl_calls["n"] == 4
        assert torch.equal(L1, L4)
        assert len(list(lout_dir.glob("*.safetensors"))) == 3
    finally:
        f2s_hooks.remove_fast_2sided_hooks(handle)


def test_stage5_budgeted_prefix_teacher_cache_hit_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref_dir = tmp_path / "ref_bf16"
    out_dir = tmp_path / "out_exl3"
    ref_dir.mkdir()
    out_dir.mkdir()
    cfg_payload = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "output_multiplier": 1.0,
        "final_logit_softcapping": 0.0,
    }
    (ref_dir / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(cfg_payload), encoding="utf-8")
    save_file(
        {"dummy.weight": torch.zeros((4, 4), dtype=torch.float16)},
        str(out_dir / "model.safetensors"),
    )

    # Direct _load_teacher_cache allow_prefix unit test.
    direct_cache = tmp_path / "direct_prefix.safetensors"
    lm_head_ref = torch.randn(16, 4, dtype=torch.float32)
    h_tr_2 = [torch.randn(1, 6, 4, dtype=torch.float32) for _ in range(2)]
    h_va_1 = [torch.randn(1, 6, 4, dtype=torch.float32)]
    _save_teacher_cache(direct_cache, lm_head_ref, h_tr_2, h_va_1)
    assert _load_teacher_cache(direct_cache, 4, 1, allow_prefix=False) is None
    pref_loaded = _load_teacher_cache(direct_cache, 4, 1, allow_prefix=True)
    assert pref_loaded is not None and len(pref_loaded[1]) == 2 and len(pref_loaded[2]) == 1

    # End-to-end budgeted Pass-1 collection: 200 train rows passed with steps=64 -> collects only 64 rows.
    tr_200 = [torch.arange(i, i + 6, dtype=torch.long).reshape(1, 6) for i in range(200)]
    va_2 = [torch.arange(300 + i, 306 + i, dtype=torch.long).reshape(1, 6) for i in range(2)]
    tok_w_200 = [torch.ones((6,), dtype=torch.float32) for _ in range(200)]
    labels_200 = ["code" if i % 2 == 0 else "chat" for i in range(200)]
    cache_path = tmp_path / "shared_teacher.safetensors"

    collected_lens: list[int] = []

    def _fake_collect(
        rdir: Path,
        tr_b: list[torch.Tensor],
        va_b: list[torch.Tensor],
        _dev: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float]:
        assert rdir == ref_dir
        collected_lens.append(len(tr_b))
        h_tr = [torch.randn(1, 6, 4, dtype=torch.float32) for _ in tr_b]
        h_va = [torch.randn(1, 6, 4, dtype=torch.float32) for _ in va_b]
        return h_tr, h_va, lm_head_ref, 1.0, 0.0

    monkeypatch.setattr(engine_mod, "_collect_streamed_teacher_pre_head", _fake_collect)
    monkeypatch.setattr(surg_mod, "_collect_streamed_teacher_pre_head", _fake_collect)
    monkeypatch.setattr(
        surg_mod, "_build_skeleton_from_quant_dir", lambda *_a, **_kw: torch.nn.Module()
    )

    # Run 1 (steps=64, 200 rows supplied): budgets to 64 rows and saves 64-row cache.
    run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=3.5,
        train_batches=tr_200,
        val_batches=va_2,
        token_weights=tok_w_200,
        row_pool_labels=labels_200,
        steps=64,
        stream_layers=True,
        teacher_cache_path=cache_path,
        device="cpu",
    )
    assert collected_lens == [64]
    assert cache_path.is_file()
    loaded_64 = _load_teacher_cache(
        cache_path,
        64,
        2,
        expected_fingerprint=_teacher_cache_fingerprint(ref_dir, tr_200[:64], va_2),
    )
    assert loaded_64 is not None and len(loaded_64[1]) == 64

    # Run 2 (next rung steps=128, same 200 rows): reuses cached 64-row prefix with 0 new collections!
    run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=3.0,
        train_batches=tr_200,
        val_batches=va_2,
        token_weights=tok_w_200,
        row_pool_labels=labels_200,
        steps=128,
        stream_layers=True,
        teacher_cache_path=cache_path,
        device="cpu",
    )
    assert collected_lens == [64]

    # Run 3 (different calibration rows, steps=128): fingerprint mismatch -> collects budgeted 128 rows!
    tr_alt = [torch.arange(500 + i, 506 + i, dtype=torch.long).reshape(1, 6) for i in range(200)]
    run_exl3_torch_polish(
        out_dir,
        ref_dir,
        bits=2.5,
        train_batches=tr_alt,
        val_batches=va_2,
        steps=128,
        stream_layers=True,
        teacher_cache_path=cache_path,
        device="cpu",
    )
    assert collected_lens == [64, 128]
