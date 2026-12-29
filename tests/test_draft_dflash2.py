"""Unit tests for Milestone E DFlash-2 fixes (auto-hess, verifier taps, D-PAL loss, coupled MLP, E2E polish)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import pack_llama.draft as draft_pkg
import pack_llama.draft.eval as draft_eval
import pack_llama.draft.heads.dflash_ridge as draft_polish
from pack_llama.draft import (
    DraftJobConfig,
    build_draft_recipe,
    resolve_drafter_profile,
    run_draft_dpal_e2e_polish,
    run_draft_job,
    run_draft_weighted_ridge_polish,
)
from pack_llama.draft.heads.dflash import _find_dpal_patchable_shards, _optimize_dpal_e2e_blocks
from pack_llama.draft.heads.dflash_ridge import _capture_target_states_live
from pack_llama.draft.heads.dfly import (
    _compute_dflash2_hout_loss,
    _dflash2_block_autograd_forward,
    _match_export_layer_key,
    _resolve_verifier_export_params,
)
from pack_llama.draft.recipe import DraftTargetCache


def _make_dflash2_draft(root: Path, *, num_layers: int = 2, block_size: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "dflash",
        "num_hidden_layers": num_layers,
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "dflash_config": {
            "target_layer_ids": [1, 3],
            "block_size": block_size,
            "selector_rank": 8,
            "selector_top_k": 4,
            "conv_kernel_size": 2,
            "conv_group_size": 8,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "fc.weight": torch.randn((32, 64), dtype=torch.bfloat16) * 0.02,
        "hidden_norm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "norm.weight": torch.ones((32,), dtype=torch.bfloat16),
        "candidate_selector.hidden_projection.weight": torch.randn((8, 32), dtype=torch.bfloat16)
        * 0.02,
        "candidate_selector.predecessor_codebook": torch.randn((64, 8), dtype=torch.bfloat16)
        * 0.02,
        "candidate_selector.successor_codebook": torch.randn((64, 8), dtype=torch.bfloat16) * 0.02,
    }
    for i in range(num_layers):
        tensors.update(
            {
                f"layers.{i}.input_layernorm.weight": torch.ones((32,), dtype=torch.bfloat16),
                f"layers.{i}.post_attention_layernorm.weight": torch.ones(
                    (32,), dtype=torch.bfloat16
                ),
                f"layers.{i}.self_attn.q_proj.weight": torch.randn((32, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.self_attn.k_proj.weight": torch.randn((16, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.self_attn.v_proj.weight": torch.randn((16, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.self_attn.o_proj.weight": torch.randn((32, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.self_attn.q_norm.weight": torch.ones((8,), dtype=torch.bfloat16),
                f"layers.{i}.self_attn.k_norm.weight": torch.ones((8,), dtype=torch.bfloat16),
                f"layers.{i}.attention_conv.base_kernel": torch.ones(
                    (2, 2, 32), dtype=torch.bfloat16
                )
                * 0.5,
                f"layers.{i}.attention_conv.kernel_projection.weight": torch.randn(
                    (16, 32), dtype=torch.bfloat16
                )
                * 0.02,
                f"layers.{i}.mlp_conv.base_kernel": torch.ones((2, 2, 32), dtype=torch.bfloat16)
                * 0.5,
                f"layers.{i}.mlp_conv.kernel_projection.weight": torch.randn(
                    (16, 32), dtype=torch.bfloat16
                )
                * 0.02,
                f"layers.{i}.mlp.gate_proj.weight": torch.randn((64, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.mlp.up_proj.weight": torch.randn((64, 32), dtype=torch.bfloat16)
                * 0.02,
                f"layers.{i}.mlp.down_proj.weight": torch.randn((32, 64), dtype=torch.bfloat16)
                * 0.02,
            }
        )
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _make_target_dir(root: Path, *, exl3: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "num_hidden_layers": 6,
        "hidden_size": 32,
        "intermediate_size": 64,
        "vocab_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
    }
    if exl3:
        cfg["quantization_config"] = {"quant_method": "exl3", "bits": 4.0}
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return root


def _make_mock_convert(out_dir: Path) -> SimpleNamespace:
    def _prepare(parsed: argparse.Namespace) -> tuple[argparse.Namespace, dict, bool, str]:
        return parsed, {}, True, ""

    def _main(in_args: argparse.Namespace, job_state: dict) -> None:
        del in_args, job_state
        out_dir.mkdir(parents=True, exist_ok=True)
        qcfg = {"quant_method": "exl3", "bits": 4.0, "spinquant_r1_applied": False}
        (out_dir / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
        (out_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["DFlash2DraftModel"],
                    "model_type": "dflash",
                    "num_hidden_layers": 2,
                    "hidden_size": 32,
                    "vocab_size": 64,
                    "quantization_config": qcfg,
                }
            ),
            encoding="utf-8",
        )
        save_file(
            {
                "layers.0.self_attn.q_proj.trellis": torch.zeros((4, 4, 16), dtype=torch.int16),
                "layers.0.self_attn.q_proj.suh": torch.ones((32,), dtype=torch.float16),
                "layers.0.self_attn.q_proj.svh": torch.ones((32,), dtype=torch.float16),
                "layers.0.self_attn.q_proj.mul1": torch.tensor(1, dtype=torch.int32),
            },
            str(out_dir / "model.safetensors"),
        )

    cp = argparse.ArgumentParser()
    cp.add_argument("-i", dest="in_dir")
    cp.add_argument("-w", dest="work_dir")
    cp.add_argument("-o", dest="out_dir")
    cp.add_argument("-b", dest="bits", type=float)
    cp.add_argument("-hb", dest="head_bits", type=int)
    cp.add_argument("-cb", dest="codebook", default="mul1")
    cp.add_argument("--out_scales", dest="out_scales", default="auto")
    cp.add_argument("-hess", dest="hessians", default=None)
    cp.add_argument("-h1", dest="hessians_one_sided", action="store_true")
    cp.add_argument("-hreg", dest="hessians_reg", type=float, default=None)
    cp.add_argument("-rcp", dest="recipe")
    cp.add_argument("-ss", dest="shard_size", type=int)
    cp.add_argument("-d", dest="devices")
    cp.add_argument("-cd", dest="cal_data", default=None)
    cp.add_argument("--no_swap", action="store_true")
    cp.add_argument("-r", dest="resume", action="store_true")
    return SimpleNamespace(parser=cp, prepare=_prepare, main=_main)


def test_run_draft_job_auto_captures_hess_and_rebuilds_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft", num_layers=2, block_size=8)
    t_dir = _make_target_dir(tmp_path / "target")
    work = tmp_path / "work"
    out = tmp_path / "out"
    hess_calls: list[dict] = []

    def _fake_capture(**kw: object) -> dict[str, torch.Tensor]:
        return {
            "aux_hidden_states": torch.randn((4, 8, 64), dtype=torch.bfloat16),
            "input_ids": torch.randint(0, 64, (4, 8), dtype=torch.long),
            "target_probs": torch.rand((4, 8), dtype=torch.float16).clamp(min=0.05),
        }

    def _fake_hess(
        target_dir: Path,
        draft_dir: Path,
        hess_dir: Path,
        token_rows: list[torch.Tensor],
        **kw: object,
    ) -> dict:
        hess_calls.append(
            {
                "target_dir": Path(target_dir),
                "draft_dir": Path(draft_dir),
                "hess_dir": Path(hess_dir),
                "num_rows": len(token_rows),
                "has_weights": kw.get("token_weights") is not None,
                "block_size": kw.get("block_size"),
            }
        )
        h_root = Path(hess_dir)
        h_root.mkdir(parents=True, exist_ok=True)
        meta = {
            "layers.0.mlp.down_proj": {
                "dim": 64,
                "n_tokens": 32,
                "mean_diag": 1.0,
                "importance": 2.4,
                "has_hout_diag": True,
            },
            "_summary": {"recommended_hreg": 0.04},
        }
        (h_root / "_draft_hess_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    monkeypatch.setattr(draft_eval, "capture_draft_hessians_prefill", _fake_hess)

    res = run_draft_job(
        DraftJobConfig(
            draft_dir=d_dir,
            work_dir=work,
            out_dir=out,
            target_dir=t_dir,
            target_bpw=4.0,
            cal_rows=4,
            cal_cols=8,
            run_bench=False,
        ),
        convert_mod=_make_mock_convert(out),
        capture_fn=_fake_capture,
        polish_fn=lambda **kw: {"applied": False, "accepted": False, "mode": "stub"},
    )
    expected_hess = work / "draft_hess"
    assert len(hess_calls) == 1
    assert hess_calls[0]["hess_dir"] == expected_hess
    assert hess_calls[0]["num_rows"] == 4
    assert hess_calls[0]["has_weights"] is True
    assert hess_calls[0]["block_size"] == 8
    assert res["hess_dir"] == str(expected_hess)
    assert "-hess" in res["argv"]
    assert res["argv"][res["argv"].index("-hess") + 1] == str(expected_hess)
    assert "--out_scales" in res["argv"]
    assert res["argv"][res["argv"].index("--out_scales") + 1] == "yaqa"
    qcfg = json.loads((out / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["pack_llama_draft_hess_dir"] == str(expected_hess)

    # Second run sharing work_dir reuses draft_hess instead of recapturing.
    out2 = tmp_path / "out2"
    res2 = run_draft_job(
        DraftJobConfig(
            draft_dir=d_dir,
            work_dir=work,
            out_dir=out2,
            target_dir=t_dir,
            target_bpw=5.0,
            cal_rows=4,
            cal_cols=8,
            run_bench=False,
        ),
        convert_mod=_make_mock_convert(out2),
        capture_fn=_fake_capture,
        polish_fn=lambda **kw: {"applied": False, "accepted": False, "mode": "stub"},
    )
    assert len(hess_calls) == 1
    assert res2["hess_dir"] == str(expected_hess)


def test_run_draft_job_supports_dpal_e2e_polish_mode(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft", block_size=8)
    t_dir = _make_target_dir(tmp_path / "target")
    work = tmp_path / "work"
    out = tmp_path / "out"
    seen_modes: list[dict] = []

    def _fake_hess(target_dir, draft_dir, hess_dir, token_rows, **kw):
        Path(hess_dir).mkdir(parents=True, exist_ok=True)
        meta = {"_summary": {"recommended_hreg": 0.02}}
        (Path(hess_dir) / "_draft_hess_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return meta

    def _fake_polish(**kw: object) -> dict[str, object]:
        seen_modes.append(dict(kw))
        return {"applied": True, "accepted": True, "mode": "draft_dpal_e2e"}

    res = run_draft_job(
        DraftJobConfig(
            draft_dir=d_dir,
            work_dir=work,
            out_dir=out,
            target_dir=t_dir,
            target_bpw=4.0,
            polish_mode="dpal",
            cal_rows=2,
            cal_cols=8,
            run_bench=False,
        ),
        convert_mod=_make_mock_convert(out),
        capture_fn=lambda **kw: {
            "aux_hidden_states": torch.randn((2, 8, 64), dtype=torch.bfloat16),
            "input_ids": torch.randint(0, 64, (2, 8), dtype=torch.long),
            "target_probs": torch.rand((2, 8), dtype=torch.float16).clamp(min=0.05),
        },
        hess_capture_fn=_fake_hess,
        polish_fn=_fake_polish,
    )
    assert res["polish_result"]["mode"] == "draft_dpal_e2e"
    assert len(seen_modes) == 1
    assert seen_modes[0]["block_size"] == 8
    assert run_draft_dpal_e2e_polish is draft_pkg.run_draft_dpal_e2e_polish


def test_verifier_params_for_and_layer_idx_never_raw_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) verifier_params_for supports looped (layer_idx, instance) tuples + norm keys.
    class _LoopedDraft:
        def verifier_params_for(self, target: object) -> dict:
            return {
                "export_state_layers": {(1, 0), (3, 1)},
                "export_state_norm_keys": {"model.norm"},
            }

    v_params, ordered = _resolve_verifier_export_params(_LoopedDraft(), object(), [1, 3])
    assert v_params["export_state_layers"] == {(1, 0), (3, 1)}
    assert v_params["export_state_norm_keys"] == {"model.norm"}
    assert ordered == [(1, 0), (3, 1)]
    assert _match_export_layer_key(SimpleNamespace(layer_idx=1), 0, {(1, 0), (3, 1)}) == (1, 0)
    assert _match_export_layer_key(SimpleNamespace(layer_idx=3), 0, {(1, 0), (3, 1)}) is None
    assert _match_export_layer_key(SimpleNamespace(layer_idx=3), 1, {(1, 0), (3, 1)}) == (3, 1)
    assert _match_export_layer_key(SimpleNamespace(), 0, {0, 1}) is None

    # 2) Fallback when tap_shift != 0 does not call verifier_params_for.
    fb_params, fb_ordered = _resolve_verifier_export_params(
        _LoopedDraft(), object(), [1, 3], tap_shift=1
    )
    assert fb_params == {"export_state_layers": {2, 4}}
    assert fb_ordered == [2, 4]

    # 3) _capture_target_states_live uses verifier_params_for + export_states, NOT raw m_idx.
    fake_exl3 = ModuleType("exllamav3")
    fake_cal = ModuleType("pack_llama.calibration")
    fake_cal.load_auto_cal_rows = lambda *a, **kw: [torch.tensor([[1, 2, 3, 4]], dtype=torch.long)]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pack_llama.calibration", fake_cal)

    class _FakeSTC:
        def begin_deferred_load(self) -> None:
            pass

        def end_deferred_load(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeMod:
        def __init__(self, marker: float, layer_idx: int | None = None, is_head: bool = False):
            self.marker = marker
            self.layer_idx = layer_idx
            self.is_head = is_head
            self.caps: dict = {}

        def load(self, device: object) -> None:
            pass

        def unload(self) -> None:
            pass

        def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
            return x

        def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
            if self.is_head:
                return torch.zeros((1, 4, 8), dtype=torch.float32)
            out = torch.full((1, 4, 2), self.marker, dtype=torch.float32)
            exp = params.get("export_states")
            if self.layer_idx is not None and self.layer_idx in params.get(
                "export_state_layers", set()
            ):
                if exp is None:
                    params["export_states"] = []
                    exp = params["export_states"]
                exp.append(out + 100.0)  # sentinel proving export_states was used
            return out

    # Intentionally insert 2 prolog modules so m_idx != layer_idx!
    fwd_mods = [
        (_FakeMod(-1.0, layer_idx=None), 0, 0),  # m_idx=0
        (_FakeMod(-2.0, layer_idx=None), 0, 1),  # m_idx=1 (would falsely match tid=1!)
        (_FakeMod(10.0, layer_idx=0), 0, 2),  # m_idx=2
        (_FakeMod(20.0, layer_idx=1), 0, 3),  # m_idx=3 -> target layer 1
        (_FakeMod(30.0, layer_idx=2), 0, 4),  # m_idx=4
        (_FakeMod(40.0, layer_idx=3), 0, 5),  # m_idx=5 -> target layer 3
        (_FakeMod(0.0, layer_idx=None, is_head=True), 0, 6),
    ]

    class _FakeCfg:
        def __init__(self) -> None:
            self.stc = _FakeSTC()

        @classmethod
        def from_directory(cls, path: str) -> _FakeCfg:
            return cls()

        def override_dynamic_seq_len(self, seq_len: int) -> None:
            pass

    class _FakeModel:
        def __init__(self) -> None:
            self.fwd_modules = fwd_mods

        @classmethod
        def from_config(cls, cfg: _FakeCfg) -> _FakeModel:
            return cls()

        def prepare_inputs(self, row: torch.Tensor, params: dict) -> torch.Tensor:
            return row

        def unload(self) -> None:
            pass

    class _DraftWithVerifier:
        def verifier_params_for(self, target: object) -> dict:
            return {"export_state_layers": {1, 3}}

    fake_exl3.Config = _FakeCfg  # type: ignore[attr-defined]
    fake_exl3.Model = _FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "exllamav3", fake_exl3)

    aux_h, inp_ids, t_probs = _capture_target_states_live(
        tmp_path,
        target_format="exl3",
        target_layer_ids=(1, 3),
        cal_data=None,
        max_rows=1,
        max_cols=4,
        device="cpu",
        draft_model=_DraftWithVerifier(),
    )
    assert inp_ids.shape == (1, 4)
    assert t_probs.shape == (1, 4)
    assert aux_h.shape == (1, 4, 4)
    # Must match layer_idx 1 (20+100=120) and layer_idx 3 (40+100=140), NOT m_idx 1 (-2) / 3 (20).
    assert torch.allclose(aux_h[0, :, :2].float(), torch.full((4, 2), 120.0))
    assert torch.allclose(aux_h[0, :, 2:].float(), torch.full((4, 2), 140.0))


def test_polish_passes_block_size_and_draft_ref_logits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft", block_size=8)
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    aux_p = cache_dir / "aux_hidden_states.safetensors"
    ids_p = cache_dir / "input_ids.safetensors"
    probs_p = cache_dir / "target_probs.safetensors"
    t_logits = torch.randn((2, 8, 64), dtype=torch.float32)
    d_logits = t_logits + 0.3 * torch.randn((2, 8, 64), dtype=torch.float32)
    save_file({"aux_hidden_states": torch.randn((2, 8, 64), dtype=torch.bfloat16)}, str(aux_p))
    save_file({"input_ids": torch.randint(0, 64, (2, 8), dtype=torch.long)}, str(ids_p))
    save_file({"target_probs": t_logits, "draft_ref_logits": d_logits}, str(probs_p))

    tc = DraftTargetCache(
        cache_dir=cache_dir,
        meta_path=cache_dir / "meta.json",
        aux_hidden_path=aux_p,
        input_ids_path=ids_p,
        target_probs_path=probs_p,
        num_rows=2,
        seq_len=8,
        target_source=str(tmp_path / "missing_target"),
        target_format="bf16",
        target_layer_ids=(1, 3),
        bytes_used=0,
        reused_cache=True,
    )

    captured_kw: dict = {}
    orig_fn = draft_polish.compute_survival_weighted_token_weights

    def _spy(*args, **kwargs):
        captured_kw.update(kwargs)
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(draft_polish, "compute_survival_weighted_token_weights", _spy)
    res = run_draft_weighted_ridge_polish(out_dir, d_dir, tc, device="cpu")
    assert captured_kw["block_size"] == 8
    assert captured_kw["draft_ref_logits"] is not None
    assert torch.allclose(captured_kw["draft_ref_logits"], d_logits)
    assert res["block_size"] == 8
    assert res["used_draft_ref_logits"] is True
    assert res["mean_tv"] > 0.0


def test_hout_loss_survival_weights_and_selector_transition_ce() -> None:
    torch.manual_seed(7)
    bsz, pred_len, hidden, vocab, rank = 1, 7, 16, 32, 8
    h_pred = torch.randn((bsz, pred_len, hidden), requires_grad=True)
    head_d = torch.randn((vocab, hidden)) * 0.2
    t_logits = torch.randn((bsz, pred_len, vocab))
    sel_proj = (torch.randn((rank, hidden)) * 0.2).requires_grad_(True)
    pred_cb = torch.randn((vocab, rank), dtype=torch.bfloat16) * 0.5
    succ_cb = torch.randn((vocab, rank), dtype=torch.bfloat16) * 0.5
    anchor = torch.tensor([3], dtype=torch.long)
    nxt = torch.randint(0, vocab, (bsz, pred_len), dtype=torch.long)

    loss_ce, stats_ce = _compute_dflash2_hout_loss(
        h_pred,
        head_d,
        top_k=8,
        target_logits=t_logits,
        block_size=8,
        selector_eta=0.5,
        sel_proj_w=sel_proj,
        pred_codebook=pred_cb,
        succ_codebook=succ_cb,
        anchor_ids=anchor,
        next_token_ids=nxt,
        selector_softcap_mode="before_correction",
    )
    assert stats_ce["used_target_logits"] == 1.0
    assert stats_ce["used_selector_ce"] == 1.0
    loss_ce.backward()
    assert h_pred.grad is not None and torch.isfinite(h_pred.grad).all()
    assert sel_proj.grad is not None and float(sel_proj.grad.abs().sum().item()) > 0.0

    # Verify after_correction mode works with softcap enabled.
    h_pred2 = h_pred.detach().clone().requires_grad_(True)
    sel_proj2 = sel_proj.detach().clone().requires_grad_(True)
    loss_ac, stats_ac = _compute_dflash2_hout_loss(
        h_pred2,
        head_d,
        softcap=10.0,
        top_k=8,
        target_logits=t_logits,
        block_size=8,
        selector_eta=0.5,
        sel_proj_w=sel_proj2,
        pred_codebook=pred_cb,
        succ_codebook=succ_cb,
        anchor_ids=anchor,
        next_token_ids=nxt,
        selector_softcap_mode="after_correction",
    )
    assert stats_ac["used_selector_ce"] == 1.0
    assert torch.isfinite(loss_ac)

    # Verify fallback when codebooks are missing.
    h_pred3 = h_pred.detach().clone().requires_grad_(True)
    _, stats_fb = _compute_dflash2_hout_loss(
        h_pred3, head_d, top_k=8, block_size=8, selector_eta=0.5, sel_proj_w=sel_proj.detach()
    )
    assert stats_fb["used_selector_ce"] == 0.0
    assert stats_fb["used_target_logits"] == 0.0


def test_build_draft_recipe_enforces_gate_up_coupled_group(tmp_path: Path) -> None:
    d_dir = _make_dflash2_draft(tmp_path / "draft", num_layers=3)
    prof = resolve_drafter_profile(d_dir)
    # Give gate_proj and up_proj wildly different sensitivities to force divergence if uncoupled.
    sens = {}
    for i in range(3):
        sens[f"layers.{i}.mlp.gate_proj"] = 0.05
        sens[f"layers.{i}.mlp.up_proj"] = 50.0
    for bpw in (3.0, 4.0, 5.0):
        _, bits = build_draft_recipe(d_dir, bpw, prof, sens_by_tensor=sens)
        for i in range(3):
            assert bits[f"layers.{i}.mlp.gate_proj"] == bits[f"layers.{i}.mlp.up_proj"]


def test_dpal_patchable_discovery_and_rollback_gate(tmp_path: Path) -> None:
    out_dir = tmp_path / "q_draft"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "layers.0.self_attn.o_proj.suh": torch.ones((16,), dtype=torch.float16),
            "layers.0.self_attn.o_proj.svh": torch.ones((16,), dtype=torch.float16),
            "layers.0.input_layernorm.weight": torch.ones((16,), dtype=torch.bfloat16),
            "norm.weight": torch.ones((16,), dtype=torch.bfloat16),
            "layers.0.attention_conv.base_kernel": torch.ones((2, 2, 16), dtype=torch.bfloat16),
            "layers.0.attention_conv.kernel_projection.weight": torch.zeros(
                (8, 16), dtype=torch.bfloat16
            ),
            "candidate_selector.hidden_projection.weight": torch.zeros(
                (4, 16), dtype=torch.bfloat16
            ),
            "candidate_selector.predecessor_codebook": torch.zeros((32, 4), dtype=torch.bfloat16),
            "candidate_selector.successor_codebook": torch.zeros((32, 4), dtype=torch.bfloat16),
        },
        str(out_dir / "model.safetensors"),
    )
    groups = _find_dpal_patchable_shards(out_dir, update_selector_codebooks=False)
    assert "layers.0.self_attn.o_proj.svh" in groups["svh"]
    assert all(not k.endswith(".suh") for b in groups.values() for k in b)
    assert set(groups["rmsnorm"]) == {"layers.0.input_layernorm.weight", "norm.weight"}
    assert set(groups["dynconv"]) == {
        "layers.0.attention_conv.base_kernel",
        "layers.0.attention_conv.kernel_projection.weight",
    }
    assert set(groups["selector"]) == {"candidate_selector.hidden_projection.weight"}

    groups_cb = _find_dpal_patchable_shards(out_dir, update_selector_codebooks=True)
    assert "candidate_selector.predecessor_codebook" in groups_cb["selector"]
    assert "candidate_selector.successor_codebook" in groups_cb["selector"]

    # Case 1: Improvable objective -> accepted, dtype preserved, .svh clamped to 1+-max_rel_step.
    torch.manual_seed(0)
    xs = [torch.randn((8, 16)) for _ in range(4)]
    head = torch.randn((12, 16)) * 0.2
    true_norm = torch.linspace(0.85, 1.15, 16)
    targets = [F.softmax(F.linear(x * true_norm, head), dim=-1) for x in xs]

    def _eval_improvable(
        bi: int,
        sm: dict[str, torch.Tensor],
        nw: dict[str, torch.Tensor],
        cw: dict[str, torch.Tensor],
        sw: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = (
            xs[bi] * sm["layers.0.self_attn.o_proj.svh"] * nw["norm.weight"]
            + 0.05 * cw["layers.0.attention_conv.base_kernel"].mean(dim=(0, 1))
            + 0.01 * sw["candidate_selector.hidden_projection.weight"].mean(dim=0)
        )
        log_p = F.log_softmax(F.linear(h, head), dim=-1)
        kl = -(targets[bi] * log_p).sum(dim=-1).mean()
        return kl, kl

    ok, upd, info = _optimize_dpal_e2e_blocks(
        _eval_improvable,
        num_blocks=4,
        svh_bases={"layers.0.self_attn.o_proj.svh": torch.ones((16,), dtype=torch.float16)},
        rmsnorm_init={"norm.weight": torch.ones((16,), dtype=torch.bfloat16)},
        dynconv_init={
            "layers.0.attention_conv.base_kernel": torch.zeros((2, 2, 16), dtype=torch.bfloat16)
        },
        selector_init={
            "candidate_selector.hidden_projection.weight": torch.zeros(
                (4, 16), dtype=torch.bfloat16
            )
        },
        steps=40,
        lr_svh=1e-2,
        lr_bf16=2e-2,
        max_rel_step=0.05,
        min_rel_gain=1e-3,
    )
    assert ok is True
    assert info["accepted"] is True
    assert info["val_kl_after"] < info["val_kl_before"]
    assert upd["layers.0.self_attn.o_proj.svh"].dtype == torch.float16
    assert upd["norm.weight"].dtype == torch.bfloat16
    assert upd["layers.0.attention_conv.base_kernel"].dtype == torch.bfloat16
    assert upd["candidate_selector.hidden_projection.weight"].dtype == torch.bfloat16
    assert float(upd["layers.0.self_attn.o_proj.svh"].min().item()) >= 0.95 - 1e-3
    assert float(upd["layers.0.self_attn.o_proj.svh"].max().item()) <= 1.05 + 1e-3

    # Case 2: Held-out val blocks have opposite gradient sign -> rollback gate rejects.
    def _eval_overfit(
        bi: int,
        sm: dict[str, torch.Tensor],
        nw: dict[str, torch.Tensor],
        cw: dict[str, torch.Tensor],
        sw: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sign = 1.0 if bi < 3 else -1.0
        v = (nw["norm.weight"] - (1.0 + sign * 0.5)).square().mean()
        return v, v

    ok_rb, upd_rb, info_rb = _optimize_dpal_e2e_blocks(
        _eval_overfit,
        num_blocks=4,
        svh_bases={},
        rmsnorm_init={"norm.weight": torch.ones((16,), dtype=torch.bfloat16)},
        dynconv_init={},
        selector_init={},
        steps=20,
        lr_bf16=5e-2,
    )
    assert ok_rb is False
    assert upd_rb == {}
    assert info_rb["reason"] == "val_kl_rollback"


def test_autograd_block_forward_routes_grads_to_dpal_overrides() -> None:
    torch.manual_seed(3)
    hidden, inter, nq, nkv, hd, ksz, gsz = 16, 32, 2, 1, 8, 2, 8
    groups = hidden // gsz

    def _lin(key: str, out_f: int, in_f: int) -> SimpleNamespace:
        return SimpleNamespace(key=key, out_features=out_f, in_features=in_f)

    def _conv(key: str) -> SimpleNamespace:
        return SimpleNamespace(
            key=key,
            key_base_kernel=f"{key}.base_kernel",
            proj=_lin(f"{key}.kernel_projection", 2 * ksz * groups, hidden),
            kernel_size=ksz,
            groups=groups,
            group_size=gsz,
            base_kernel=torch.ones((2, ksz, hidden), dtype=torch.float32) * 0.25,
        )

    blk = SimpleNamespace(
        attn_norm=SimpleNamespace(key="layers.0.input_layernorm", weight=torch.ones(hidden)),
        mlp_norm=SimpleNamespace(
            key="layers.0.post_attention_layernorm", weight=torch.ones(hidden)
        ),
        attn_conv=_conv("layers.0.attention_conv"),
        mlp_conv=_conv("layers.0.mlp_conv"),
        attn=SimpleNamespace(
            num_q_heads=nq,
            num_kv_heads=nkv,
            head_dim=hd,
            norm_eps=1e-6,
            q_proj=_lin("layers.0.self_attn.q_proj", hidden, hidden),
            k_proj=_lin("layers.0.self_attn.k_proj", nkv * hd, hidden),
            v_proj=_lin("layers.0.self_attn.v_proj", nkv * hd, hidden),
            o_proj=_lin("layers.0.self_attn.o_proj", hidden, hidden),
            q_norm=SimpleNamespace(key="layers.0.self_attn.q_norm", weight=torch.ones(hd)),
            k_norm=SimpleNamespace(key="layers.0.self_attn.k_norm", weight=torch.ones(hd)),
            rope=None,
        ),
        mlp=SimpleNamespace(
            gate_proj=_lin("layers.0.mlp.gate_proj", inter, hidden),
            up_proj=_lin("layers.0.mlp.up_proj", inter, hidden),
            down_proj=_lin("layers.0.mlp.down_proj", hidden, inter),
        ),
    )
    w_oi = {
        "layers.0.attention_conv.kernel_projection": torch.randn((2 * ksz * groups, hidden)) * 0.1,
        "layers.0.mlp_conv.kernel_projection": torch.randn((2 * ksz * groups, hidden)) * 0.1,
        "layers.0.self_attn.q_proj": torch.randn((hidden, hidden)) * 0.1,
        "layers.0.self_attn.k_proj": torch.randn((nkv * hd, hidden)) * 0.1,
        "layers.0.self_attn.v_proj": torch.randn((nkv * hd, hidden)) * 0.1,
        "layers.0.self_attn.o_proj": torch.randn((hidden, hidden)) * 0.1,
        "layers.0.mlp.gate_proj": torch.randn((inter, hidden)) * 0.1,
        "layers.0.mlp.up_proj": torch.randn((inter, hidden)) * 0.1,
        "layers.0.mlp.down_proj": torch.randn((hidden, inter)) * 0.1,
    }
    svh_m = {"layers.0.self_attn.o_proj": torch.ones(hidden, requires_grad=True)}
    norm_w = {"layers.0.input_layernorm": torch.ones(hidden, requires_grad=True)}
    conv_k = {
        "layers.0.attention_conv.base_kernel": (
            torch.ones((2, ksz, hidden), dtype=torch.float32) * 0.25
        ).requires_grad_(True)
    }
    x = torch.randn((1, 4, hidden))
    ck = torch.randn((1, 2, nkv, hd))
    cv = torch.randn((1, 2, nkv, hd))
    refs: dict[str, torch.Tensor] = {}
    out = _dflash2_block_autograd_forward(
        blk,
        x,
        ck,
        cv,
        w_oi,
        refs,
        norm_weights=norm_w,
        conv_base_kernels=conv_k,
        svh_mults=svh_m,
    )
    out.square().mean().backward()
    assert svh_m["layers.0.self_attn.o_proj"].grad is not None
    assert float(svh_m["layers.0.self_attn.o_proj"].grad.abs().sum().item()) > 0.0
    assert norm_w["layers.0.input_layernorm"].grad is not None
    assert float(norm_w["layers.0.input_layernorm"].grad.abs().sum().item()) > 0.0
    assert conv_k["layers.0.attention_conv.base_kernel"].grad is not None
    assert float(conv_k["layers.0.attention_conv.base_kernel"].grad.abs().sum().item()) > 0.0
