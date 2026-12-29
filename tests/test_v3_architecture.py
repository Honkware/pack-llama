"""Reference-oracle tests for v3.0.0 exl3_adapter, PolishEngine, surgery_hf, draft heads, ladder, and CLI docs."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from pack_llama.cli import SUBCOMMANDS, build_parser
from pack_llama.core.specs import ArchTrait, ModelTopology, QuantJobConfig
from pack_llama.core.sym_ops import block_tri_diag, block_tri_scale_diag
from pack_llama.core.traits import is_consolidated_mxfp4_checkpoint
from pack_llama.draft.heads import (
    DFlashHeadAdapter,
    DFlyHeadAdapter,
    MtpHeadAdapter,
    select_head_adapter,
)
from pack_llama.exl3_adapter import (
    Exl3AdapterDriftError,
    Exl3HookStack,
    attach_exl3_adapter,
    require_symbols,
)
from pack_llama.polish.engine import PolishEngine, resolve_polish_backend
from pack_llama.polish.surgery_hf import apply_hf_submodule_surgery
from pack_llama.runner.ladder import run_ladder_job
from pack_llama.runner.prep import maybe_normalize_consolidated_input

REPO_ROOT = Path(__file__).resolve().parents[1]


def _oracle_block_tri_dense(packed: torch.Tensor, dim: int, block: int = 64) -> torch.Tensor:
    """Naive dense expansion oracle for PACK_BLOCK upper-triangular packed Hessians."""
    nb = (dim + block - 1) // block
    blocks = packed.view(nb * (nb + 1) // 2, block, block)
    dense = torch.zeros((nb * block, nb * block), dtype=packed.dtype, device=packed.device)
    idx = 0
    for bi in range(nb):
        r0, r1 = bi * block, (bi + 1) * block
        for bj in range(bi, nb):
            c0, c1 = bj * block, (bj + 1) * block
            blk = blocks[idx]
            dense[r0:r1, c0:c1] = blk
            if bj > bi:
                dense[c0:c1, r0:r1] = blk.T
            idx += 1
    return dense[:dim, :dim]


def test_block_tri_ops_match_dense_oracle() -> None:
    torch.manual_seed(7)
    for dim in (64, 96, 130):
        block = 64
        nb = (dim + block - 1) // block
        packed = torch.randn(nb * (nb + 1) // 2, block, block, dtype=torch.float64)
        dense_before = _oracle_block_tri_dense(packed.reshape(-1), dim, block)
        diag_got = block_tri_diag(packed.reshape(-1), dim, block)
        assert torch.allclose(diag_got, torch.diagonal(dense_before), atol=0.0, rtol=0.0)

        scale = torch.linspace(0.5, 2.0, dim, dtype=torch.float64)
        packed_scaled = packed.reshape(-1).clone()
        block_tri_scale_diag(packed_scaled, dim, scale, block)
        dense_after = _oracle_block_tri_dense(packed_scaled, dim, block)
        oracle_after = scale[:, None] * dense_before * scale[None, :]
        assert torch.allclose(dense_after, oracle_after, atol=1e-12, rtol=1e-12)


def test_exl3_adapter_require_symbols_fails_loud_on_drift() -> None:
    good = SimpleNamespace(regularize=lambda w, s, v: w, refit_scales=lambda w, q, h, u, v: w)
    require_symbols(
        good,
        "mock_quant",
        ("regularize", "refit_scales"),
        disable_env="PACK_LLAMA_DISABLE_ENCODE_HOOKS",
        required_params={"regularize": ("w", "s", "v")},
    )

    missing_sym = SimpleNamespace(regularize=lambda w, s, v: w)
    with pytest.raises(Exl3AdapterDriftError, match="refit_scales"):
        require_symbols(
            missing_sym,
            "mock_quant",
            ("regularize", "refit_scales"),
            disable_env="PACK_LLAMA_DISABLE_ENCODE_HOOKS",
        )

    bad_sig = SimpleNamespace(regularize=lambda w: w, refit_scales=lambda w, q, h, u, v: w)
    with pytest.raises(Exl3AdapterDriftError, match="signature drift"):
        require_symbols(
            bad_sig,
            "mock_quant",
            ("regularize", "refit_scales"),
            disable_env="PACK_LLAMA_DISABLE_ENCODE_HOOKS",
            required_params={"regularize": ("w", "s", "v")},
        )

    renamed_sig = SimpleNamespace(
        regularize=lambda a, b, c: a, refit_scales=lambda w, q, h, u, v: w
    )
    with pytest.raises(Exl3AdapterDriftError, match="missing expected parameter"):
        require_symbols(
            renamed_sig,
            "mock_quant",
            ("regularize", "refit_scales"),
            disable_env="PACK_LLAMA_DISABLE_ENCODE_HOOKS",
            required_params={"regularize": ("w", "s", "v")},
        )


def test_attach_exl3_adapter_strict_and_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    incomplete = SimpleNamespace(regularize=lambda *a, **kw: a)
    with Exl3HookStack() as stack, pytest.raises(Exl3AdapterDriftError):
        attach_exl3_adapter(
            stack,
            exl3_quant_mod=incomplete,
            enable_moe_batch=False,
            enable_ptq_hooks=False,
            strict=True,
        )

    monkeypatch.setenv("PACK_LLAMA_DISABLE_ENCODE_HOOKS", "1")
    monkeypatch.setenv("PACK_LLAMA_DISABLE_FAST_2SIDED", "1")
    monkeypatch.setenv("PACK_LLAMA_DISABLE_MOE_BATCH", "1")
    monkeypatch.setenv("PACK_LLAMA_DISABLE_PTQ_HOOKS", "1")
    with Exl3HookStack() as stack:
        summary = attach_exl3_adapter(
            stack,
            exl3_quant_mod=incomplete,
            convert_mod=SimpleNamespace(),
            strict=True,
        )
    assert summary["encode"]["disabled"] is True
    assert summary["fast_2sided"]["gpu_state_stats"]["disabled"] is True
    assert summary["ptq"]["viterbi_v2_enabled"] == 1


def test_attach_exl3_adapter_lifo_teardown_restores_originals() -> None:
    def _orig_reg(*a: Any, **kw: Any) -> str:
        return "orig_reg"

    def _orig_refit(*a: Any, **kw: Any) -> str:
        return "orig_refit"

    def _orig_ldlq(*a: Any, **kw: Any) -> str:
        return "orig_ldlq"

    def _orig_prep(*a: Any, **kw: Any) -> str:
        return "orig_prep"

    def _orig_frac(*a: Any, **kw: Any) -> str:
        return "orig_frac"

    qmod = SimpleNamespace(
        regularize=_orig_reg,
        refit_scales=_orig_refit,
        ldlq_2hess=_orig_ldlq,
        prepare_H_out=_orig_prep,
        get_temp_buffers_frac=_orig_frac,
    )
    cmod = SimpleNamespace(group_quant_linears=lambda *a, **kw: "orig_grp")
    orig_grp = cmod.group_quant_linears

    with Exl3HookStack() as stack:
        attach_exl3_adapter(stack, exl3_quant_mod=qmod, convert_mod=cmod, strict=True)
        assert qmod.ldlq_2hess is not _orig_ldlq
        assert qmod.regularize is not _orig_reg
        assert qmod.get_temp_buffers_frac is not _orig_frac
        assert cmod.group_quant_linears is not orig_grp

    assert qmod.regularize is _orig_reg
    assert qmod.refit_scales is _orig_refit
    assert qmod.ldlq_2hess is _orig_ldlq
    assert qmod.prepare_H_out is _orig_prep
    assert qmod.get_temp_buffers_frac is _orig_frac
    assert cmod.group_quant_linears is orig_grp


def test_apply_hf_submodule_surgery_matches_fp32_oracle() -> None:
    torch.manual_seed(11)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 6, bias=True)
            self.norm = nn.LayerNorm(6)
            self.out = nn.Linear(6, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out(self.norm(self.proj(x)))

    class _ScaledLinear(nn.Module):
        def __init__(self, src: nn.Linear) -> None:
            super().__init__()
            self.weight = nn.Parameter(src.weight.detach().clone())
            self.bias = nn.Parameter(src.bias.detach().clone()) if src.bias is not None else None
            self.scale = nn.Parameter(torch.ones(src.out_features))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = torch.nn.functional.linear(x, self.weight, self.bias)
            return y * self.scale

    model = _ToyModel()
    x = torch.randn(3, 8)
    oracle_y = model(x).detach()

    counts = apply_hf_submodule_surgery(
        model,
        replace_linear_fn=lambda name, mod: _ScaledLinear(mod) if name in ("proj", "out") else None,
    )
    assert counts == {"linear": 2, "moe": 0, "attn": 0}
    assert isinstance(model.proj, _ScaledLinear)
    assert isinstance(model.out, _ScaledLinear)
    assert isinstance(model.norm, nn.LayerNorm)
    assert torch.allclose(model(x).detach(), oracle_y, atol=1e-6, rtol=1e-6)


def test_polish_engine_routing_and_head_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def _fake_hf(out_dir: Any, ref_dir: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("hf_surgery")
        return {"applied": False, "accepted": False, "reason": "AutoModel unrecognized arch"}

    def _fake_trait(out_dir: Any, ref_dir: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("trait_blocks")
        return {"applied": True, "accepted": True, "reason": "trait_ok"}

    monkeypatch.setattr("pack_llama.polish.engine.run_exl3_torch_polish", _fake_hf)
    monkeypatch.setattr("pack_llama.polish.engine.run_trait_trunk_polish", _fake_trait)
    monkeypatch.setattr("pack_llama.polish.engine.is_trait_trunk_architecture", lambda _p: True)

    engine = PolishEngine(prefer_hf_surgery=True)
    res = engine.polish_trunk(
        tmp_path / "out",
        tmp_path / "ref",
        bits=3.0,
        train_batches=[torch.ones(1, 4, dtype=torch.long)],
        val_batches=[torch.ones(1, 4, dtype=torch.long)],
    )
    assert calls == ["hf_surgery", "trait_blocks"]
    assert res["accepted"] is True

    class _StubAdapter:
        name = "stub_head"

        def run(self, out_dir: Path | str, ref_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
            return {"adapter": self.name, "out_dir": str(out_dir), "bits": kwargs.get("bits")}

    h_res = engine.polish_target(_StubAdapter(), tmp_path / "h_out", tmp_path / "h_ref", bits=4.0)
    assert h_res == {"adapter": "stub_head", "out_dir": str(tmp_path / "h_out"), "bits": 4.0}
    assert resolve_polish_backend(tmp_path, has_hf_class=True) == "hf_surgery"
    assert resolve_polish_backend(tmp_path, has_hf_class=False, head_kind="mtp") == "head:mtp"


def test_select_head_adapter_by_trait() -> None:
    def _topo(**kw: Any) -> ModelTopology:
        base = dict(
            arch="TestModel",
            num_layers=2,
            hidden_size=64,
            intermediate_size=128,
            vocab_size=1024,
            head_dim=32,
            num_q_heads=2,
            num_kv_heads=2,
        )
        base.update(kw)
        return ModelTopology(**base)

    assert isinstance(select_head_adapter(_topo(is_dflash_draft=True)), DFlashHeadAdapter)
    assert isinstance(select_head_adapter(_topo(has_dfly_mtp=True)), DFlyHeadAdapter)
    assert isinstance(select_head_adapter(_topo(has_mtp=True)), MtpHeadAdapter)
    assert isinstance(select_head_adapter(_topo(traits=ArchTrait.SPECULATIVE_HEAD)), MtpHeadAdapter)
    with pytest.raises(ValueError, match="no speculative head trait"):
        select_head_adapter(_topo())


def test_ladder_reuses_shared_prep_and_auto_normalize_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_prep: list[Path | None] = []

    def _fake_batch(cfg: QuantJobConfig, rungs: list[float], **kwargs: Any) -> dict[str, Any]:
        seen_prep.extend([cfg.prep_dir for _ in rungs])
        return {"results": [{"bits": r, "prep_dir": str(cfg.prep_dir)} for r in rungs]}

    monkeypatch.setattr("pack_llama.runner.ladder.run_quant_batch", _fake_batch)
    cfg = QuantJobConfig(
        in_dir=tmp_path / "in",
        work_dir=tmp_path / "work",
        out_dir=tmp_path / "out",
        target_bpw=3.0,
    )
    out = run_ladder_job(cfg, "2.5,3.0,3.5")
    assert [r["bits"] for r in out["results"]] == [2.5, 3.0, 3.5]
    assert seen_prep == [tmp_path / "work" / "prep"] * 3

    raw_dir = tmp_path / "consolidated_model"
    raw_dir.mkdir()
    (raw_dir / "params.json").write_text(
        json.dumps({"hybrid_layer_pattern": "M-"}), encoding="utf-8"
    )
    (raw_dir / "consolidated-00001-of-00001.safetensors").write_bytes(b"")
    assert is_consolidated_mxfp4_checkpoint(raw_dir) is True

    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text("{}", encoding="utf-8")
    assert is_consolidated_mxfp4_checkpoint(hf_dir) is False
    assert maybe_normalize_consolidated_input(hf_dir, tmp_path / "work") == hf_dir


def test_cli_subcommands_match_docs_and_parse_examples() -> None:
    assert SUBCOMMANDS == (
        "doctor",
        "inspect",
        "calibrate",
        "yaqa",
        "quant",
        "ladder",
        "polish",
        "draft",
        "bench",
    )
    parser = build_parser()
    cmd_count = 0
    for doc_path in (REPO_ROOT / "README.md", REPO_ROOT / "docs" / "cli-reference.md"):
        text = doc_path.read_text(encoding="utf-8")
        for block in re.findall(r"```bash\n(.*?)```", text, flags=re.S):
            joined = block.replace("\\\n", " ")
            for line in joined.splitlines():
                stripped = line.strip()
                if not stripped.startswith("pack-llama "):
                    continue
                argv = shlex.split(stripped)[1:]
                ns = parser.parse_args(argv)
                assert ns.command in SUBCOMMANDS
                cmd_count += 1
    assert cmd_count >= 7, f"expected >= 7 documented CLI invocations, parsed {cmd_count}"


def test_patches_ptq_math_oracles_and_hooks(tmp_path: Path) -> None:
    from pack_llama.exl3_adapter.patches_ptq import (
        _balance_gauge,
        clamp_slab_scales,
        install_ptq_hooks,
        partition_gpu_pairs,
        quantize_with_pre_ldl_order,
        winsorized_quadratic_weights,
    )

    assert partition_gpu_pairs("0,1") == ["0,1"]
    assert partition_gpu_pairs("0,1,2,3") == ["0,1", "2,3"]

    # clamp_slab_scales preserves inter-slab 2x ratio and bounds intra-slab outlier.
    s = torch.cat([torch.full((128,), 2.0), torch.full((128,), 1.0)])
    s[0] = 100.0
    out_s = clamp_slab_scales(s, slab_size=128)
    assert float(out_s[0].item()) <= 4.0 + 1e-6
    assert float(out_s[:128].median().item() / out_s[128:].median().item()) > 1.5

    # winsorized_quadratic_weights clips at p99 BEFORE squaring with no mean division.
    rw = torch.cat([torch.linspace(0.1, 1.0, 100), torch.tensor([50.0])])
    wq = winsorized_quadratic_weights(rw, winsor_q=0.99)
    assert float(wq[-1].item()) <= 1.05

    # _balance_gauge matches FP64 symmetric RMS ratio and preserves su * sv.
    su = torch.full((32,), 4.0, dtype=torch.float32)
    sv = torch.full((32,), 1.0, dtype=torch.float32)
    su_b, sv_b = _balance_gauge(su, sv)
    assert torch.allclose(su_b * sv_b, su * sv, atol=1e-6, rtol=1e-6)
    assert abs(float(su_b.mean().item()) - 2.0) < 1e-5

    # quantize_with_pre_ldl_order preserves exact identity roundtrip for 1-sided and 2-sided.
    torch.manual_seed(19)
    w = torch.randn(32, 256, dtype=torch.float32)
    h_in = torch.eye(32) * torch.linspace(1.0, 32.0, 32)
    h_out = torch.eye(256) * torch.linspace(1.0, 16.0, 256)
    wq_1, _ = quantize_with_pre_ldl_order(
        w,
        h_in,
        lambda h: h,
        lambda wp, _lp: (wp * 2.0, torch.zeros((wp.shape[0] // 16, wp.shape[1] // 16))),
    )
    assert torch.allclose(wq_1, w * 2.0, atol=1e-6)
    wq_2, _ = quantize_with_pre_ldl_order(
        w,
        h_in,
        lambda h: h,
        lambda wp, _lp: (wp, torch.zeros((wp.shape[0] // 16, wp.shape[1] // 16))),
        h_out_r=h_out,
        ldlq_2hess_fn=lambda wp, _li, _lo: (
            wp * 3.0,
            torch.zeros((wp.shape[0] // 16, wp.shape[1] // 16)),
        ),
    )
    assert torch.allclose(wq_2, w * 3.0, atol=1e-6)

    # install_ptq_hooks exercises salience_suh scaling and 2-sided diagonal ALS refit.
    seen_su: list[torch.Tensor] = []

    def _orig_reg(weight, su, sv, qa, verbose, h_diag, pb, skip_g_scale=False, q_fallback=False):
        seen_su.append(su.clone())
        return weight, su, sv

    def _orig_prep_hout(h_o, sv, qa, verbose, dev):
        return h_o, qa

    def _orig_refit(weight, weight_q, h, su, sv, *a, **kw):
        raise AssertionError("2-sided ALS path should intercept refit_scales")

    qmod = SimpleNamespace(
        regularize=_orig_reg,
        prepare_H_out=_orig_prep_hout,
        refit_scales=_orig_refit,
    )
    linmod = SimpleNamespace(Linear=SimpleNamespace(capture_H=lambda *a, **kw: None))
    w_big = torch.randn(128, 64, dtype=torch.float32)
    su0 = torch.ones(128, dtype=torch.float32)
    sv0 = torch.ones(64, dtype=torch.float32)
    h_diag = torch.linspace(0.5, 4.0, 128)
    with install_ptq_hooks(
        qmod,
        linmod,
        enable_ungated_moe_affinity=False,
        enable_moe_down_lw_qis=False,
        strict=True,
    ) as stats:
        qmod.regularize(w_big, su0, sv0, {}, False, h_diag, None)
        qmod.prepare_H_out(torch.eye(64), sv0, {"sigma_reg_out": 0.01}, False, "cpu")
        wq_r, su_r, sv_r, e_b, e_a = qmod.refit_scales(w_big, w_big * 0.9, torch.eye(128), su0, sv0)
    assert stats["salience_suh_calls"] == 1
    assert stats["prepare_hout_damped_calls"] == 1
    assert stats["two_sided_refit_calls"] == 1
    assert not torch.allclose(seen_su[0], su0)
    assert e_a <= e_b + 1e-9
    assert wq_r.shape == w_big.shape and su_r.shape == su0.shape and sv_r.shape == sv0.shape
    assert qmod.regularize is _orig_reg
    assert qmod.refit_scales is _orig_refit

    # cli/commands recipe fallback and bounds validation.
    from pack_llama.cli.commands import _build_quant_cfg, _resolve_recipe_target_bpw

    rcp = tmp_path / "rcp.yaml"
    rcp.write_text("achieved_bpw: 2.75\n", encoding="utf-8")
    assert _resolve_recipe_target_bpw(rcp) == 2.75
    assert _resolve_recipe_target_bpw(tmp_path / "missing.yaml", fallback=3.5) == 3.5

    parser = build_parser()
    ns_rcp = parser.parse_args(["quant", "-i", "m", "-w", "w", "-o", "o", "--recipe", str(rcp)])
    cfg = _build_quant_cfg(ns_rcp)
    assert cfg.target_bpw == 2.75
    assert cfg.explicit_bits is False

    ns_bad_frac = parser.parse_args(
        ["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "3.0", "--polish-onpolicy-frac", "1.5"]
    )
    with pytest.raises(ValueError, match="polish-onpolicy-frac"):
        _build_quant_cfg(ns_bad_frac)

    ns_bad_ckpt = parser.parse_args(
        ["quant", "-i", "m", "-w", "w", "-o", "o", "-b", "3.0", "--checkpoint-interval", "0"]
    )
    with pytest.raises(ValueError, match="checkpoint-interval"):
        _build_quant_cfg(ns_bad_ckpt)
