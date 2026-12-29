"""Tests for zero-sync grouped EXL3 MoE autograd, batched reconstruction, Triton stubs, and packaging."""

from __future__ import annotations

import json
import shutil
import tomllib
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from pack_llama.polish import (
    DenseSwiGLUMLP,
    EXL3GroupedProjection,
    GroupedMoEExperts,
    _save_teacher_cache,
    exl3_bilateral_linear,
    grouped_mm_dispatch,
    polish_acceleration_status,
    run_trait_trunk_polish,
)
from pack_llama.polish.blocks.moe import (
    _BitrateGroup,
    _GroupedProjectionMeta,
    _reconstruct_grouped_weights,
)
from pack_llama.runner.prep import run_doctor


class _PerExpertBilateralLinear(torch.nn.Module):
    def __init__(self, w_rot: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("w_rot", w_rot.clone())
        self.register_buffer("suh", suh.clone())
        self.register_buffer("svh_base", svh.clone())
        self.svh_delta = torch.nn.Parameter(torch.zeros_like(self.svh_base))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return exl3_bilateral_linear(
            x,
            self.suh,
            self.svh_base * (1.0 + self.svh_delta),
            self.w_rot,
            None,
            slice_cols=128,
        )


def test_grouped_moe_forward_backward_matches_per_expert_with_empty_expert() -> None:
    torch.manual_seed(101)
    num_experts, k_dim, i_dim = 4, 128, 128
    # Route tokens ONLY to experts 0, 2, 3 (expert 1 is intentionally empty).
    counts = [5, 0, 3, 4]
    sorted_e_list: list[int] = []
    for e_id, cnt in enumerate(counts):
        sorted_e_list.extend([e_id] * cnt)
    sorted_e = torch.tensor(sorted_e_list, dtype=torch.long)
    offs = torch.cumsum(torch.tensor(counts, dtype=torch.int32), dim=0, dtype=torch.int32)
    m_tok = len(sorted_e_list)

    w_g = [torch.randn((k_dim, i_dim), dtype=torch.float32) * 0.05 for _ in range(num_experts)]
    w_u = [torch.randn((k_dim, i_dim), dtype=torch.float32) * 0.05 for _ in range(num_experts)]
    w_d = [torch.randn((i_dim, k_dim), dtype=torch.float32) * 0.05 for _ in range(num_experts)]
    suh_g = [torch.randn((k_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]
    svh_g = [torch.randn((i_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]
    suh_u = [torch.randn((k_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]
    svh_u = [torch.randn((i_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]
    suh_d = [torch.randn((i_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]
    svh_d = [torch.randn((k_dim,), dtype=torch.float32) * 0.2 + 1.0 for _ in range(num_experts)]

    x_base = torch.randn((m_tok, k_dim), dtype=torch.float32) * 0.3
    upstream = torch.randn((m_tok, k_dim), dtype=torch.float32) * 0.2

    # Reference per-expert path.
    x_ref = x_base.clone().requires_grad_(True)
    ref_experts = [
        DenseSwiGLUMLP(
            gate_proj=_PerExpertBilateralLinear(w_g[e], suh_g[e], svh_g[e]),
            up_proj=_PerExpertBilateralLinear(w_u[e], suh_u[e], svh_u[e]),
            down_proj=_PerExpertBilateralLinear(w_d[e], suh_d[e], svh_d[e]),
        )
        for e in range(num_experts)
    ]
    ref_chunks: list[torch.Tensor] = []
    pos = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        ref_chunks.append(ref_experts[e](x_ref[pos : pos + cnt]))
        pos += cnt
    y_ref = torch.cat(ref_chunks, dim=0)
    (y_ref * upstream).sum().backward()

    # Grouped path.
    x_grp = x_base.clone().requires_grad_(True)
    grp_mod = GroupedMoEExperts(
        gate_proj=EXL3GroupedProjection(w_g, svh_g, suh_g, is_rotated=True),
        up_proj=EXL3GroupedProjection(w_u, svh_u, suh_u, is_rotated=True),
        down_proj=EXL3GroupedProjection(w_d, svh_d, suh_d, is_rotated=True),
    )
    y_grp = grp_mod(x_grp, sorted_e, offs)
    (y_grp * upstream).sum().backward()

    assert (y_grp - y_ref).abs().max().item() < 1e-4
    assert x_grp.grad is not None and x_ref.grad is not None
    assert (x_grp.grad - x_ref.grad).abs().max().item() < 1e-4
    for e in range(num_experts):
        for name, g_proj in (
            ("gate_proj", grp_mod.gate_proj),
            ("up_proj", grp_mod.up_proj),
            ("down_proj", grp_mod.down_proj),
        ):
            ref_grad = getattr(ref_experts[e], name).svh_delta.grad
            grp_grad = g_proj.svh_delta.grad[e]
            assert grp_grad is not None
            if counts[e] == 0:
                assert torch.equal(grp_grad, torch.zeros_like(grp_grad))
            else:
                assert ref_grad is not None
                assert (grp_grad - ref_grad).abs().max().item() < 1e-4


def test_reconstruct_grouped_weights_single_and_multi_bitrate_mock() -> None:
    k_dim, n_dim = 128, 128
    svh_f16 = torch.ones((4, n_dim), dtype=torch.float16)
    calls: list[dict[str, Any]] = []

    class _MockExt:
        @staticmethod
        def reconstruct_had_batch(
            unpacked: torch.Tensor,
            packed_ptrs: torch.Tensor,
            suh_ptrs: torch.Tensor,
            svh_ptrs: torch.Tensor,
            k_bits: float,
            mcg: bool,
            mul1: bool,
        ) -> None:
            calls.append(
                {
                    "shape": tuple(unpacked.shape),
                    "packed_ptrs": packed_ptrs.tolist(),
                    "suh_ptrs": suh_ptrs.tolist(),
                    "svh_ptrs": svh_ptrs.tolist(),
                    "k_bits": k_bits,
                    "mcg": mcg,
                    "mul1": mul1,
                }
            )
            unpacked.fill_(float(k_bits))

    ones_n = torch.ones((n_dim,), dtype=torch.float16)
    ones_ptr = int(ones_n.data_ptr())

    # 1. Single-bitrate identity fast path -> 1 launch, exact svh row pointers.
    e_all = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    meta_single = _GroupedProjectionMeta(
        num_experts=4,
        k_dim=k_dim,
        n_dim=n_dim,
        use_ext=True,
        is_rotated=True,
        groups=[
            _BitrateGroup(
                k_bits=3.0,
                mcg=False,
                mul1=True,
                expert_ids=e_all,
                packed_ptrs=torch.tensor([10, 20, 30, 40], dtype=torch.int64),
                suh_ptrs=torch.tensor([100, 200, 300, 400], dtype=torch.int64),
                ones_n_ptrs=torch.full((4,), ones_ptr, dtype=torch.int64),
                is_identity=True,
            )
        ],
        trellis_refs=[],
        ones_n_buf=ones_n,
        w_unit_3d=None,
    )
    w_single = _reconstruct_grouped_weights(
        meta_single, svh_f16, use_unit_svh=False, ext_mod=_MockExt
    )
    assert len(calls) == 1
    assert calls[0]["shape"] == (4, k_dim, n_dim)
    base_ptr = int(svh_f16.data_ptr())
    assert calls[0]["svh_ptrs"] == [base_ptr + i * n_dim * 2 for i in range(4)]
    assert torch.all(w_single == 3.0)

    # 2. Multi-bitrate path -> 1 launch per bitrate group, exact expert scatter, unit svh pointers.
    calls.clear()
    meta_multi = _GroupedProjectionMeta(
        num_experts=4,
        k_dim=k_dim,
        n_dim=n_dim,
        use_ext=True,
        is_rotated=True,
        groups=[
            _BitrateGroup(
                k_bits=2.0,
                mcg=False,
                mul1=True,
                expert_ids=torch.tensor([0, 2], dtype=torch.long),
                packed_ptrs=torch.tensor([11, 33], dtype=torch.int64),
                suh_ptrs=torch.tensor([111, 333], dtype=torch.int64),
                ones_n_ptrs=torch.full((2,), ones_ptr, dtype=torch.int64),
                is_identity=False,
            ),
            _BitrateGroup(
                k_bits=4.0,
                mcg=True,
                mul1=False,
                expert_ids=torch.tensor([1, 3], dtype=torch.long),
                packed_ptrs=torch.tensor([22, 44], dtype=torch.int64),
                suh_ptrs=torch.tensor([222, 444], dtype=torch.int64),
                ones_n_ptrs=torch.full((2,), ones_ptr, dtype=torch.int64),
                is_identity=False,
            ),
        ],
        trellis_refs=[],
        ones_n_buf=ones_n,
        w_unit_3d=None,
    )
    w_multi = _reconstruct_grouped_weights(meta_multi, svh_f16, use_unit_svh=True, ext_mod=_MockExt)
    assert len(calls) == 2
    assert calls[0]["svh_ptrs"] == [ones_ptr, ones_ptr]
    assert calls[1]["svh_ptrs"] == [ones_ptr, ones_ptr]
    assert torch.all(w_multi[0] == 2.0) and torch.all(w_multi[2] == 2.0)
    assert torch.all(w_multi[1] == 4.0) and torch.all(w_multi[3] == 4.0)


def test_grouped_mm_dispatch_zero_rows_and_reference() -> None:
    a_empty = torch.empty((0, 16), dtype=torch.float32)
    b = torch.randn((3, 16, 8), dtype=torch.float32)
    offs_empty = torch.zeros((3,), dtype=torch.int32)
    out_empty = grouped_mm_dispatch(a_empty, b, offs_empty)
    assert out_empty.shape == (0, 8)

    a = torch.randn((5, 16), dtype=torch.float32)
    offs = torch.tensor([2, 2, 5], dtype=torch.int32)
    got = grouped_mm_dispatch(a, b, offs)
    ref = torch.cat((a[:2] @ b[0], a[2:5] @ b[2]), dim=0)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_qwen4_polish_grouped_moe_end_to_end_matches_per_expert(tmp_path: Path) -> None:
    from test_trait_trunk_polish import _write_tiny_qwen4_ckpt

    base_ckpt = tmp_path / "base"
    _write_tiny_qwen4_ckpt(base_ckpt, seed=41)
    torch.manual_seed(43)
    train_b = [torch.randint(0, 32, (1, 8)) for _ in range(4)]
    val_b = [torch.randint(0, 32, (1, 8))]
    t_train = [torch.randn((1, 8, 16), dtype=torch.float16) for _ in range(4)]
    t_val = [torch.randn((1, 8, 16), dtype=torch.float16)]
    cache_path = tmp_path / "teacher.safetensors"
    _save_teacher_cache(cache_path, torch.randn((32, 16), dtype=torch.float16), t_train, t_val)

    def _run(tag: str, grouped: bool) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        ckpt = tmp_path / tag
        shutil.copytree(base_ckpt, ckpt)
        calls = {"n": 0}

        def _mock_accept(_d: Path, _b: Any, _dev: torch.device) -> tuple[list[torch.Tensor], None]:
            calls["n"] += 1
            return ([t_val[0] + 2.0] if calls["n"] == 1 else [t_val[0].clone()]), None

        res = run_trait_trunk_polish(
            ckpt,
            ckpt,
            bits=3.5,
            train_batches=train_b,
            val_batches=val_b,
            steps=2,
            grad_accum=2,
            eval_every=2,
            teacher_cache_path=cache_path,
            device="cpu",
            multi_gpu=False,
            use_checkpoint=True,
            use_grouped_moe=grouped,
            parity_max_rel_err=100.0,
            parity_min_cos_sim=-1.0,
            exl3_hidden_fn=_mock_accept,
        )
        assert res["applied"] is True and res["accepted"] is True
        return res, load_file(str(ckpt / "model.safetensors"))

    res_seq, sd_seq = _run("seq", grouped=False)
    res_grp, sd_grp = _run("grp", grouped=True)
    assert abs(res_grp["loss_start"] - res_seq["loss_start"]) < 1e-5
    assert abs(res_grp["loss_end"] - res_seq["loss_end"]) < 1e-5
    assert set(sd_grp.keys()) == set(sd_seq.keys())
    max_diff = max((sd_grp[k].float() - sd_seq[k].float()).abs().max().item() for k in sd_seq)
    assert max_diff < 1e-5


def test_qwen4_grouped_row_keys_export_unpack(tmp_path: Path) -> None:
    """Verify stacked [E, N] grouped export_fn._row_keys unpacks back to per-expert shard keys."""
    from pack_llama.polish.blocks import parse_trait_trunk_config
    from pack_llama.polish.blocks.trunk_builder import _build_trait_runner_from_shards

    ckpt = tmp_path / "rowkey_ckpt"
    ckpt.mkdir()
    k_dim, i_dim, n_exp = 128, 128, 2
    cfg = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "hidden_size": k_dim,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "hc_count": 2,
            "layer_types": ["linear_attention"],
            "head_dim": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "linear_conv_kernel_dim": 3,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "output_gate_type": "silu",
            "num_experts": n_exp,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": i_dim,
            "ple_layer_ids": [],
        },
    }
    (ckpt / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    p = "model.language_model"
    sd: dict[str, torch.Tensor] = {
        f"{p}.embed_tokens.weight": torch.randn((32, k_dim), dtype=torch.float16) * 0.05,
        "lm_head.weight": torch.randn((32, k_dim), dtype=torch.float16) * 0.05,
    }
    for site, comb in (
        (f"{p}.layers.0.attn_hyper_connection", True),
        (f"{p}.layers.0.mlp_hyper_connection", True),
        (f"{p}.hyper_connection_mixer", False),
    ):
        sd[f"{site}.hc_norm.weight"] = torch.zeros((2, k_dim), dtype=torch.bfloat16)
        sd[f"{site}.input_mix_weight_down.weight"] = torch.randn(
            (8, 2 * k_dim), dtype=torch.float16
        )
        sd[f"{site}.input_mix_weight_up.weight"] = torch.randn((2 * k_dim, 8), dtype=torch.float16)
        if comb:
            sd[f"{site}.block_inject_weight.weight"] = torch.randn(
                (2, 2 * k_dim), dtype=torch.float16
            )
    ak = f"{p}.layers.0.linear_attn"
    sd[f"{ak}.in_proj_qkv.weight"] = torch.randn((384, k_dim), dtype=torch.float16) * 0.05
    sd[f"{ak}.in_proj_z.weight"] = torch.randn((128, k_dim), dtype=torch.float16) * 0.05
    sd[f"{ak}.in_proj_b.weight"] = torch.randn((2, k_dim), dtype=torch.float16) * 0.05
    sd[f"{ak}.in_proj_a.weight"] = torch.randn((2, k_dim), dtype=torch.float16) * 0.05
    sd[f"{ak}.out_proj.weight"] = torch.randn((k_dim, 128), dtype=torch.float16) * 0.05
    sd[f"{ak}.conv1d.weight"] = torch.randn((384, 1, 3), dtype=torch.float16) * 0.05
    sd[f"{ak}.A_log"] = torch.full((2,), -1.0, dtype=torch.float32)
    sd[f"{ak}.dt_bias"] = torch.zeros((2,), dtype=torch.bfloat16)
    sd[f"{ak}.norm.weight"] = torch.ones((64,), dtype=torch.bfloat16)

    mk = f"{p}.layers.0.mlp"
    sd[f"{mk}.gate.weight"] = torch.randn((n_exp, k_dim), dtype=torch.float16) * 0.05
    for e_idx in range(n_exp):
        for p_name in ("gate_proj", "up_proj", "down_proj"):
            kp = f"{mk}.experts.{e_idx}.{p_name}"
            sd[f"{kp}.trellis"] = torch.zeros((k_dim // 16, i_dim // 16, 48), dtype=torch.int16)
            sd[f"{kp}.suh"] = torch.ones((k_dim,), dtype=torch.float16)
            sd[f"{kp}.svh"] = torch.full((i_dim,), float(e_idx + 1), dtype=torch.float16)
            sd[f"{kp}.mul1"] = torch.zeros((1,), dtype=torch.int16)
    save_file(sd, str(ckpt / "model.safetensors"))

    from pack_llama.core.contract import load_shard_map
    from pack_llama.polish.blocks import _FallbackCompressedLinear

    res_tuple = _build_trait_runner_from_shards(
        ckpt,
        parse_trait_trunk_config(cfg),
        load_shard_map(ckpt),
        torch.device("cpu"),
        compressed_linear_cls=_FallbackCompressedLinear,
        multi_gpu=False,
        use_grouped_moe=True,
    )
    assert len(res_tuple) == 8
    trainable = res_tuple[4]
    grouped_entries = [t for t in trainable if getattr(t[2], "_row_keys", None) is not None]
    assert len(grouped_entries) == 3
    for _key, _p, export_fn, _dt, is_rel, g_tag in grouped_entries:
        assert is_rel is True and g_tag == "expert"
        rk = export_fn._row_keys
        assert len(rk) == n_exp
        val = export_fn()
        assert tuple(val.shape) == (n_exp, i_dim)
        assert torch.allclose(val[0], torch.full((i_dim,), 1.0))
        assert torch.allclose(val[1], torch.full((i_dim,), 2.0))


def test_acceleration_status_doctor_and_pyproject_fast_extra(tmp_path: Path) -> None:
    status = polish_acceleration_status()
    expected_keys = {
        "exllamav3_ext",
        "reconstruct_had_batch",
        "hgemm_recon",
        "torch_grouped_mm",
        "triton",
        "fla_autograd",
    }
    assert set(status.keys()) == expected_keys
    assert all(isinstance(v, bool) for v in status.values())

    doc = run_doctor(tmp_path)
    assert "polish_acceleration" in doc
    assert doc["polish_acceleration"] == status

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    parsed = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    fast_deps = parsed["project"]["optional-dependencies"]["fast"]
    joined = " ".join(fast_deps)
    assert "triton" in joined
    assert "flash-linear-attention" in joined
    assert "einops" in joined
