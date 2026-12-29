"""Reference-oracle tests for stock exllamav3 contract, provenance, fusion guards, and shard patching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from pack_llama.core.contract import (
    GLIMMER_EOS_TOKEN_ID,
    METHOD_ID,
    allow_global_r1,
    assert_export_contract,
    check_glimmer_eos,
    inspect_model_topology,
    is_safe_new_bias_key,
    min_cal_seqlen,
    patch_tensor_in_place,
    validate_export_contract,
)


def _write_minimal_exl3_dir(
    root: Path,
    extra_tensors: dict[str, torch.Tensor] | None = None,
    qcfg_override: dict | None = None,
) -> Path:
    tensors: dict[str, torch.Tensor] = {
        "model.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 56), dtype=torch.int16),
        "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.self_attn.k_proj.trellis": torch.zeros((8, 4, 56), dtype=torch.int16),
        "model.layers.0.self_attn.k_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.k_proj.svh": torch.ones((64,), dtype=torch.float16),
        "model.layers.0.self_attn.k_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.self_attn.v_proj.trellis": torch.zeros((8, 4, 56), dtype=torch.int16),
        "model.layers.0.self_attn.v_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.v_proj.svh": torch.ones((64,), dtype=torch.float16),
        "model.layers.0.self_attn.v_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.mlp.gate_proj.trellis": torch.zeros((8, 16, 48), dtype=torch.int16),
        "model.layers.0.mlp.gate_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.mlp.gate_proj.svh": torch.ones((256,), dtype=torch.float16),
        "model.layers.0.mlp.gate_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.mlp.up_proj.trellis": torch.zeros((8, 16, 48), dtype=torch.int16),
        "model.layers.0.mlp.up_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.mlp.up_proj.svh": torch.ones((256,), dtype=torch.float16),
        "model.layers.0.mlp.up_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.mlp.down_proj.trellis": torch.zeros((16, 8, 56), dtype=torch.int16),
        "model.layers.0.mlp.down_proj.suh": torch.ones((256,), dtype=torch.float16),
        "model.layers.0.mlp.down_proj.svh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.mlp.down_proj.mul1": torch.tensor([1], dtype=torch.int32),
    }
    if extra_tensors:
        tensors.update(extra_tensors)
    save_file(tensors, str(root / "model.safetensors"))
    qcfg = (
        qcfg_override
        if qcfg_override is not None
        else {"quant_method": "exl3", "pack_llama_method": METHOD_ID}
    )
    (root / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    return root


def test_provenance_supports_pack_llama_v2_and_legacy_honkquant_v1(tmp_path: Path) -> None:
    assert METHOD_ID == "pack_llama_v3"

    # Default pack_llama_v2 write tag passes.
    _write_minimal_exl3_dir(
        tmp_path, qcfg_override={"quant_method": "exl3", "pack_llama_method": "pack_llama_v2"}
    )
    assert validate_export_contract(tmp_path) == []

    # Legacy honkquant_v1 read-compatibility passes.
    _write_minimal_exl3_dir(
        tmp_path, qcfg_override={"quant_method": "exl3", "honkquant_method": "honkquant_v1"}
    )
    assert validate_export_contract(tmp_path) == []

    # Unknown method tag fails provenance check.
    _write_minimal_exl3_dir(
        tmp_path, qcfg_override={"quant_method": "exl3", "pack_llama_method": "unknown_v0"}
    )
    errs = validate_export_contract(tmp_path)
    assert any("quantization_config.json method=" in e for e in errs)


def test_patch_tensor_in_place_preserves_siblings_and_header_cache_base(tmp_path: Path) -> None:
    shard = tmp_path / "weights.safetensors"
    orig_a = torch.arange(32, dtype=torch.float16)
    orig_b = torch.linspace(-2.0, 2.0, 64, dtype=torch.float16)
    orig_c = torch.arange(16, dtype=torch.int16)
    save_file({"a": orig_a, "b": orig_b, "c": orig_c}, str(shard))

    cache: dict = {}
    new_b = torch.full((64,), 3.5, dtype=torch.float16)
    patch_tensor_in_place(shard, "b", new_b, header_cache=cache)
    new_a = torch.full((32,), -1.25, dtype=torch.float16)
    patch_tensor_in_place(shard, "a", new_a, header_cache=cache)

    reloaded = load_file(str(shard))
    assert torch.equal(reloaded["a"], new_a)
    assert torch.equal(reloaded["b"], new_b)
    assert torch.equal(reloaded["c"], orig_c)


def test_patch_tensors_in_place_batched_preserves_siblings(tmp_path: Path) -> None:
    from pack_llama.core.contract import patch_tensors_in_place_batched

    shard = tmp_path / "batched.safetensors"
    orig_a = torch.arange(32, dtype=torch.float16)
    orig_b = torch.linspace(-2.0, 2.0, 64, dtype=torch.float16)
    orig_c = torch.arange(16, dtype=torch.int16)
    save_file({"a": orig_a, "b": orig_b, "c": orig_c}, str(shard))

    cache: dict = {}
    new_a = torch.full((32,), -2.5, dtype=torch.float16)
    new_b = torch.full((64,), 4.25, dtype=torch.float16)
    written = patch_tensors_in_place_batched(shard, {"a": new_a, "b": new_b}, header_cache=cache)
    assert written == 2
    assert shard in cache

    reloaded = load_file(str(shard))
    assert torch.equal(reloaded["a"], new_a)
    assert torch.equal(reloaded["b"], new_b)
    assert torch.equal(reloaded["c"], orig_c)
    assert patch_tensors_in_place_batched(shard, {}, header_cache=cache) == 0


def test_contract_passes_valid_mul1_checkpoint_with_safe_biases(tmp_path: Path) -> None:
    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.o_proj.bias": torch.zeros((128,), dtype=torch.float16),
            "model.layers.0.mlp.down_proj.bias": torch.zeros((128,), dtype=torch.float16),
        },
    )
    assert_export_contract(tmp_path)


def test_contract_rejects_dense_gate_up_mismatch_forbidden_bias_and_non_mul1(
    tmp_path: Path,
) -> None:
    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.q_proj.bias": torch.zeros((128,), dtype=torch.float16),
            "model.layers.0.mlp.gate_proj.mcg": torch.tensor([1], dtype=torch.int32),
            # Dense K_gate (3.0) != K_up (4.0) violates Issue #502 / MultiLinear lockstep.
            "model.layers.0.mlp.up_proj.trellis": torch.zeros((8, 16, 64), dtype=torch.int16),
        },
    )
    raw = load_file(str(tmp_path / "model.safetensors"))
    del raw["model.layers.0.mlp.gate_proj.mul1"]
    save_file(raw, str(tmp_path / "model.safetensors"))

    errs = validate_export_contract(tmp_path)
    assert any("q_proj.bias" in e for e in errs)
    assert any("gate_proj" in e and "mul1" in e for e in errs)
    assert any("Issue #502" in e for e in errs)
    with pytest.raises(RuntimeError):
        assert_export_contract(tmp_path)


def test_contract_allows_preexisting_base_bias_and_blocks_fp16_down_proj(tmp_path: Path) -> None:
    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.q_proj.bias": torch.zeros((128,), dtype=torch.float16),
        },
    )
    assert (
        validate_export_contract(
            tmp_path,
            base_bias_keys={"model.layers.0.self_attn.q_proj.bias"},
        )
        == []
    )

    raw = load_file(str(tmp_path / "model.safetensors"))
    for k in list(raw):
        if "mlp.down_proj." in k:
            del raw[k]
    raw["model.layers.0.mlp.down_proj.weight"] = torch.zeros((128, 256), dtype=torch.float16)
    save_file(raw, str(tmp_path / "model.safetensors"))
    errs = validate_export_contract(
        tmp_path, base_bias_keys={"model.layers.0.self_attn.q_proj.bias"}
    )
    assert any("BC_GatedMLP" in e for e in errs)


def test_topology_detection_glimmer_eos_200008_and_dflash2_r1_guard(tmp_path: Path) -> None:
    glimmer_cfg = {
        "architectures": ["MuseGlimmerForCausalLM"],
        "model_type": "glimmer",
        "num_hidden_layers": 52,
        "hidden_size": 5120,
        "intermediate_size": 14336,
        "vocab_size": 152064,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "nope_layer_interval": 4,
        "eos_token_id": [151645, GLIMMER_EOS_TOKEN_ID],
    }
    topo = inspect_model_topology(glimmer_cfg)
    assert topo.has_dflash2 is True
    assert allow_global_r1(topo) is False
    assert len(topo.nope_layers) == 13
    assert is_safe_new_bias_key("model.layers.0.self_attn.o_proj.bias") is True
    assert is_safe_new_bias_key("model.layers.0.mlp.experts.3.down_proj.bias") is False
    assert check_glimmer_eos(glimmer_cfg) is True
    assert check_glimmer_eos({"eos_token_id": 151645}) is False

    _write_minimal_exl3_dir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(glimmer_cfg), encoding="utf-8")
    assert validate_export_contract(tmp_path, topo=topo) == []

    bad_cfg = dict(glimmer_cfg, eos_token_id=151645)
    (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    errs = validate_export_contract(tmp_path, topo=topo)
    assert any("200008" in e for e in errs)


def test_nemochonk_and_qwen4_topology_and_qsa_k8_moe_contract_guards(tmp_path: Path) -> None:
    nemo_cfg = {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "vocab_size": 262144,
        "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128},
        "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "num_shared_experts": 1,
            "expert_hidden_dim": 4096,
        },
        "wide_residual_num_streams": 3,
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {"num_hidden_layers": 30},
    }
    topo = inspect_model_topology(nemo_cfg)
    assert topo.is_moe is True
    assert topo.num_experts == 512
    assert topo.num_kv_heads == 1
    assert topo.has_qsa_indexer is True
    assert topo.has_mhc is True
    assert topo.has_mtp is True
    assert topo.has_vision is True
    assert topo.activation_fn == "squared_relu"
    assert min_cal_seqlen(topo) == 4096

    # FP16 index_qk_proj and non-K=8 index_qk_proj must fail contract; K=8 must pass.
    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.index_qk_proj.weight": torch.zeros(
                (128, 128), dtype=torch.float16
            )
        },
    )
    errs_fp16 = validate_export_contract(tmp_path)
    assert any("CUDA graphs" in e for e in errs_fp16)

    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.index_qk_proj.trellis": torch.zeros(
                (8, 8, 96), dtype=torch.int16
            ),
            "model.layers.0.self_attn.index_qk_proj.suh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.self_attn.index_qk_proj.svh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.self_attn.index_qk_proj.mul1": torch.tensor([1], dtype=torch.int32),
        },
    )
    errs_non_k8 = validate_export_contract(tmp_path)
    assert any("index_qk_proj" in e and "K=8" in e for e in errs_non_k8)

    # Asymmetric MoE K_gate == K_up != K_down must pass; K_gate != K_up must fail.
    _write_minimal_exl3_dir(
        tmp_path,
        extra_tensors={
            "model.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 128), dtype=torch.int16),
            "model.layers.0.self_attn.k_proj.trellis": torch.zeros((8, 8, 128), dtype=torch.int16),
            "model.layers.0.self_attn.v_proj.trellis": torch.zeros((8, 8, 128), dtype=torch.int16),
            "model.layers.0.self_attn.indexer.index_qk_proj.trellis": torch.zeros(
                (8, 8, 128), dtype=torch.int16
            ),
            "model.layers.0.self_attn.indexer.index_qk_proj.suh": torch.ones(
                (128,), dtype=torch.float16
            ),
            "model.layers.0.self_attn.indexer.index_qk_proj.svh": torch.ones(
                (128,), dtype=torch.float16
            ),
            "model.layers.0.self_attn.indexer.index_qk_proj.mul1": torch.tensor(
                [1], dtype=torch.int32
            ),
            "model.layers.0.mlp.experts.0.gate_proj.trellis": torch.zeros(
                (8, 8, 32), dtype=torch.int16
            ),
            "model.layers.0.mlp.experts.0.gate_proj.suh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.gate_proj.svh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.gate_proj.mul1": torch.tensor([1], dtype=torch.int32),
            "model.layers.0.mlp.experts.0.up_proj.trellis": torch.zeros(
                (8, 8, 32), dtype=torch.int16
            ),
            "model.layers.0.mlp.experts.0.up_proj.suh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.up_proj.svh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.up_proj.mul1": torch.tensor([1], dtype=torch.int32),
            "model.layers.0.mlp.experts.0.down_proj.trellis": torch.zeros(
                (8, 8, 48), dtype=torch.int16
            ),
            "model.layers.0.mlp.experts.0.down_proj.suh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.down_proj.svh": torch.ones((128,), dtype=torch.float16),
            "model.layers.0.mlp.experts.0.down_proj.mul1": torch.tensor([1], dtype=torch.int32),
        },
    )
    assert validate_export_contract(tmp_path) == []

    # Non-8 index_qk_proj must fail sparse-indexer collapse guard.
    raw = load_file(str(tmp_path / "model.safetensors"))
    raw["model.layers.0.self_attn.indexer.index_qk_proj.trellis"] = torch.zeros(
        (8, 8, 96), dtype=torch.int16
    )
    save_file(raw, str(tmp_path / "model.safetensors"))
    assert any("must be K=8 EXL3" in e for e in validate_export_contract(tmp_path))

    # K=8 index_qk_proj paired with lower q/k/v bitrates is valid (exllamav3 falls back cleanly).
    raw["model.layers.0.self_attn.indexer.index_qk_proj.trellis"] = torch.zeros(
        (8, 8, 128), dtype=torch.int16
    )
    for qkv_leaf in ("q_proj", "k_proj", "v_proj"):
        raw[f"model.layers.0.self_attn.{qkv_leaf}.trellis"] = torch.zeros(
            (8, 8, 96), dtype=torch.int16
        )
    save_file(raw, str(tmp_path / "model.safetensors"))
    assert validate_export_contract(tmp_path) == []

    # Restore q/k/v to K=8 for subsequent checks.
    for qkv_leaf in ("q_proj", "k_proj", "v_proj"):
        raw[f"model.layers.0.self_attn.{qkv_leaf}.trellis"] = torch.zeros(
            (8, 8, 128), dtype=torch.int16
        )
    raw["model.layers.0.mlp.experts.0.up_proj.trellis"] = torch.zeros((8, 8, 48), dtype=torch.int16)
    save_file(raw, str(tmp_path / "model.safetensors"))
    errs_moe = validate_export_contract(tmp_path)
    assert any("gate_proj vs up_proj" in e for e in errs_moe)

    # Paired synthesized intermediate + output bias on the same block triggers CUDA-graph OOB guard.
    raw["model.layers.0.mlp.experts.0.up_proj.trellis"] = torch.zeros((8, 8, 32), dtype=torch.int16)
    raw["model.layers.0.self_attn.q_proj.bias"] = torch.zeros((128,), dtype=torch.float16)
    raw["model.layers.0.self_attn.o_proj.bias"] = torch.zeros((128,), dtype=torch.float16)
    save_file(raw, str(tmp_path / "model.safetensors"))
    errs_oob = validate_export_contract(tmp_path)
    assert any("CUDA-graph OOB" in e for e in errs_oob)


def test_contract_dflash_draft_topology_r1_guard_and_glimmer_assistant(tmp_path: Path) -> None:
    from pack_llama.core.contract import allow_global_r1, inspect_model_topology

    for arch, exp_ver in (
        ("DFlashDraftModel", 1),
        ("DFlash2DraftModel", 2),
        ("DFlashLagunaForCausalLM", 1),
        ("MuseGlimmerAssistantModel", 1),
    ):
        topo = inspect_model_topology(
            {
                "architectures": [arch],
                "num_hidden_layers": 5,
                "hidden_size": 256,
                "vocab_size": 1024,
                "target_layer_ids": [1, 2],
            }
        )
        assert (topo.is_dflash_draft, topo.dflash_version, topo.has_dflash2) == (
            True,
            exp_ver,
            False,
        )
        assert allow_global_r1(topo) is False

    # Anonymous directory checkpoint with fc.weight + target_layer_ids.
    anon_dir = tmp_path / "anon_draft"
    anon_dir.mkdir()
    (anon_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["AnonDraft"],
                "num_hidden_layers": 5,
                "hidden_size": 128,
                "vocab_size": 1024,
                "target_layer_ids": [0, 1],
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {"fc.weight": torch.zeros((128, 256), dtype=torch.float16)},
        str(anon_dir / "model.safetensors"),
    )
    anon_topo = inspect_model_topology(anon_dir)
    assert (anon_topo.is_dflash_draft, anon_topo.dflash_version, anon_topo.has_dflash2) == (
        True,
        1,
        False,
    )
    assert allow_global_r1(anon_topo) is False

    # MuseGlimmerAssistantModel must not fail target Glimmer EOS 200008 check.
    asst_dir = tmp_path / "glimmer_asst"
    asst_dir.mkdir()
    _write_minimal_exl3_dir(asst_dir)
    (asst_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MuseGlimmerAssistantModel"],
                "model_type": "muse_glimmer_assistant",
                "num_hidden_layers": 5,
                "hidden_size": 128,
                "vocab_size": 1024,
                "target_layer_ids": [3, 7],
            }
        ),
        encoding="utf-8",
    )
    asst_topo = inspect_model_topology(asst_dir)
    assert validate_export_contract(asst_dir, topo=asst_topo) == []

    # spinquant_r1_applied=True must still be rejected on DFlash drafts.
    qcfg_path = asst_dir / "quantization_config.json"
    qcfg = json.loads(qcfg_path.read_text(encoding="utf-8"))
    qcfg["spinquant_r1_applied"] = True
    qcfg_path.write_text(json.dumps(qcfg), encoding="utf-8")
    assert any(
        "spinquant_r1_applied" in e for e in validate_export_contract(asst_dir, topo=asst_topo)
    )


def test_read_safetensors_header_cap_and_polish_auto_policy(tmp_path: Path) -> None:
    import struct

    import pytest

    from pack_llama.core.contract import read_safetensors_header
    from pack_llama.core.specs import resolve_polish_auto_action
    from pack_llama.core.traits import MAX_SAFETENSORS_HEADER_BYTES

    bad = tmp_path / "oversized.safetensors"
    bad.write_bytes(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds limit"):
        read_safetensors_header(bad)

    assert resolve_polish_auto_action(3.0, gpu_only_fits=True, stage5_mode="full") == (
        "full",
        "auto_stage5_le_4.2bpw",
    )
    assert resolve_polish_auto_action(
        3.0, gpu_only_fits=False, compressed_exl3_fits=True, stage5_mode="full"
    ) == (
        "full",
        "auto_stage5_le_4.2bpw",
    )
    assert resolve_polish_auto_action(3.0, gpu_only_fits=False, stage5_mode="full") == (
        "ridge",
        "auto_ridge_vram_fallback",
    )
    assert resolve_polish_auto_action(4.4, gpu_only_fits=True, stage5_mode="full") == (
        "ridge",
        "auto_ridge_lt_4.6bpw",
    )
    assert resolve_polish_auto_action(4.6, gpu_only_fits=True, stage5_mode="full") == (
        "off",
        "auto_off_ge_4.6bpw",
    )


def test_stamp_provenance_schema_v2(tmp_path: Path) -> None:
    from pack_llama.core.contract import stamp_provenance

    cfg_a = {"b": 2, "a": 1}
    cfg_b = {"a": 1, "b": 2}
    p1 = stamp_provenance(tmp_path, config=cfg_a, extra={"target_bpw": 3.5})
    data1 = json.loads(p1.read_text(encoding="utf-8"))
    assert data1["schema_version"] == 2
    assert data1["pack_llama_method"] == METHOD_ID
    assert data1["quant_method"] == "exl3"
    assert data1["target_bpw"] == 3.5
    for key in (
        "package_version",
        "git_sha",
        "exllamav3_version",
        "torch_version",
        "cuda_version",
        "hardware",
        "config_digest",
        "created_at_utc",
    ):
        assert key in data1
    assert isinstance(data1["hardware"], dict)
    assert isinstance(data1["config_digest"], str) and len(data1["config_digest"]) == 64

    p2 = stamp_provenance(tmp_path, config=cfg_b)
    data2 = json.loads(p2.read_text(encoding="utf-8"))
    assert data2["config_digest"] == data1["config_digest"]


def test_hot_patch_mtp_tensors_strips_multiple_shards_rebuilds_index_and_rolls_back(
    tmp_path: Path,
) -> None:
    from pack_llama.core.contract import hot_patch_mtp_tensors, rollback_mtp_hot_patch
    from pack_llama.core.traits import read_safetensors_header

    qdir = tmp_path / "quant"
    qdir.mkdir()
    bdir = tmp_path / "backup"

    shard1_tensors = {
        "model.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 56), dtype=torch.int16),
        "model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "mtp.fc_hidden.weight": torch.full((16, 16), 1.0, dtype=torch.bfloat16),
    }
    shard2_tensors = {
        "model.layers.0.self_attn.k_proj.trellis": torch.zeros((8, 4, 56), dtype=torch.int16),
        "model.layers.0.self_attn.k_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.k_proj.svh": torch.ones((64,), dtype=torch.float16),
        "model.layers.0.self_attn.k_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.layers.0.self_attn.v_proj.trellis": torch.zeros((8, 4, 56), dtype=torch.int16),
        "model.layers.0.self_attn.v_proj.suh": torch.ones((128,), dtype=torch.float16),
        "model.layers.0.self_attn.v_proj.svh": torch.ones((64,), dtype=torch.float16),
        "model.layers.0.self_attn.v_proj.mul1": torch.tensor([1], dtype=torch.int32),
        "model.mtp.legacy.weight": torch.zeros((8, 8), dtype=torch.bfloat16),
        "model.dfly_layers.eh_proj.weight": torch.zeros((8, 8), dtype=torch.bfloat16),
    }
    shard3_mtp_only = {
        "mtp.old_only.weight": torch.zeros((8, 8), dtype=torch.bfloat16),
    }
    save_file(shard1_tensors, str(qdir / "model-00001-of-00003.safetensors"))
    save_file(shard2_tensors, str(qdir / "model-00002-of-00003.safetensors"))
    save_file(shard3_mtp_only, str(qdir / "model-00003-of-00003.safetensors"))

    cfg_orig = {
        "model_type": "qwen4_exp",
        "quantization_config": {"quant_method": "exl3", "mtp_bits": 3.0},
    }
    qcfg_orig = {
        "quant_method": "exl3",
        "pack_llama_method": METHOD_ID,
        "mtp_bits": 3.0,
    }
    (qdir / "config.json").write_text(json.dumps(cfg_orig), encoding="utf-8")
    (qdir / "quantization_config.json").write_text(json.dumps(qcfg_orig), encoding="utf-8")
    orig_cfg_bytes = (qdir / "config.json").read_bytes()
    orig_qcfg_bytes = (qdir / "quantization_config.json").read_bytes()

    new_mtp = {
        "mtp.fc_hidden.weight": torch.full((16, 16), 2.0, dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.trellis": torch.zeros((8, 8, 128), dtype=torch.int16),
        "mtp.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16),
        "mtp.layers.0.self_attn.q_proj.svh": torch.ones((128,), dtype=torch.float16),
        "mtp.layers.0.self_attn.q_proj.mul1": torch.tensor([1], dtype=torch.int32),
    }
    res = hot_patch_mtp_tensors(
        qdir,
        new_mtp,
        mtp_bits="role_a8_s8_e2.5_3.0",
        backup_dir=bdir,
    )
    assert res["stripped_old_keys"] == 4
    assert res["removed_shards"] == ["model-00003-of-00003.safetensors"]
    assert not (qdir / "model-00003-of-00003.safetensors").exists()
    assert (qdir / "mtp.safetensors").is_file()

    # Verify zero duplicate keys across all shards and exact index regeneration.
    seen_keys: dict[str, str] = {}
    expected_total_bytes = 0
    for shard in sorted(qdir.glob("*.safetensors")):
        hdr, _ = read_safetensors_header(shard)
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            assert k not in seen_keys, f"duplicate key {k} in {shard.name} and {seen_keys[k]}"
            seen_keys[k] = shard.name
            start, end = meta["data_offsets"]
            expected_total_bytes += int(end) - int(start)

    assert "mtp.old_only.weight" not in seen_keys
    assert "model.mtp.legacy.weight" not in seen_keys
    assert "model.dfly_layers.eh_proj.weight" not in seen_keys
    assert seen_keys["mtp.fc_hidden.weight"] == "mtp.safetensors"

    idx = json.loads((qdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx["weight_map"] == seen_keys
    assert idx["metadata"]["total_size"] == expected_total_bytes

    cfg_after = json.loads((qdir / "config.json").read_text(encoding="utf-8"))
    qcfg_after = json.loads((qdir / "quantization_config.json").read_text(encoding="utf-8"))
    assert cfg_after["quantization_config"]["mtp_bits"] == "role_a8_s8_e2.5_3.0"
    assert qcfg_after["mtp_bits"] == "role_a8_s8_e2.5_3.0"
    assert qcfg_after["pack_llama_method"] == METHOD_ID
    assert_export_contract(qdir)

    # Verify full rollback restores original shards and configs and deletes new mtp.safetensors.
    rb = rollback_mtp_hot_patch(qdir, bdir)
    assert "mtp.safetensors" in rb["removed_files"]
    assert not (qdir / "mtp.safetensors").exists()
    assert (qdir / "model-00003-of-00003.safetensors").is_file()
    assert (qdir / "config.json").read_bytes() == orig_cfg_bytes
    assert (qdir / "quantization_config.json").read_bytes() == orig_qcfg_bytes
    s1_restored = load_file(str(qdir / "model-00001-of-00003.safetensors"))
    assert torch.equal(s1_restored["mtp.fc_hidden.weight"], shard1_tensors["mtp.fc_hidden.weight"])


def test_hot_patch_mtp_tensors_rejects_non_mtp_collision(tmp_path: Path) -> None:
    from pack_llama.core.contract import hot_patch_mtp_tensors

    qdir = _write_minimal_exl3_dir(tmp_path)
    with pytest.raises(ValueError, match="collide with non-MTP"):
        hot_patch_mtp_tensors(
            qdir,
            {"model.layers.0.self_attn.q_proj.suh": torch.ones((128,), dtype=torch.float16)},
            mtp_bits=8,
        )
    assert not (qdir / "mtp.safetensors").exists()
