"""Offline CPU tests for Phase-4 Stage-5 polish helpers, OnQ gating, and DAG acyclicity."""

from __future__ import annotations

import ast
import inspect
import json
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

import pack_llama.calibration as calibrate_mod
from pack_llama.polish import (
    cap_batches_for_oom,
    check_onq_rollback_gate,
    chunked_skewed_fkl,
    compute_loop_rate_16gram,
    compute_onq_dynamic_kl,
    greedy_loop_rate_from_hidden,
    has_16gram_loop,
    load_cal_token_weights,
    onq_loss_from_hidden,
    resolve_auto_polish_row_weights,
    resolve_onq_fraction,
    resolve_teacher_cache_path,
    run_exl3_torch_polish,
    run_trait_trunk_polish,
    weighted_chunked_skewed_fkl,
)
from pack_llama.polish import trunk_engine as engine_mod

POLISH_DIR = Path(__file__).resolve().parents[1] / "src" / "pack_llama" / "polish"


def _extract_imports(py_file: Path) -> tuple[set[str], set[str]]:
    """Return (top_level_pack_llama_targets, intra_polish_targets) from AST."""
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    top_targets: set[str] = set()
    intra_targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "pack_llama" and len(parts) >= 2:
                    top_targets.add(parts[1])
                    if parts[1] == "polish" and len(parts) >= 3:
                        intra_targets.add(parts[2])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod:
                parts = mod.split(".")
                if parts[0] == "pack_llama" and len(parts) >= 2:
                    top_targets.add(parts[1])
                    if parts[1] == "polish" and len(parts) >= 3:
                        intra_targets.add(parts[2])
            elif node.level == 1:
                if mod:
                    intra_targets.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            intra_targets.add(alias.name.split(".")[0])
            elif node.level == 2:
                if mod:
                    top_targets.add(mod.split(".")[0])
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            top_targets.add(alias.name.split(".")[0])
    return top_targets, intra_targets


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.get(u, ())):
            if v == u:
                return [u, u]
            st = state.get(v, 0)
            if st == 1:
                return [*stack[stack.index(v) :], v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[u] = 2
        return None

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            cyc = dfs(node)
            if cyc is not None:
                return cyc
    return None


def test_load_cal_token_weights_safetensors_pt_and_fallbacks(tmp_path: Path) -> None:
    assert load_cal_token_weights(None, 2) is None
    assert load_cal_token_weights(tmp_path / "missing.safetensors", 2) is None
    assert load_cal_token_weights(tmp_path / "missing.safetensors", 0) is None

    # Missing token_weights key returns None.
    no_w = tmp_path / "no_weights.safetensors"
    save_file({"input_ids": torch.zeros((2, 6), dtype=torch.int32)}, str(no_w))
    assert load_cal_token_weights(no_w, 2) is None

    # Corrupt file returns None cleanly.
    bad = tmp_path / "corrupt.safetensors"
    bad.write_bytes(b"corrupt-bytes")
    assert load_cal_token_weights(bad, 2) is None

    # Safetensors with lengths, max_cols, and non-finite/negative sanitization.
    cal_st = tmp_path / "cal.safetensors"
    tw = torch.tensor(
        [
            [1.0, 4.0, float("nan"), -2.0, 3.0, 5.0],
            [0.1, 0.2, float("inf"), 2.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    save_file(
        {
            "input_ids": torch.zeros((3, 6), dtype=torch.int32),
            "lengths": torch.tensor([5, 3, 6], dtype=torch.int32),
            "token_weights": tw,
        },
        str(cal_st),
    )
    loaded = load_cal_token_weights(cal_st, num_rows=2, max_cols=4)
    assert loaded is not None and len(loaded) == 2
    assert loaded[0].dtype == torch.float32
    assert torch.allclose(loaded[0], torch.tensor([1.0, 4.0, 1.0, 0.0]))
    assert torch.allclose(loaded[1], torch.tensor([0.1, 0.2, 1.0]))

    # .pt payload with list of variable-length tensors.
    cal_pt = tmp_path / "cal.pt"
    torch.save(
        {
            "token_weights": [
                torch.tensor([1.0, 2.0, 4.0]),
                torch.tensor([0.5, 1.5]),
            ]
        },
        str(cal_pt),
    )
    loaded_pt = load_cal_token_weights(cal_pt, num_rows=2, max_cols=2)
    assert loaded_pt is not None and len(loaded_pt) == 2
    assert torch.allclose(loaded_pt[0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(loaded_pt[1], torch.tensor([0.5, 1.5]))


def test_resolve_auto_polish_row_weights_calls_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[dict[str, float], dict[str, float]]] = []
    orig_solver = calibrate_mod.solve_polish_cal_mix

    def _spy(
        pool_kl_gaps: dict[str, float],
        prior_weights: dict[str, float],
        **kwargs: Any,
    ) -> dict[str, float]:
        calls.append((dict(pool_kl_gaps), dict(prior_weights)))
        return orig_solver(pool_kl_gaps, prior_weights, **kwargs)

    monkeypatch.setattr(calibrate_mod, "solve_polish_cal_mix", _spy)

    empty_w, empty_mix = resolve_auto_polish_row_weights({}, [])
    assert empty_w.numel() == 0 and empty_mix == {}
    assert calls == []

    labels = ["web_prose", "web_prose", "code", "math_think"]
    gaps = {"web_prose": 0.05, "code": 0.20, "math_think": 0.60}
    row_w, mix_w = resolve_auto_polish_row_weights(gaps, labels)

    assert len(calls) == 1
    assert calls[0][0] == gaps
    assert abs(sum(calls[0][1].values()) - 1.0) < 1e-6
    assert row_w.shape == (len(labels),)
    assert row_w.dtype == torch.float32
    assert torch.isfinite(row_w).all()
    assert abs(float(row_w.mean().item()) - 1.0) < 1e-5
    # Higher KL gap pool (math_think) receives strictly higher per-row weight than web_prose.
    assert float(row_w[3].item()) > float(row_w[0].item())
    assert abs(sum(mix_w.values()) - 1.0) < 1e-4

    # Explicit prior_weights are forwarded verbatim.
    custom_prior = {"web_prose": 0.5, "code": 0.3, "math_think": 0.2}
    resolve_auto_polish_row_weights(gaps, labels, prior_weights=custom_prior)
    assert calls[-1][1] == custom_prior


def test_resolve_onq_fraction_thresholds_and_disable() -> None:
    assert resolve_onq_fraction(2.0) == pytest.approx(0.30)
    assert resolve_onq_fraction(2.5) == pytest.approx(0.30)
    assert resolve_onq_fraction(3.0) == pytest.approx(0.30)
    assert resolve_onq_fraction(3.01) == pytest.approx(0.0)
    assert resolve_onq_fraction(3.5) == pytest.approx(0.0)
    assert resolve_onq_fraction(4.0) == pytest.approx(0.0)
    # Explicit override works above threshold.
    assert resolve_onq_fraction(4.0, polish_onpolicy_frac=0.25) == pytest.approx(0.25)
    assert resolve_onq_fraction(2.5, polish_onpolicy_frac=0.0) == pytest.approx(0.0)
    # disable_onq always wins.
    assert resolve_onq_fraction(2.5, disable_onq=True) == pytest.approx(0.0)
    assert resolve_onq_fraction(2.5, polish_onpolicy_frac=0.45, disable_onq=True) == pytest.approx(
        0.0
    )
    with pytest.raises(ValueError, match="polish_onpolicy_frac"):
        resolve_onq_fraction(2.5, polish_onpolicy_frac=1.5)
    with pytest.raises(ValueError, match="polish_onpolicy_frac"):
        resolve_onq_fraction(2.5, polish_onpolicy_frac=-0.1)


def test_compute_onq_dynamic_kl_finite_nonneg_and_grad_flow() -> None:
    torch.manual_seed(7)
    t_logits = torch.randn(2, 8, 32, requires_grad=True)
    s_logits = torch.randn(2, 8, 32, requires_grad=True)

    loss = compute_onq_dynamic_kl(t_logits, s_logits, skew_alpha=0.1)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0

    loss.backward()
    assert s_logits.grad is not None
    assert torch.isfinite(s_logits.grad).all()
    assert float(s_logits.grad.abs().sum().item()) > 0.0
    # Teacher logits must remain detached from autograd graph.
    assert t_logits.grad is None

    # Exact zero when teacher == student.
    same = torch.randn(4, 16)
    zero_skew = compute_onq_dynamic_kl(same, same.clone(), skew_alpha=0.1)
    zero_fkl = compute_onq_dynamic_kl(same, same.clone(), skew_alpha=0.0)
    assert float(zero_skew.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(zero_fkl.item()) == pytest.approx(0.0, abs=1e-6)

    with pytest.raises(ValueError, match="shape"):
        compute_onq_dynamic_kl(torch.randn(2, 4), torch.randn(2, 5))


def test_check_onq_rollback_gate() -> None:
    ok, msg = check_onq_rollback_gate(
        val_kld_before=0.10,
        val_kld_after=0.09,
        loop_rate_before=0.02,
        loop_rate_after=0.01,
    )
    assert ok and "accepted" in msg

    # Equal metrics do not trigger regression rejection.
    ok_eq, _ = check_onq_rollback_gate(
        val_kld_before=0.10,
        val_kld_after=0.10,
        loop_rate_before=0.02,
        loop_rate_after=0.02,
    )
    assert ok_eq

    # Val KLD regression rejected even if loop rate improves.
    ok_kl, msg_kl = check_onq_rollback_gate(
        val_kld_before=0.10,
        val_kld_after=0.105,
        loop_rate_before=0.05,
        loop_rate_after=0.01,
    )
    assert not ok_kl and "KLD regressed" in msg_kl

    # Loop-rate increase rejected even if val KLD improves strongly.
    ok_loop, msg_loop = check_onq_rollback_gate(
        val_kld_before=0.10,
        val_kld_after=0.05,
        loop_rate_before=0.01,
        loop_rate_after=0.02,
    )
    assert not ok_loop and "loop rate increased" in msg_loop

    # Non-finite metric rejected.
    ok_nan, msg_nan = check_onq_rollback_gate(
        val_kld_before=0.10,
        val_kld_after=float("nan"),
        loop_rate_before=0.0,
        loop_rate_after=0.0,
    )
    assert not ok_nan and "non-finite" in msg_nan


def test_weighted_chunked_skewed_fkl_matches_unweighted_and_masks() -> None:
    torch.manual_seed(11)
    h_s1 = torch.randn(2, 6, 8, requires_grad=True)
    h_s2 = h_s1.detach().clone().requires_grad_(True)
    h_t = torch.randn(2, 6, 8)
    w_head = torch.randn(32, 8)

    loss_ref = chunked_skewed_fkl(
        h_s1,
        h_t,
        w_head,
        alpha=0.1,
        chunk_size=12,
        output_multiplier=1.2,
        final_logit_softcapping=15.0,
        huber_delta=0.5,
        conf_gamma=0.5,
    )
    ones = torch.ones(12, dtype=torch.float32)
    loss_wt = weighted_chunked_skewed_fkl(
        h_s2,
        h_t,
        w_head,
        ones,
        alpha=0.1,
        chunk_size=12,
        output_multiplier=1.2,
        final_logit_softcapping=15.0,
        huber_delta=0.5,
        conf_gamma=0.5,
    )
    loss_ref.backward()
    loss_wt.backward()
    assert torch.allclose(loss_ref, loss_wt, atol=1e-6, rtol=1e-5)
    assert h_s1.grad is not None and h_s2.grad is not None
    assert torch.allclose(h_s1.grad, h_s2.grad, atol=1e-6, rtol=1e-5)

    # Zero weight on all tokens except index 0 zeroes gradient elsewhere.
    h_s3 = h_s1.detach().clone().requires_grad_(True)
    mask = torch.zeros(12, dtype=torch.float32)
    mask[0] = 5.0
    loss_m = weighted_chunked_skewed_fkl(h_s3, h_t, w_head, mask, alpha=0.1, chunk_size=16)
    loss_m.backward()
    assert h_s3.grad is not None
    assert float(h_s3.grad.reshape(-1, 8)[0].abs().sum().item()) > 0.0
    assert float(h_s3.grad.reshape(-1, 8)[1:].abs().sum().item()) == 0.0

    # onq_loss_from_hidden stays finite, non-negative, and differentiable.
    h_s4 = h_s1.detach().clone().requires_grad_(True)
    onq_l = onq_loss_from_hidden(h_s4, h_t, w_head, onq_frac=0.30, skew_alpha=0.1)
    assert torch.isfinite(onq_l) and float(onq_l.item()) >= 0.0
    onq_l.backward()
    assert h_s4.grad is not None and float(h_s4.grad.abs().sum().item()) > 0.0


def test_loop_detection_and_oom_row_capping() -> None:
    pattern = list(range(16))
    assert has_16gram_loop(pattern * 4)
    assert not has_16gram_loop(pattern * 3)
    assert not has_16gram_loop(list(range(100)))
    assert compute_loop_rate_16gram([pattern * 4, list(range(80))]) == pytest.approx(0.5)

    # Chunked greedy loop rate from hidden states.
    w_head = torch.eye(16, dtype=torch.float32)
    # Build hidden sequence that deterministically selects token 0 for 64 steps -> 16-gram loop.
    h_loop = torch.zeros(1, 64, 16)
    h_loop[:, :, 0] = 10.0
    assert greedy_loop_rate_from_hidden([h_loop], w_head, chunk_size=4) == pytest.approx(1.0)

    # OOM capping trims >4096 rows cleanly under 50/40/10 schedule and aligns weights/teacher.
    logs: list[str] = []
    batches = [torch.zeros(1, 6000, dtype=torch.long) for _ in range(4)]
    weights = [torch.ones(6000) for _ in range(4)]
    teachers = [torch.zeros(1, 6000, 8) for _ in range(4)]
    capped_b, capped_w, capped_t, n_cap = cap_batches_for_oom(
        batches,
        max_seq_len=4096,
        token_weights=weights,
        teacher_hiddens=teachers,
        log_fn=logs.append,
    )
    assert n_cap == 4
    assert all(int(b.shape[-1]) <= 4096 for b in capped_b)
    assert any(int(b.shape[-1]) == 2048 for b in capped_b)
    assert capped_w is not None and capped_t is not None
    for b, w, t in zip(capped_b, capped_w, capped_t, strict=True):
        assert w.shape[0] == b.shape[-1]
        assert t.shape[1] == b.shape[-1]
    assert logs and "50/40/10" in logs[0]


class _CudaHeadStub(torch.Tensor):
    """CPU tensor that claims CUDA residency until moved with .cpu()."""

    is_cuda = True  # type: ignore[assignment]

    def cpu(self, *_a: Any, **_kw: Any) -> torch.Tensor:
        return self.as_subclass(torch.Tensor)


class _TinyTrunk(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Identity()])
        self.emb = torch.nn.Embedding(16, 4)
        self.svh = torch.nn.Parameter(torch.full((4,), 0.9))

    def gradient_checkpointing_enable(self, **_kw: Any) -> None:
        return None

    def forward(self, input_ids: torch.Tensor, **_kw: Any) -> Any:
        return types.SimpleNamespace(hidden_states=[self.emb(input_ids) * self.svh])


@pytest.mark.parametrize("n_oom", [0, 4])
def test_stage5_oom_ladder_is_logged_and_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    n_oom: int,
) -> None:
    torch.manual_seed(3)
    (tmp_path / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    save_file({"proj.svh": torch.ones(4)}, str(tmp_path / "model.safetensors"))
    monkeypatch.setenv("PACK_LLAMA_STAGE5_CKPT_STRIDE", "2")
    monkeypatch.delenv("PACK_LLAMA_STAGE5_MBS", raising=False)

    trunk = _TinyTrunk()
    train = [torch.randint(0, 16, (1, n)) for n in (3000, 3000, 1200)]
    val = [torch.randint(0, 16, (1, 8))]
    with torch.no_grad():
        prep = {
            "train_batches": train,
            "eff_token_weights_in": None,
            "eff_row_pool_labels": None,
            "teacher_train": [trunk.emb(b) for b in train],
            "teacher_val": [trunk.emb(b) for b in val],
            "lm_head_w": torch.randn(16, 4).as_subclass(_CudaHeadStub),
            "eff_out_mult": 1.0,
            "eff_softcap": 0.0,
            "teacher": trunk,
            "reused_quant_skeleton": False,
        }
    monkeypatch.setattr(engine_mod, "prepare_teacher_and_cache", lambda **_kw: prep)
    trainable = [("proj.svh", trunk.svh, lambda: trunk.svh, torch.float32, True, 3.0, None)]
    monkeypatch.setattr(engine_mod, "apply_exl3_decoder_surgery", lambda **_kw: (trainable, 0))

    calls = {"n": 0}
    real_build = engine_mod.build_bucket_micro_batch

    def _build(*a: Any, **kw: Any) -> Any:
        calls["n"] += 1
        if calls["n"] <= n_oom:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real_build(*a, **kw)

    monkeypatch.setattr(engine_mod, "build_bucket_micro_batch", _build)
    res = run_exl3_torch_polish(
        tmp_path,
        tmp_path,
        bits=3.0,
        train_batches=train,
        val_batches=val,
        steps=2,
        grad_accum=3,
        micro_batch_size=2,
        ulp_snap=False,
        disable_onq=True,
        device="cpu",
    )
    assert res["applied"] is True
    assert res["steps"] == 2
    prefix = "[pack-llama] stage5 OOM ladder: "
    lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.startswith(prefix)]
    receipt_keys = (
        "oom_ladder",
        "final_mbs",
        "final_ckpt_stride",
        "final_max_row_len",
        "final_row_len_hist",
        "lm_head_device",
        "oom_capped_rows",
    )
    receipt = json.loads(json.dumps({k: res[k] for k in receipt_keys}))
    if n_oom == 0:
        assert lines == []
        assert receipt == {
            "oom_ladder": [],
            "final_mbs": 2,
            "final_ckpt_stride": 2,
            "final_max_row_len": 3000,
            "final_row_len_hist": {"1200": 1, "3000": 2},
            "lm_head_device": "cpu",
            "oom_capped_rows": 0,
        }
        return
    assert lines == [
        f"{prefix}step=1 ckpt_stride 2->1 (ckpt_stride=1 mbs=2 lm_head=cpu max_row_len=3000)",
        f"{prefix}step=1 mbs 2->1 (ckpt_stride=1 mbs=1 lm_head=cpu max_row_len=3000)",
        f"{prefix}step=1 lm_head to cpu (ckpt_stride=1 mbs=1 lm_head=cpu max_row_len=3000)",
        f"{prefix}step=1 row cap 1500 on 2 rows (ckpt_stride=1 mbs=1 lm_head=cpu max_row_len=1500)",
    ]
    assert receipt == {
        "oom_ladder": [
            "step=1 ckpt_stride 2->1",
            "step=1 mbs 2->1",
            "step=1 lm_head to cpu",
            "step=1 row cap 1500 on 2 rows",
        ],
        "final_mbs": 1,
        "final_ckpt_stride": 1,
        "final_max_row_len": 1500,
        "final_row_len_hist": {"1200": 1, "1500": 2},
        "lm_head_device": "cpu",
        "oom_capped_rows": 2,
    }


def test_phase4_polish_entrypoints_preserve_kwargs_and_exports() -> None:
    expected_kwargs = {
        "token_weights",
        "cal_data_path",
        "row_pool_labels",
        "auto_polish_mix",
        "polish_onpolicy_frac",
        "disable_onq",
    }
    s5_params = set(inspect.signature(run_exl3_torch_polish).parameters)
    q4_params = set(inspect.signature(run_trait_trunk_polish).parameters)
    assert expected_kwargs <= s5_params
    assert expected_kwargs <= q4_params
    assert callable(resolve_teacher_cache_path)


def test_polish_subpackage_dag_acyclicity_and_tier_purity() -> None:
    py_files = sorted(p for p in POLISH_DIR.glob("*.py") if p.name != "__init__.py")
    names = {p.stem for p in py_files}
    graph: dict[str, set[str]] = {}
    for py_file in py_files:
        top_targets, intra_targets = _extract_imports(py_file)
        # Tier-3 polish/* must never import Tier-4 verify or bench.
        forbidden = top_targets & {"verify", "bench"}
        assert not forbidden, f"{py_file.name} imports Tier-4 module(s): {sorted(forbidden)}"
        intra = {t for t in intra_targets if t in names and t != py_file.stem}
        graph[py_file.stem] = intra

    # loss_stream.py only depends optionally on triton_kernels.
    assert graph["loss_stream"] <= {"triton_kernels"}, (
        f"unexpected loss_stream deps: {graph['loss_stream']}"
    )
    # blocks/trunk_polish.py must never import trunk_engine.py.
    _, tp_intra = _extract_imports(POLISH_DIR / "blocks" / "trunk_polish.py")
    assert "trunk_engine" not in tp_intra, "trunk_polish.py must never import trunk_engine.py"

    cycle = _find_cycle(graph)
    assert cycle is None, f"Intra-package cycle in polish/: {' -> '.join(cycle)}"

    # Zero em/en dashes across owned polish files.
    for fname in (
        "loss_stream.py",
        "trunk_engine.py",
        "trunk_surgery.py",
        "teacher_cache.py",
        "surgery_hf.py",
        "engine.py",
        "__init__.py",
    ):
        text = (POLISH_DIR / fname).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in polish/{fname}"
        assert "\u2013" not in text, f"en dash found in polish/{fname}"


def test_build_skeleton_from_quant_dir_falls_back_to_image_text_to_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from pack_llama.polish.surgery_hf import _build_skeleton_from_quant_dir

    ref_dir = tmp_path / "ref_vlm"
    quant_dir = tmp_path / "quant_vlm"
    ref_dir.mkdir()
    quant_dir.mkdir()

    class _DummyVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = torch.nn.Module()
            self.vision_tower.proj = torch.nn.Linear(4, 4, bias=False)
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(16, 8)
            self.model.norm = torch.nn.LayerNorm(8, elementwise_affine=True, bias=False)
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(8, 8, bias=False)])
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

    from_cfg_calls: list[str] = []

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(path: str, **kwargs: Any) -> Any:
            _ = (path, kwargs)
            return types.SimpleNamespace(model_type="muse_glimmer")

    class _FakeCausalLM:
        @staticmethod
        def from_config(cfg: Any, **kwargs: Any) -> torch.nn.Module:
            _ = (cfg, kwargs)
            from_cfg_calls.append("AutoModelForCausalLM")
            raise ValueError(
                "Unrecognized configuration class MuseGlimmerConfig for AutoModelForCausalLM"
            )

    class _FakeImageTextToText:
        @staticmethod
        def from_config(cfg: Any, **kwargs: Any) -> torch.nn.Module:
            _ = (cfg, kwargs)
            from_cfg_calls.append("AutoModelForImageTextToText")
            return _DummyVLM()

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoConfig = _FakeAutoConfig  # type: ignore[attr-defined]
    fake_tf.AutoModelForCausalLM = _FakeCausalLM  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _FakeImageTextToText  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    shard_name = "model.safetensors"
    emb_w = torch.randn(16, 8, dtype=torch.float16)
    norm_w = torch.ones(8, dtype=torch.float16)
    trellis_stub = torch.zeros((1, 1, 4), dtype=torch.int16)
    save_file(
        {
            "model.embed_tokens.weight": emb_w,
            "model.norm.weight": norm_w,
            "model.layers.0.trellis": trellis_stub,
        },
        str(quant_dir / shard_name),
    )
    shard_map = {
        "model.embed_tokens.weight": shard_name,
        "model.norm.weight": shard_name,
        "model.layers.0.trellis": shard_name,
    }

    skel = _build_skeleton_from_quant_dir(ref_dir, quant_dir, shard_map, torch.float16)
    assert skel is not None
    assert from_cfg_calls == ["AutoModelForCausalLM", "AutoModelForImageTextToText"]
    assert all(p.device.type == "cpu" for p in skel.parameters())
    assert tuple(skel.model.layers[0].weight.shape) == (1, 1)
    assert torch.allclose(skel.model.embed_tokens.weight, emb_w)
    assert torch.allclose(skel.model.norm.weight, norm_w)

    # Missing required text weight (embed_tokens) must still abort cleanly with None.
    bad_map = {"model.norm.weight": shard_name, "model.layers.0.trellis": shard_name}
    assert _build_skeleton_from_quant_dir(ref_dir, quant_dir, bad_map, torch.float16) is None
