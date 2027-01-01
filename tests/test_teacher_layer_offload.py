"""Offline CPU tests for the layer_offload teacher mode: parity, OOM retry, override, host RAM."""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from pack_llama.polish import teacher_cache as cache_mod
from pack_llama.polish import trunk_surgery as surg_mod
from pack_llama.polish.surgery_hf import _find_decoder_layers
from pack_llama.polish.teacher_cache import PolishOutOfMemoryError, _load_teacher_cache
from pack_llama.polish.trunk_runtime import get_pre_head_hidden, load_hf_causal_or_vlm_model
from pack_llama.polish.trunk_surgery import prepare_teacher_and_cache

CPU = torch.device("cpu")
N_LAYERS = 4
RETRY_LINE = "[pack-llama] stage5 teacher cache: resident OOM, retrying with layer_offload\n"


def _rows(*lens: int, seed: int) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 97, (1, n), generator=gen) for n in lens]


# Repeated lengths are batched together, the others run alone.
TRAIN = _rows(9, 17, 9, 33, 17, 9, seed=1)
VAL = _rows(12, 21, seed=2)
GENERAL_VAL = _rows(7, seed=3)


@pytest.fixture(scope="module")
def ref_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    path = tmp_path_factory.mktemp("teacher") / "ref"
    transformers.LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(path)
    return path


class _Teacher:
    """prepare_teacher_and_cache over a real tiny checkpoint, with every teacher load recorded."""

    def __init__(self, ref: Path, root: Path) -> None:
        self.ref = ref
        self.root = root
        self.dev = CPU
        self.loads: list[bool] = []
        self.models: list[weakref.ref[Any]] = []
        self.alive_at_load: list[int] = []
        self.pre_head: Callable[..., torch.Tensor] = lambda m, b: get_pre_head_hidden(
            m, b, self.dev
        )

    def _load(self, on_cpu: bool) -> Any:
        self.alive_at_load.append(sum(r() is not None for r in self.models))
        self.loads.append(on_cpu)
        # device_map needs accelerate, so "resident" here is a CPU load moved to dev.
        model = load_hf_causal_or_vlm_model(
            self.ref, dev=CPU, load_dt=torch.bfloat16, on_cpu=True
        )
        self.models.append(weakref.ref(model))
        return model if on_cpu else model.to(self.dev)

    def prepare(
        self,
        *,
        cache: Path | None = None,
        use_stream: bool = False,
        auto_teacher: str | None = None,
    ) -> dict[str, Any]:
        return prepare_teacher_and_cache(
            root=self.root,
            ref_path=self.ref,
            shard_map={},
            train_batches=TRAIN,
            val_batches=VAL,
            general_val_batches=GENERAL_VAL,
            steps=4,
            token_weights=None,
            row_pool_labels=None,
            output_multiplier=None,
            final_logit_softcapping=None,
            teacher_cache_path=cache,
            use_stream=use_stream,
            auto_teacher=auto_teacher,
            dev=self.dev,
            load_dt=torch.bfloat16,
            load_hf_model=self._load,
            get_pre_head=self.pre_head,
        )

    def oom_on(self, *modes_on_cpu: bool) -> None:
        """Raise a GPU OOM from inside the third layer, as a failed attempt would."""

        def _pre_head(model: Any, batch: torch.Tensor) -> torch.Tensor:
            if self.loads[-1] not in modes_on_cpu:
                return get_pre_head_hidden(model, batch, CPU)

            def _raise(*_a: Any) -> None:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory: simulated")

            model.model.layers[2].register_forward_pre_hook(_raise)
            return get_pre_head_hidden(model, batch, CPU)

        self.pre_head = _pre_head


@pytest.fixture
def teacher(ref_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Teacher:
    monkeypatch.delenv("PACK_LLAMA_STAGE5_TEACHER", raising=False)
    monkeypatch.delenv("PACK_LLAMA_STAGE5_MBS", raising=False)
    monkeypatch.delenv("PACK_LLAMA_TEACHER_CACHE", raising=False)
    monkeypatch.setattr(
        surg_mod, "_build_skeleton_from_quant_dir", lambda *_a: torch.nn.Linear(1, 1)
    )
    monkeypatch.setattr("pack_llama.yaqa.dma._detect_available_ram_bytes", lambda: 2**40)
    return _Teacher(ref_dir, tmp_path / "out")


def _assert_same_cache(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert torch.equal(a["lm_head_w"], b["lm_head_w"])
    assert a["lm_head_w"].dtype == b["lm_head_w"].dtype
    for key in ("teacher_train", "teacher_val", "teacher_general_val"):
        assert len(a[key]) == len(b[key]) > 0
        for x, y in zip(a[key], b[key], strict=True):
            assert (x.dtype, x.device) == (y.dtype, y.device) == (torch.float16, CPU)
            assert torch.equal(x, y)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_layer_offload_cache_is_bit_identical_to_resident(
    teacher: _Teacher, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    teacher.dev = torch.device(device)
    resident_peaks: list[int] = []
    real_evict = cache_mod.StreamedBlockOffloader.evict_all

    def _evict_all(self: Any) -> None:
        resident_peaks.append(self.max_resident_blocks)
        real_evict(self)

    monkeypatch.setattr(cache_mod.StreamedBlockOffloader, "evict_all", _evict_all)
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "resident")
    resident = teacher.prepare()
    assert resident_peaks == []
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "layer_offload")
    offload = teacher.prepare()

    assert teacher.loads == [False, True]
    assert (resident["teacher_mode"], offload["teacher_mode"]) == ("resident", "layer_offload")
    assert resident_peaks == [1]
    assert [h.shape[1] for h in offload["teacher_train"]] == [b.shape[1] for b in TRAIN]
    _assert_same_cache(resident, offload)
    gc.collect()
    assert [r() for r in teacher.models] == [None, None]


def test_every_op_runs_on_the_compute_device(
    ref_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The meta device rejects CPU operands, so a tensor left behind on the CPU fails here."""
    meta = torch.device("meta")

    def _assign(_self: Any, owner: Any, key: str, kind: str, tensor: torch.Tensor) -> None:
        # Tensor.data cannot cross between cpu and meta; cpu to cuda can.
        assert kind in ("buffer", "param")
        if kind == "param":
            owner._parameters[key] = torch.nn.Parameter(tensor, requires_grad=False)
        else:
            owner._buffers[key] = tensor

    monkeypatch.setattr(cache_mod.StreamedBlockOffloader, "_assign", _assign)
    # Reads a value to detect packed rows, which meta tensors do not have.
    monkeypatch.setattr(
        "transformers.masking_utils.find_packed_sequence_indices", lambda *_a, **_kw: None
    )
    model = load_hf_causal_or_vlm_model(ref_dir, dev=CPU, load_dt=torch.bfloat16, on_cpu=True)
    vlm = torch.nn.Module()
    vlm.model = torch.nn.Module()
    vlm.model.visual = torch.nn.Linear(4, 4)
    vlm.model.language_model = model.model
    vlm.lm_head = model.lm_head
    layers = _find_decoder_layers(vlm)
    assert layers is not None and len(layers) == N_LAYERS

    def _devices(mod: torch.nn.Module) -> set[str]:
        return {t.device.type for t in (*mod.parameters(), *mod.buffers())}

    seen: list[list[set[str]]] = []
    with torch.no_grad(), cache_mod.layer_offloaded_forward(vlm.model.language_model, layers, meta):
        for layer in layers:
            layer.register_forward_pre_hook(
                lambda *_a: seen.append([_devices(blk) for blk in layers])
            )
        out = get_pre_head_hidden(vlm, TRAIN[0], meta)
        assert _devices(model.model.embed_tokens) == {"meta"}
        assert _devices(model.model.norm) == {"meta"}
        assert _devices(model.model.rotary_emb) == {"meta"}
    assert out.device == meta
    assert seen == [
        [{"meta"} if i == active else {"cpu"} for i in range(N_LAYERS)]
        for active in range(N_LAYERS)
    ]
    assert [_devices(blk) for blk in layers] == [{"cpu"}] * N_LAYERS
    assert _devices(vlm.model.visual) == _devices(vlm.lm_head) == {"cpu"}


def test_resident_oom_retries_once_after_releasing_the_teacher(
    teacher: _Teacher, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    want = teacher.prepare()
    assert (want["teacher_mode"], want["teacher_oom_retry"]) == ("resident", False)
    teacher.loads.clear()
    teacher.alive_at_load.clear()
    capsys.readouterr()

    teacher.oom_on(False)
    got = teacher.prepare()

    assert teacher.loads == [False, True]
    assert teacher.alive_at_load == [0, 0]
    assert (got["teacher_mode"], got["teacher_oom_retry"]) == ("layer_offload", True)
    assert capsys.readouterr().err.count(RETRY_LINE) == 1
    _assert_same_cache(want, got)


def test_preflight_selected_layer_offload_never_calls_the_streamed_collector(
    teacher: _Teacher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _streamed(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("streamed collector called")

    monkeypatch.setattr(surg_mod, "_collect_streamed_teacher_pre_head", _streamed)
    want = teacher.prepare()
    cache = tmp_path / "teacher.safetensors"
    got = teacher.prepare(cache=cache, use_stream=True, auto_teacher="layer_offload")
    assert (got["teacher_mode"], got["teacher_oom_retry"]) == ("layer_offload", False)
    assert teacher.loads == [False, True]
    _assert_same_cache(want, got)
    # Unlike the environment override, the automatic choice reuses a cache file.
    again = teacher.prepare(cache=cache, use_stream=True, auto_teacher="layer_offload")
    assert again["teacher_mode"] == "disk_cache"

    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "resident")
    forced = teacher.prepare(use_stream=True, auto_teacher="layer_offload")
    assert forced["teacher_mode"] == "resident"

    monkeypatch.delenv("PACK_LLAMA_STAGE5_TEACHER")
    monkeypatch.setattr("pack_llama.yaqa.dma._detect_available_ram_bytes", lambda: 1)
    teacher.loads.clear()
    with pytest.raises(PolishOutOfMemoryError, match="of host RAM") as err:
        teacher.prepare(use_stream=True, auto_teacher="layer_offload")
    assert (err.value.teacher_mode, err.value.oom_retry) == ("layer_offload", False)
    assert teacher.loads == []


def test_layer_offload_oom_after_retry_is_a_tagged_failure(teacher: _Teacher) -> None:
    teacher.oom_on(False, True)
    with pytest.raises(PolishOutOfMemoryError) as err:
        teacher.prepare()
    assert teacher.loads == [False, True]
    assert (err.value.phase, err.value.teacher_mode) == ("teacher_cache", "layer_offload")
    assert err.value.oom_retry is True


def test_non_oom_error_is_not_retried(teacher: _Teacher) -> None:
    def _bad(*_a: Any) -> torch.Tensor:
        raise RuntimeError("shape mismatch")

    teacher.pre_head = _bad
    with pytest.raises(RuntimeError, match="shape mismatch"):
        teacher.prepare()
    assert teacher.loads == [False]


@pytest.mark.parametrize("mode", ["resident", "layer_offload"])
def test_override_forces_the_mode_without_retry(
    teacher: _Teacher, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", mode)
    on_cpu = mode == "layer_offload"
    # stream_layers alone would pick the exllamav3 teacher.
    forced = teacher.prepare(use_stream=True)
    assert (forced["teacher_mode"], forced["teacher_oom_retry"]) == (mode, False)
    assert teacher.loads == [on_cpu]

    teacher.oom_on(on_cpu)
    with pytest.raises(PolishOutOfMemoryError) as err:
        teacher.prepare()
    assert teacher.loads == [on_cpu, on_cpu]
    assert (err.value.teacher_mode, err.value.oom_retry) == (mode, False)


def test_override_collects_again_and_refreshes_the_disk_cache(
    teacher: _Teacher, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "teacher.safetensors"
    teacher.prepare(cache=cache)
    assert teacher.prepare(cache=cache)["teacher_mode"] == "disk_cache"
    cache.write_bytes(b"stale")
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "layer_offload")
    for _ in range(2):
        forced = teacher.prepare(cache=cache)
        assert forced["teacher_mode"] == "layer_offload"
    assert teacher.loads == [False, True, True]
    saved = _load_teacher_cache(cache, len(TRAIN), len(VAL))
    assert saved is not None
    assert all(torch.equal(a, b) for a, b in zip(saved[1], forced["teacher_train"], strict=True))


def test_unknown_override_is_rejected(teacher: _Teacher, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "cpu")
    with pytest.raises(ValueError, match="PACK_LLAMA_STAGE5_TEACHER must be resident or layer_off"):
        teacher.prepare()
    assert teacher.loads == []


def test_short_host_ram_fails_before_loading(
    teacher: _Teacher, monkeypatch: pytest.MonkeyPatch
) -> None:
    gib = 1024**3
    monkeypatch.setattr(
        "pack_llama.yaqa.stream_layers.estimate_model_safetensors_bytes", lambda _p: 56 * gib
    )
    tokens = sum(b.numel() for b in (*TRAIN, *VAL, *GENERAL_VAL))
    required = 60 * gib + 2 * 32 * tokens
    avail = [required - 1]
    monkeypatch.setattr("pack_llama.yaqa.dma._detect_available_ram_bytes", lambda: avail[0])
    monkeypatch.setenv("PACK_LLAMA_STAGE5_TEACHER", "layer_offload")
    with pytest.raises(
        PolishOutOfMemoryError, match=r"needs 60\.0 GiB of host RAM .* 60\.0 GiB is available"
    ) as err:
        teacher.prepare()
    assert isinstance(err.value.cause, MemoryError)
    assert teacher.loads == []

    avail[0] = required
    assert teacher.prepare()["teacher_mode"] == "layer_offload"
