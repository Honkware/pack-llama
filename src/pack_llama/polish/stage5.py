"""Stage 5 compressed-EXL3 svh polish, teacher cache, and streamed pre-head hidden collection."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

from .autograd import (
    _HAS_EXLLAMAV3_EXT,
    EXL3BilateralAutograd,
    chunked_skewed_fkl,
    compute_l2_slice_cols,
    evaluate_polish_rollback,
    exl3_svh_linear,
    exllamav3_ext,
    should_run_polish,
    ste_fp16,
)
from .stream import (
    StreamedBlockOffloader,
    TemporaryDeviceContext,
    _can_use_hgemm,
    align_token_weights_for_batch,
    build_onq_weights,
    cap_batches_for_oom,
    check_onq_rollback_gate,
    greedy_loop_rate_from_hidden,
    load_cal_token_weights,
    recommend_stage5_tuning,
    resolve_auto_polish_row_weights,
    resolve_onq_fraction,
    resolve_teacher_cache_path,
    run_unified_chunked_skewed_fkl,
    streamed_layer_stage5_step,
    weighted_chunked_skewed_fkl,
)
from .triton_kernels import _HAS_TRITON, triton_skewed_fkl_chunk_pass2


def load_shard_map(model_dir: Any) -> dict[str, str]:
    """Return tensor_key -> relative shard filename map from index json or single safetensors shard."""
    from ..contract import load_shard_map as _load_shard_map

    return _load_shard_map(model_dir)


class _EXL3SvhOverride:
    """Stock exllamav3 params['ovr'] shim routing LinearEXL3 through EXL3SvhAutograd with trainable svh."""

    def __init__(
        self,
        inner: Any,
        svh_param: torch.nn.Parameter,
        *,
        slice_cols: int = 2048,
    ) -> None:
        self.inner = inner
        self.svh_param = svh_param
        self.slice_cols = slice_cols

    def forward(
        self,
        x: torch.Tensor,
        params: dict[str, Any],
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        # Keep inner's stored FP16 svh synced to current parameter value for native forward.
        with torch.no_grad():
            self.inner.svh.copy_(self.svh_param.detach().to(self.inner.svh.dtype))
        y = exl3_svh_linear(
            x_c,
            self.svh_param,
            self.inner.suh,
            self.inner.trellis,
            getattr(self.inner, "bias", None),
            slice_cols=self.slice_cols,
            k_bits=int(getattr(self.inner, "K", 0)),
            exl3_linear=self.inner,
        )
        if out_dtype is not None and y.dtype != out_dtype:
            y = y.to(out_dtype)
        return y


def _collect_pre_head_hidden(
    model: Any,
    batches: list[torch.Tensor],
    *,
    ovr: dict[str, Any] | None = None,
) -> list[torch.Tensor]:
    """Run exllamav3 Model forward up to final norm (pre-lm_head) via stock params['skip_lm_head']=True."""
    hiddens: list[torch.Tensor] = []
    for batch in batches:
        ids = batch if batch.ndim == 2 else batch.unsqueeze(0)
        params: dict[str, Any] = {"skip_lm_head": True}
        if ovr:
            params["ovr"] = ovr
        x = model.forward(ids, params=params)
        hiddens.append(x)
    return hiddens


def _teacher_cache_fingerprint(
    ref_dir: Any,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
) -> str:
    """Deterministic fingerprint for cached Stage-5 teacher pre-head hidden states."""
    import hashlib

    h = hashlib.sha256()
    h.update(str(Path(ref_dir).resolve()).encode("utf-8"))
    h.update(f"|tr={len(train_batches)}|va={len(val_batches)}|".encode())
    for group_name, batches in (("tr", train_batches), ("va", val_batches)):
        h.update(group_name.encode())
        for b in batches:
            t = b.detach().cpu().contiguous()
            h.update(f"{tuple(t.shape)}:{t.dtype}:".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def _read_logit_scaling_from_dir(ref_dir: Path) -> tuple[float, float]:
    """Read `(output_multiplier, final_logit_softcapping)` from `ref_dir/config.json`."""
    import json

    cfg_path = ref_dir / "config.json"
    if not cfg_path.is_file():
        return 1.0, 0.0
    try:
        cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 1.0, 0.0
    if not isinstance(cfg_raw, dict):
        return 1.0, 0.0
    raw_sub = cfg_raw.get("text_config")
    sub: dict[str, Any] = raw_sub if isinstance(raw_sub, dict) else {}
    out_mult = float(cfg_raw.get("output_multiplier", sub.get("output_multiplier", 1.0)))
    softcap = float(cfg_raw.get("final_logit_softcapping", sub.get("final_logit_softcapping", 0.0)))
    return out_mult, softcap


def _load_teacher_cache(
    cache_file: Path,
    n_train: int,
    n_val: int,
    *,
    expected_fingerprint: str | None = None,
    allow_prefix: bool = False,
    prefix_fingerprint_fn: Any | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]] | None:
    """Load cached `(lm_head_w, teacher_train, teacher_val)` from a safetensors file if valid."""
    if not cache_file.is_file():
        return None
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(str(cache_file), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            keys = set(sf.keys())
            if "lm_head" not in keys:
                return None
            if not all(f"va_{i}" in keys for i in range(n_val)):
                return None
            k_tr = 0
            while k_tr < n_train and f"tr_{k_tr}" in keys:
                k_tr += 1
            tr_ok = (0 < k_tr <= n_train) if allow_prefix else (k_tr == n_train)
            if not tr_ok:
                return None
            if expected_fingerprint is not None:
                saved_fp = meta.get("fingerprint")
                if saved_fp and saved_fp != expected_fingerprint:
                    fp_ok = False
                    if allow_prefix and callable(prefix_fingerprint_fn):
                        saved_n_raw = meta.get("n_train")
                        if saved_n_raw is not None:
                            try:
                                saved_n_tr = int(saved_n_raw)
                            except ValueError:
                                saved_n_tr = k_tr
                        else:
                            saved_n_tr = sum(1 for k in keys if k.startswith("tr_"))
                        if saved_n_tr > 0:
                            alt_fp = prefix_fingerprint_fn(saved_n_tr)
                            fp_ok = alt_fp is not None and saved_fp == alt_fp
                    if not fp_ok:
                        return None
            lm_head = sf.get_tensor("lm_head")
            tr = [sf.get_tensor(f"tr_{i}") for i in range(k_tr)]
            va = [sf.get_tensor(f"va_{i}") for i in range(n_val)]
    except (OSError, RuntimeError, ValueError, SafetensorError):
        return None
    return lm_head, tr, va


def _save_teacher_cache(
    cache_file: Path,
    lm_head_w: torch.Tensor,
    teacher_train: list[torch.Tensor],
    teacher_val: list[torch.Tensor],
    *,
    fingerprint: str | None = None,
) -> None:
    """Atomically save `(lm_head_w, teacher_train, teacher_val)` to disk."""
    import os

    from safetensors.torch import save_file

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {
        "lm_head": lm_head_w.detach().to(torch.float16).cpu().contiguous()
    }
    for i, h in enumerate(teacher_train):
        tensors[f"tr_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    for i, h in enumerate(teacher_val):
        tensors[f"va_{i}"] = h.detach().to(torch.float16).cpu().contiguous()
    metadata: dict[str, str] | None = (
        {
            "fingerprint": str(fingerprint),
            "n_train": str(len(teacher_train)),
            "n_val": str(len(teacher_val)),
        }
        if fingerprint
        else None
    )
    tmp = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
    try:
        if metadata is not None:
            save_file(tensors, str(tmp), metadata=metadata)
        else:
            save_file(tensors, str(tmp))
        os.replace(tmp, cache_file)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class _ScaledFrozenLinear(torch.nn.Module):
    """Exact bit-for-bit EXL3 linear surrogate: frozen Hadamard trellis Q_had [out, in] + trainable FP16 suh [in] & svh [out].

    Uses relative multiplicative parameterization (`base * (1 + delta)`) so every channel receives
    scale-invariant updates regardless of whether `svh` is 0.005 or 2.0.
    """

    def __init__(
        self,
        w_unit_oi: torch.Tensor,
        svh_init: torch.Tensor,
        suh_init: torch.Tensor | None = None,
        bias_init: torch.Tensor | None = None,
        *,
        train_suh: bool = True,
        train_bias: bool = True,
    ) -> None:
        super().__init__()
        self.w_unit: torch.Tensor
        self.svh_base: torch.Tensor
        self.suh_base: torch.Tensor | None
        self.register_buffer("w_unit", w_unit_oi.detach().to(torch.float16), persistent=False)
        self.register_buffer(
            "svh_base", svh_init.detach().to(torch.float32).clone(), persistent=False
        )
        self.svh_delta = torch.nn.Parameter(torch.zeros_like(self.svh_base))
        if suh_init is not None:
            self.register_buffer(
                "suh_base", suh_init.detach().to(torch.float32).clone(), persistent=False
            )
            if train_suh:
                assert self.suh_base is not None
                self.suh_delta: torch.nn.Parameter | None = torch.nn.Parameter(
                    torch.zeros_like(self.suh_base)
                )
            else:
                self.suh_delta = None
        else:
            self.suh_base = None
            self.suh_delta = None
        if bias_init is not None:
            if train_bias:
                self.bias: torch.nn.Parameter | torch.Tensor | None = torch.nn.Parameter(
                    bias_init.detach().to(torch.float32).clone()
                )
            else:
                self.register_buffer("bias", bias_init.detach().to(torch.float16), persistent=False)
        else:
            self.bias = None

    def effective_svh(self) -> torch.Tensor:
        return self.svh_base * (1.0 + self.svh_delta)

    def effective_suh(self) -> torch.Tensor | None:
        if self.suh_base is None:
            return None
        if self.suh_delta is None:
            return self.suh_base
        return self.suh_base * (1.0 + self.suh_delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        xin = x.to(self.w_unit.dtype)
        su_eff = self.effective_suh()
        if su_eff is not None:
            su = (
                ste_fp16(su_eff).to(xin.dtype)
                if self.suh_delta is not None
                else su_eff.to(xin.dtype)
            )
            xin = xin * su
        y = F.linear(xin, self.w_unit)
        s = ste_fp16(self.effective_svh()).to(y.dtype)
        y = y * s
        if self.bias is not None:
            b = (
                ste_fp16(self.bias).to(y.dtype)
                if isinstance(self.bias, torch.nn.Parameter)
                else self.bias.to(y.dtype)
            )
            y = y + b
        return y.to(x.dtype)


class _CompressedEXL3Linear(torch.nn.Module):
    """Low-VRAM EXL3 linear surrogate backed by EXL3BilateralAutograd.

    Keeps the frozen trellis tensor compressed (int16 [K/16, N/16, words]) instead of
    materializing a 4-5x larger FP16 weight matrix. Also accepts a 2D rotated weight
    tensor [K, N] for pure-PyTorch CPU testing.
    """

    def __init__(
        self,
        w_or_trellis: torch.Tensor,
        svh_init: torch.Tensor,
        suh_init: torch.Tensor | None = None,
        bias_init: torch.Tensor | None = None,
        *,
        k_bits: float = 0.0,
        mcg: bool = False,
        mul1: bool = True,
        slice_cols: int = 2048,
        train_suh: bool = True,
        train_bias: bool = True,
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.trellis: torch.Tensor
        self.svh_base: torch.Tensor
        self.suh_base: torch.Tensor
        is_packed = w_or_trellis.ndim == 3 and w_or_trellis.dtype == torch.int16
        store_t = w_or_trellis.detach() if is_packed else w_or_trellis.detach().to(torch.float32)
        self.register_buffer("trellis", store_t, persistent=False)
        self.register_buffer(
            "svh_base", svh_init.detach().to(torch.float32).clone(), persistent=False
        )
        self.svh_delta = torch.nn.Parameter(torch.zeros_like(self.svh_base))
        in_features = int(w_or_trellis.shape[0]) * 16 if is_packed else int(w_or_trellis.shape[0])
        if suh_init is not None:
            self.register_buffer(
                "suh_base", suh_init.detach().to(torch.float32).clone(), persistent=False
            )
            self.suh_delta: torch.nn.Parameter | None = (
                torch.nn.Parameter(torch.zeros_like(self.suh_base)) if train_suh else None
            )
        else:
            self.register_buffer(
                "suh_base", torch.ones((in_features,), dtype=torch.float32), persistent=False
            )
            self.suh_delta = None
        if bias_init is not None:
            if train_bias:
                self.bias: torch.nn.Parameter | torch.Tensor | None = torch.nn.Parameter(
                    bias_init.detach().to(torch.float32).clone()
                )
            else:
                self.register_buffer("bias", bias_init.detach().to(torch.float16), persistent=False)
        else:
            self.bias = None
        self.k_bits = (
            float(k_bits) if k_bits else (float(w_or_trellis.shape[2]) / 16.0 if is_packed else 0.0)
        )
        self.mcg = bool(mcg)
        self.mul1 = bool(mul1)
        self.slice_cols = int(slice_cols)
        self._meta = SimpleNamespace(mcg=self.mcg, mul1=self.mul1)

    def effective_svh(self) -> torch.Tensor:
        return self.svh_base * (1.0 + self.svh_delta)

    def effective_suh(self) -> torch.Tensor:
        if self.suh_delta is None:
            return self.suh_base
        return self.suh_base * (1.0 + self.suh_delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        su_eff = self.effective_suh()
        su = ste_fp16(su_eff) if self.suh_delta is not None else su_eff
        sv = ste_fp16(self.effective_svh())
        b = ste_fp16(self.bias) if isinstance(self.bias, torch.nn.Parameter) else self.bias
        return EXL3BilateralAutograd.apply(
            x,
            su,
            sv,
            self.trellis,
            b,
            self.slice_cols,
            self.k_bits,
            self._meta,
        )


def _find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module] | None:
    """Locate the primary transformer block ModuleList across common HF layouts."""
    for path in (
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, torch.nn.ModuleList) and len(cur) >= 2:
            return list(cur)
    best: torch.nn.ModuleList | None = None
    for mod in model.modules():
        if (
            isinstance(mod, torch.nn.ModuleList)
            and len(mod) >= 2
            and (best is None or len(mod) > len(best))
        ):
            best = mod
    return list(best) if best is not None else None


def _collect_streamed_teacher_pre_head(
    ref_dir: Path,
    train_batches: Sequence[torch.Tensor],
    val_batches: Sequence[torch.Tensor],
    device: torch.device,
    *,
    max_train_rows: int | None = None,
    max_val_rows: int | None = None,
    log_every_layers: int = 8,
    log_every_rows: int = 16,
    log_fn: Any | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, float, float]:
    """Stream unquantized teacher via exllamav3 (1 block in VRAM) to cache pre-lm_head hidden states."""
    import sys
    import time

    from exllamav3 import Config, Model
    from safetensors import safe_open

    tr_used = (
        list(train_batches[: max(0, int(max_train_rows))])
        if max_train_rows is not None
        else list(train_batches)
    )
    va_used = (
        list(val_batches[: max(0, int(max_val_rows))])
        if max_val_rows is not None
        else list(val_batches)
    )
    all_seqs = [
        (b if b.ndim == 2 else b.unsqueeze(0)).detach().to(dtype=torch.long, device="cpu")
        for b in (*tr_used, *va_used)
    ]
    n_tr = len(tr_used)
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    ref_steps = ref_model.fwd_modules
    params_rows: list[dict[str, Any]] = [{} for _ in all_seqs]
    states = [ref_model.prepare_inputs(r, p) for r, p in zip(all_seqs, params_rows, strict=True)]
    lm_head_w: torch.Tensor | None = None

    _emit = log_fn if log_fn is not None else (lambda msg: print(msg, file=sys.stderr, flush=True))
    t0 = time.monotonic()
    total_layers = len(ref_steps)
    total_rows = len(all_seqs)
    eff_layer_step = int(log_every_layers) if log_every_layers and log_every_layers > 0 else 0
    eff_row_step = int(log_every_rows) if log_every_rows and log_every_rows > 0 else 0
    if eff_layer_step > 0 or eff_row_step > 0:
        _emit(
            f"[pack-llama] stage5 teacher stream start: "
            f"{total_rows} rows (tr={n_tr}, va={len(va_used)}) x {total_layers} modules"
        )

    try:
        with torch.inference_mode():
            for idx, (mod, inst, _m_idx) in enumerate(ref_steps):
                is_last = idx == total_layers - 1
                ref_cfg.stc.begin_deferred_load()
                mod.load(device if not mod.caps.get("prefer_cpu") else "cpu")
                ref_cfg.stc.end_deferred_load()
                if is_last:
                    inner = getattr(mod, "inner", mod)
                    w_attr = getattr(inner, "weight", None)
                    if isinstance(w_attr, torch.Tensor):
                        lm_head_w = w_attr.detach().cpu().contiguous()
                    mod.unload()
                    ref_cfg.stc.close()
                    if eff_layer_step > 0:
                        _emit(
                            f"[pack-llama] stage5 teacher stream: "
                            f"layer {idx + 1}/{total_layers} lm_head done "
                            f"(elapsed={time.monotonic() - t0:.1f}s)"
                        )
                    break
                next_states: list[Any] = []
                for r in range(len(states)):
                    p = params_rows[r]
                    p.setdefault("input_ids", all_seqs[r])
                    p["layer_instance"] = inst
                    x = mod.prepare_for_device(states[r], p)
                    y = mod.forward(x, p)
                    if torch.is_tensor(y):
                        # Preserve FP32 between layers for hyperconnection (GatedResidual/PLE) kFloat kernels.
                        y = y.detach().cpu()
                    next_states.append(y)
                    del x
                    if eff_row_step > 0 and ((r + 1) % eff_row_step == 0 or r == total_rows - 1):
                        _emit(
                            f"[pack-llama] stage5 teacher stream: "
                            f"layer {idx + 1}/{total_layers} row {r + 1}/{total_rows} "
                            f"elapsed={time.monotonic() - t0:.1f}s"
                        )
                states = next_states
                mod.unload()
                ref_cfg.stc.close()
                if eff_layer_step > 0 and (
                    idx == 0 or (idx + 1) % eff_layer_step == 0 or idx == total_layers - 1
                ):
                    _emit(
                        f"[pack-llama] stage5 teacher stream: "
                        f"layer {idx + 1}/{total_layers} done "
                        f"({total_rows} rows, elapsed={time.monotonic() - t0:.1f}s)"
                    )
    finally:
        with suppress(Exception):
            ref_model.unload()
        with suppress(Exception):
            ref_cfg.stc.close()

    if lm_head_w is None:
        rmap = load_shard_map(ref_dir)
        for cand_k in (
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ):
            if cand_k in rmap:
                with safe_open(str(ref_dir / rmap[cand_k]), framework="pt", device="cpu") as sf:
                    lm_head_w = sf.get_tensor(cand_k).detach().cpu()
                break
    if lm_head_w is None:
        raise RuntimeError(f"Could not extract lm_head weight from {ref_dir}")

    out_mult, softcap = _read_logit_scaling_from_dir(ref_dir)

    teacher_train = [t.to(torch.float16).cpu() for t in states[:n_tr]]
    teacher_val = [t.to(torch.float16).cpu() for t in states[n_tr:]]
    return teacher_train, teacher_val, lm_head_w, out_mult, softcap


def _extract_logit_scaling(config: Any) -> tuple[float, float]:
    """Read (output_multiplier, final_logit_softcapping) from HF config or nested text_config."""
    if config is None:
        return 1.0, 0.0
    sub = getattr(config, "text_config", None)

    def _get(attr: str, default: float) -> float:
        val = getattr(config, attr, None)
        if val is None and sub is not None:
            val = getattr(sub, attr, None)
        return float(default if val is None else val)

    return _get("output_multiplier", 1.0), _get("final_logit_softcapping", 0.0)


def snap_fp16_with_grad(
    param: torch.Tensor,
    grad: torch.Tensor | None,
    *,
    midpoint_band: float = 0.5,
) -> torch.Tensor:
    """Round FP32 scale tensor to FP16, flipping near-midpoint entries in the descent direction."""
    x = param.detach().to(torch.float32)
    y0_16 = x.to(torch.float16)
    if grad is None or midpoint_band <= 0.0:
        return y0_16
    g = grad.detach().to(device=x.device, dtype=torch.float32)
    y0 = y0_16.to(torch.float32)
    inf_neg = torch.full_like(y0_16, float("-inf"))
    inf_pos = torch.full_like(y0_16, float("inf"))
    target_16 = torch.where(g > 0.0, inf_neg, inf_pos)
    y_alt_16 = torch.nextafter(y0_16, target_16)
    y_alt = y_alt_16.to(torch.float32)
    mid = 0.5 * (y0 + y_alt)
    ulp = (y_alt - y0).abs()
    valid = torch.isfinite(x) & torch.isfinite(g) & (g != 0.0) & torch.isfinite(y_alt) & (ulp > 0.0)
    near_mid = valid & ((x - mid).abs() <= (0.5 * float(midpoint_band) * ulp))
    return torch.where(near_mid, y_alt_16, y0_16)


@torch.no_grad()
def _chunked_kl_per_token(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    chunk_size: int = 4096,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
) -> torch.Tensor:
    """Exact 2-pass vocab-chunked forward KL per token [n_tok] using unified hgemm/TC kernel."""
    kl, _ = run_unified_chunked_skewed_fkl(
        h_student,
        h_teacher,
        lm_head_weight,
        token_weights=None,
        alpha=0.0,
        temperature=1.0,
        chunk_size=chunk_size,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
        huber_delta=0.0,
        conf_gamma=0.0,
        need_grad=False,
        return_per_token=True,
    )
    return kl


def _reconstruct_exl3_unit_weight(
    trellis: torch.Tensor,
    suh: torch.Tensor | None,
    *,
    k_bits: float,
    mcg: bool = False,
    mul1: bool = True,
    slice_cols: int = 2048,
) -> torch.Tensor:
    """Reconstruct exact [out, in] FP16 weight matrix with svh=1 (and suh=1 when suh is None) via reconstruct_had_slice."""
    k_dim = int(trellis.shape[0]) * 16
    n_dim = int(trellis.shape[1]) * 16
    dev = trellis.device
    suh_f16 = (
        torch.ones((k_dim,), dtype=torch.float16, device=dev)
        if suh is None
        else suh.detach().contiguous().half().to(dev)
    )
    w_kn = torch.empty((k_dim, n_dim), dtype=torch.float16, device=dev)
    for n_off in range(0, n_dim, slice_cols):
        n_sl = min(slice_cols, n_dim - n_off)
        ones = torch.ones((n_sl,), dtype=torch.float16, device=dev)
        unpacked = torch.empty((k_dim, n_sl), dtype=torch.float16, device=dev)
        exllamav3_ext.reconstruct_had_slice(
            unpacked,
            trellis,
            suh_f16,
            ones,
            float(k_bits),
            bool(mcg),
            bool(mul1),
            int(n_off),
        )
        w_kn[:, n_off : n_off + n_sl] = unpacked
    return w_kn.T.contiguous()


def _is_gdn_dense_architecture(model_dir: Path) -> bool:
    """Return True if model_dir/config.json describes a dense (non-MoE) GDN/linear_attention model."""
    import json

    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    sub = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {}
    num_experts = int(sub.get("num_experts", raw.get("num_experts", 1)) or 1)
    if num_experts > 1:
        return False
    layer_types = sub.get("layer_types", raw.get("layer_types"))
    if isinstance(layer_types, list) and any(str(t) == "linear_attention" for t in layer_types):
        return True
    return bool(sub.get("linear_num_key_heads") or raw.get("linear_num_key_heads"))


def _check_gdn_long_context_batches(
    val_batches: Sequence[torch.Tensor],
    *,
    min_seqlen: int = 2048,
) -> tuple[bool, int]:
    """Check whether validation batches cover long context for GDN dense models."""
    max_seq = max((int(b.shape[-1]) for b in val_batches), default=0)
    return max_seq >= int(min_seqlen), max_seq


_NON_TEXT_MODULE_TOKENS = (
    "vision_tower",
    "vision_encoder",
    "vision_model",
    "visual.",
    "v.blk.",
    "multi_modal_projector",
    "mm_projector",
    "merger",
    "vision_language_adapter",
    "mtp",
)


def _is_non_text_module_name(name: str) -> bool:
    low = name.lower()
    if low == "visual" or low.endswith(".visual"):
        return True
    return any(tok in low for tok in _NON_TEXT_MODULE_TOKENS)


def _is_lm_head_module_name(name: str) -> bool:
    low = name.lower()
    return (
        low == "lm_head"
        or low.startswith("lm_head.")
        or ".lm_head." in low
        or low.endswith(".lm_head")
    )


def _build_skeleton_from_quant_dir(
    ref_dir: Path,
    quant_dir: Path,
    shard_map: dict[str, str],
    load_dt: torch.dtype,
) -> torch.nn.Module | None:
    """Build a CPU model skeleton without loading a full 100 GB BF16 copy of ref_dir.

    Instantiates config structure with meta parameters (preserving real CPU buffers when
    accelerate is available) and materializes only non-trellis weights already present in
    quant_dir (leaving quantized linear weights as tiny placeholders until Pass 2 swaps
    them for _CompressedEXL3Linear). Returns None if unsupported.
    """
    import transformers as _tf
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from accelerate import init_empty_weights
    except Exception:
        init_empty_weights = None

    try:
        cfg = AutoConfig.from_pretrained(str(ref_dir), trust_remote_code=True)
        mdl: torch.nn.Module | None = None
        init_ctx: Any = (
            init_empty_weights(include_buffers=False)
            if init_empty_weights is not None
            else torch.device("meta")
        )

        def _try_from_config(cls_obj: Any) -> torch.nn.Module:
            try:
                return cls_obj.from_config(cfg, trust_remote_code=True, attn_implementation="sdpa")
            except (TypeError, NotImplementedError):
                return cls_obj.from_config(cfg, trust_remote_code=True)
            except ValueError as exc:
                if "unrecognized configuration class" in str(exc).lower():
                    raise
                return cls_obj.from_config(cfg, trust_remote_code=True)

        with init_ctx:
            try:
                mdl = _try_from_config(AutoModelForCausalLM)
            except (ValueError, KeyError):
                for cls_name in (
                    "AutoModelForImageTextToText",
                    "AutoModelForVision2Seq",
                    "AutoModel",
                ):
                    cls_obj = getattr(_tf, cls_name, None)
                    if cls_obj is None or not callable(getattr(cls_obj, "from_config", None)):
                        continue
                    try:
                        mdl = _try_from_config(cls_obj)
                        break
                    except (ValueError, KeyError):
                        continue
        if mdl is None:
            return None
    except (ValueError, RuntimeError, OSError, ImportError, TypeError, AttributeError):
        return None

    # Identify non-trellis keys supplied by quant_dir (exclude .trellis/.suh/.svh/.mcg/.mul1).
    quant_bases = {k[: -len(".trellis")] for k in shard_map if k.endswith(".trellis")}
    shard_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _load_q(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_cache:
            with safe_open(str(quant_dir / rel), framework="pt", device="cpu") as sf:
                shard_cache[rel] = {k: sf.get_tensor(k) for k in sf.keys()}  # noqa: SIM118
        return shard_cache[rel].get(key)

    # Materialize meta params: real weights from quant_dir where available, empty CPU tensor otherwise.
    for name, mod in list(mdl.named_modules()):
        for pname, param in list(mod._parameters.items()):
            if param is None or param.device.type != "meta":
                continue
            full_key = f"{name}.{pname}" if name else pname
            if isinstance(mod, torch.nn.Linear) and name in quant_bases and pname == "weight":
                # Replaced immediately in Pass 2 with _CompressedEXL3Linear; allocate 1-byte stub.
                mod._parameters[pname] = torch.nn.Parameter(
                    torch.empty((1, 1), dtype=load_dt, device="cpu"), requires_grad=False
                )
                continue
            q_val = _load_q(full_key)
            if q_val is not None and tuple(q_val.shape) == tuple(param.shape):
                mod._parameters[pname] = torch.nn.Parameter(
                    q_val.detach().to(device="cpu", dtype=load_dt), requires_grad=False
                )
            elif full_key.endswith("lm_head.weight") or _is_non_text_module_name(full_key):
                # Stage-5 text polish runs text decoder blocks only and supplies lm_head_w
                # separately from Pass 1; stub unused vision/MTP or tied lm_head meta weights.
                stub_dt = load_dt if param.is_floating_point() else param.dtype
                mod._parameters[pname] = torch.nn.Parameter(
                    torch.empty((1,), dtype=stub_dt, device="cpu"), requires_grad=False
                )
            else:
                # Required non-trellis weight missing from quant_dir -> abort skeleton safely.
                shard_cache.clear()
                return None
        for bname, buf in list(mod._buffers.items()):
            if buf is None:
                continue
            full_key = f"{name}.{bname}" if name else bname
            q_buf = _load_q(full_key)
            if q_buf is not None and tuple(q_buf.shape) == tuple(buf.shape):
                mod._buffers[bname] = q_buf.detach().to(device="cpu")
            elif buf.device.type == "meta":
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device="cpu")

    shard_cache.clear()
    mdl.eval()
    return mdl


_CONFIG_DROPOUT_ATTRS = (
    "attention_dropout",
    "hidden_dropout",
    "residual_dropout",
    "dropout",
    "drop_path_rate",
)


def _enable_train_for_grad_ckpt_with_zero_dropout_guard(
    model: torch.nn.Module,
    *,
    ckpt_stride: int | None = None,
    enable_ckpt: bool = True,
) -> dict[str, Any]:
    """Enable model.train() + use_reentrant=False selective gradient checkpointing safely.

    Scans all nn.Dropout submodules and config dropout attributes (including nested
    text_config). If any config dropout attribute > 0.0, fails closed (keeps model.eval()).
    If any non-zero nn.Dropout submodule exists with zero config dropout, pins those
    submodules back to .eval() so output stays deterministic.
    Rollback via PACK_LLAMA_DISABLE_GC_TRAIN=1; stride via PACK_LLAMA_STAGE5_CKPT_STRIDE.
    """
    env_disable = os.environ.get("PACK_LLAMA_DISABLE_GC_TRAIN", "").strip().lower()
    if env_disable in {"1", "true", "yes"}:
        model.eval()
        return {
            "training_enabled": False,
            "gc_enabled": False,
            "ckpt_stride": 0,
            "pinned_dropouts": [],
            "nonzero_config_dropouts": [],
            "failed_closed": False,
            "reason": "disabled_by_env",
        }

    nonzero_cfg: list[tuple[str, float]] = []
    cfg = getattr(model, "config", None)
    if cfg is not None:
        sources: list[tuple[str, Any]] = [("config", cfg)]
        sub = getattr(cfg, "text_config", None)
        if sub is not None:
            sources.append(("text_config", sub))
        for src_name, src_obj in sources:
            for attr in _CONFIG_DROPOUT_ATTRS:
                val = getattr(src_obj, attr, None)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
                    nonzero_cfg.append((f"{src_name}.{attr}", float(val)))

    dropout_base = torch.nn.modules.dropout._DropoutNd
    nonzero_mods: list[tuple[str, torch.nn.Module]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, dropout_base):
            p_val = float(getattr(mod, "p", 0.0) or 0.0)
            if p_val > 0.0:
                nonzero_mods.append((name, mod))

    if nonzero_cfg:
        model.eval()
        for _, mod in nonzero_mods:
            mod.eval()
        return {
            "training_enabled": False,
            "gc_enabled": False,
            "ckpt_stride": 0,
            "pinned_dropouts": [n for n, _ in nonzero_mods],
            "nonzero_config_dropouts": nonzero_cfg,
            "failed_closed": True,
            "reason": f"nonzero_config_dropout:{nonzero_cfg}",
        }

    model.train()
    pinned_names: list[str] = []
    for name, mod in nonzero_mods:
        mod.eval()
        pinned_names.append(name)

    if ckpt_stride is not None:
        stride = max(1, int(ckpt_stride))
    else:
        env_stride = os.environ.get("PACK_LLAMA_STAGE5_CKPT_STRIDE", "").strip()
        try:
            stride = max(1, int(env_stride)) if env_stride else 2
        except ValueError:
            stride = 2

    gc_enabled = False
    gc_fn: Any = getattr(model, "gradient_checkpointing_enable", None)
    if enable_ckpt and callable(gc_fn):
        try:
            gc_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
            gc_enabled = True
        except TypeError:
            gc_fn()
            gc_enabled = True
        eirg_fn: Any = getattr(model, "enable_input_require_grads", None)
        if callable(eirg_fn):
            eirg_fn()
        if stride > 1:
            layers = _find_decoder_layers(model)
            if layers:
                for li, layer in enumerate(layers):
                    if hasattr(layer, "gradient_checkpointing"):
                        layer_any: Any = layer
                        layer_any.gradient_checkpointing = li % stride == 0

    return {
        "training_enabled": True,
        "gc_enabled": gc_enabled,
        "ckpt_stride": stride,
        "pinned_dropouts": pinned_names,
        "nonzero_config_dropouts": [],
        "failed_closed": False,
        "reason": "ok",
    }


def _resolve_stage5_mbs(requested_mbs: int) -> int:
    """Resolve effective Stage-5 micro-batch cap respecting PACK_LLAMA_STAGE5_MBS rollback env."""
    env_mbs = os.environ.get("PACK_LLAMA_STAGE5_MBS", "").strip()
    if env_mbs:
        try:
            return max(1, int(env_mbs))
        except ValueError:
            pass
    if int(requested_mbs) > 1:
        return int(requested_mbs)
    return max(1, int(recommend_stage5_tuning().get("micro_batch_size", 1)))


def _plan_length_bucketed_microbatches(
    step_indices: Sequence[int],
    seq_lens: Sequence[int],
    *,
    base_mbs: int = 2,
    max_mbs_short: int = 4,
    short_len: int = 1024,
    mid_len: int = 2048,
) -> list[list[int]]:
    """Group exact same-length rows inside one optimizer step into bounded micro-batches."""
    if int(base_mbs) <= 1:
        return [[int(i)] for i in step_indices]
    groups: list[list[int]] = []
    open_buckets: dict[int, list[int]] = {}
    for raw_i in step_indices:
        idx = int(raw_i)
        s_len = int(seq_lens[idx])
        if s_len <= int(short_len):
            cap = max(int(base_mbs), int(max_mbs_short))
        elif s_len <= int(mid_len):
            cap = min(int(base_mbs), 2)
        else:
            cap = 1
        bucket = open_buckets.get(s_len)
        if bucket is None or len(bucket) >= cap:
            bucket = [idx]
            open_buckets[s_len] = bucket
            groups.append(bucket)
        else:
            bucket.append(idx)
    return groups


def _collect_pre_head_batched(
    model: Any,
    batches: Sequence[torch.Tensor],
    *,
    get_pre_head_fn: Any,
    max_mbs_short: int = 8,
    max_mbs_mid: int = 4,
    short_len: int = 1024,
    mid_len: int = 2048,
) -> list[torch.Tensor]:
    """Collect Pass-1 teacher pre-head hidden states using exact-length micro-batching."""
    n_items = len(batches)
    if n_items == 0:
        return []
    env_mbs = os.environ.get("PACK_LLAMA_STAGE5_MBS", "").strip()
    force_single = env_mbs == "1"
    seq_lens = [int(b.shape[-1]) for b in batches]
    out: list[torch.Tensor | None] = [None] * n_items

    # Only batch 1D or [1, T] entries; leave pre-batched [B>1, T] rows standalone.
    bucketable: list[int] = []
    for i, b in enumerate(batches):
        if not force_single and (b.ndim == 1 or (b.ndim == 2 and b.shape[0] == 1)):
            bucketable.append(i)
        else:
            out[i] = get_pre_head_fn(model, b).detach().to(torch.float16).cpu()

    groups = _plan_length_bucketed_microbatches(
        bucketable,
        seq_lens,
        base_mbs=1 if force_single else max_mbs_mid,
        max_mbs_short=max_mbs_short,
        short_len=short_len,
        mid_len=mid_len,
    )
    for grp in groups:
        if len(grp) == 1:
            idx = grp[0]
            out[idx] = get_pre_head_fn(model, batches[idx]).detach().to(torch.float16).cpu()
        else:
            cat_in = torch.cat(
                [batches[i] if batches[i].ndim == 2 else batches[i].unsqueeze(0) for i in grp],
                dim=0,
            )
            cat_h = get_pre_head_fn(model, cat_in).detach().to(torch.float16).cpu()
            for row_i, idx in enumerate(grp):
                out[idx] = cat_h[row_i : row_i + 1].contiguous()
    return [t for t in out if t is not None]


def _should_keep_lm_head_on_gpu(
    lm_head_w: torch.Tensor | None,
    device: torch.device,
    *,
    headroom_bytes: int = 8 * 1024**3,
) -> bool:
    """Return True when free CUDA VRAM comfortably fits lm_head_w plus headroom."""
    if lm_head_w is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    if lm_head_w.device == device:
        return True
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    except RuntimeError:
        return False
    need_bytes = lm_head_w.numel() * lm_head_w.element_size() + int(headroom_bytes)
    return int(free_bytes) > int(need_bytes)


def run_exl3_torch_polish(
    out_dir: Any,
    ref_dir: Any,
    *,
    bits: float,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    mode: str = "fast",
    polish_suh: bool = True,
    polish_norms: bool = True,
    polish_bias: bool = True,
    steps: int = 64,
    lr: float = 1e-3,
    warmup_steps: int = 8,
    grad_accum: int = 8,
    anchor_wd: float = 5e-4,
    eval_every: int = 8,
    alpha: float = 0.1,
    chunk_size: int = 8192,
    micro_batch_size: int = 1,
    max_p99_regress: float = 0.03,
    shuffle_seed: int = 42,
    force: bool = False,
    bitrate_lr_scale: bool = True,
    huber_delta: float = -1.0,
    conf_gamma: float = 0.5,
    damp_eps: float = 1e-4,
    ulp_snap: bool = True,
    ulp_snap_use_ema: bool = True,
    use_compressed_exl3: bool = True,
    stream_layers: bool = False,
    slice_cols: int | None = None,
    teacher_cache_path: Path | str | None = None,
    output_multiplier: float | None = None,
    final_logit_softcapping: float | None = None,
    device: str | torch.device | None = None,
    token_weights: list[torch.Tensor] | None = None,
    cal_data_path: Path | str | None = None,
    row_pool_labels: Sequence[str] | None = None,
    auto_polish_mix: bool = True,
    polish_onpolicy_frac: float | None = None,
    disable_onq: bool = False,
) -> dict[str, Any]:
    """Differentiable PyTorch-autograd skewed-FKL scale polish for stock EXL3 checkpoints.

    Uses compressed _CompressedEXL3Linear (EXL3BilateralAutograd) when CUDA + exllamav3_ext are
    available (4-5x lower VRAM than FP16 reconstruction), optionally streams 1 decoder block at
    a time via StreamedBlockOffloader when stream_layers=True, jointly optimizes relative FP16
    suh + svh (+ optional RMSNorm weights & biases) against exact softcap-aware log-Huber
    confidence-weighted ChunkedSkewedFKL, and patches safetensors in-place only if held-out
    per-token Mean/Med/p99 KLD improves. Dispatches Qwen4* / Qwen4Exp* checkpoints to the
    native compressed-EXL3 differentiable Qwen4 runner with mandatory dual safety gates.
    """
    if mode == "off" or not should_run_polish(bits, force=force):
        return {
            "applied": False,
            "accepted": False,
            "reason": f"skipped: polish disabled for bpw={bits:.2f}",
        }
    if not train_batches or not val_batches:
        return {"applied": False, "accepted": False, "reason": "skipped: empty batches"}

    import gc
    import sys
    from pathlib import Path

    from safetensors import safe_open

    from ..contract import patch_tensors_in_place_batched
    from .qwen4_polish import is_qwen4_architecture, run_qwen4_exl3_polish

    root = Path(out_dir)
    ref_path = Path(ref_dir)
    if is_qwen4_architecture(root) or is_qwen4_architecture(ref_path):
        eff_q4_slice = (
            int(slice_cols)
            if slice_cols is not None
            else int(recommend_stage5_tuning()["slice_cols"])
        )
        q4_max_steps = 48 if str(mode).lower() == "deep" else 24
        return run_qwen4_exl3_polish(
            root,
            ref_path,
            bits=bits,
            train_batches=train_batches,
            val_batches=val_batches,
            mode=mode,
            steps=min(int(steps), q4_max_steps),
            warmup_steps=min(int(warmup_steps), 4),
            grad_accum=min(int(grad_accum), 4),
            anchor_wd=anchor_wd,
            eval_every=min(int(eval_every), 8),
            val_eval_limit=8,
            alpha=alpha,
            chunk_size=chunk_size,
            shuffle_seed=shuffle_seed,
            force=force,
            ulp_snap=ulp_snap,
            slice_cols=eff_q4_slice,
            teacher_cache_path=teacher_cache_path,
            device=device,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
            compressed_linear_cls=_CompressedEXL3Linear,
            collect_teacher_fn=_collect_streamed_teacher_pre_head,
            micro_batch_size=int(micro_batch_size) if int(micro_batch_size) > 1 else None,
            token_weights=token_weights,
            cal_data_path=cal_data_path,
            row_pool_labels=row_pool_labels,
            auto_polish_mix=auto_polish_mix,
            polish_onpolicy_frac=polish_onpolicy_frac,
            disable_onq=disable_onq,
        )

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    load_dt = (
        torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    )
    eff_slice_cols = (
        int(slice_cols) if slice_cols is not None else int(recommend_stage5_tuning()["slice_cols"])
    )
    shard_map = load_shard_map(root)
    use_stream = bool(stream_layers)
    is_gdn_dense = _is_gdn_dense_architecture(root) or _is_gdn_dense_architecture(ref_path)
    gdn_long_ctx_ok, gdn_max_val_seqlen = _check_gdn_long_context_batches(val_batches)
    if is_gdn_dense and not gdn_long_ctx_ok:
        return {
            "applied": False,
            "accepted": False,
            "reason": (
                f"gdn_dense_long_ctx_guard: max val seqlen {gdn_max_val_seqlen} < 2048; "
                "refusing short-context polish without long-context GDN validation"
            ),
            "gdn_dense": True,
            "gdn_max_val_seqlen": gdn_max_val_seqlen,
        }

    def _load_hf_model(on_cpu: bool) -> Any:
        from transformers import AutoModelForCausalLM

        dmap = None if on_cpu else {"": dev}
        kw: dict[str, Any] = {
            "torch_dtype": load_dt,
            "trust_remote_code": True,
        }
        if on_cpu:
            kw["low_cpu_mem_usage"] = True
        else:
            kw["device_map"] = dmap

        def _try_load(cls_obj: Any) -> Any:
            try:
                return cls_obj.from_pretrained(str(ref_dir), attn_implementation="sdpa", **kw)
            except (TypeError, NotImplementedError):
                return cls_obj.from_pretrained(str(ref_dir), **kw)
            except ValueError as exc:
                if "unrecognized configuration class" in str(exc).lower():
                    raise
                return cls_obj.from_pretrained(str(ref_dir), **kw)

        try:
            return _try_load(AutoModelForCausalLM)
        except ValueError:
            import transformers as _tf

            last_exc: Exception | None = None
            for cls_name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq"):
                cls_obj = getattr(_tf, cls_name, None)
                if cls_obj is None:
                    continue
                try:
                    return _try_load(cls_obj)
                except ValueError as exc:
                    last_exc = exc
            raise (last_exc or ValueError(f"Could not load model from {ref_dir}")) from last_exc

    def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
        base = getattr(mdl, "model", getattr(mdl, "transformer", None))
        if base is not None:
            base = getattr(base, "language_model", base)
            out = base(input_ids=ids, use_cache=False)
            return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
        return out.hidden_states[-1]

    # Pass 1: Collect teacher pre-lm_head hidden states and lm_head weight.
    # Budget Pass-1 teacher collection to the rows actually needed by `steps` so 64-128 step runs
    # do not compute BF16 hidden states for unused tail rows, while allowing prefix reuse across rungs.
    orig_train_batches = list(train_batches)
    n_needed = min(len(orig_train_batches), max(64, int(steps)))
    if len(orig_train_batches) > 128 and int(steps) <= 128:
        n_needed = min(n_needed, 128)
    train_batches = list(orig_train_batches[:n_needed])
    eff_token_weights_in: list[torch.Tensor] | None = (
        list(token_weights[:n_needed]) if token_weights is not None else None
    )
    eff_row_pool_labels: list[str] | None = (
        [str(lbl) for lbl in row_pool_labels[:n_needed]] if row_pool_labels is not None else None
    )

    teacher_train: list[torch.Tensor] | None = None
    teacher_val: list[torch.Tensor] | None = None
    lm_head_w: torch.Tensor | None = None
    eff_out_mult = 1.0 if output_multiplier is None else float(output_multiplier)
    eff_softcap = 0.0 if final_logit_softcapping is None else float(final_logit_softcapping)
    teacher: Any = None

    reused_quant_skeleton = False
    resolved_cache_path = resolve_teacher_cache_path(root, teacher_cache_path)
    save_cache_target = (
        resolved_cache_path
        if (resolved_cache_path is not None and resolved_cache_path.suffix.lower() != ".pt")
        else None
    )
    cache_fp = (
        _teacher_cache_fingerprint(ref_path, train_batches, val_batches)
        if resolved_cache_path is not None
        else None
    )

    def _prefix_fp(n_cached_tr: int) -> str | None:
        if n_cached_tr <= 0 or n_cached_tr > len(orig_train_batches):
            return None
        return _teacher_cache_fingerprint(ref_path, orig_train_batches[:n_cached_tr], val_batches)

    def _try_save_cache(
        lm_head_t: torch.Tensor,
        tr_h: list[torch.Tensor],
        va_h: list[torch.Tensor],
    ) -> None:
        if save_cache_target is None:
            return
        try:
            _save_teacher_cache(
                save_cache_target,
                lm_head_t,
                tr_h,
                va_h,
                fingerprint=cache_fp,
            )
            print(
                f"[pack-llama] stage5 saved teacher cache: {save_cache_target} "
                f"(tr={len(tr_h)}, va={len(va_h)})",
                file=sys.stderr,
                flush=True,
            )
        except OSError as exc:
            print(
                f"[pack-llama] warn: could not save teacher cache {save_cache_target}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    if resolved_cache_path is not None:
        cached = _load_teacher_cache(
            resolved_cache_path,
            len(train_batches),
            len(val_batches),
            expected_fingerprint=cache_fp,
            allow_prefix=True,
            prefix_fingerprint_fn=_prefix_fp,
        )
        if cached is not None:
            lm_head_cpu, teacher_train, teacher_val = cached
            if len(teacher_train) < len(train_batches):
                n_used = len(teacher_train)
                train_batches = train_batches[:n_used]
                if eff_token_weights_in is not None:
                    eff_token_weights_in = eff_token_weights_in[:n_used]
                if eff_row_pool_labels is not None:
                    eff_row_pool_labels = eff_row_pool_labels[:n_used]
            lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
            lm_head_w = lm_head_cpu.to(dtype=lm_head_dt).cpu()
            c_mult, c_cap = _read_logit_scaling_from_dir(ref_path)
            if output_multiplier is None:
                eff_out_mult = c_mult
            if final_logit_softcapping is None:
                eff_softcap = c_cap
            print(
                f"[pack-llama] stage5 reused teacher cache: {resolved_cache_path} "
                f"(tr={len(teacher_train)}, va={len(teacher_val)})",
                file=sys.stderr,
                flush=True,
            )

    if use_stream:
        if teacher_train is None or teacher_val is None or lm_head_w is None:
            try:
                (
                    teacher_train,
                    teacher_val,
                    lm_head_cpu,
                    s_mult,
                    s_cap,
                ) = _collect_streamed_teacher_pre_head(ref_path, train_batches, val_batches, dev)
                lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
                lm_head_w = lm_head_cpu.to(dtype=lm_head_dt).cpu()
                if output_multiplier is None:
                    eff_out_mult = s_mult
                if final_logit_softcapping is None:
                    eff_softcap = s_cap
                _try_save_cache(lm_head_cpu, teacher_train, teacher_val)
            except (ImportError, RuntimeError, ValueError, OSError, KeyError, AttributeError):
                teacher_train = None
                teacher_val = None
                lm_head_w = None
        if teacher_train is None or teacher_val is None or lm_head_w is None:
            # Fallback to CPU-resident HF teacher and reuse it directly for Pass 2 (no double 100 GB load).
            t_hf = _load_hf_model(on_cpu=True)
            t_hf.eval()
            cfg_out_mult, cfg_softcap = _extract_logit_scaling(getattr(t_hf, "config", None))
            eff_out_mult = cfg_out_mult if output_multiplier is None else float(output_multiplier)
            eff_softcap = (
                cfg_softcap if final_logit_softcapping is None else float(final_logit_softcapping)
            )
            lm_head_w = t_hf.get_output_embeddings().weight.detach().to(dtype=load_dt).cpu()
            with torch.no_grad():
                old_dev = dev
                try:
                    t_hf_layers = _find_decoder_layers(t_hf)
                    if t_hf_layers is None:
                        raise RuntimeError(
                            "Could not locate decoder layers for streamed teacher fallback"
                        )
                    base_m = getattr(t_hf, "model", getattr(t_hf, "transformer", None))
                    base_m = (
                        getattr(base_m, "language_model", base_m) if base_m is not None else t_hf
                    )
                    emb = t_hf.get_input_embeddings()
                    final_norm = getattr(base_m, "norm", getattr(base_m, "ln_f", None))
                    rot_fn = getattr(base_m, "rotary_emb", None)
                    t_off = StreamedBlockOffloader(t_hf_layers, old_dev)

                    def _stream_teacher_one(batch: torch.Tensor) -> torch.Tensor:
                        ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to("cpu")
                        h = emb(ids).to(old_dev)
                        seq_len = int(ids.shape[1])
                        pos_ids = (
                            torch.arange(seq_len, device=old_dev)
                            .unsqueeze(0)
                            .expand(ids.shape[0], -1)
                        )
                        pos_emb = rot_fn(h, pos_ids) if rot_fn is not None else None
                        for li in range(len(t_hf_layers)):
                            t_off.activate(li)
                            blk = t_hf_layers[li]
                            if pos_emb is not None:
                                b_out = blk(h, position_embeddings=pos_emb, use_cache=False)
                            else:
                                b_out = blk(h, use_cache=False)
                            h = b_out[0] if isinstance(b_out, tuple) else b_out
                            t_off.evict(li)
                        if final_norm is not None:
                            final_norm.to(old_dev)
                            h = final_norm(h)
                            final_norm.to("cpu")
                        return h.detach().to(torch.float16).cpu()

                    teacher_train = [_stream_teacher_one(b) for b in train_batches]
                    teacher_val = [_stream_teacher_one(b) for b in val_batches]
                    t_off.evict_all()
                except Exception as exc:
                    del t_hf
                    gc.collect()
                    return {
                        "applied": False,
                        "accepted": False,
                        "reason": f"stream_layers_unsupported: {exc}",
                    }
            _try_save_cache(lm_head_w, teacher_train, teacher_val)
            teacher = t_hf
        else:
            # Avoid loading a 100 GB CPU BF16 model when quant_dir already supplies non-trellis weights.
            skel = _build_skeleton_from_quant_dir(ref_path, root, shard_map, load_dt)
            if skel is not None:
                teacher = skel
                reused_quant_skeleton = True
            else:
                teacher = _load_hf_model(on_cpu=True)
                teacher.eval()
    else:
        if teacher_train is None or teacher_val is None or lm_head_w is None:
            t_ref = _load_hf_model(on_cpu=False)
            t_ref.eval()
            cfg_out_mult, cfg_softcap = _extract_logit_scaling(getattr(t_ref, "config", None))
            eff_out_mult = cfg_out_mult if output_multiplier is None else float(output_multiplier)
            eff_softcap = (
                cfg_softcap if final_logit_softcapping is None else float(final_logit_softcapping)
            )
            lm_head_dt = torch.float16 if _can_use_hgemm(dev) else load_dt
            lm_head_w = t_ref.get_output_embeddings().weight.detach().to(dtype=lm_head_dt).cpu()
            with torch.no_grad():
                teacher_train = _collect_pre_head_batched(
                    t_ref,
                    train_batches,
                    get_pre_head_fn=_get_pre_head,
                    max_mbs_short=8,
                    max_mbs_mid=4,
                )
                teacher_val = _collect_pre_head_batched(
                    t_ref,
                    val_batches,
                    get_pre_head_fn=_get_pre_head,
                    max_mbs_short=8,
                    max_mbs_mid=4,
                )
            _try_save_cache(lm_head_w, teacher_train, teacher_val)
            # Free the full BF16 teacher from GPU before Pass 2 starts at 0 GiB VRAM.
            del t_ref
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        skel = _build_skeleton_from_quant_dir(ref_path, root, shard_map, load_dt)
        if skel is not None:
            teacher = skel
            reused_quant_skeleton = True
        else:
            teacher = _load_hf_model(on_cpu=True)
            teacher.eval()

    # Pass 2: Replace every quantized decoder nn.Linear in-place with _CompressedEXL3Linear or _ScaledFrozenLinear!
    shard_tensors: dict[str, dict[str, torch.Tensor]] = {}

    def _load_key(key: str) -> torch.Tensor | None:
        rel = shard_map.get(key)
        if rel is None:
            return None
        if rel not in shard_tensors:
            with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                shard_tensors[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return shard_tensors[rel].get(key)

    for p in teacher.parameters():
        p.requires_grad_(False)

    param_dev = dev
    # Each entry: (checkpoint_key, trainable_param, export_fn, orig_dtype, is_relative_delta, k_bits, base_tensor_or_none)
    trainable: list[
        tuple[str, torch.nn.Parameter, Any, torch.dtype, bool, float, torch.Tensor | None]
    ] = []
    used_compressed = 0
    replaced_cuda_linears = 0
    # Store only module name strings so replaced nn.Linear weights are freed immediately.
    mod_names = [n for n, _ in teacher.named_modules()]
    for name in mod_names:
        if (
            not name
            or "lm_head" in name
            or "embed_tokens" in name
            or _is_non_text_module_name(name)
        ):
            continue
        try:
            mod = teacher.get_submodule(name)
        except AttributeError:
            continue
        if isinstance(mod, torch.nn.Linear):
            trellis = _load_key(f"{name}.trellis")
            suh = _load_key(f"{name}.suh")
            svh = _load_key(f"{name}.svh")
            if trellis is not None and suh is not None and svh is not None:
                k_bits = float(trellis.shape[2]) / 16.0
                mcg = _load_key(f"{name}.mcg") is not None
                mul1 = (_load_key(f"{name}.mul1") is not None) or (not mcg)
                bias_t = _load_key(f"{name}.bias")
                if bias_t is None and mod.bias is not None:
                    bias_t = mod.bias.detach().cpu()
                was_on_cuda = any(p.is_cuda for p in mod.parameters(recurse=False))
                k_dim = int(trellis.shape[0]) * 16
                n_dim = int(trellis.shape[1]) * 16
                can_compress = (
                    bool(use_compressed_exl3)
                    and _HAS_EXLLAMAV3_EXT
                    and dev.type == "cuda"
                    and k_dim % 128 == 0
                    and n_dim % 128 == 0
                )
                if can_compress:
                    layer_slice_cols = (
                        int(eff_slice_cols)
                        if slice_cols is not None
                        else compute_l2_slice_cols(k_dim, device=dev)
                    )
                    wrapped: Any = _CompressedEXL3Linear(
                        trellis.cpu() if use_stream else trellis.to(dev),
                        svh.to(param_dev),
                        suh.to(param_dev) if polish_suh else suh.to(param_dev),
                        bias_t.to(param_dev) if bias_t is not None else None,
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                        slice_cols=layer_slice_cols,
                        train_suh=polish_suh,
                        train_bias=polish_bias and (f"{name}.bias" in shard_map),
                    )
                    if not use_stream:
                        wrapped = wrapped.to(dev)
                    used_compressed += 1
                else:
                    w_rec_dev = dev if not use_stream else torch.device("cpu")
                    w_unit = _reconstruct_exl3_unit_weight(
                        trellis.to(dev),
                        None if polish_suh else suh.to(dev),
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                    ).to(w_rec_dev)
                    wrapped = _ScaledFrozenLinear(
                        w_unit,
                        svh.to(param_dev),
                        suh.to(param_dev) if polish_suh else None,
                        bias_t.to(param_dev) if bias_t is not None else None,
                        train_suh=polish_suh,
                        train_bias=polish_bias and (f"{name}.bias" in shard_map),
                    )
                    if not use_stream:
                        wrapped = wrapped.to(dev)
                parent_name, _, child_name = name.rpartition(".")
                parent = teacher.get_submodule(parent_name) if parent_name else teacher
                setattr(parent, child_name, wrapped)
                del mod
                if was_on_cuda:
                    replaced_cuda_linears += 1
                    if torch.cuda.is_available() and replaced_cuda_linears % 32 == 0:
                        torch.cuda.empty_cache()
                if polish_suh and wrapped.suh_delta is not None:
                    trainable.append(
                        (
                            f"{name}.suh",
                            wrapped.suh_delta,
                            wrapped.effective_suh,
                            suh.dtype,
                            True,
                            k_bits,
                            wrapped.suh_base,
                        )
                    )
                trainable.append(
                    (
                        f"{name}.svh",
                        wrapped.svh_delta,
                        wrapped.effective_svh,
                        svh.dtype,
                        True,
                        k_bits,
                        wrapped.svh_base,
                    )
                )
                if polish_bias and isinstance(wrapped.bias, torch.nn.Parameter):
                    dt_b = bias_t.dtype if bias_t is not None else torch.float16
                    trainable.append(
                        (
                            f"{name}.bias",
                            wrapped.bias,
                            lambda w=wrapped: w.bias,
                            dt_b,
                            False,
                            k_bits,
                            None,
                        )
                    )
            else:
                del mod
        elif polish_norms and "norm" in name.lower() and hasattr(mod, "weight"):
            w = getattr(mod, "weight", None)
            w_key = f"{name}.weight"
            w_disk = _load_key(w_key)
            if isinstance(w, torch.nn.Parameter) and w.ndim == 1 and w_disk is not None:
                w.data = w_disk.detach().to(device=param_dev, dtype=torch.float32).clone()
                w.requires_grad_(True)
                trainable.append((w_key, w, lambda p=w: p, w_disk.dtype, False, float(bits), None))
            del mod
        else:
            del mod

    shard_tensors.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not trainable:
        del teacher, lm_head_w
        gc.collect()
        return {
            "applied": False,
            "accepted": False,
            "reason": "skipped: no EXL3 svh tensors matched",
        }

    # Move remaining CPU non-trellis text decoder params/buffers (embeddings, norms, rotary) to dev
    # while keeping vision/MTP/lm_head stubs on CPU so they consume zero VRAM.
    if not use_stream:
        has_base = getattr(teacher, "model", getattr(teacher, "transformer", None)) is not None
        for m_name, mod in teacher.named_modules():
            if _is_non_text_module_name(m_name):
                continue
            if (has_base or reused_quant_skeleton) and _is_lm_head_module_name(m_name):
                continue
            for param in mod._parameters.values():
                if param is None or param.device == dev or param.requires_grad:
                    continue
                param.data = param.data.to(dev)
            for bname, buf in list(mod._buffers.items()):
                if buf is None or buf.device == dev:
                    continue
                mod._buffers[bname] = buf.to(dev)

    # Configure optional double-buffered block streaming for large models.
    stream_offloader: StreamedBlockOffloader | None = None
    stream_blocks: list[torch.nn.Module] | None = None
    stream_emb: Any = None
    stream_norm: Any = None
    stream_rot: Any = None
    stream_pos_embs: list[Any] = []
    if use_stream:
        stream_blocks = _find_decoder_layers(teacher)
        if not stream_blocks:
            del teacher, lm_head_w
            gc.collect()
            return {
                "applied": False,
                "accepted": False,
                "reason": "stream_layers_unsupported: could not locate decoder ModuleList",
            }
        base_m = getattr(teacher, "model", getattr(teacher, "transformer", None))
        base_m = getattr(base_m, "language_model", base_m) if base_m is not None else teacher
        stream_emb = teacher.get_input_embeddings()
        stream_norm = getattr(base_m, "norm", getattr(base_m, "ln_f", None))
        stream_rot = getattr(base_m, "rotary_emb", None)
        if stream_norm is not None:
            stream_norm.to(dev)
        stream_offloader = StreamedBlockOffloader(
            stream_blocks,
            dev,
            inner_tensor_attrs=("trellis", "w_unit", "weight", "q_weight"),
        )
        # Validate decoder block forward signature once on a tiny dummy pass.
        try:
            probe_ids = (
                train_batches[0] if train_batches[0].ndim == 2 else train_batches[0].unsqueeze(0)
            ).to("cpu")
            with torch.no_grad():
                h0 = stream_emb(probe_ids).to(dev)
                pos_ids = torch.arange(h0.shape[1], device=dev).unsqueeze(0).expand(h0.shape[0], -1)
                p_emb = stream_rot(h0, pos_ids) if stream_rot is not None else None
                stream_offloader.activate(0)
                if p_emb is not None:
                    _ = stream_blocks[0](h0, position_embeddings=p_emb, use_cache=False)
                else:
                    _ = stream_blocks[0](h0, use_cache=False)
                stream_offloader.evict(0)
            del h0, p_emb
        except Exception as exc:
            stream_offloader.evict_all()
            del teacher, lm_head_w
            gc.collect()
            return {
                "applied": False,
                "accepted": False,
                "reason": f"stream_layers_unsupported: {exc}",
            }
    orig_teacher_training: bool | None = None
    orig_layer_gc_flags: list[tuple[Any, bool]] = []
    try:
        if not use_stream and hasattr(teacher, "gradient_checkpointing_enable"):
            orig_teacher_training = bool(getattr(teacher, "training", False))
            orig_layer_gc_flags = [
                (layer, bool(layer.gradient_checkpointing))
                for layer in (_find_decoder_layers(teacher) or ())
                if hasattr(layer, "gradient_checkpointing")
            ]
            gc_guard = _enable_train_for_grad_ckpt_with_zero_dropout_guard(teacher)
            if gc_guard["pinned_dropouts"] and gc_guard["training_enabled"]:
                with torch.no_grad():
                    probe_b = train_batches[0]
                    p_out1 = _get_pre_head(teacher, probe_b)
                    p_out2 = _get_pre_head(teacher, probe_b)
                    if not torch.equal(p_out1, p_out2):
                        teacher.eval()
                        gc_guard["training_enabled"] = False
                        gc_guard["gc_enabled"] = False
                        gc_guard["failed_closed"] = True
                        gc_guard["reason"] = "non_deterministic_after_pinning_dropout"

        # Keep lm_head_w GPU-resident when VRAM comfortably allows to eliminate H2D churn + sync.
        if not use_stream and _should_keep_lm_head_on_gpu(lm_head_w, dev):
            assert lm_head_w is not None
            lm_head_w = lm_head_w.to(dev)

        def _embed_for_stream(batch: torch.Tensor) -> tuple[torch.Tensor, Any]:
            ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to("cpu")
            with torch.no_grad():
                h0 = stream_emb(ids).to(dev)
                if stream_rot is not None:
                    pos_ids = (
                        torch.arange(h0.shape[1], device=dev).unsqueeze(0).expand(h0.shape[0], -1)
                    )
                    p_emb = stream_rot(h0, pos_ids)
                else:
                    p_emb = None
            return h0, p_emb

        def _stream_block_fwd(blk: torch.nn.Module, h_in: torch.Tensor, m_idx: int) -> torch.Tensor:
            p_emb = stream_pos_embs[m_idx] if m_idx < len(stream_pos_embs) else None
            out = (
                blk(h_in, position_embeddings=p_emb, use_cache=False)
                if p_emb is not None
                else blk(h_in, use_cache=False)
            )
            return out[0] if isinstance(out, tuple) else out

        originals = {k: p.detach().clone() for k, p, *_ in trainable}

        def _eval_val_kld(
            *, return_loop_rate: bool = False
        ) -> tuple[dict[str, float], float] | dict[str, float]:
            kls: list[torch.Tensor] = []
            val_hiddens: list[torch.Tensor] = []
            assert lm_head_w is not None
            with torch.no_grad(), TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                for idx, batch in enumerate(val_batches):
                    if use_stream and stream_offloader is not None and stream_blocks is not None:
                        h_s, p_emb = _embed_for_stream(batch)
                        for li in range(len(stream_blocks)):
                            stream_offloader.activate(li)
                            b_out = (
                                stream_blocks[li](h_s, position_embeddings=p_emb, use_cache=False)
                                if p_emb is not None
                                else stream_blocks[li](h_s, use_cache=False)
                            )
                            h_s = b_out[0] if isinstance(b_out, tuple) else b_out
                            stream_offloader.evict(li)
                        if stream_norm is not None:
                            h_s = stream_norm(h_s)
                    else:
                        h_s = _get_pre_head(teacher, batch)
                    if return_loop_rate:
                        val_hiddens.append(h_s.detach().cpu())
                    h_t = teacher_val[idx].to(dev)
                    tok_kl = _chunked_kl_per_token(
                        h_s,
                        h_t,
                        lhw_dev,
                        chunk_size=chunk_size,
                        output_multiplier=eff_out_mult,
                        final_logit_softcapping=eff_softcap,
                    )
                    kls.append(tok_kl.cpu())
                loop_r = (
                    greedy_loop_rate_from_hidden(val_hiddens, lhw_dev, chunk_size=chunk_size)
                    if return_loop_rate
                    else 0.0
                )
            vec = torch.cat(kls, dim=0).to(torch.float32)
            stats = {
                "mean": float(vec.mean().item()),
                "med": float(vec.median().item()),
                "p99": float(torch.quantile(vec, 0.99).item())
                if vec.numel() > 1
                else float(vec.max().item()),
            }
            if return_loop_rate:
                return stats, loop_r
            return stats

        def _run_student_hidden_no_grad(batch: torch.Tensor) -> torch.Tensor:
            if use_stream and stream_offloader is not None and stream_blocks is not None:
                h_s, p_emb = _embed_for_stream(batch)
                for li in range(len(stream_blocks)):
                    stream_offloader.activate(li)
                    b_out = (
                        stream_blocks[li](h_s, position_embeddings=p_emb, use_cache=False)
                        if p_emb is not None
                        else stream_blocks[li](h_s, use_cache=False)
                    )
                    h_s = b_out[0] if isinstance(b_out, tuple) else b_out
                    stream_offloader.evict(li)
                if stream_norm is not None:
                    h_s = stream_norm(h_s)
                return h_s
            return _get_pre_head(teacher, batch)

        onq_frac = resolve_onq_fraction(bits, polish_onpolicy_frac, disable_onq=disable_onq)
        eff_token_weights = eff_token_weights_in
        if eff_token_weights is None and cal_data_path is not None:
            eff_token_weights = load_cal_token_weights(cal_data_path, len(train_batches))

        if onq_frac > 0.0:
            before_res = _eval_val_kld(return_loop_rate=True)
            assert isinstance(before_res, tuple)
            before_kld, loop_rate_before = before_res
        else:
            before_raw = _eval_val_kld()
            assert isinstance(before_raw, dict)
            before_kld = before_raw
            loop_rate_before = 0.0
        loop_rate_after = loop_rate_before
        best_kld = dict(before_kld)
        best_state = {k: p.detach().clone() for k, p, *_ in trainable}

        # Optional automatic pool KL scan & Group-DRO row weighting via solve_polish_cal_mix.
        auto_polish_mix_weights: dict[str, float] | None = None
        row_weights: torch.Tensor | None = None
        if auto_polish_mix and eff_row_pool_labels is not None and len(eff_row_pool_labels) > 0:
            eff_labels = [str(lbl) for lbl in eff_row_pool_labels[: len(train_batches)]]
            if len(eff_labels) == len(train_batches):
                scan_limit = min(len(train_batches), 64)
                scan_step = max(1, len(train_batches) // scan_limit)
                scan_indices = list(range(0, len(train_batches), scan_step))[:scan_limit]
                pool_kl_sums: dict[str, float] = {}
                pool_kl_cnts: dict[str, int] = {}
                with torch.no_grad(), TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                    for s_idx in scan_indices:
                        h_s = _run_student_hidden_no_grad(train_batches[s_idx])
                        h_t = teacher_train[s_idx].to(dev)
                        tok_kl = _chunked_kl_per_token(
                            h_s,
                            h_t,
                            lhw_dev,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                        lbl = eff_labels[s_idx]
                        pool_kl_sums[lbl] = pool_kl_sums.get(lbl, 0.0) + float(tok_kl.mean().item())
                        pool_kl_cnts[lbl] = pool_kl_cnts.get(lbl, 0) + 1
                pool_kl_gaps = {
                    lbl: pool_kl_sums[lbl] / float(pool_kl_cnts[lbl]) for lbl in pool_kl_sums
                }
                row_weights, auto_polish_mix_weights = resolve_auto_polish_row_weights(
                    pool_kl_gaps, eff_labels
                )
                print(
                    f"[pack-llama] stage5 auto_polish_mix weights={auto_polish_mix_weights}",
                    file=sys.stderr,
                    flush=True,
                )

        eff_huber_delta = (
            2.5 * max(float(before_kld["med"]), 1e-4)
            if float(huber_delta) < 0.0
            else float(huber_delta)
        )
        eff_conf_gamma = max(0.0, float(conf_gamma))

        # Build bitrate-scaled AdamW param groups so high-bit tensors never thrash >1 FP16 ULP.
        grouped_params: dict[float, list[torch.nn.Parameter]] = {}
        for _, p, _, _, is_rel, k_b, _ in trainable:
            if is_rel:
                if bitrate_lr_scale:
                    mult = min(2.0, max(0.15, 2.0 ** (-(float(k_b) - 2.5))))
                    lr_grp = round(float(lr) * mult, 10)
                else:
                    lr_grp = float(lr)
            else:
                lr_grp = float(lr) * 0.3
            grouped_params.setdefault(lr_grp, []).append(p)
        param_groups = [{"params": ps, "lr": g_lr} for g_lr, ps in sorted(grouped_params.items())]
        all_cuda = dev.type == "cuda" and all(p.is_cuda for _, p, *_ in trainable)
        opt_eps = max(1e-8, float(damp_eps))
        if all_cuda:
            try:
                opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, fused=True)
            except (RuntimeError, TypeError):
                opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)
        else:
            opt = torch.optim.AdamW(param_groups, eps=opt_eps, weight_decay=0.0, foreach=None)
        total_steps = max(1, int(steps))
        wu = max(0, min(int(warmup_steps), total_steps - 1))

        def _lr_lambda(s: int) -> float:
            if wu > 0 and s < wu:
                return float(s + 1) / float(wu)
            prog = float(s - wu) / float(max(1, total_steps - wu))
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        accum = max(1, int(grad_accum))
        mbs = _resolve_stage5_mbs(micro_batch_size)
        n_train = len(train_batches)
        g_shuf = torch.Generator(device="cpu")
        g_shuf.manual_seed(int(shuffle_seed))
        train_order = torch.randperm(n_train, generator=g_shuf).tolist()
        losses: list[float] = []
        val_history: list[dict[str, Any]] = [{"step": 0, **before_kld}]
        batch_cursor = 0
        ema_start_step = max(0, total_steps - 8)
        ema_decay = 0.8
        ema_grads: dict[str, torch.Tensor] = {}

        def _build_bucket_micro_batch(
            grp_indices: Sequence[int],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, float]:
            assert teacher_train is not None
            if len(grp_indices) == 1:
                idx = int(grp_indices[0])
                bx = train_batches[idx]
                bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
                row_len = int(bx2.shape[-1])
                tw = (
                    align_token_weights_for_batch(
                        eff_token_weights[idx], row_len, torch.device("cpu")
                    )
                    if (eff_token_weights is not None and idx < len(eff_token_weights))
                    else None
                )
                rw = float(row_weights[idx].item()) if row_weights is not None else 1.0
                return bx2, teacher_train[idx].to(dev), tw, None, rw

            picked_x: list[torch.Tensor] = []
            picked_t: list[torch.Tensor] = []
            picked_tw: list[torch.Tensor] = []
            picked_rw: list[float] = []
            has_any_tw = False
            row_len = 0
            for raw_idx in grp_indices:
                idx = int(raw_idx)
                bx = train_batches[idx]
                bx2 = bx if bx.ndim == 2 else bx.unsqueeze(0)
                row_len = int(bx2.shape[-1])
                picked_x.append(bx2)
                picked_t.append(teacher_train[idx])
                if eff_token_weights is not None and idx < len(eff_token_weights):
                    has_any_tw = True
                    w_row = align_token_weights_for_batch(
                        eff_token_weights[idx], row_len, torch.device("cpu")
                    )
                    assert w_row is not None
                    picked_tw.append(w_row)
                else:
                    picked_tw.append(torch.ones((row_len,), dtype=torch.float32))
                picked_rw.append(float(row_weights[idx].item()) if row_weights is not None else 1.0)

            sum_rw = sum(picked_rw)
            rw_uniform = all(abs(r - picked_rw[0]) <= 1e-12 for r in picked_rw)
            if has_any_tw or not rw_uniform:
                eff_w_rows: list[torch.Tensor] = []
                for w_row, rw in zip(picked_tw, picked_rw, strict=True):
                    denom_r = float(w_row.sum().item())
                    if denom_r > 1e-12:
                        eff_w_rows.append(w_row * (rw / denom_r))
                    else:
                        eff_w_rows.append(torch.zeros_like(w_row))
                cat_tw: torch.Tensor | None = torch.cat(eff_w_rows, dim=0)
            else:
                cat_tw = None

            onq_w = (
                build_onq_weights(
                    len(grp_indices) * row_len,
                    onq_frac,
                    dev,
                    per_row_len=row_len,
                    row_weights=picked_rw,
                )
                if onq_frac > 0.0
                else None
            )
            return (
                torch.cat(picked_x, dim=0),
                torch.cat(picked_t, dim=0).to(dev),
                cat_tw,
                onq_w,
                sum_rw,
            )

        def _compute_batch_loss(
            h_s: torch.Tensor,
            h_t: torch.Tensor,
            lm_w: torch.Tensor,
            tok_w: torch.Tensor | None,
            onq_w: torch.Tensor | None,
            weight_sum: float,
        ) -> torch.Tensor:
            lm_w_dev = lm_w if lm_w.device == h_s.device else lm_w.to(h_s.device)
            if tok_w is not None or onq_frac > 0.0 or onq_w is not None:
                # Fused single 2-pass loop handles token_weights + OnQ with 0 extra lm_head matmuls.
                base_loss = weighted_chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_w_dev,
                    tok_w,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                    onq_frac=onq_frac,
                    onq_weights=onq_w,
                    triton_pass2_fn=triton_skewed_fkl_chunk_pass2 if _HAS_TRITON else None,
                )
            else:
                base_loss = chunked_skewed_fkl(
                    h_s,
                    h_t,
                    lm_w_dev,
                    alpha=alpha,
                    chunk_size=chunk_size,
                    output_multiplier=eff_out_mult,
                    final_logit_softcapping=eff_softcap,
                    huber_delta=eff_huber_delta,
                    conf_gamma=eff_conf_gamma,
                )
            return base_loss * float(weight_sum)

        oom_capped_rows = 0
        for step in range(total_steps):
            while True:
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                saved_cursor = batch_cursor
                step_indices = [train_order[(batch_cursor + j) % n_train] for j in range(accum)]
                batch_cursor += accum
                seq_lens = [int(b.shape[-1]) for b in train_batches]
                bucket_groups = _plan_length_bucketed_microbatches(
                    step_indices,
                    seq_lens,
                    base_mbs=mbs,
                    max_mbs_short=4 if mbs >= 2 else 1,
                )
                try:
                    if use_stream and stream_offloader is not None and stream_blocks is not None:
                        micro_h0: list[torch.Tensor] = []
                        micro_ht: list[torch.Tensor] = []
                        micro_tw: list[torch.Tensor | None] = []
                        micro_onqw: list[torch.Tensor | None] = []
                        micro_ws: list[float] = []
                        stream_pos_embs.clear()
                        for grp in bucket_groups:
                            bx, h_t, tw, onq_w, ws = _build_bucket_micro_batch(grp)
                            h0, p_emb = _embed_for_stream(bx)
                            micro_h0.append(h0)
                            micro_ht.append(h_t.cpu())
                            micro_tw.append(tw)
                            micro_onqw.append(onq_w)
                            micro_ws.append(ws)
                            stream_pos_embs.append(p_emb)
                        n_mb_grp = float(max(1, len(micro_h0)))

                        with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:

                            def _stream_loss_fn(
                                h_last: torch.Tensor,
                                m_idx: int,
                                _lw: torch.Tensor = lhw_dev,
                                _mht: list[torch.Tensor] = micro_ht,
                                _mtw: list[torch.Tensor | None] = micro_tw,
                                _monq: list[torch.Tensor | None] = micro_onqw,
                                _mws: list[float] = micro_ws,
                                _nm: float = n_mb_grp,
                            ) -> torch.Tensor:
                                h_s = stream_norm(h_last) if stream_norm is not None else h_last
                                return _compute_batch_loss(
                                    h_s,
                                    _mht[m_idx].to(dev),
                                    _lw,
                                    _mtw[m_idx],
                                    _monq[m_idx],
                                    _mws[m_idx],
                                ) * (_nm / float(accum))

                            s_info = streamed_layer_stage5_step(
                                stream_blocks,
                                micro_h0,
                                _stream_loss_fn,
                                block_forward=_stream_block_fwd,
                                offloader=stream_offloader,
                                compute_device=dev,
                            )
                        step_loss = float(s_info["loss"])
                        stream_pos_embs.clear()
                    else:
                        with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                            for grp in bucket_groups:
                                bx, h_t, tw, onq_w, ws = _build_bucket_micro_batch(grp)
                                h_s = _get_pre_head(teacher, bx)
                                kl_loss = _compute_batch_loss(h_s, h_t, lhw_dev, tw, onq_w, ws)
                                (kl_loss / float(accum)).backward()
                                step_loss += float(kl_loss.detach().item()) / float(accum)
                    break
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    stream_pos_embs.clear()
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    capped_b, capped_tw, capped_th, n_cap = cap_batches_for_oom(
                        train_batches,
                        max_seq_len=4096,
                        token_weights=eff_token_weights,
                        teacher_hiddens=teacher_train,
                    )
                    if n_cap > 0:
                        train_batches = capped_b
                        eff_token_weights = capped_tw
                        if capped_th is not None:
                            teacher_train = capped_th
                        oom_capped_rows += n_cap
                        batch_cursor = saved_cursor
                        continue
                    raise

            if anchor_wd > 0.0:
                with torch.no_grad():
                    g_list: list[torch.Tensor] = []
                    p_list: list[torch.Tensor] = []
                    o_list: list[torch.Tensor] = []
                    for key, p, *_ in trainable:
                        if p.grad is not None:
                            g_list.append(p.grad)
                            p_list.append(p.detach())
                            o_list.append(originals[key])
                    if g_list:
                        try:
                            diffs = torch._foreach_sub(p_list, o_list)
                            torch._foreach_add_(g_list, diffs, alpha=float(anchor_wd))
                        except RuntimeError:
                            for g_t, p_t, o_t in zip(g_list, p_list, o_list, strict=True):
                                g_t.add_(p_t - o_t, alpha=float(anchor_wd))

            if ulp_snap and ulp_snap_use_ema and step >= ema_start_step:
                with torch.no_grad():
                    for key, p, _, dt, is_rel, _, _ in trainable:
                        if is_rel and dt == torch.float16 and p.grad is not None:
                            # Keep EMA grads on each parameter's own device (no blocking D2H copies).
                            g_cur = p.grad.detach().float()
                            if key in ema_grads:
                                ema_grads[key].mul_(ema_decay).add_(g_cur, alpha=1.0 - ema_decay)
                            else:
                                ema_grads[key] = g_cur.clone()

            torch.nn.utils.clip_grad_norm_([p for _, p, *_ in trainable], max_norm=1.0)
            opt.step()
            sched.step()
            losses.append(step_loss)

            if ((step + 1) % max(1, int(eval_every)) == 0) or (step + 1 == total_steps):
                if onq_frac > 0.0:
                    cand_res = _eval_val_kld(return_loop_rate=True)
                    assert isinstance(cand_res, tuple)
                    cand_kld, cand_loop = cand_res
                else:
                    cand_raw = _eval_val_kld()
                    assert isinstance(cand_raw, dict)
                    cand_kld = cand_raw
                    cand_loop = loop_rate_before
                ok_cand, _cand_reason = evaluate_polish_rollback(
                    best_kld, cand_kld, max_p99_regress=max_p99_regress
                )
                val_history.append(
                    {
                        "step": step + 1,
                        "train_loss": step_loss,
                        **cand_kld,
                        "ok": ok_cand,
                        "loop_rate": cand_loop,
                    }
                )
                if ok_cand and cand_kld["mean"] < best_kld["mean"]:
                    best_kld = dict(cand_kld)
                    best_state = {k: p.detach().clone() for k, p, *_ in trainable}
                    loop_rate_after = cand_loop

        # Restore best held-out snapshot.
        with torch.no_grad():
            for key, p, *_ in trainable:
                p.copy_(best_state[key])

        after_kld = best_kld
        accepted, reason = evaluate_polish_rollback(
            before_kld, after_kld, max_p99_regress=max_p99_regress
        )
        if after_kld["mean"] >= before_kld["mean"]:
            accepted = False
            reason = f"rejected: no held-out mean improvement ({before_kld['mean']:.5g} -> {after_kld['mean']:.5g})"

        onq_gate_ok = True
        if accepted and onq_frac > 0.0:
            onq_gate_ok, onq_reason = check_onq_rollback_gate(
                val_kld_before=before_kld["mean"],
                val_kld_after=after_kld["mean"],
                loop_rate_before=loop_rate_before,
                loop_rate_after=loop_rate_after,
            )
            if not onq_gate_ok:
                accepted = False
                reason = onq_reason

        # Optional gradient-guided FP16 ULP snapping (zero val leakage).
        # Reuses EMA training gradients when ulp_snap_use_ema=True to skip extra fwd+bwd passes.
        ulp_snap_kept = False
        snapped_export: dict[str, torch.Tensor] = {}
        if accepted and ulp_snap:
            snap_grads: dict[str, torch.Tensor] = {}
            if ulp_snap_use_ema and ema_grads:
                snap_grads = ema_grads
            else:
                opt.zero_grad(set_to_none=True)
                n_snap = min(4, n_train)
                if use_stream and stream_offloader is not None and stream_blocks is not None:
                    snap_h0: list[torch.Tensor] = []
                    snap_ht: list[torch.Tensor] = []
                    stream_pos_embs.clear()
                    for s_i in range(n_snap):
                        idx = train_order[s_i]
                        h0, p_emb = _embed_for_stream(train_batches[idx])
                        snap_h0.append(h0)
                        snap_ht.append(teacher_train[idx].cpu())
                        stream_pos_embs.append(p_emb)
                    with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:

                        def _snap_loss_fn(
                            h_last: torch.Tensor, m_idx: int, _lw: torch.Tensor = lhw_dev
                        ) -> torch.Tensor:
                            h_s = stream_norm(h_last) if stream_norm is not None else h_last
                            return chunked_skewed_fkl(
                                h_s,
                                snap_ht[m_idx].to(dev),
                                _lw,
                                alpha=alpha,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                                huber_delta=eff_huber_delta,
                                conf_gamma=eff_conf_gamma,
                            )

                        streamed_layer_stage5_step(
                            stream_blocks,
                            snap_h0,
                            _snap_loss_fn,
                            block_forward=_stream_block_fwd,
                            offloader=stream_offloader,
                            compute_device=dev,
                        )
                    stream_pos_embs.clear()
                else:
                    with TemporaryDeviceContext(lm_head_w, dev) as lhw_dev:
                        for s_i in range(n_snap):
                            idx = train_order[s_i]
                            h_s = _get_pre_head(teacher, train_batches[idx])
                            h_t = teacher_train[idx].to(dev)
                            kl_s = chunked_skewed_fkl(
                                h_s,
                                h_t,
                                lhw_dev,
                                alpha=alpha,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                                huber_delta=eff_huber_delta,
                                conf_gamma=eff_conf_gamma,
                            )
                            (kl_s / float(n_snap)).backward()
                snap_grads = {
                    key: p.grad.detach().float()
                    for key, p, _, dt, is_rel, _, _ in trainable
                    if is_rel and dt == torch.float16 and p.grad is not None
                }

            with torch.no_grad():
                for key, p, export_fn, dt, is_rel, _, base_t in trainable:
                    g_snap = snap_grads.get(key)
                    if is_rel and dt == torch.float16 and g_snap is not None and base_t is not None:
                        g_snap_dev = g_snap.to(device=base_t.device, dtype=torch.float32)
                        eff = export_fn().detach().float()
                        g_eff = g_snap_dev * torch.where(base_t.detach().float() >= 0.0, 1.0, -1.0)
                        cand16 = snap_fp16_with_grad(eff, g_eff, midpoint_band=0.5)
                        snapped_export[key] = cand16
                        # Write snapped delta into p temporarily to evaluate exact held-out KLD.
                        safe_base = torch.where(
                            base_t.abs() > 1e-12, base_t, torch.ones_like(base_t)
                        )
                        p.copy_(
                            torch.where(base_t.abs() > 1e-12, cand16.float() / safe_base - 1.0, p)
                        )
                snap_kld = _eval_val_kld()
                assert isinstance(snap_kld, dict)
                ok_snap, _ = evaluate_polish_rollback(
                    after_kld, snap_kld, max_p99_regress=max_p99_regress
                )
                if ok_snap and snap_kld["mean"] < after_kld["mean"]:
                    after_kld = snap_kld
                    ulp_snap_kept = True
                else:
                    snapped_export.clear()
                    for key, p, *_ in trainable:
                        p.copy_(best_state[key])

        patched_keys: list[str] = []
        if accepted:
            with torch.no_grad():
                by_shard: dict[str, dict[str, torch.Tensor]] = {}
                for key, _, export_fn, dt, *_ in trainable:
                    rel = shard_map.get(key)
                    if rel is not None:
                        if key in snapped_export:
                            val_t = snapped_export[key].to(dt).cpu()
                        else:
                            val_t = export_fn().detach().to(dt).cpu()
                        by_shard.setdefault(rel, {})[key] = val_t
                        patched_keys.append(key)
                header_cache: dict[Any, Any] = {}
                for rel, updates in by_shard.items():
                    patch_tensors_in_place_batched(root / rel, updates, header_cache=header_cache)
        else:
            with torch.no_grad():
                for key, p, *_ in trainable:
                    p.copy_(originals[key])

        if stream_offloader is not None:
            stream_offloader.evict_all()
    finally:
        if teacher is not None and orig_teacher_training is not None:
            teacher.train(orig_teacher_training)
            for _layer_ref, _orig_gc in orig_layer_gc_flags:
                if hasattr(_layer_ref, "gradient_checkpointing"):
                    _layer_any: Any = _layer_ref
                    _layer_any.gradient_checkpointing = _orig_gc
    teacher = None
    lm_head_w = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "applied": True,
        "accepted": accepted,
        "reason": reason,
        "num_params": len(trainable),
        "used_compressed": used_compressed,
        "stream_layers": use_stream,
        "reused_quant_skeleton": reused_quant_skeleton,
        "gdn_dense": is_gdn_dense,
        "steps": len(losses),
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "before_kld": before_kld,
        "after_kld": after_kld,
        "val_history": val_history,
        "patched_keys": len(patched_keys),
        "ulp_snap_kept": ulp_snap_kept,
        "output_multiplier": eff_out_mult,
        "final_logit_softcapping": eff_softcap,
        "huber_delta": eff_huber_delta,
        "conf_gamma": eff_conf_gamma,
        "onq_frac": onq_frac,
        "onq_gate_ok": onq_gate_ok,
        "loop_rate_before": loop_rate_before,
        "loop_rate_after": loop_rate_after,
        "auto_polish_mix_weights": auto_polish_mix_weights,
        "used_token_weights": eff_token_weights is not None,
        "oom_capped_rows": oom_capped_rows,
    }
