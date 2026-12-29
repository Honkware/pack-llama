"""In-place HF AutoModel submodule surgery, compressed EXL3 linears, and zero-dropout ckpt guard."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .autograd import EXL3BilateralAutograd, ste_bf16, ste_fp16
from .loss_stream import _exllamav3_ext as exllamav3_ext
from .loss_stream import run_unified_chunked_skewed_fkl


def _probe_norm_weight_offset(mod: nn.Module, w0: torch.Tensor) -> tuple[float, str]:
    """Detect whether a 1D norm applies ``w`` (c=0.0) or ``(1 + w)`` (c=1.0) using an odd-symmetric unit-RMS probe."""
    if w0.ndim != 1 or w0.numel() < 2:
        return 0.0, "additive"
    n = int(w0.numel())
    v = torch.empty((1, 1, n), dtype=torch.float32, device=w0.device)
    v[..., 0::2] = 1.0
    v[..., 1::2] = -1.0
    if n % 2 == 1:
        # Ensure exact unit RMS for odd vector lengths.
        v = v / v.square().mean().sqrt().clamp_min(1e-12)
    try:
        with torch.no_grad():
            y_pos = mod(v.to(w0.dtype))
            y_neg = mod(-v.to(w0.dtype))
        if isinstance(y_pos, tuple):
            y_pos = y_pos[0]
        if isinstance(y_neg, tuple):
            y_neg = y_neg[0]
        g_eff = 0.5 * (y_pos.float() - y_neg.float()).reshape(-1) / v.reshape(-1)
        diff = g_eff - w0.detach().float()
        offset = float(torch.median(diff).item())
    except (RuntimeError, TypeError, ValueError):
        return 0.0, "additive"
    if abs(offset - 1.0) < 0.05 and float((diff - 1.0).abs().max().item()) < 0.05:
        return 1.0, "log"
    if abs(offset) < 0.05 and float(diff.abs().max().item()) < 0.05:
        return 0.0, "log"
    return 0.0, "additive"


class _LogCoordNormState:
    """Attach bounded multiplicative log-coordinate delta to a 1D norm via forward_pre_hook."""

    def __init__(
        self,
        mod: nn.Module,
        w_disk: torch.Tensor,
        *,
        offset_c: float,
        max_norm_delta: float = 0.06,
    ) -> None:
        self.mod = mod
        self.offset_c = float(offset_c)
        self.orig_dtype = w_disk.dtype
        self.max_norm_delta = float(max_norm_delta)
        orig_w = mod.weight
        w_dev = orig_w.device if isinstance(orig_w, torch.Tensor) else w_disk.device
        w0 = w_disk.detach().to(device=w_dev, dtype=torch.float32).clone()
        g_base = w0 + self.offset_c
        active_mask = (g_base.abs() >= 1e-4).to(torch.float32)
        self.g_base = g_base
        self.delta = nn.Parameter(torch.zeros_like(w0, dtype=torch.float32))
        self.orig_weight: nn.Parameter | None = orig_w if isinstance(orig_w, nn.Parameter) else None
        mod.register_buffer("_pl_norm_g_base", g_base, persistent=False)
        mod.register_buffer("_pl_norm_active_mask", active_mask, persistent=False)
        mod.register_parameter("_pl_norm_delta", self.delta)
        mod._parameters.pop("weight", None)
        object.__setattr__(mod, "weight", self.effective_weight().detach())
        self._hook = mod.register_forward_pre_hook(self._pre_hook)

    def effective_weight(self) -> torch.Tensor:
        delta_p: Any = self.mod._pl_norm_delta
        g_base: Any = self.mod._pl_norm_g_base
        active_mask: Any = self.mod._pl_norm_active_mask
        d = delta_p.clamp(-self.max_norm_delta, self.max_norm_delta) * active_mask
        g_eff = g_base * torch.exp(d)
        raw_w = g_eff - self.offset_c
        return ste_bf16(raw_w) if self.orig_dtype == torch.bfloat16 else ste_fp16(raw_w)

    def _pre_hook(self, mod: nn.Module, _args: Any) -> None:
        object.__setattr__(mod, "weight", self.effective_weight())

    def detach_hook(self) -> None:
        self._hook.remove()
        if "weight" in self.mod.__dict__:
            object.__delattr__(self.mod, "weight")
        self.mod._parameters["weight"] = self.orig_weight


class _ScaledFrozenLinear(torch.nn.Module):
    """Exact bit-for-bit EXL3 linear surrogate: frozen Hadamard trellis Q_had [out, in] + trainable FP16 suh [in] & svh [out].

    Uses bounded multiplicative log-coordinates (`base * exp(clamp(delta, -d_max, d_max))`)
    so updates remain strictly sign-preserving and symmetric across scale ratios.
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
        max_scale_delta: float = 0.12,
    ) -> None:
        super().__init__()
        self.w_unit: torch.Tensor
        self.svh_base: torch.Tensor
        self.suh_base: torch.Tensor | None
        self.max_scale_delta = max(0.0, float(max_scale_delta))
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
        d = (
            self.svh_delta.clamp(-self.max_scale_delta, self.max_scale_delta)
            if self.max_scale_delta > 0.0
            else self.svh_delta
        )
        return self.svh_base * torch.exp(d)

    def effective_suh(self) -> torch.Tensor | None:
        if self.suh_base is None:
            return None
        if self.suh_delta is None:
            return self.suh_base
        d = (
            self.suh_delta.clamp(-self.max_scale_delta, self.max_scale_delta)
            if self.max_scale_delta > 0.0
            else self.suh_delta
        )
        return self.suh_base * torch.exp(d)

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
        max_scale_delta: float = 0.12,
    ) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.trellis: torch.Tensor
        self.svh_base: torch.Tensor
        self.suh_base: torch.Tensor
        self.max_scale_delta = max(0.0, float(max_scale_delta))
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
        d = (
            self.svh_delta.clamp(-self.max_scale_delta, self.max_scale_delta)
            if self.max_scale_delta > 0.0
            else self.svh_delta
        )
        return self.svh_base * torch.exp(d)

    def effective_suh(self) -> torch.Tensor:
        if self.suh_delta is None:
            return self.suh_base
        d = (
            self.suh_delta.clamp(-self.max_scale_delta, self.max_scale_delta)
            if self.max_scale_delta > 0.0
            else self.suh_delta
        )
        return self.suh_base * torch.exp(d)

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
            "active_gc_layers": 0,
            "attn_impl": None,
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

    stride = (
        max(1, int(ckpt_stride)) if ckpt_stride is not None else resolve_safe_ckpt_stride(model)
    )

    gc_enabled = False
    active_gc_layers = 0
    gc_fn: Any = getattr(model, "gradient_checkpointing_enable", None)
    if enable_ckpt:
        if callable(gc_fn):
            try:
                gc_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
            except TypeError:
                gc_fn()
                gc_enabled = True
            eirg_fn: Any = getattr(model, "enable_input_require_grads", None)
            if callable(eirg_fn):
                eirg_fn()
        for inner in (
            getattr(getattr(model, "model", None), "language_model", None),
            getattr(model, "language_model", None),
        ):
            if inner is None:
                continue
            if hasattr(inner, "gradient_checkpointing"):
                inner.gradient_checkpointing = True
                gc_enabled = True
            igc_fn: Any = getattr(inner, "gradient_checkpointing_enable", None)
            if callable(igc_fn) and not getattr(inner, "gradient_checkpointing", False):
                try:
                    igc_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
                    gc_enabled = True
                except TypeError:
                    igc_fn()
                    gc_enabled = True
        active_gc_layers = set_decoder_ckpt_stride(model, stride)

    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    attn_impl = getattr(text_cfg, "_attn_implementation", None) or getattr(
        cfg, "_attn_implementation", None
    )
    return {
        "training_enabled": True,
        "gc_enabled": gc_enabled,
        "ckpt_stride": stride,
        "active_gc_layers": active_gc_layers,
        "attn_impl": str(attn_impl) if attn_impl is not None else None,
        "pinned_dropouts": pinned_names,
        "nonzero_config_dropouts": [],
        "failed_closed": False,
        "reason": "ok",
    }


def resolve_safe_ckpt_stride(
    model: nn.Module,
    *,
    mbs: int = 1,
    max_seq_len: int = 2048,
) -> int:
    """Choose a VRAM-safe gradient checkpointing stride (1 for >=40-layer or >=4096-hidden models)."""
    env_stride = os.environ.get("PACK_LLAMA_STAGE5_CKPT_STRIDE", "").strip()
    if env_stride.isdigit() and int(env_stride) >= 1:
        return int(env_stride)
    layers = _find_decoder_layers(model) or []
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or len(layers))
    hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
    if n_layers >= 40 or hidden >= 4096 or (mbs * max_seq_len >= 4096 and n_layers >= 24):
        return 1
    return 2


def set_decoder_ckpt_stride(model: nn.Module, stride: int) -> int:
    """Update per-layer gradient_checkpointing flags for dynamic OOM backoff."""
    eff = max(1, int(stride))
    layers = _find_decoder_layers(model) or []
    active = 0
    for li, layer in enumerate(layers):
        if hasattr(layer, "gradient_checkpointing"):
            flag = li % eff == 0
            layer_any: Any = layer
            layer_any.gradient_checkpointing = flag
            if flag:
                active += 1
    return active


def apply_hf_submodule_surgery(
    model: nn.Module,
    *,
    replace_linear_fn: Callable[[str, nn.Module], nn.Module | None],
    replace_moe_fn: Callable[[str, nn.Module], nn.Module | None] | None = None,
    replace_attn_fn: Callable[[str, nn.Module], nn.Module | None] | None = None,
) -> dict[str, int]:
    """Walk an HF AutoModel graph and swap linear, 3D MoE, and special attention modules in-place."""
    counts = {"linear": 0, "moe": 0, "attn": 0}
    for name, mod in list(model.named_modules()):
        if not name:
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        replacement: nn.Module | None = None
        if replace_moe_fn is not None:
            replacement = replace_moe_fn(name, mod)
            if replacement is not None:
                setattr(parent, leaf, replacement)
                counts["moe"] += 1
                continue
        if replace_attn_fn is not None:
            replacement = replace_attn_fn(name, mod)
            if replacement is not None:
                setattr(parent, leaf, replacement)
                counts["attn"] += 1
                continue
        if isinstance(mod, nn.Linear):
            replacement = replace_linear_fn(name, mod)
            if replacement is not None:
                setattr(parent, leaf, replacement)
                counts["linear"] += 1
    return counts
