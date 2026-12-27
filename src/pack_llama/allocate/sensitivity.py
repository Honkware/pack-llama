"""Adjoint sensitivity measurement and streamed HF activation runners."""

from __future__ import annotations

import gc
import json
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..specs import ModelTopology
from .milp import (
    _EMPIRICAL_EXL3_RD,
    _EXPERT_IDX_RE,
    _STANDARD_EXL3_BITS,
    VALID_EXL3_BITS,
    AllocationSolution,
    TensorGroupSens,
    _apply_hybrid_full_attn_floor,
    _pack_upper_tri_f32,
    default_allowed_bits,
    generate_recipe,
    solve_joint_milp,
    write_recipe_yaml,
)
from .shaped_sens import _is_hf_arch_unsupported_error, measure_hout_diag_exl3_native


def measure_adjoint_sensitivities(
    model: Any,
    input_batches: Sequence[Any],
    *,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    max_full_hout_dim: int = 8192,
    fisher_mode: str = "model_stratified",
    apply_lw_qis: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    rank_guard: float = 1e-4,
) -> list[TensorGroupSens]:
    """Compute 2nd-order Fisher E2E KL sensitivity (and optional LW-QIS --hessians hout/hout_diag) in 1 forward pass.

    When fisher_mode == "model_stratified", uses exact top-1 deterministic + 1 conditional-tail draw
    from the model distribution p = softmax(softcap(logits)) with zero label-noise bias.
    """
    import torch
    import torch.nn.functional as F

    if not input_batches:
        raise ValueError("input_batches must be non-empty")
    if fisher_mode not in ("model_stratified", "empirical"):
        raise ValueError(
            f"Unsupported fisher_mode={fisher_mode!r}; expected 'model_stratified' or 'empirical'"
        )

    x_sq_acc: dict[str, torch.Tensor] = {}
    g_sq_acc: dict[str, torch.Tensor] = {}
    g_cov_acc: dict[str, torch.Tensor] = {}
    tok_acc: dict[str, int] = {}
    fwd_obs: dict[str, int] = {}
    count_toks = [True]
    linears: dict[str, torch.nn.Linear] = {}
    handles: list[Any] = []
    want_hout = hout_dir is not None
    out_mult = float(output_multiplier)
    softcap = float(final_logit_softcapping)
    if out_mult == 1.0 and softcap == 0.0:
        from ..polish import _extract_logit_scaling

        out_mult, softcap = _extract_logit_scaling(getattr(model, "config", None))

    def _make_fwd_hook(name: str):
        def _hook(_mod: Any, inputs: tuple[Any, ...], _output: Any) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
            sq = (x * x).mean(dim=0).cpu()
            x_sq_acc[name] = sq if name not in x_sq_acc else (x_sq_acc[name] + sq)
            fwd_obs[name] = fwd_obs.get(name, 0) + 1

        return _hook

    def _make_bwd_hook(name: str, out_dim: int):
        do_full = want_hout and export_full_hout and out_dim <= max_full_hout_dim

        def _hook(_mod: Any, _grad_in: Any, grad_out: tuple[Any, ...]) -> None:
            if not grad_out or not isinstance(grad_out[0], torch.Tensor):
                return
            g = grad_out[0].detach().to(torch.float32).reshape(-1, grad_out[0].shape[-1])
            n_tok = max(int(g.shape[0]), 1)
            if fisher_mode == "model_stratified":
                # Each draw scales per-token NLL by sqrt(w_draw), so summing raw squares/outer
                # products across Draw 1 (top-1) and Draw 2 (tail) yields exact E_p[g g^T] * n_tok.
                sq = (g * g).sum(dim=0).cpu()
                g_sq_acc[name] = sq if name not in g_sq_acc else (g_sq_acc[name] + sq)
                if do_full:
                    cov = (g.T @ g).cpu()
                    g_cov_acc[name] = cov if name not in g_cov_acc else (g_cov_acc[name] + cov)
                if count_toks[0]:
                    tok_acc[name] = tok_acc.get(name, 0) + n_tok
            else:
                sq = (g * g).mean(dim=0).cpu()
                g_sq_acc[name] = sq if name not in g_sq_acc else (g_sq_acc[name] + sq)
                if do_full:
                    cov = ((g.T @ g) / float(n_tok)).cpu()
                    g_cov_acc[name] = cov if name not in g_cov_acc else (g_cov_acc[name] + cov)
                tok_acc[name] = tok_acc.get(name, 0) + 1

        return _hook

    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if any(s in name for s in exclude_substrings):
            continue
        if mod.in_features % 128 != 0 or mod.out_features % 128 != 0:
            continue
        linears[name] = mod
        handles.append(mod.register_forward_hook(_make_fwd_hook(name)))
        handles.append(mod.register_full_backward_hook(_make_bwd_hook(name, int(mod.out_features))))

    was_training = bool(getattr(model, "training", False))
    model.eval()
    prev_grad_flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in prev_grad_flags:
        p.requires_grad_(False)

    # Keep all weight.requires_grad=False (halves BF16 VRAM & skips weight.grad compute);
    # enable grad flow from input embedding outputs so full backward hooks receive grad_out.
    emb_mods: list[torch.nn.Module] = []
    if callable(getattr(model, "get_input_embeddings", None)):
        emb_cand = model.get_input_embeddings()
        if isinstance(emb_cand, torch.nn.Module):
            emb_mods.append(emb_cand)
    if not emb_mods:
        emb_mods = [m for m in model.modules() if isinstance(m, torch.nn.Embedding)]

    def _enable_out_grad(_mod: Any, _inputs: Any, output: Any) -> Any:
        if (
            isinstance(output, torch.Tensor)
            and output.is_floating_point()
            and not output.requires_grad
        ):
            output.requires_grad_(True)
        return output

    if emb_mods:
        for emb_m in emb_mods:
            handles.append(emb_m.register_forward_hook(_enable_out_grad))
    else:
        for mod in linears.values():
            mod.weight.requires_grad_(True)

    is_gc = bool(getattr(model, "is_gradient_checkpointing", False))

    try:
        for batch in input_batches:
            ids = (
                batch
                if isinstance(batch, torch.Tensor)
                else torch.as_tensor(batch, dtype=torch.long)
            )
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            dev = next(model.parameters()).device
            ids = ids.to(dev)
            model.zero_grad(set_to_none=True)

            def _fwd_log_probs(tok_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                out_t = model(tok_ids)
                logits_t = out_t.logits if hasattr(out_t, "logits") else out_t
                if logits_t.shape[1] < 2:
                    return logits_t, logits_t
                sh = logits_t[:, :-1, :].contiguous().to(torch.float32) * out_mult
                if softcap > 0.0:
                    sh = softcap * torch.tanh(sh / softcap)
                flat = sh.view(-1, sh.shape[-1])
                return flat, F.log_softmax(
                    flat, dim=-1
                ) if fisher_mode == "model_stratified" else flat

            if fisher_mode == "model_stratified":
                flat_logits, log_p = _fwd_log_probs(ids)
                if flat_logits.shape[1] < 2 and log_p.shape[1] < 2:
                    continue
                with torch.no_grad():
                    p = torch.exp(log_p)
                    w1, c1 = p.max(dim=-1)
                    w2 = (1.0 - w1).clamp(min=0.0)
                    has_tail = bool((w2 > 1e-9).any())
                    if has_tail:
                        p.scatter_(1, c1.unsqueeze(1), 0.0)
                        p.div_(p.sum(dim=-1, keepdim=True).clamp(min=1e-12))
                        c2 = torch.multinomial(p, 1).squeeze(-1)
                    else:
                        c2 = c1
                    del p
                count_toks[0] = True
                nll1 = -log_p.gather(1, c1.unsqueeze(1)).squeeze(1)
                loss1 = (w1.detach().sqrt() * nll1).sum()
                loss1.backward(retain_graph=(has_tail and not is_gc))
                if has_tail:
                    model.zero_grad(set_to_none=True)
                    count_toks[0] = False
                    if is_gc:
                        del log_p, flat_logits, nll1, loss1
                        _flat2, log_p = _fwd_log_probs(ids)
                    nll2 = -log_p.gather(1, c2.unsqueeze(1)).squeeze(1)
                    loss2 = (w2.detach().sqrt() * nll2).sum()
                    loss2.backward()
                    count_toks[0] = True
            else:
                flat_logits, _ = _fwd_log_probs(ids)
                if flat_logits.ndim < 2 or flat_logits.shape[0] == 0:
                    continue
                shift_labels = ids[:, 1:].contiguous()
                loss = F.cross_entropy(flat_logits, shift_labels.view(-1))
                loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        for p, flag in prev_grad_flags:
            p.requires_grad_(flag)
        if was_training:
            model.train()

    groups: list[TensorGroupSens] = []
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS)
    if not valid_bits:
        valid_bits = _STANDARD_EXL3_BITS

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        from safetensors.torch import save_file

        from ..hessian import shrink_lw_qis

        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    for name, mod in linears.items():
        n_fwd = max(fwd_obs.get(name, 0), 1)
        n_tok = max(tok_acc.get(name, 0), 1)
        x_sq = x_sq_acc.get(name)
        g_sq = g_sq_acc.get(name)
        w32 = mod.weight.detach().to(torch.float32).cpu()
        if x_sq is not None and g_sq is not None:
            x_mean = (x_sq / float(n_fwd)).clamp(min=1e-12)
            g_mean = (g_sq / float(n_tok)).clamp(min=1e-12)
            # Exact diagonal 2nd-order E2E KL sensitivity: sum_{o,i} g_o^2 * W_{o,i}^2 * x_i^2 / 12
            w_x = (w32 * w32) @ x_mean
            raw_sens[name] = max(float(torch.dot(g_mean, w_x).item()) / 12.0, 1e-18)
            if hout_root is not None:
                payload: dict[str, torch.Tensor] = {"hout_diag": g_mean.contiguous().cpu()}
                if name in g_cov_acc:
                    cov_mean = g_cov_acc[name] / float(n_tok)
                    if apply_lw_qis:
                        n_eff_val = (
                            max(float(n_tok), 20.0)
                            if fisher_mode == "model_stratified"
                            else max(float(n_tok * 32), 20.0)
                        )
                        cov_mean = shrink_lw_qis(
                            cov_mean, n_eff=n_eff_val, rank_guard=float(rank_guard)
                        )
                    payload["hout"] = _pack_upper_tri_f32(cov_mean)
                save_file(payload, str(hout_root / f"{name}.safetensors"))
        else:
            raw_sens[name] = max(float((w32 * w32).sum().item()) / 12.0, 1e-18)

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    # Normalize + square-root damp raw 1-pass Fisher variance so MILP never starves wide MLPs.
    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    for name, mod in linears.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=int(mod.weight.numel()),
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups


def build_adjoint_milp_recipe(
    model: Any,
    input_batches: Sequence[Any],
    target_bpw: float,
    *,
    head_bits: int = 8,
    topo: ModelTopology | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
) -> tuple[dict[str, Any], AllocationSolution]:
    """Run 1-pass adjoint Fisher sensitivity + exact HiGHS MILP (+ optional --hessians hout export) and emit -rcp YAML."""
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    groups = measure_adjoint_sensitivities(
        model,
        input_batches,
        allowed_bits=allowed_bits,
        hout_dir=hout_dir,
        export_full_hout=export_full_hout,
    )
    if topo is not None and topo.is_hybrid and topo.nope_layers:
        groups = [
            replace(
                g,
                allowed_bits=_apply_hybrid_full_attn_floor(
                    g.name, g.allowed_bits, float(target_bpw), topo
                ),
            )
            for g in groups
        ]
    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol


_NON_TEXT_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "visual",
    "multi_modal_projector",
    "audio_tower",
    "vision_model",
    "mm_projector",
)


def _is_non_text_module_name(name: str) -> bool:
    low = name.lower()
    return any(s in low for s in _NON_TEXT_MODULE_SUBSTRINGS)


@contextmanager
def _init_empty_parameters():
    """Instantiate a PyTorch/HF module with all parameters on meta while preserving real CPU buffers."""
    try:
        from accelerate import init_empty_weights
    except Exception:
        init_empty_weights = None

    if init_empty_weights is not None:
        with init_empty_weights(include_buffers=False):
            yield
        return

    import torch

    orig_register_parameter = torch.nn.Module.register_parameter

    def _meta_register_parameter(self: torch.nn.Module, name: str, param: Any) -> None:
        if param is not None:
            param = torch.nn.Parameter(
                torch.empty(param.shape, dtype=param.dtype, device="meta"),
                requires_grad=False,
            )
        orig_register_parameter(self, name, param)

    torch.nn.Module.register_parameter = _meta_register_parameter
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = orig_register_parameter


def _hf_auto_model_classes() -> list[Any]:
    import transformers

    classes: list[Any] = []
    for attr in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModel",
    ):
        cls = getattr(transformers, attr, None)
        if cls is not None and cls not in classes:
            classes.append(cls)
    return classes


def _instantiate_hf_model_meta(ref_dir: Path | str, *, trust_remote_code: bool = True) -> Any:
    """Build an HF model skeleton with meta parameters and initialized CPU buffers."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(ref_dir), trust_remote_code=trust_remote_code)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = False

    last_err: Exception | None = None
    for cls in _hf_auto_model_classes():
        from_cfg = getattr(cls, "from_config", None)
        if not callable(from_cfg):
            continue
        try:
            with _init_empty_parameters():
                return from_cfg(cfg, trust_remote_code=trust_remote_code)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"failed to instantiate HF model skeleton for {ref_dir}: {last_err}")


def _load_hf_model_resident(
    ref_dir: Path | str,
    *,
    dtype: Any,
    device_map: Any,
    trust_remote_code: bool = True,
) -> Any:
    """Load an HF model trying AutoModelForCausalLM first, then multimodal AutoModel fallbacks."""
    last_err: Exception | None = None
    for cls in _hf_auto_model_classes():
        from_pt = getattr(cls, "from_pretrained", None)
        if not callable(from_pt):
            continue
        try:
            return from_pt(
                str(ref_dir),
                torch_dtype=dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"failed to load HF model from {ref_dir}: {last_err}")


class _SafetensorsWeightReader:
    """LRU-cached safetensors shard reader supporting tied lm_head fallback."""

    def __init__(self, model_dir: Path | str, *, max_open: int = 8) -> None:
        from ..polish import load_shard_map

        self.root = Path(model_dir)
        self.shard_map = load_shard_map(self.root)
        self.max_open = max(1, int(max_open))
        self._handles: OrderedDict[str, Any] = OrderedDict()

    def _open_shard(self, rel: str) -> Any:
        from safetensors import safe_open

        handle = self._handles.pop(rel, None)
        if handle is not None:
            self._handles[rel] = handle
            return handle
        while len(self._handles) >= self.max_open:
            _, old_handle = self._handles.popitem(last=False)
            with suppress(Exception):
                old_handle.__exit__(None, None, None)
        handle = safe_open(str(self.root / rel), framework="pt", device="cpu")
        self._handles[rel] = handle
        return handle

    def resolve_key(self, full_name: str, *, embed_weight_key: str | None = None) -> str | None:
        if full_name in self.shard_map:
            return full_name
        if (
            full_name.endswith("lm_head.weight")
            and embed_weight_key is not None
            and embed_weight_key in self.shard_map
        ):
            return embed_weight_key
        return None

    def get_tensor(
        self,
        full_name: str,
        *,
        device: Any,
        dtype: Any | None = None,
        embed_weight_key: str | None = None,
    ) -> Any | None:
        resolved = self.resolve_key(full_name, embed_weight_key=embed_weight_key)
        if resolved is None:
            return None
        handle = self._open_shard(self.shard_map[resolved])
        tensor = handle.get_tensor(resolved)
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype=dtype)
        return tensor.to(device=device)

    def close(self) -> None:
        while self._handles:
            _, handle = self._handles.popitem(last=False)
            with suppress(Exception):
                handle.__exit__(None, None, None)


def _set_nested_attr(root: Any, dotted_name: str, value: Any) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], value)


def _evict_module_weights_to_meta(mod: Any) -> None:
    """Replace all parameters inside `mod` with meta placeholders, keeping buffers intact."""
    import torch

    for pname, param in list(mod.named_parameters(recurse=True)):
        if getattr(param, "is_meta", False):
            continue
        placeholder = torch.nn.Parameter(
            torch.empty(param.shape, dtype=param.dtype, device="meta"),
            requires_grad=False,
        )
        _set_nested_attr(mod, pname, placeholder)


def _materialize_module_weights(
    mod: Any,
    prefix: str,
    reader: _SafetensorsWeightReader,
    *,
    device: Any,
    dtype: Any,
    embed_weight_key: str | None = None,
) -> None:
    """Load parameters (and any serialized buffers) of `mod` from safetensors onto `(device, dtype)`."""
    import torch

    for pname, param in list(mod.named_parameters(recurse=True)):
        full_key = f"{prefix}.{pname}" if prefix else pname
        loaded = reader.get_tensor(
            full_key,
            device=device,
            dtype=dtype,
            embed_weight_key=embed_weight_key,
        )
        if loaded is not None:
            _set_nested_attr(mod, pname, torch.nn.Parameter(loaded, requires_grad=False))
        elif getattr(param, "is_meta", False):
            zeros = torch.zeros(
                param.shape,
                dtype=dtype if param.is_floating_point() else param.dtype,
                device=device,
            )
            _set_nested_attr(mod, pname, torch.nn.Parameter(zeros, requires_grad=False))
        elif param.device != torch.device(device) or (
            param.is_floating_point() and param.dtype != dtype
        ):
            moved = param.detach().to(
                device=device, dtype=dtype if param.is_floating_point() else param.dtype
            )
            _set_nested_attr(mod, pname, torch.nn.Parameter(moved, requires_grad=False))

    for bname, buf in list(mod.named_buffers(recurse=True)):
        if buf is None:
            continue
        full_key = f"{prefix}.{bname}" if prefix else bname
        loaded_buf = reader.get_tensor(
            full_key,
            device=device,
            dtype=None,
            embed_weight_key=embed_weight_key,
        )
        if loaded_buf is not None:
            _set_nested_attr(mod, bname, loaded_buf)
        elif not getattr(buf, "is_meta", False) and buf.device != torch.device(device):
            _set_nested_attr(mod, bname, buf.to(device=device))


def _find_decoder_layer_list(model: Any) -> tuple[str, Any] | None:
    """Locate the main text decoder ModuleList and its dotted prefix."""
    import torch

    candidates = (
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, torch.nn.ModuleList) and len(cur) > 0:
            return ".".join(chain), cur

    best_name: str | None = None
    best_list: Any = None
    best_len = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) == 0:
            continue
        low_name = name.lower()
        if (
            _is_non_text_module_name(name)
            or "mtp" in low_name
            or "dfly_layers" in low_name
            or ".dfly." in low_name
        ):
            continue
        if not any(isinstance(sub, torch.nn.Linear) for sub in mod[0].modules()):
            continue
        if len(mod) > best_len:
            best_len = len(mod)
            best_name = name
            best_list = mod
    if best_name is not None and best_list is not None:
        return best_name, best_list
    return None


def _find_input_embedding(model: Any) -> tuple[str | None, Any | None, str | None]:
    """Return (module_prefix, embedding_module, weight_key) for the text input embedding."""
    import torch

    emb_mod: Any = None
    if callable(getattr(model, "get_input_embeddings", None)):
        try:
            cand = model.get_input_embeddings()
            if isinstance(cand, torch.nn.Module):
                emb_mod = cand
        except Exception:
            emb_mod = None
    if emb_mod is not None:
        for name, mod in model.named_modules():
            if mod is emb_mod:
                wkey = f"{name}.weight" if name else "weight"
                return name, emb_mod, wkey
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Embedding) and not _is_non_text_module_name(name):
            wkey = f"{name}.weight" if name else "weight"
            return name, mod, wkey
    return None, None, None


def _find_output_head(model: Any) -> tuple[str | None, Any | None]:
    """Return (module_prefix, lm_head_module)."""
    import torch

    head_mod: Any = None
    if callable(getattr(model, "get_output_embeddings", None)):
        try:
            cand = model.get_output_embeddings()
            if isinstance(cand, torch.nn.Module):
                head_mod = cand
        except Exception:
            head_mod = None
    if head_mod is None:
        cand = getattr(model, "lm_head", None)
        if isinstance(cand, torch.nn.Module):
            head_mod = cand
    if head_mod is not None:
        for name, mod in model.named_modules():
            if mod is head_mod:
                return name, head_mod
    return None, None


def _find_final_norm(model: Any) -> Any | None:
    """Locate the final decoder norm immediately before lm_head, if present."""
    for chain in (
        ("model", "language_model", "norm"),
        ("language_model", "model", "norm"),
        ("language_model", "norm"),
        ("model", "norm"),
        ("transformer", "ln_f"),
        ("gpt_neox", "final_layer_norm"),
        ("norm",),
    ):
        cur: Any = model
        ok = True
        for attr in chain:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok:
            return cur
    return None


def _make_evict_autograd_fn():
    import torch

    class _EvictLayerOnBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, evict_fn: Any) -> torch.Tensor:
            ctx.evict_fn = evict_fn
            return x

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):
            ctx.evict_fn()
            return grad_out, None

    return _EvictLayerOnBackward


def _pack_equal_length_batches(
    input_batches: Sequence[Any],
    *,
    max_tokens: int = 2048,
) -> list[Any]:
    """Pack consecutive equal-length 2D token batches up to max_tokens to cut streamed layer reads."""
    import torch

    packed: list[Any] = []
    cur: list[torch.Tensor] = []
    cur_len: int | None = None
    cur_rows = 0

    def _flush() -> None:
        nonlocal cur, cur_len, cur_rows
        if not cur:
            return
        packed.append(cur[0] if len(cur) == 1 else torch.cat(cur, dim=0))
        cur = []
        cur_len = None
        cur_rows = 0

    for batch in input_batches:
        ids = batch if isinstance(batch, torch.Tensor) else torch.as_tensor(batch, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2:
            _flush()
            packed.append(ids)
            continue
        rows, seq_len = int(ids.shape[0]), int(ids.shape[1])
        if cur_len is not None and seq_len == cur_len and (cur_rows + rows) * seq_len <= max_tokens:
            cur.append(ids)
            cur_rows += rows
        else:
            _flush()
            cur = [ids]
            cur_len = seq_len
            cur_rows = rows
    _flush()
    return packed


def measure_adjoint_sensitivities_streamed(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    *,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    max_full_hout_dim: int = 8192,
    fisher_mode: str = "model_stratified",
    apply_lw_qis: bool = True,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float = 0.0,
    rank_guard: float = 1e-4,
    device: str | Any | None = None,
    dtype: Any | None = None,
    model_factory: Any | None = None,
    _resident_tracker: dict[str, int] | None = None,
) -> list[TensorGroupSens]:
    """Compute exact 2nd-order Fisher sensitivities and hout_diag by streaming 1 BF16 layer at a time."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if not input_batches:
        raise ValueError("input_batches must be non-empty")
    if fisher_mode not in ("model_stratified", "empirical"):
        raise ValueError(
            f"Unsupported fisher_mode={fisher_mode!r}; expected 'model_stratified' or 'empirical'"
        )

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if dtype is not None:
        load_dt = dtype
    elif dev.type == "cuda":
        load_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        load_dt = torch.float32

    if model_factory is not None:
        with _init_empty_parameters():
            model = model_factory(ref_dir)
    else:
        model = _instantiate_hf_model_meta(ref_dir)

    reader = _SafetensorsWeightReader(ref_dir)
    handles: list[Any] = []
    orig_layer_fwds: list[tuple[Any, Any]] = []
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        found_layers = _find_decoder_layer_list(model)
        if found_layers is None:
            raise RuntimeError("could not locate decoder layer list for layer-streamed hout_diag")
        layers_prefix, layer_list = found_layers

        emb_prefix, emb_mod, emb_weight_key = _find_input_embedding(model)
        layer_prefixes = tuple(f"{layers_prefix}.{i}" for i in range(len(layer_list)))

        # Materialize small non-layer, non-vision, non-embedding text params (norm, lm_head, etc.)
        # and move non-meta buffers (e.g. rotary_emb.inv_freq) onto device.
        for pname, param in list(model.named_parameters(recurse=True)):
            if _is_non_text_module_name(pname):
                continue
            if any(pname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            if emb_weight_key is not None and pname == emb_weight_key:
                continue
            loaded = reader.get_tensor(
                pname,
                device=dev,
                dtype=load_dt,
                embed_weight_key=emb_weight_key,
            )
            if loaded is not None:
                _set_nested_attr(model, pname, torch.nn.Parameter(loaded, requires_grad=False))
            elif getattr(param, "is_meta", False):
                zeros = torch.zeros(
                    param.shape,
                    dtype=load_dt if param.is_floating_point() else param.dtype,
                    device=dev,
                )
                _set_nested_attr(model, pname, torch.nn.Parameter(zeros, requires_grad=False))
            elif param.device != dev or (param.is_floating_point() and param.dtype != load_dt):
                moved = param.detach().to(
                    device=dev, dtype=load_dt if param.is_floating_point() else param.dtype
                )
                _set_nested_attr(model, pname, torch.nn.Parameter(moved, requires_grad=False))

        for bname, buf in list(model.named_buffers(recurse=True)):
            if buf is None or _is_non_text_module_name(bname):
                continue
            if any(bname.startswith(lp + ".") for lp in layer_prefixes):
                continue
            loaded_buf = reader.get_tensor(
                bname,
                device=dev,
                dtype=None,
                embed_weight_key=emb_weight_key,
            )
            if loaded_buf is not None:
                _set_nested_attr(model, bname, loaded_buf)
            elif not getattr(buf, "is_meta", False) and buf.device != dev:
                _set_nested_attr(model, bname, buf.to(device=dev))

        for layer_mod in layer_list:
            _evict_module_weights_to_meta(layer_mod)
        if emb_mod is not None:
            _evict_module_weights_to_meta(emb_mod)

        out_mult = float(output_multiplier)
        softcap = float(final_logit_softcapping)
        if out_mult == 1.0 and softcap == 0.0:
            from ..polish import _extract_logit_scaling

            out_mult, softcap = _extract_logit_scaling(getattr(model, "config", None))

        wx_sq_acc: dict[str, torch.Tensor] = {}
        g_sq_acc: dict[str, torch.Tensor] = {}
        g_cov_acc: dict[str, torch.Tensor] = {}
        tok_acc: dict[str, int] = {}
        fwd_obs: dict[str, int] = {}
        count_toks = [True]
        record_fwd = [True]
        in_recompute = [False]
        want_hout = hout_dir is not None

        linear_shapes: dict[str, tuple[int, int]] = {}
        for name, mod in model.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            if any(s in name for s in exclude_substrings):
                continue
            if mod.in_features % 128 != 0 or mod.out_features % 128 != 0:
                continue
            linear_shapes[name] = (int(mod.in_features), int(mod.out_features))

            def _make_fwd_hook(lname: str):
                def _hook(m: Any, inputs: tuple[Any, ...], _output: Any) -> None:
                    if not record_fwd[0] or not inputs or not isinstance(inputs[0], torch.Tensor):
                        return
                    x = inputs[0].detach().to(torch.float32).reshape(-1, inputs[0].shape[-1])
                    x_mean = (x * x).mean(dim=0)
                    w32 = m.weight.detach().to(torch.float32)
                    wx = ((w32 * w32) @ x_mean).cpu()
                    wx_sq_acc[lname] = wx if lname not in wx_sq_acc else (wx_sq_acc[lname] + wx)
                    fwd_obs[lname] = fwd_obs.get(lname, 0) + 1

                return _hook

            def _make_bwd_hook(lname: str, out_dim: int):
                do_full = want_hout and export_full_hout and out_dim <= max_full_hout_dim

                def _hook(_m: Any, _grad_in: Any, grad_out: tuple[Any, ...]) -> None:
                    if not grad_out or not isinstance(grad_out[0], torch.Tensor):
                        return
                    g = grad_out[0].detach().to(torch.float32).reshape(-1, grad_out[0].shape[-1])
                    n_tok = max(int(g.shape[0]), 1)
                    if fisher_mode == "model_stratified":
                        sq = (g * g).sum(dim=0).cpu()
                        g_sq_acc[lname] = sq if lname not in g_sq_acc else (g_sq_acc[lname] + sq)
                        if do_full:
                            cov = (g.T @ g).cpu()
                            g_cov_acc[lname] = (
                                cov if lname not in g_cov_acc else (g_cov_acc[lname] + cov)
                            )
                        if count_toks[0]:
                            tok_acc[lname] = tok_acc.get(lname, 0) + n_tok
                    else:
                        sq = (g * g).mean(dim=0).cpu()
                        g_sq_acc[lname] = sq if lname not in g_sq_acc else (g_sq_acc[lname] + sq)
                        if do_full:
                            cov = ((g.T @ g) / float(n_tok)).cpu()
                            g_cov_acc[lname] = (
                                cov if lname not in g_cov_acc else (g_cov_acc[lname] + cov)
                            )
                        tok_acc[lname] = tok_acc.get(lname, 0) + 1

                return _hook

            handles.append(mod.register_forward_hook(_make_fwd_hook(name)))
            handles.append(
                mod.register_full_backward_hook(_make_bwd_hook(name, int(mod.out_features)))
            )

        # Stream input embedding just for the lookup and enable grad at its output so backward
        # never touches embed_tokens.weight.
        if emb_mod is not None and emb_prefix is not None:

            def _emb_pre(_m: Any, _inp: Any) -> None:
                _materialize_module_weights(
                    emb_mod,
                    emb_prefix,
                    reader,
                    device=dev,
                    dtype=load_dt,
                    embed_weight_key=emb_weight_key,
                )

            def _emb_post(_m: Any, _inp: Any, output: Any) -> Any:
                _evict_module_weights_to_meta(emb_mod)
                if (
                    isinstance(output, torch.Tensor)
                    and output.is_floating_point()
                    and not output.requires_grad
                ):
                    output.requires_grad_(True)
                return output

            handles.append(emb_mod.register_forward_pre_hook(_emb_pre))
            handles.append(emb_mod.register_forward_hook(_emb_post))
        elif len(layer_list) > 0:

            def _first_layer_grad(_m: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
                if (
                    inputs
                    and isinstance(inputs[0], torch.Tensor)
                    and inputs[0].is_floating_point()
                    and not inputs[0].requires_grad
                ):
                    return (inputs[0].requires_grad_(True), *inputs[1:])
                return inputs

            handles.append(layer_list[0].register_forward_pre_hook(_first_layer_grad))

        evict_fn_cls = _make_evict_autograd_fn()
        resident_layers: set[int] = set()
        if _resident_tracker is not None:
            _resident_tracker["max_resident"] = 0
            _resident_tracker["current_resident"] = 0

        def _mark_resident(idx: int) -> None:
            resident_layers.add(idx)
            if _resident_tracker is not None:
                _resident_tracker["current_resident"] = len(resident_layers)
                _resident_tracker["max_resident"] = max(
                    _resident_tracker.get("max_resident", 0), len(resident_layers)
                )

        def _mark_evicted(idx: int) -> None:
            resident_layers.discard(idx)
            if _resident_tracker is not None:
                _resident_tracker["current_resident"] = len(resident_layers)

        for l_idx, layer_mod in enumerate(layer_list):
            orig_fwd = layer_mod.forward
            orig_layer_fwds.append((layer_mod, orig_fwd))
            l_prefix = f"{layers_prefix}.{l_idx}"

            def _make_streamed_fwd(idx: int, blk: Any, blk_prefix: str, ofn: Any):
                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    use_kw = "hidden_states" in kwargs and isinstance(
                        kwargs["hidden_states"], torch.Tensor
                    )
                    if use_kw:
                        h_raw = kwargs["hidden_states"]
                        other_args = args
                        other_kwargs = {k: v for k, v in kwargs.items() if k != "hidden_states"}
                    elif args and isinstance(args[0], torch.Tensor):
                        h_raw = args[0]
                        other_args = args[1:]
                        other_kwargs = dict(kwargs)
                    else:
                        return ofn(*args, **kwargs)

                    def _evict_after_bwd() -> None:
                        _evict_module_weights_to_meta(blk)
                        _mark_evicted(idx)
                        in_recompute[0] = False

                    h_in = evict_fn_cls.apply(h_raw, _evict_after_bwd)
                    calls = [0]

                    def _run_layer(x: torch.Tensor, *pos_rest: Any) -> Any:
                        is_first = calls[0] == 0
                        calls[0] += 1
                        _materialize_module_weights(
                            blk,
                            blk_prefix,
                            reader,
                            device=dev,
                            dtype=load_dt,
                            embed_weight_key=emb_weight_key,
                        )
                        _mark_resident(idx)
                        prev_rec = record_fwd[0]
                        record_fwd[0] = is_first
                        in_recompute[0] = not is_first
                        try:
                            if use_kw:
                                return ofn(*pos_rest, hidden_states=x, **other_kwargs)
                            return ofn(x, *pos_rest, **other_kwargs)
                        finally:
                            record_fwd[0] = prev_rec
                            if is_first:
                                _evict_module_weights_to_meta(blk)
                                _mark_evicted(idx)
                                in_recompute[0] = False

                    return checkpoint(_run_layer, h_in, *other_args, use_reentrant=False)

                return _wrapped

            layer_mod.forward = _make_streamed_fwd(l_idx, layer_mod, l_prefix, orig_fwd)

        run_batches = (
            _pack_equal_length_batches(input_batches, max_tokens=2048)
            if fisher_mode == "model_stratified"
            else list(input_batches)
        )

        def _pack_saved(t: torch.Tensor) -> tuple[Any, torch.Tensor]:
            if not in_recompute[0] and t.is_cuda and t.numel() >= 16384:
                return (t.device, t.detach().to("cpu"))
            return (None, t)

        def _unpack_saved(packed: tuple[Any, torch.Tensor]) -> torch.Tensor:
            orig_dev, t = packed
            if orig_dev is not None:
                return t.to(orig_dev)
            return t

        def _run_one_batch(ids_in: torch.Tensor) -> None:
            ids = ids_in.to(dev)
            model.zero_grad(set_to_none=True)

            def _exec() -> None:
                out_t = model(ids)
                logits_t = out_t.logits if hasattr(out_t, "logits") else out_t
                if logits_t.ndim < 3 or logits_t.shape[1] < 2:
                    return
                sh = logits_t[:, :-1, :].contiguous().to(torch.float32) * out_mult
                if softcap > 0.0:
                    sh = softcap * torch.tanh(sh / softcap)
                flat = sh.view(-1, sh.shape[-1])
                if fisher_mode == "model_stratified":
                    log_p = F.log_softmax(flat, dim=-1)
                    with torch.no_grad():
                        p = torch.exp(log_p)
                        w1, c1 = p.max(dim=-1)
                        w2 = (1.0 - w1).clamp(min=0.0)
                        has_tail = bool((w2 > 1e-9).any())
                        if has_tail:
                            p.scatter_(1, c1.unsqueeze(1), 0.0)
                            p.div_(p.sum(dim=-1, keepdim=True).clamp(min=1e-12))
                            c2 = torch.multinomial(p, 1).squeeze(-1)
                        else:
                            c2 = c1
                        del p
                    count_toks[0] = True
                    nll1 = -log_p.gather(1, c1.unsqueeze(1)).squeeze(1)
                    loss1 = (w1.detach().sqrt() * nll1).sum()
                    loss1.backward(retain_graph=has_tail)
                    if has_tail:
                        model.zero_grad(set_to_none=True)
                        count_toks[0] = False
                        nll2 = -log_p.gather(1, c2.unsqueeze(1)).squeeze(1)
                        loss2 = (w2.detach().sqrt() * nll2).sum()
                        loss2.backward()
                        count_toks[0] = True
                else:
                    shift_labels = ids[:, 1:].contiguous()
                    loss = F.cross_entropy(flat, shift_labels.view(-1))
                    loss.backward()

            if dev.type == "cuda":
                with torch.autograd.graph.saved_tensors_hooks(_pack_saved, _unpack_saved):
                    _exec()
            else:
                _exec()

        for batch in run_batches:
            ids = (
                batch
                if isinstance(batch, torch.Tensor)
                else torch.as_tensor(batch, dtype=torch.long)
            )
            if ids.ndim == 1:
                ids = ids.unsqueeze(0)
            try:
                _run_one_batch(ids)
            except RuntimeError as exc:
                if dev.type == "cuda" and ids.shape[0] > 1 and "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    for r in range(ids.shape[0]):
                        _run_one_batch(ids[r : r + 1])
                else:
                    raise
    finally:
        for h in handles:
            h.remove()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        with suppress(Exception):
            model.zero_grad(set_to_none=True)
        reader.close()

    groups: list[TensorGroupSens] = []
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS)
    if not valid_bits:
        valid_bits = _STANDARD_EXL3_BITS

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        from safetensors.torch import save_file

        from ..hessian import shrink_lw_qis

        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    fallback_reader = _SafetensorsWeightReader(ref_dir)
    try:
        for name in linear_shapes:
            n_fwd = max(fwd_obs.get(name, 0), 1)
            n_tok = max(tok_acc.get(name, 0), 1)
            wx_sq = wx_sq_acc.get(name)
            g_sq = g_sq_acc.get(name)
            if wx_sq is not None and g_sq is not None:
                wx_mean = (wx_sq / float(n_fwd)).clamp(min=1e-12)
                g_mean = (g_sq / float(n_tok)).clamp(min=1e-12)
                raw_sens[name] = max(float(torch.dot(g_mean, wx_mean).item()) / 12.0, 1e-18)
                if hout_root is not None:
                    payload: dict[str, torch.Tensor] = {"hout_diag": g_mean.contiguous().cpu()}
                    if name in g_cov_acc:
                        cov_mean = g_cov_acc[name] / float(n_tok)
                        if apply_lw_qis:
                            n_eff_val = (
                                max(float(n_tok), 20.0)
                                if fisher_mode == "model_stratified"
                                else max(float(n_tok * 32), 20.0)
                            )
                            cov_mean = shrink_lw_qis(
                                cov_mean, n_eff=n_eff_val, rank_guard=float(rank_guard)
                            )
                        payload["hout"] = _pack_upper_tri_f32(cov_mean)
                    save_file(payload, str(hout_root / f"{name}.safetensors"))
            else:
                raw_sens[name] = -1.0
    finally:
        fallback_reader.close()

    _active_vals = [v for v in raw_sens.values() if v > 0.0]
    _med_active = float(np.median(_active_vals)) if _active_vals else 1e-6
    for name in list(raw_sens):
        if raw_sens[name] <= 0.0:
            raw_sens[name] = _med_active

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    for name, (in_f, out_f) in linear_shapes.items():
        rel_sens = max(raw_sens[name] / max(med_sens, 1e-18), 1e-6)
        base_sens = float(rel_sens**0.5)
        kl_map = {
            float(b): base_sens * _EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5)))
            for b in valid_bits
        }
        coupled: str | None = None
        norm_name = _EXPERT_IDX_RE.sub(".experts.*.", name)
        if "gate_proj" in norm_name and ".self_attn." not in norm_name:
            coupled = norm_name.replace("gate_proj", "mlp_swiglu")
        elif "up_proj" in norm_name:
            coupled = norm_name.replace("up_proj", "mlp_swiglu")
        elif norm_name.endswith((".w1", ".w3")):
            coupled = norm_name[:-3] + ".mlp_swiglu"
        elif _EXPERT_IDX_RE.search(name):
            coupled = norm_name

        groups.append(
            TensorGroupSens(
                name=name,
                numel=in_f * out_f,
                kl_by_bits=kl_map,
                allowed_bits=valid_bits,
                coupled_group=coupled,
            )
        )
    return groups


def build_adjoint_milp_recipe_streamed(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    target_bpw: float,
    *,
    head_bits: int = 8,
    topo: ModelTopology | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    hout_dir: Path | str | None = None,
    export_full_hout: bool = True,
    device: str | Any | None = None,
    model_factory: Any | None = None,
) -> tuple[dict[str, Any], AllocationSolution]:
    """Run layer-streamed 1-pass adjoint Fisher sensitivity + exact HiGHS MILP and emit -rcp YAML."""
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    try:
        import sys as _sys

        _pkg = _sys.modules.get("pack_llama.allocate")
        _adj_fn = getattr(
            _pkg, "measure_adjoint_sensitivities_streamed", measure_adjoint_sensitivities_streamed
        )
        groups = _adj_fn(
            ref_dir,
            input_batches,
            allowed_bits=allowed_bits,
            hout_dir=hout_dir,
            export_full_hout=export_full_hout,
            device=device,
            model_factory=model_factory,
        )
    except Exception as exc:
        if model_factory is not None or not _is_hf_arch_unsupported_error(exc):
            raise
        import sys as _sys

        print(
            f"[pack-llama] transformers unsupported ({exc}); using native exllamav3 hout_diag",
            file=_sys.stderr,
        )
        import sys as _sys

        _pkg = _sys.modules.get("pack_llama.allocate")
        _nat_fn = getattr(_pkg, "measure_hout_diag_exl3_native", measure_hout_diag_exl3_native)
        groups = _nat_fn(
            ref_dir,
            input_batches,
            hout_dir=hout_dir,
            allowed_bits=allowed_bits,
            device=device,
        )
    if topo is not None and topo.is_hybrid and topo.nope_layers:
        groups = [
            replace(
                g,
                allowed_bits=_apply_hybrid_full_attn_floor(
                    g.name, g.allowed_bits, float(target_bpw), topo
                ),
            )
            for g in groups
        ]
    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol
