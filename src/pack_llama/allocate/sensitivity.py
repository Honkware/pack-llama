"""Adjoint sensitivity measurement and streamed HF activation runners."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..core.specs import ModelTopology
from .block_kl import measure_adjoint_sensitivities_streamed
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
from .shaped_pullback import _is_hf_arch_unsupported_error
from .shaped_stream import measure_hout_diag_exl3_native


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

        from ..ldlq.hessian import shrink_lw_qis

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
