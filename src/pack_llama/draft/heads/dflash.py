"""Standalone DFlash-1/2 DPAL end-to-end polish head adapter."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ...core.contract import patch_tensors_in_place_batched
from ...core.traits import read_safetensors_header
from ..recipe import DraftTargetCache, resolve_drafter_profile
from .dfly import (
    _apply_k_rope_ctx,
    _apply_rms_weight,
    _build_masked_draft_block,
    _compute_dflash2_hout_loss,
    _dflash2_block_attention_forward,
    _dflash2_block_autograd_forward,
    _extract_linear_weight_oi,
)


def _find_dpal_patchable_shards(
    out_dir: Path,
    *,
    update_selector_codebooks: bool = False,
) -> dict[str, dict[str, Path]]:
    """Discover stock-safe trainable tensor keys mapped to their safetensors shard path.

    Categorizes tensors into:
    - ``svh``: ``*.svh`` output scales (never ``*.suh``).
    - ``rmsnorm``: ``norm.weight``, ``hidden_norm.weight``, ``*layernorm.weight``, ``q_norm.weight``, ``k_norm.weight``.
    - ``dynconv``: ``*.base_kernel`` and ``*.kernel_projection.weight``.
    - ``selector``: ``*candidate_selector.hidden_projection.weight`` (and optionally codebooks).
    """
    idx_path = out_dir / "model.safetensors.index.json"
    all_keys: dict[str, Path] = {}
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        all_keys = {str(k): out_dir / str(v) for k, v in wmap.items()}
    else:
        for sf in sorted(out_dir.glob("*.safetensors")):
            header, _ = read_safetensors_header(sf)
            for k in header:
                if k != "__metadata__":
                    all_keys[k] = sf

    groups: dict[str, dict[str, Path]] = {
        "svh": {},
        "rmsnorm": {},
        "dynconv": {},
        "selector": {},
    }
    norm_suffixes = (
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "hidden_norm.weight",
        "q_norm.weight",
        "k_norm.weight",
    )
    for k, path in sorted(all_keys.items()):
        if k.endswith(".suh"):
            continue
        if k.endswith(".svh"):
            groups["svh"][k] = path
        elif k == "norm.weight" or k.endswith(norm_suffixes):
            groups["rmsnorm"][k] = path
        elif k.endswith(".base_kernel") or k.endswith(".kernel_projection.weight"):
            groups["dynconv"][k] = path
        elif k.endswith("candidate_selector.hidden_projection.weight") or (
            update_selector_codebooks
            and (
                k.endswith("candidate_selector.predecessor_codebook")
                or k.endswith("candidate_selector.successor_codebook")
                or k.endswith("candidate_selector.predecessor_codebook.weight")
                or k.endswith("candidate_selector.successor_codebook.weight")
            )
        ):
            groups["selector"][k] = path
    return groups


def _optimize_dpal_e2e_blocks(
    eval_and_loss_fn: Callable[
        [
            int,
            dict[str, torch.Tensor],
            dict[str, torch.Tensor],
            dict[str, torch.Tensor],
            dict[str, torch.Tensor],
        ],
        tuple[torch.Tensor, torch.Tensor],
    ],
    *,
    num_blocks: int,
    svh_bases: dict[str, torch.Tensor],
    rmsnorm_init: dict[str, torch.Tensor],
    dynconv_init: dict[str, torch.Tensor],
    selector_init: dict[str, torch.Tensor],
    steps: int = 40,
    lr_svh: float = 5e-3,
    lr_bf16: float = 1e-3,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-4,
    val_fraction: float = 0.25,
) -> tuple[bool, dict[str, torch.Tensor], dict[str, Any]]:
    """Optimize ``.svh`` multipliers and BF16 norm/dynconv/selector params with strict val_kl gate.

    ``eval_and_loss_fn(block_idx, svh_mults, norm_w, conv_w, sel_w)`` returns
    ``(loss_total, loss_kl)`` for block ``block_idx``. Candidates are cast back to
    each tensor's exact on-disk dtype before computing ``val_kl_after``; if held-out
    ``val_kl`` does not strictly improve by ``min_rel_gain``, all updates roll back.
    """
    if num_blocks < 2:
        return (
            False,
            {},
            {
                "accepted": False,
                "reason": "insufficient_blocks",
                "val_kl_before": 0.0,
                "val_kl_after": 0.0,
                "rel_gain": 0.0,
                "steps_run": 0,
            },
        )

    val_n = max(1, int(round(num_blocks * float(val_fraction))))
    val_n = min(val_n, num_blocks - 1)
    tr_indices = list(range(num_blocks - val_n))
    va_indices = list(range(num_blocks - val_n, num_blocks))

    orig_dtypes: dict[str, torch.dtype] = {}
    orig_devs: dict[str, torch.device] = {}
    for bucket in (svh_bases, rmsnorm_init, dynconv_init, selector_init):
        for k, v in bucket.items():
            orig_dtypes[k] = v.dtype
            orig_devs[k] = v.device

    lo = 1.0 - float(max_rel_step)
    hi = 1.0 + float(max_rel_step)

    svh_mults: dict[str, torch.Tensor] = {
        k: torch.ones_like(v, dtype=torch.float32, device=v.device).requires_grad_(True)
        for k, v in svh_bases.items()
    }
    norm_params: dict[str, torch.Tensor] = {
        k: v.detach().to(dtype=torch.float32).clone().requires_grad_(True)
        for k, v in rmsnorm_init.items()
    }
    conv_params: dict[str, torch.Tensor] = {
        k: v.detach().to(dtype=torch.float32).clone().requires_grad_(True)
        for k, v in dynconv_init.items()
    }
    sel_params: dict[str, torch.Tensor] = {
        k: v.detach().to(dtype=torch.float32).clone().requires_grad_(True)
        for k, v in selector_init.items()
    }

    param_groups: list[dict[str, Any]] = []
    if svh_mults:
        param_groups.append({"params": list(svh_mults.values()), "lr": float(lr_svh)})
    bf16_list = list(norm_params.values()) + list(conv_params.values()) + list(sel_params.values())
    if bf16_list:
        param_groups.append({"params": bf16_list, "lr": float(lr_bf16)})
    if not param_groups:
        return (
            False,
            {},
            {
                "accepted": False,
                "reason": "no_trainable_params",
                "val_kl_before": 0.0,
                "val_kl_after": 0.0,
                "rel_gain": 0.0,
                "steps_run": 0,
            },
        )

    def _materialize_casted() -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        eff_svh_m: dict[str, torch.Tensor] = {}
        flat_updates: dict[str, torch.Tensor] = {}
        for k, m in svh_mults.items():
            base = svh_bases[k]
            base_f = base.detach().to(torch.float32)
            cand = (base_f * m.detach().clamp(min=lo, max=hi)).to(orig_dtypes[k])
            flat_updates[k] = cand
            safe_b = torch.where(base_f.abs() <= 1e-30, torch.ones_like(base_f), base_f)
            eff_svh_m[k] = torch.where(
                base_f.abs() <= 1e-30,
                torch.ones_like(safe_b),
                cand.to(torch.float32) / safe_b,
            )
        eff_norm: dict[str, torch.Tensor] = {}
        for k, p in norm_params.items():
            c = p.detach().to(orig_dtypes[k])
            flat_updates[k] = c
            eff_norm[k] = c.to(torch.float32)
        eff_conv: dict[str, torch.Tensor] = {}
        for k, p in conv_params.items():
            c = p.detach().to(orig_dtypes[k])
            flat_updates[k] = c
            eff_conv[k] = c.to(torch.float32)
        eff_sel: dict[str, torch.Tensor] = {}
        for k, p in sel_params.items():
            c = p.detach().to(orig_dtypes[k])
            flat_updates[k] = c
            eff_sel[k] = c.to(torch.float32)
        return eff_svh_m, eff_norm, eff_conv, eff_sel, flat_updates

    def _eval_val_kl(
        sm: dict[str, torch.Tensor],
        nw: dict[str, torch.Tensor],
        cw: dict[str, torch.Tensor],
        sw: dict[str, torch.Tensor],
    ) -> float:
        vals: list[float] = []
        with torch.no_grad():
            for bi in va_indices:
                _, kl_t = eval_and_loss_fn(bi, sm, nw, cw, sw)
                vals.append(float(kl_t.detach().item()))
        return sum(vals) / float(len(vals))

    init_sm, init_nw, init_cw, init_sw, _ = _materialize_casted()
    val_before = _eval_val_kl(init_sm, init_nw, init_cw, init_sw)
    best_val = val_before
    best_updates: dict[str, torch.Tensor] = {}

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)
    all_params = [p for g in param_groups for p in g["params"]]
    n_steps = max(1, int(steps))
    eval_every = max(1, min(10, n_steps // 2 if n_steps >= 2 else 1))
    steps_run = 0
    for step_i in range(n_steps):
        opt.zero_grad(set_to_none=True)
        bi = tr_indices[step_i % len(tr_indices)]
        loss_total, _ = eval_and_loss_fn(bi, svh_mults, norm_params, conv_params, sel_params)
        if not torch.isfinite(loss_total):
            break
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        opt.step()
        with torch.no_grad():
            for m in svh_mults.values():
                m.clamp_(min=lo, max=hi)
        steps_run += 1

        if (step_i + 1) % eval_every == 0 or (step_i + 1) == n_steps:
            c_sm, c_nw, c_cw, c_sw, c_upd = _materialize_casted()
            cur_val = _eval_val_kl(c_sm, c_nw, c_cw, c_sw)
            if math.isfinite(cur_val) and cur_val < best_val:
                best_val = cur_val
                best_updates = {k: v.detach().cpu().clone() for k, v in c_upd.items()}

    rel_gain = (val_before - best_val) / max(val_before, 1e-18)
    accepted = bool(
        math.isfinite(best_val)
        and math.isfinite(val_before)
        and best_val < val_before * (1.0 - float(min_rel_gain))
        and bool(best_updates)
    )
    if not accepted:
        return (
            False,
            {},
            {
                "accepted": False,
                "reason": "val_kl_rollback",
                "val_kl_before": round(val_before, 6),
                "val_kl_after": round(best_val, 6),
                "rel_gain": round(rel_gain, 6),
                "steps_run": steps_run,
            },
        )
    return (
        True,
        best_updates,
        {
            "accepted": True,
            "reason": "val_kl_improved",
            "val_kl_before": round(val_before, 6),
            "val_kl_after": round(best_val, 6),
            "rel_gain": round(rel_gain, 6),
            "steps_run": steps_run,
        },
    )


def run_draft_dpal_e2e_polish(
    draft_out_dir: Path | str,
    draft_ref_dir: Path | str,
    target_cache: DraftTargetCache,
    *,
    device: str = "cuda:0",
    steps: int = 40,
    lr_svh: float = 5e-3,
    lr_bf16: float = 1e-3,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-4,
    selector_eta: float = 0.25,
    top_k: int = 16,
    val_fraction: float = 0.25,
    block_size: int | None = None,
    max_polish_tokens: int = 4096,
    update_selector_codebooks: bool = False,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Post-quant end-to-end D-PAL + CandidateSelector polish with held-out val_kl rollback gate.

    Updates ONLY:
    - ``.svh`` output scale multipliers (clamped to ``1 +- max_rel_step``; ``.suh`` untouched)
    - BF16/FP16 ``RMSNorm`` weights
    - BF16/FP16 ``DFlash2DynConv`` parameters (``base_kernel`` and ``kernel_projection.weight``)
    - BF16/FP16 ``CandidateSelector`` parameters (``hidden_projection.weight``, plus codebooks
      only when ``update_selector_codebooks=True``)

    Strictly evaluates held-out ``val_kl`` after casting every candidate tensor back to its
    exact on-disk dtype and rolls back completely (writing zero bytes) if ``val_kl`` regresses
    or fails to clear ``min_rel_gain``.
    """
    if polish_fn is not None:
        return polish_fn(
            draft_out_dir=Path(draft_out_dir),
            draft_ref_dir=Path(draft_ref_dir),
            target_cache=target_cache,
            device=device,
            steps=steps,
            lr_svh=lr_svh,
            lr_bf16=lr_bf16,
            max_rel_step=max_rel_step,
            min_rel_gain=min_rel_gain,
            selector_eta=selector_eta,
            top_k=top_k,
            val_fraction=val_fraction,
            block_size=block_size,
            update_selector_codebooks=update_selector_codebooks,
        )

    out_dir = Path(draft_out_dir)
    ref_dir = Path(draft_ref_dir)
    if not out_dir.is_dir() or not target_cache.aux_hidden_path.is_file():
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_dpal_e2e",
            "reason": "missing_draft_or_target_cache",
            "tensors_checked": 0,
            "tensors_accepted": 0,
            "suh_untouched_invariant": True,
        }

    patchable = _find_dpal_patchable_shards(
        out_dir, update_selector_codebooks=update_selector_codebooks
    )
    key_to_shard: dict[str, Path] = {}
    for bucket in patchable.values():
        key_to_shard.update(bucket)
    if not key_to_shard:
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_dpal_e2e",
            "reason": "no_patchable_dpal_tensors",
            "tensors_checked": 0,
            "tensors_accepted": 0,
            "suh_untouched_invariant": True,
        }

    import gc

    from exllamav3 import Config, Model
    from exllamav3.modules import Linear
    from safetensors import safe_open

    with safe_open(str(target_cache.target_probs_path), framework="pt", device="cpu") as f:
        t_probs = f.get_tensor("target_probs")
    with safe_open(str(target_cache.aux_hidden_path), framework="pt", device="cpu") as f:
        aux_h = f.get_tensor("aux_hidden_states")
    with safe_open(str(target_cache.input_ids_path), framework="pt", device="cpu") as f:
        inp_ids = f.get_tensor("input_ids")

    r_cfg = Config.from_directory(str(ref_dir))
    q_cfg = Config.from_directory(str(out_dir))
    eff_block_size = (
        int(block_size)
        if block_size is not None
        else int(resolve_drafter_profile(ref_dir).block_size)
    )
    out_mult = float(getattr(r_cfg, "output_multiplier", 1.0))
    softcap = float(getattr(r_cfg, "final_logit_softcapping", 0.0))
    sel_softcap_mode = str(getattr(r_cfg, "selector_softcap_mode", "before_correction"))
    norm_eps = float(getattr(r_cfg, "rms_norm_eps", 1e-6))
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # Stage shared target lm_head + token/mask embeddings on CPU, then unload target.
    t_src = Path(target_cache.target_source)
    if not t_src.is_dir():
        raise RuntimeError(f"target directory missing for E2E D-PAL polish: {t_src}")
    t_cfg = Config.from_directory(str(t_src))
    t_model = Model.from_config(t_cfg)
    lm_head_w: torch.Tensor | None = None
    mask_embed_cpu: torch.Tensor | None = None
    target_embeds_by_row: list[torch.Tensor] = []
    mask_token_id = int(getattr(r_cfg, "mask_token_id", 0))
    embed_modules = 1
    if len(getattr(t_model, "modules", ())) > 1 and str(
        getattr(t_model.modules[1], "key", "")
    ).endswith("embed_norm"):
        embed_modules = 2
    loaded_mods: list[Any] = []
    try:
        if getattr(t_model, "logit_layer_idx", None) is not None:
            lm_mod = t_model.modules[t_model.logit_layer_idx]
            lm_mod.load(device=dev)
            loaded_mods.append(lm_mod)
            lm_head_w = _extract_linear_weight_oi(lm_mod, dtype=torch.float16, device_out="cpu")
            if hasattr(lm_mod, "unload"):
                lm_mod.unload()
                loaded_mods.remove(lm_mod)
        e_mods = list(t_model.modules[:embed_modules])
        for e_mod in e_mods:
            e_mod.load(device=dev)
            loaded_mods.append(e_mod)
        with torch.no_grad():
            m_ids = torch.tensor([[mask_token_id]], dtype=torch.long, device="cpu")
            m_x: Any = m_ids
            m_p: dict[str, Any] = {"input_ids": m_ids}
            for e_mod in e_mods:
                m_x = e_mod.prepare_for_device(m_x, m_p)
                m_x = e_mod.forward(m_x, m_p)
            if torch.is_tensor(m_x):
                mask_embed_cpu = m_x.detach().to(torch.float16).cpu()
            seen_e = 0
            for r_i in range(int(aux_h.shape[0])):
                if seen_e >= int(max_polish_tokens):
                    break
                take = min(int(aux_h.shape[1]), int(max_polish_tokens) - seen_e)
                ids_r = inp_ids[r_i : r_i + 1, :take].to(dtype=torch.long, device="cpu")
                e_x: Any = ids_r
                e_p: dict[str, Any] = {"input_ids": ids_r}
                for e_mod in e_mods:
                    e_x = e_mod.prepare_for_device(e_x, e_p)
                    e_x = e_mod.forward(e_x, e_p)
                if not torch.is_tensor(e_x):
                    raise RuntimeError("target embedding module returned non-tensor")
                target_embeds_by_row.append(e_x.detach().to(torch.float16).cpu())
                seen_e += take
    finally:
        for mod in reversed(loaded_mods):
            if hasattr(mod, "unload"):
                mod.unload()
        del t_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if lm_head_w is None or mask_embed_cpu is None or not target_embeds_by_row:
        raise RuntimeError("failed to extract target head/embeddings for E2E D-PAL polish")

    # Build block metadata list and capture reference teacher logits from BF16 drafter (Pass 1).
    ref_logits_by_block: list[torch.Tensor] = []
    block_specs: list[tuple[int, int, int]] = []
    r_model = Model.from_config(r_cfg)
    r_model.load()
    try:
        r_blocks = [
            m for m in getattr(r_model, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")
        ]
        r_inp = getattr(r_model, "input_layer", None)
        r_emb_scale = (
            float(getattr(r_inp, "input_embedding_scale", 1.0)) if r_inp is not None else 1.0
        )
        r_final_norm = next(
            (
                m
                for m in reversed(getattr(r_model, "modules", []))
                if getattr(m, "key", "") == "norm"
            ),
            None,
        )
        r_learned_mask = getattr(r_inp, "mask_embedding", None) if r_inp is not None else None
        r_mask_vec = (
            r_learned_mask.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
            if isinstance(r_learned_mask, torch.Tensor)
            else mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * r_emb_scale
        )
        head_dev_r = lm_head_w.to(device=dev, dtype=torch.float16)
        with torch.inference_mode():
            for r_i, emb_r in enumerate(target_embeds_by_row):
                take = int(emb_r.shape[1])
                ctx_h = aux_h[r_i : r_i + 1, :take, :].to(device=dev, dtype=torch.float16)
                if r_inp is not None:
                    norm_h = r_inp.norm.forward(
                        r_inp.proj.forward(ctx_h, {}, out_dtype=torch.half),
                        {},
                        out_dtype=torch.half,
                    )
                else:
                    norm_h = ctx_h
                q_in = emb_r.to(device=dev, dtype=torch.float32) * r_emb_scale
                ctx_k_list: list[torch.Tensor] = []
                ctx_v_list: list[torch.Tensor] = []
                for blk in r_blocks:
                    attn = blk.attn
                    nkv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                    hd = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, nkv)))
                    ck = attn.k_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                    cv = attn.v_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                    ctx_k_list.append(_apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype))
                    ctx_v_list.append(cv)
                for p0 in range(0, take, eff_block_size):
                    p1 = min(p0 + eff_block_size, take)
                    if p1 - p0 <= 1:
                        continue
                    x_blk = _build_masked_draft_block(q_in[:, p0 : p0 + 1, :], r_mask_vec, p1 - p0)
                    for b_idx, blk in enumerate(r_blocks):
                        lt = (
                            r_cfg.layer_types[b_idx]
                            if b_idx < len(getattr(r_cfg, "layer_types", ()))
                            else "full_attention"
                        )
                        is_causal = (
                            bool(getattr(r_cfg, "is_causal", True))
                            if lt == "sliding_attention"
                            else bool(getattr(r_cfg, "is_causal", False) or False)
                        )
                        x_blk = _dflash2_block_attention_forward(
                            blk,
                            x_blk,
                            ctx_k_list[b_idx][:, : p0 + 1, :, :],
                            ctx_v_list[b_idx][:, : p0 + 1, :, :],
                            position_offset=p0,
                            is_causal=is_causal,
                        )
                    h_pred = _apply_rms_weight(x_blk[:, 1:, :], r_final_norm, norm_eps)
                    t_lg = F.linear(h_pred.to(head_dev_r.dtype), head_dev_r).float() * out_mult
                    if softcap > 0.0:
                        t_lg = torch.tanh(t_lg / softcap) * softcap
                    ref_logits_by_block.append(t_lg.detach().to(torch.float16).cpu())
                    block_specs.append((r_i, p0, p1))
        del head_dev_r
    finally:
        r_model.unload()
        del r_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Load base tensors for all patchable keys from quantized safetensors shards.
    def _load_bucket(bucket: dict[str, Path]) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, sp in bucket.items():
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                out[k] = f.get_tensor(k).clone().to(dev)
        return out

    svh_bases = _load_bucket(patchable["svh"])
    rmsnorm_init = _load_bucket(patchable["rmsnorm"])
    dynconv_init = _load_bucket(patchable["dynconv"])
    selector_init = _load_bucket(patchable["selector"])

    # Load quantized drafter once for differentiable E2E D-PAL optimization.
    q_model = Model.from_config(q_cfg)
    q_model.load()
    head_dev = lm_head_w.to(device=dev, dtype=torch.float16)
    has_full_t_probs = (
        t_probs.ndim >= 2
        and t_probs.shape[-1] > 1
        and int(t_probs.shape[-1]) == int(lm_head_w.shape[0])
    )
    try:
        q_blocks = [
            m for m in getattr(q_model, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")
        ]
        q_inp = getattr(q_model, "input_layer", None)
        q_emb_scale = (
            float(getattr(q_inp, "input_embedding_scale", 1.0)) if q_inp is not None else 1.0
        )
        q_final_norm = next(
            (
                m
                for m in reversed(getattr(q_model, "modules", []))
                if getattr(m, "key", "") == "norm"
            ),
            None,
        )
        q_learned_mask = getattr(q_inp, "mask_embedding", None) if q_inp is not None else None
        q_mask_vec = (
            q_learned_mask.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
            if isinstance(q_learned_mask, torch.Tensor)
            else mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * q_emb_scale
        )
        ag_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        base_weights_oi: dict[str, torch.Tensor] = {}
        stk = list(getattr(q_model, "modules", []))
        while stk:
            mod = stk.pop()
            if isinstance(mod, Linear):
                mk = str(getattr(mod, "key", ""))
                if mk and "candidate_selector" not in mk:
                    w_oi = _extract_linear_weight_oi(mod, dtype=ag_dtype, device_out=dev)
                    if w_oi is not None:
                        base_weights_oi[mk] = w_oi
            stk.extend(getattr(mod, "modules", []))

        q_sel = getattr(q_model, "selector", None)
        raw_pred_cb = getattr(q_sel, "pred_codebook", None) if q_sel is not None else None
        raw_succ_cb = getattr(q_sel, "succ_codebook", None) if q_sel is not None else None
        sel_pred_key = next(
            (k for k in selector_init if "predecessor_codebook" in k),
            None,
        )
        sel_succ_key = next(
            (k for k in selector_init if "successor_codebook" in k),
            None,
        )
        sel_proj_key = next(
            (k for k in selector_init if k.endswith("candidate_selector.hidden_projection.weight")),
            None,
        )

        def _eval_and_loss(
            b_idx_global: int,
            cur_svh_mults: dict[str, torch.Tensor],
            cur_norm_w: dict[str, torch.Tensor],
            cur_conv_w: dict[str, torch.Tensor],
            cur_sel_w: dict[str, torch.Tensor],
            _head_ref: torch.Tensor = head_dev,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            r_i, p0, p1 = block_specs[b_idx_global]
            blk_len = p1 - p0
            # Map *.svh -> module key and *.kernel_projection.weight -> module key.
            mod_svh_mult = {k[:-4]: v for k, v in cur_svh_mults.items()}
            w_eff = dict(base_weights_oi)
            for ck, cv in cur_conv_w.items():
                if ck.endswith(".weight"):
                    w_eff[ck[:-7]] = cv
            conv_bases = {ck: cv for ck, cv in cur_conv_w.items() if ck.endswith(".base_kernel")}
            norm_by_mod = {nk[:-7]: nv for nk, nv in cur_norm_w.items() if nk.endswith(".weight")}

            ctx_slice = aux_h[r_i : r_i + 1, : p0 + 1, :].to(device=dev, dtype=torch.float32)
            if q_inp is not None and "fc" in w_eff:
                proj_h = F.linear(ctx_slice.to(w_eff["fc"].dtype), w_eff["fc"]).float()
                if "fc" in mod_svh_mult:
                    proj_h = proj_h * mod_svh_mult["fc"].to(proj_h.dtype)
                in_norm_key = str(getattr(q_inp.norm, "key", "hidden_norm"))
                norm_h = _apply_rms_weight(
                    proj_h, q_inp.norm, norm_eps, weight_override=norm_by_mod.get(in_norm_key)
                )
            else:
                norm_h = ctx_slice

            q_in = (
                target_embeds_by_row[r_i][:, p0 : p0 + 1, :].to(device=dev, dtype=torch.float32)
                * q_emb_scale
            )
            x_cur = _build_masked_draft_block(q_in, q_mask_vec, blk_len)
            dummy_refs: dict[str, torch.Tensor] = {}
            for l_idx, blk in enumerate(q_blocks):
                attn = blk.attn
                nkv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                hd = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, nkv)))
                kk = str(getattr(attn.k_proj, "key", ""))
                vk = str(getattr(attn.v_proj, "key", ""))
                ck_flat = F.linear(norm_h.to(w_eff[kk].dtype), w_eff[kk]).float()
                cv_flat = F.linear(norm_h.to(w_eff[vk].dtype), w_eff[vk]).float()
                if kk in mod_svh_mult:
                    ck_flat = ck_flat * mod_svh_mult[kk].to(ck_flat.dtype)
                if vk in mod_svh_mult:
                    cv_flat = cv_flat * mod_svh_mult[vk].to(cv_flat.dtype)
                ck_g = _apply_k_rope_ctx(attn, ck_flat.view(1, p0 + 1, nkv, hd), position_offset=0)
                cv_g = cv_flat.view(1, p0 + 1, nkv, hd)
                lt = (
                    q_cfg.layer_types[l_idx]
                    if l_idx < len(getattr(q_cfg, "layer_types", ()))
                    else "full_attention"
                )
                is_causal = (
                    bool(getattr(q_cfg, "is_causal", True))
                    if lt == "sliding_attention"
                    else bool(getattr(q_cfg, "is_causal", False) or False)
                )
                x_cur = _dflash2_block_autograd_forward(
                    blk,
                    x_cur,
                    ck_g,
                    cv_g,
                    w_eff,
                    dummy_refs,
                    position_offset=p0,
                    is_causal=is_causal,
                    norm_weights=norm_by_mod,
                    conv_base_kernels=conv_bases,
                    svh_mults=mod_svh_mult,
                )

            final_norm_key = str(getattr(q_final_norm, "key", "norm"))
            h_post_pred = _apply_rms_weight(
                x_cur[:, 1:, :],
                q_final_norm,
                norm_eps,
                weight_override=norm_by_mod.get(final_norm_key),
            )
            ref_tl = (
                t_probs[r_i : r_i + 1, p0 + 1 : p1, :]
                if has_full_t_probs
                else ref_logits_by_block[b_idx_global]
            )
            row_ids = inp_ids[r_i].reshape(-1)
            anc_id = row_ids[p0 : p0 + 1] if int(row_ids.numel()) > p0 else None
            nxt_ids = row_ids[p0 + 1 : p1].unsqueeze(0) if int(row_ids.numel()) >= p1 else None
            sel_proj_cur = cur_sel_w.get(sel_proj_key) if sel_proj_key is not None else None
            pred_cb_cur = cur_sel_w.get(sel_pred_key) if sel_pred_key is not None else raw_pred_cb
            succ_cb_cur = cur_sel_w.get(sel_succ_key) if sel_succ_key is not None else raw_succ_cb

            loss_total, stats = _compute_dflash2_hout_loss(
                h_post_pred,
                _head_ref,
                out_mult=out_mult,
                softcap=softcap,
                top_k=top_k,
                target_logits=ref_tl,
                block_size=eff_block_size,
                selector_eta=selector_eta,
                sel_proj_w=sel_proj_cur,
                pred_codebook=pred_cb_cur,
                succ_codebook=succ_cb_cur,
                anchor_ids=anc_id,
                next_token_ids=nxt_ids,
                selector_softcap_mode=sel_softcap_mode,
            )
            return loss_total, torch.tensor(stats["loss_kl"], dtype=torch.float32, device=dev)

        accepted, best_updates, opt_info = _optimize_dpal_e2e_blocks(
            _eval_and_loss,
            num_blocks=len(block_specs),
            svh_bases=svh_bases,
            rmsnorm_init=rmsnorm_init,
            dynconv_init=dynconv_init,
            selector_init=selector_init,
            steps=steps,
            lr_svh=lr_svh,
            lr_bf16=lr_bf16,
            max_rel_step=max_rel_step,
            min_rel_gain=min_rel_gain,
            val_fraction=val_fraction,
        )
    finally:
        q_model.unload()
        del q_model, head_dev
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    patched_total = 0
    patched_keys: list[str] = []
    if accepted and best_updates:
        updates_by_shard: dict[Path, dict[str, torch.Tensor]] = {}
        for k, tensor in best_updates.items():
            sp = key_to_shard[k]
            updates_by_shard.setdefault(sp, {})[k] = tensor
            patched_keys.append(k)
        header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
        for sp, upd in updates_by_shard.items():
            patched_total += patch_tensors_in_place_batched(sp, upd, header_cache=header_cache)

    return {
        "applied": True,
        "accepted": bool(accepted and patched_total > 0),
        "mode": "draft_dpal_e2e",
        "tensors_checked": len(key_to_shard),
        "tensors_accepted": patched_total,
        "patched_keys": sorted(patched_keys),
        "suh_untouched_invariant": True,
        "update_selector_codebooks": bool(update_selector_codebooks),
        **opt_info,
    }
