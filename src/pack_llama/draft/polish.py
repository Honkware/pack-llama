"""Target-state caching, survival weighting, and draft weighted ridge polish."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..contract import (
    patch_tensors_in_place_batched,
    read_safetensors_header,
)
from ..draft_opt import (
    compute_survival_weighted_token_weights,
    solve_subspace_draft_ridge,
)
from ..polish import solve_diagonal_ridge_fp16
from .dfly import (
    _apply_k_rope_ctx,
    _apply_rms_weight,
    _build_masked_draft_block,
    _compute_dflash2_hout_loss,
    _dflash2_block_attention_forward,
    _dflash2_block_autograd_forward,
    _extract_linear_weight_oi,
    _match_export_layer_key,
    _resolve_verifier_export_params,
)
from .recipe import (
    DRAFT_CACHE_MAX_BYTES,
    DrafterProfile,
    DraftTargetCache,
    _is_exl3_dir,
    resolve_drafter_profile,
)


def _cache_fingerprint(
    target_dir: Path,
    target_layer_ids: tuple[int, ...],
    cal_data: Path | None,
    max_rows: int,
    max_cols: int,
) -> str:
    payload = {
        "target_dir": str(target_dir.resolve()),
        "target_layer_ids": list(target_layer_ids),
        "cal_data": str(cal_data.resolve()) if cal_data else None,
        "max_rows": int(max_rows),
        "max_cols": int(max_cols),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_or_load_target_cache(
    target_dir: Path | str,
    profile: DrafterProfile,
    cache_dir: Path | str,
    *,
    cal_data: Path | None = None,
    max_rows: int = 32,
    max_cols: int = 1024,
    max_bytes: int = DRAFT_CACHE_MAX_BYTES,
    device: str = "cuda:0",
    draft_dir: Path | str | None = None,
    capture_fn: Callable[..., dict[str, torch.Tensor]] | None = None,
) -> DraftTargetCache:
    """Run --target once and cache compact BF16/FP16 aux_hidden_states + top-K target probs.

    Supports both BF16 and EXL3 targets. Subsequent bitrates in a batch ladder reuse the cache
    automatically when the manifest fingerprint matches.
    """
    t_root = Path(target_dir)
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    meta_path = c_dir / "draft_cache_meta.json"
    aux_path = c_dir / "aux_hidden_states.safetensors"
    ids_path = c_dir / "input_ids.safetensors"
    probs_path = c_dir / "target_probs.safetensors"
    fp = _cache_fingerprint(t_root, profile.target_layer_ids, cal_data, max_rows, max_cols)
    t_fmt = "exl3" if _is_exl3_dir(t_root) else "bf16"

    if meta_path.is_file() and aux_path.is_file() and ids_path.is_file() and probs_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fp:
                return DraftTargetCache(
                    cache_dir=c_dir,
                    meta_path=meta_path,
                    aux_hidden_path=aux_path,
                    input_ids_path=ids_path,
                    target_probs_path=probs_path,
                    num_rows=int(meta["num_rows"]),
                    seq_len=int(meta["seq_len"]),
                    target_source=str(t_root),
                    target_format=str(meta.get("target_format", t_fmt)),
                    target_layer_ids=profile.target_layer_ids,
                    bytes_used=int(meta.get("bytes_used", 0)),
                    reused_cache=True,
                )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(
                f"[pack-llama] warn: ignoring unreadable draft cache metadata: {exc}",
                file=sys.stderr,
            )

    if capture_fn is not None:
        captured = capture_fn(
            target_dir=t_root,
            target_format=t_fmt,
            target_layer_ids=profile.target_layer_ids,
            cal_data=cal_data,
            max_rows=max_rows,
            max_cols=max_cols,
            device=device,
        )
        aux_h = captured["aux_hidden_states"].to(torch.bfloat16).contiguous().cpu()
        inp_ids = captured["input_ids"].to(torch.long).contiguous().cpu()
        t_probs = captured["target_probs"].to(torch.float16).contiguous().cpu()
    else:
        aux_h, inp_ids, t_probs = _capture_target_states_live(
            t_root,
            target_format=t_fmt,
            target_layer_ids=profile.target_layer_ids,
            cal_data=cal_data,
            max_rows=max_rows,
            max_cols=max_cols,
            device=device,
            draft_dir=draft_dir,
        )

    # Enforce ~6 GB cap by trimming calibration rows cleanly if needed.
    def _est_bytes(a: torch.Tensor, i: torch.Tensor, p: torch.Tensor) -> int:
        return (
            a.numel() * a.element_size()
            + i.numel() * i.element_size()
            + p.numel() * p.element_size()
        )

    est = _est_bytes(aux_h, inp_ids, t_probs)
    if est > max_bytes and aux_h.shape[0] > 1:
        per_row = max(1, est // int(aux_h.shape[0]))
        keep = max(1, int(max_bytes // per_row))
        aux_h = aux_h[:keep].contiguous()
        inp_ids = inp_ids[:keep].contiguous()
        t_probs = t_probs[:keep].contiguous()

    from safetensors.torch import save_file

    save_file({"aux_hidden_states": aux_h}, str(aux_path))
    save_file({"input_ids": inp_ids}, str(ids_path))
    save_file({"target_probs": t_probs}, str(probs_path))

    bytes_used = sum(p.stat().st_size for p in (aux_path, ids_path, probs_path) if p.is_file())
    meta = {
        "fingerprint": fp,
        "target_source": str(t_root),
        "target_format": t_fmt,
        "target_layer_ids": list(profile.target_layer_ids),
        "num_rows": int(inp_ids.shape[0]),
        "seq_len": int(inp_ids.shape[1]) if inp_ids.ndim >= 2 else 0,
        "bytes_used": bytes_used,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return DraftTargetCache(
        cache_dir=c_dir,
        meta_path=meta_path,
        aux_hidden_path=aux_path,
        input_ids_path=ids_path,
        target_probs_path=probs_path,
        num_rows=int(meta["num_rows"]),
        seq_len=int(meta["seq_len"]),
        target_source=str(t_root),
        target_format=t_fmt,
        target_layer_ids=profile.target_layer_ids,
        bytes_used=bytes_used,
        reused_cache=False,
    )


def _capture_target_states_live(
    target_dir: Path,
    *,
    target_format: str,
    target_layer_ids: tuple[int, ...],
    cal_data: Path | None,
    max_rows: int,
    max_cols: int,
    device: str,
    draft_dir: Path | str | None = None,
    draft_model: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Capture aux_hidden_states and top-1 target token confidence from a BF16 or EXL3 target."""
    from ..calibrate import load_auto_cal_rows

    batches = load_auto_cal_rows(
        target_dir,
        cal_data,
        max_rows=max_rows,
        max_cols=max_cols,
    )
    if not batches:
        raise RuntimeError(f"failed to load calibration rows for target {target_dir}")
    inp_ids = torch.cat([b.reshape(1, -1) if b.ndim == 1 else b for b in batches], dim=0)[
        :max_rows, :max_cols
    ]

    if target_format == "exl3":
        from exllamav3 import Config as Exl3Config
        from exllamav3 import Model as Exl3Model

        cfg = Exl3Config.from_directory(str(target_dir))
        cfg.override_dynamic_seq_len(int(inp_ids.shape[1]))
        model = Exl3Model.from_config(cfg)
        d_model_ref = draft_model
        if d_model_ref is None and draft_dir is not None:
            d_cfg_ref = Exl3Config.from_directory(str(draft_dir))
            d_model_ref = Exl3Model.from_config(d_cfg_ref)
        try:
            dev = torch.device(device)
            verifier_params, ordered_keys = _resolve_verifier_export_params(
                d_model_ref, model, target_layer_ids, tap_shift=0
            )
            export_set = set(verifier_params.get("export_state_layers", ()))
            taps_by_row: list[torch.Tensor] = []
            last_probs: list[torch.Tensor] = []
            for r in range(inp_ids.shape[0]):
                row = inp_ids[r : r + 1]
                params: dict[str, Any] = {"input_ids": row, **verifier_params}
                params["export_state_layers"] = set(export_set)
                x = model.prepare_inputs(row, params)
                row_taps: dict[int | tuple[int, int], torch.Tensor] = {}
                deferred_keys: list[int | tuple[int, int]] = []
                for step in model.fwd_modules:
                    if isinstance(step, tuple):
                        module, instance = step[0], step[1]
                    else:
                        module, instance = step.module, step
                    cfg.stc.begin_deferred_load()
                    prefer_cpu = bool(getattr(module, "caps", {}).get("prefer_cpu"))
                    module.load(dev if not prefer_cpu else "cpu")
                    cfg.stc.end_deferred_load()
                    params["layer_instance"] = instance
                    exp_list_before = params.get("export_states")
                    prev_exp_len = len(exp_list_before) if exp_list_before is not None else 0
                    x = module.prepare_for_device(x, params)
                    x = module.forward(x, params)
                    match_key = _match_export_layer_key(module, instance, export_set)
                    exp_list_after = params.get("export_states")
                    cur_exp_len = len(exp_list_after) if exp_list_after is not None else 0
                    if cur_exp_len > prev_exp_len and exp_list_after is not None:
                        for new_state in exp_list_after[prev_exp_len:]:
                            if match_key is not None and match_key not in row_taps:
                                row_taps[match_key] = new_state.detach().to(torch.bfloat16).cpu()
                            elif deferred_keys:
                                d_key = deferred_keys.pop(0)
                                row_taps[d_key] = new_state.detach().to(torch.bfloat16).cpu()
                    elif match_key is not None:
                        if params.get("_gr_export_next") is not None:
                            deferred_keys.append(match_key)
                        elif torch.is_tensor(x):
                            row_taps[match_key] = x.detach().to(torch.bfloat16).cpu()
                    module.unload()
                    cfg.stc.close()
                ordered = [row_taps[k] for k in ordered_keys if k in row_taps]
                if not ordered and params.get("export_states"):
                    ordered = [s.detach().to(torch.bfloat16).cpu() for s in params["export_states"]]
                if not ordered:
                    raise RuntimeError(
                        f"no target layer taps matched export_state_layers={sorted(map(str, export_set))}"
                    )
                taps_by_row.append(torch.cat(ordered, dim=-1))
                logits = x.detach().float()
                probs = torch.softmax(logits, dim=-1).max(dim=-1).values.to(torch.float16).cpu()
                last_probs.append(probs)
            aux_h = torch.cat(taps_by_row, dim=0) if taps_by_row else torch.empty(0)
            t_probs = torch.cat(last_probs, dim=0)
            return aux_h, inp_ids.cpu(), t_probs
        finally:
            model.unload()

    from transformers import AutoModelForCausalLM

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
        "device_map": "auto" if dev.type == "cuda" else None,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(str(target_dir), **load_kw)
    except ValueError:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(str(target_dir), **load_kw)
    model.eval()
    taps_all: list[torch.Tensor] = []
    probs_all: list[torch.Tensor] = []
    with torch.no_grad():
        for r in range(inp_ids.shape[0]):
            row = inp_ids[r : r + 1].to(model.device)
            out = model(input_ids=row, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            selected = [
                hs[min(tid + 1, len(hs) - 1)].detach().to(torch.bfloat16).cpu()
                for tid in target_layer_ids
            ]
            taps_all.append(
                torch.cat(selected, dim=-1)
                if selected
                else hs[-1].detach().to(torch.bfloat16).cpu()
            )
            p_max = (
                torch.softmax(out.logits.detach().float(), dim=-1)
                .max(dim=-1)
                .values.to(torch.float16)
                .cpu()
            )
            probs_all.append(p_max)
    del model
    return torch.cat(taps_all, dim=0), inp_ids.cpu(), torch.cat(probs_all, dim=0)


def compute_target_acceptance_weights(
    target_probs_or_logits: torch.Tensor,
    draft_ref_logits: torch.Tensor | None = None,
    *,
    gamma: float = 0.5,
    margin_beta: float = 0.0,
    block_size: int | None = None,
    gamma_pos: float = 0.85,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute mean-1 per-token weights emphasizing tokens with high speculative acceptance value.

    Accepts either target top-1 probabilities [N] / [B, T] or full target logits [..., V].
    When draft_ref_logits is supplied, uses exact Leviathan et al. acceptance overlap
    ``sum_v min(p_t, p_d) = 1 - TV(p_t, p_d)``. When ``block_size`` is provided, applies
    exact block-drafting prefix survival x continuation derivatives.
    """
    res = compute_survival_weighted_token_weights(
        target_probs_or_logits,
        draft_ref_logits,
        gamma_acc=gamma,
        margin_beta=margin_beta,
        block_size=block_size,
        gamma_pos=gamma_pos,
        eps=eps,
    )
    assert isinstance(res, torch.Tensor)
    return res


def solve_weighted_draft_logit_ridge(
    h_quant: torch.Tensor,
    h_ref: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_weights: torch.Tensor,
    base_scale: torch.Tensor | None = None,
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-5,
    val_fraction: float = 0.25,
    chunk_rows: int = 128,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Closed-form ridge polish minimizing target-weighted draft-logit MSE via shared lm_head.

    Uses train/val split gating on exact target-weighted draft-logit MSE so any scale change
    that does not strictly improve held-out acceptance-weighted logit error is rolled back.
    """
    hq = h_quant.detach().reshape(-1, h_quant.shape[-1]).to(torch.float32)
    hr = h_ref.detach().to(device=hq.device, dtype=torch.float32).reshape(-1, h_ref.shape[-1])
    if hq.shape != hr.shape:
        raise ValueError(
            f"h_quant shape {tuple(hq.shape)} must match h_ref shape {tuple(hr.shape)}"
        )
    n_tok, dim = hq.shape
    w_tok = token_weights.detach().to(device=hq.device, dtype=torch.float32).reshape(n_tok)
    sqrt_w = torch.sqrt(w_tok.clamp(min=1e-8)).unsqueeze(-1)
    head_w = lm_head_weight.detach().to(device=hq.device, dtype=torch.float32)

    val_n = max(1, int(round(n_tok * float(val_fraction)))) if n_tok >= 4 else 0
    tr_n = n_tok - val_n if val_n > 0 else n_tok

    # Scale rows by sqrt(token_weight) so diagonal ridge solves the weighted objective directly.
    hq_tr = hq[:tr_n] * sqrt_w[:tr_n]
    hr_tr = hr[:tr_n] * sqrt_w[:tr_n]
    hq_va = hq[tr_n:] * sqrt_w[tr_n:] if val_n > 0 else hq_tr
    hr_va = hr[tr_n:] * sqrt_w[tr_n:] if val_n > 0 else hr_tr

    # Channel sensitivity weight from shared target lm_head column energy (||lm_head[:, d]||^2).
    head_col_e = head_w.square().sum(dim=0).clamp(min=1e-12)
    head_col_e = head_col_e / head_col_e.mean().clamp(min=1e-12)
    sqrt_col = torch.sqrt(head_col_e).unsqueeze(0)

    cand_scale, ridge_info = solve_diagonal_ridge_fp16(
        hq_tr * sqrt_col,
        hr_tr * sqrt_col,
        base_scale=base_scale,
        ridge_lambda=ridge_lambda,
        max_rel_step=max_rel_step,
        min_rel_gain=0.0,
        eval_y_quant=hq_va * sqrt_col,
        eval_y_ref=hr_va * sqrt_col,
    )

    # Gate strictly on exact target-weighted draft-logit MSE through shared target lm_head.
    if base_scale is not None:
        safe_b = torch.where(base_scale.abs() <= 1e-30, torch.ones_like(base_scale), base_scale)
        mult = (cand_scale.to(torch.float32) / safe_b.to(torch.float32)).to(hq.device)
        mult = torch.where(base_scale.abs().to(hq.device) <= 1e-30, torch.ones_like(mult), mult)
    else:
        mult = cand_scale.to(device=hq.device, dtype=torch.float32)

    def _weighted_logit_mse(a: torch.Tensor, b: torch.Tensor, apply_mult: bool) -> float:
        total = 0.0
        rows = max(1, int(a.shape[0]))
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            qa = a[r0:r1] * mult.unsqueeze(0) if apply_mult else a[r0:r1]
            diff = F.linear(qa - b[r0:r1], head_w)
            total += float(diff.square().mean(dim=-1).sum().item())
        return total / float(rows)

    val_before = _weighted_logit_mse(hq_va, hr_va, apply_mult=False)
    val_after = _weighted_logit_mse(hq_va, hr_va, apply_mult=True)
    rel_gain = (val_before - val_after) / max(val_before, 1e-18)
    accepted = val_after < val_before * (1.0 - float(min_rel_gain))
    out_scale = (
        cand_scale
        if accepted
        else (
            base_scale.detach().clone()
            if base_scale is not None
            else torch.ones((dim,), dtype=hq.dtype, device=hq.device)
        )
    )

    return out_scale, {
        "accepted": bool(accepted),
        "val_logit_mse_before": val_before,
        "val_logit_mse_after": val_after,
        "rel_gain": rel_gain,
        "ridge_info": ridge_info,
    }


def _find_svh_shards(out_dir: Path) -> dict[str, Path]:
    """Map ``<module_key>.svh`` tensor names to their safetensors shard path."""
    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            return {str(k): out_dir / str(v) for k, v in wmap.items() if str(k).endswith(".svh")}
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"[pack-llama] warn: ignoring unreadable shard index: {exc}", file=sys.stderr)
    out: dict[str, Path] = {}
    for sf in sorted(out_dir.glob("*.safetensors")):
        try:
            header, _ = read_safetensors_header(sf)
            for k in header:
                if k.endswith(".svh"):
                    out[k] = sf
        except Exception:
            continue
    return out


def _polish_target_keys(svh_map: dict[str, Path], *, include_context_kv: bool = True) -> list[str]:
    """Select stock-safe ``.svh`` output-scale keys for closed-form DFlash-2 ridge polish.

    Never patches ``.suh`` alone (invalidates Hadamard-rotated trellis input without re-encoding).
    """
    keep: list[str] = []
    for key in sorted(svh_map):
        if key.endswith((".o_proj.svh", ".down_proj.svh")) or (
            include_context_kv and key.endswith((".k_proj.svh", ".v_proj.svh"))
        ):
            keep.append(key)
    return keep


def run_draft_weighted_ridge_polish(
    draft_out_dir: Path | str,
    draft_ref_dir: Path | str,
    target_cache: DraftTargetCache,
    *,
    device: str = "cuda:0",
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-5,
    selector_eta: float = 0.25,
    top_k: int = 16,
    include_context_kv: bool = True,
    val_fraction: float = 0.25,
    block_size: int | None = None,
    draft_ref_logits: torch.Tensor | None = None,
    max_polish_tokens: int = 4096,
    polish_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run held-out-gated closed-form subspace ridge ``.svh`` polish on an exported EXL3 drafter.

    Patches ONLY ``.svh`` output scales (preserving packed trellis and Hadamard gauge safety)
    using exact coupled Hadamard normal equations minimizing the combined top-K unary KL/margin
    Fisher and frozen ``candidate_selector.hidden_projection`` pairwise subspace error.
    Strictly rolls back any tensor whose held-out validation error does not improve (including
    post-RMSNorm directional gating for final-layer residual projections).
    """
    if polish_fn is not None:
        return polish_fn(
            draft_out_dir=Path(draft_out_dir),
            draft_ref_dir=Path(draft_ref_dir),
            target_cache=target_cache,
            device=device,
            ridge_lambda=ridge_lambda,
            max_rel_step=max_rel_step,
        )

    out_dir = Path(draft_out_dir)
    ref_dir = Path(draft_ref_dir)
    if not out_dir.is_dir() or not target_cache.aux_hidden_path.is_file():
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_subspace_ridge_svh",
            "reason": "missing_draft_or_target_cache",
            "tensors_checked": 0,
            "tensors_accepted": 0,
        }

    import gc

    from safetensors import safe_open

    try:
        cached_draft_logits = draft_ref_logits
        with safe_open(str(target_cache.target_probs_path), framework="pt", device="cpu") as f:
            t_probs = f.get_tensor("target_probs")
            if cached_draft_logits is None and "draft_ref_logits" in f.keys():  # noqa: SIM118
                cached_draft_logits = f.get_tensor("draft_ref_logits")
        with safe_open(str(target_cache.aux_hidden_path), framework="pt", device="cpu") as f:
            aux_h = f.get_tensor("aux_hidden_states")
        with safe_open(str(target_cache.input_ids_path), framework="pt", device="cpu") as f:
            inp_ids = f.get_tensor("input_ids")

        if block_size is not None:
            eff_block_size = int(block_size)
        else:
            profile = resolve_drafter_profile(ref_dir)
            eff_block_size = int(profile.block_size)

        used_draft_ref_logits = (
            cached_draft_logits is not None and cached_draft_logits.shape == t_probs.shape
        )
        weights, w_diag = compute_survival_weighted_token_weights(
            t_probs,
            draft_ref_logits=cached_draft_logits if used_draft_ref_logits else None,
            block_size=eff_block_size,
            return_diagnostics=True,
        )
        svh_map = _find_svh_shards(out_dir)
        target_keys = _polish_target_keys(svh_map, include_context_kv=include_context_kv)
        if not target_keys:
            return {
                "applied": False,
                "accepted": False,
                "mode": "draft_subspace_ridge_svh",
                "reason": "no_patchable_svh_keys",
                "tensors_checked": 0,
                "tensors_accepted": 0,
                "block_size": eff_block_size,
                "target_weights_mean": float(weights.mean().item()),
                "target_weights_ess": w_diag["effective_sample_size"],
                "mean_overlap": w_diag["mean_overlap"],
                "mean_tv": w_diag["mean_tv"],
                "used_draft_ref_logits": used_draft_ref_logits,
            }

        from exllamav3 import Config, Model
        from exllamav3.modules import Linear

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        r_cfg = Config.from_directory(str(ref_dir))
        q_cfg = Config.from_directory(str(out_dir))
        norm_eps = float(getattr(r_cfg, "rms_norm_eps", 1e-6))

        # Load shared target lm_head weight + exact token/mask embeddings on CPU first.
        lm_head_w: torch.Tensor | None = None
        target_embeds_by_row: list[torch.Tensor] = []
        mask_embed_cpu: torch.Tensor | None = None
        mask_token_id = int(getattr(r_cfg, "mask_token_id", 0))
        t_src = Path(target_cache.target_source)
        if t_src.is_dir():
            t_cfg = Config.from_directory(str(t_src))
            t_model = Model.from_config(t_cfg)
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
                    lm_head_w = _extract_linear_weight_oi(
                        lm_mod, dtype=torch.float32, device_out="cpu"
                    )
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
                    m_params: dict[str, Any] = {"input_ids": m_ids}
                    for e_mod in e_mods:
                        m_x = e_mod.prepare_for_device(m_x, m_params)
                        m_x = e_mod.forward(m_x, m_params)
                    if torch.is_tensor(m_x):
                        mask_embed_cpu = m_x.detach().to(torch.float16).cpu()

                    tok_budget = int(max_polish_tokens)
                    seen_e = 0
                    for r_i in range(int(aux_h.shape[0])):
                        if seen_e >= tok_budget:
                            break
                        seq_len = int(aux_h.shape[1])
                        take = min(seq_len, tok_budget - seen_e)
                        ids_r = inp_ids[r_i : r_i + 1, :take].to(dtype=torch.long, device="cpu")
                        e_x: Any = ids_r
                        e_params: dict[str, Any] = {"input_ids": ids_r}
                        for e_mod in e_mods:
                            e_x = e_mod.prepare_for_device(e_x, e_params)
                            e_x = e_mod.forward(e_x, e_params)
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

            if mask_embed_cpu is None or not target_embeds_by_row:
                raise RuntimeError(
                    "failed to extract target token/mask embeddings for draft polish"
                )

        def _collect_linears(model: Any) -> dict[str, Any]:
            found: dict[str, Any] = {}
            stk = list(getattr(model, "modules", []))
            while stk:
                mod = stk.pop()
                if isinstance(mod, Linear):
                    mk = str(getattr(mod, "key", ""))
                    if mk:
                        found[mk] = mod
                stk.extend(getattr(mod, "modules", []))
            return found

        capture_phase: list[str] = ["idle"]

        def _install_cap(
            lin_map: dict[str, Any],
            keys: list[str],
            sink: dict[str, list[torch.Tensor]],
            saved: dict[str, Any],
        ) -> None:
            for mk in keys:
                lin = lin_map[mk]
                saved[mk] = lin.forward
                is_kv = mk.endswith((".k_proj", ".v_proj"))
                is_resid = mk.endswith((".o_proj", ".down_proj"))

                def _make(orig: Any, key_name: str, kv_flag: bool, resid_flag: bool) -> Any:
                    def _wrapped(x_in: Any, params_in: Any = None, **kw: Any) -> Any:
                        y = orig(x_in, **kw) if params_in is None else orig(x_in, params_in, **kw)
                        phase = capture_phase[0]
                        if torch.is_tensor(y) and y.ndim >= 2:
                            if phase == "context" and kv_flag:
                                sink[key_name].append(
                                    y.detach().reshape(-1, y.shape[-1]).float().cpu()
                                )
                            elif phase == "block" and resid_flag:
                                # Slice to predicted positions 1..block_len-1 (matching dflash2.py:340).
                                if y.ndim >= 3 and y.shape[1] > 1:
                                    sink[key_name].append(
                                        y[:, 1:, :].detach().reshape(-1, y.shape[-1]).float().cpu()
                                    )
                                elif y.ndim == 2 and y.shape[0] > 1:
                                    sink[key_name].append(y[1:, :].detach().float().cpu())
                        return y

                    return _wrapped

                lin.forward = _make(saved[mk], mk, is_kv, is_resid)

        row_stride_w = int(aux_h.shape[1]) if aux_h.ndim >= 2 else 0
        ctx_weight_indices: list[int] = []
        pred_weight_indices: list[int] = []

        def _run_model_capture(mdl: Any, cfg_obj: Any, *, record_indices: bool = False) -> None:
            blocks = [
                m for m in getattr(mdl, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")
            ]
            inp_layer = getattr(mdl, "input_layer", None)
            emb_scale = (
                float(getattr(inp_layer, "input_embedding_scale", 1.0))
                if inp_layer is not None
                else 1.0
            )
            learned_mask = (
                getattr(inp_layer, "mask_embedding", None) if inp_layer is not None else None
            )
            if isinstance(learned_mask, torch.Tensor):
                mask_vec = (
                    learned_mask.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
                )
            elif mask_embed_cpu is not None:
                mask_vec = (
                    mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * emb_scale
                )
            else:
                mask_vec = None

            tok_budget = int(max_polish_tokens)
            seen = 0
            stride = max(1, int(getattr(cfg_obj, "block_size", 16)))
            with torch.inference_mode():
                for r_i in range(int(aux_h.shape[0])):
                    if seen >= tok_budget:
                        break
                    ctx_h = aux_h[r_i : r_i + 1].to(device=dev, dtype=torch.float16)
                    seq_len = int(ctx_h.shape[1])
                    take = min(seq_len, tok_budget - seen)
                    ctx_h = ctx_h[:, :take, :]
                    if inp_layer is not None:
                        proj_h = inp_layer.proj.forward(ctx_h, {}, out_dtype=torch.half)
                        norm_h = inp_layer.norm.forward(proj_h, {}, out_dtype=torch.half)
                    else:
                        norm_h = ctx_h

                    if r_i < len(target_embeds_by_row):
                        q_in = (
                            target_embeds_by_row[r_i][:, :take, :].to(
                                device=dev, dtype=torch.float32
                            )
                            * emb_scale
                        )
                    else:
                        q_in = norm_h.float()
                    row_mask_vec = mask_vec if mask_vec is not None else q_in[:, :1, :]

                    # Context K/V pass with exact k_norm + RoPE at position 0 (dflash.py:195-206).
                    capture_phase[0] = "context"
                    ctx_k_list: list[torch.Tensor] = []
                    ctx_v_list: list[torch.Tensor] = []
                    for blk in blocks:
                        attn = blk.attn
                        nkv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                        hd = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, nkv)))
                        ck = attn.k_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                        cv = attn.v_proj.forward(norm_h, {}).view(1, take, nkv, hd)
                        ck = _apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype)
                        ctx_k_list.append(ck)
                        ctx_v_list.append(cv)
                    if record_indices:
                        base_off = r_i * row_stride_w
                        ctx_weight_indices.extend(range(base_off, base_off + take))

                    # Independent masked-block forward [anchor_p0, mask x (block_size-1)] across all layers.
                    capture_phase[0] = "block"
                    for p0 in range(0, take, stride):
                        p1 = min(p0 + stride, take)
                        blk_len = p1 - p0
                        if blk_len <= 1:
                            continue
                        x_blk = _build_masked_draft_block(
                            q_in[:, p0 : p0 + 1, :], row_mask_vec, blk_len
                        )
                        for b_idx, blk in enumerate(blocks):
                            layer_type = (
                                cfg_obj.layer_types[b_idx]
                                if b_idx < len(getattr(cfg_obj, "layer_types", ()))
                                else "full_attention"
                            )
                            is_causal = (
                                bool(getattr(cfg_obj, "is_causal", True))
                                if layer_type == "sliding_attention"
                                else bool(getattr(cfg_obj, "is_causal", False) or False)
                            )
                            cks = ctx_k_list[b_idx][:, : p0 + 1, :, :]
                            cvs = ctx_v_list[b_idx][:, : p0 + 1, :, :]
                            x_blk = _dflash2_block_attention_forward(
                                blk,
                                x_blk,
                                cks,
                                cvs,
                                position_offset=p0,
                                is_causal=is_causal,
                            )
                        if record_indices:
                            base_off = r_i * row_stride_w
                            pred_weight_indices.extend(range(base_off + p0 + 1, base_off + p1))
                            if want_ref_pred_h and x_blk.ndim >= 3 and int(x_blk.shape[1]) > 1:
                                r_pred_hidden_chunks.append(
                                    x_blk[:, 1:, :]
                                    .detach()
                                    .reshape(-1, x_blk.shape[-1])
                                    .float()
                                    .cpu()
                                )
                    capture_phase[0] = "idle"
                    seen += take

        r_pred_hidden_chunks: list[torch.Tensor] = []
        want_ref_pred_h = (
            not used_draft_ref_logits
            and t_probs.ndim >= 2
            and t_probs.shape[-1] > 1
            and lm_head_w is not None
            and int(t_probs.shape[-1]) == int(lm_head_w.shape[0])
        )

        # Pass 1 (ref only): load -> capture -> unload to cut peak VRAM ~40%.
        sel_proj_w: torch.Tensor | None = None
        final_norm_w: torch.Tensor | None = None
        r_outs: dict[str, list[torch.Tensor]] = {}
        r_keys: list[str] = []
        r_model = Model.from_config(r_cfg)
        r_model.load()
        r_linears = _collect_linears(r_model)
        r_keys = [k[:-4] for k in target_keys if k[:-4] in r_linears]
        r_outs = {k: [] for k in r_keys}
        r_saved: dict[str, Any] = {}
        try:
            sel_mod = getattr(r_model, "selector", None)
            if sel_mod is not None and hasattr(sel_mod, "hidden_proj"):
                sel_proj_w = _extract_linear_weight_oi(
                    sel_mod.hidden_proj, dtype=torch.float32, device_out="cpu"
                )
            final_norm = next(
                (
                    m
                    for m in reversed(getattr(r_model, "modules", []))
                    if getattr(m, "key", "") == "norm"
                ),
                None,
            )
            if final_norm is not None:
                fw = getattr(final_norm, "weight", None)
                if isinstance(fw, torch.Tensor):
                    final_norm_w = fw.detach().to(torch.float32).cpu()
            _install_cap(r_linears, r_keys, r_outs, r_saved)
            _run_model_capture(r_model, r_cfg, record_indices=True)
        finally:
            capture_phase[0] = "idle"
            for mk, fn in r_saved.items():
                r_linears[mk].forward = fn
            r_model.unload()
            del r_model, r_linears, r_saved
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Pass 2 (quant only): load -> capture -> unload.
        q_outs: dict[str, list[torch.Tensor]] = {}
        mod_keys: list[str] = []
        q_model = Model.from_config(q_cfg)
        q_model.load()
        q_linears = _collect_linears(q_model)
        mod_keys = [mk for mk in r_keys if mk in q_linears]
        q_outs = {k: [] for k in mod_keys}
        q_saved: dict[str, Any] = {}
        try:
            _install_cap(q_linears, mod_keys, q_outs, q_saved)
            _run_model_capture(q_model, q_cfg, record_indices=False)
        finally:
            capture_phase[0] = "idle"
            for mk, fn in q_saved.items():
                q_linears[mk].forward = fn
            q_model.unload()
            del q_model, q_linears, q_saved
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Stage shared metric matrices on dev ONCE after models are unloaded.
        lm_head_dev = (
            lm_head_w.to(device=dev, dtype=torch.float32) if lm_head_w is not None else None
        )
        sel_proj_dev = (
            sel_proj_w.to(device=dev, dtype=torch.float32) if sel_proj_w is not None else None
        )
        final_norm_dev = (
            final_norm_w.to(device=dev, dtype=torch.float32) if final_norm_w is not None else None
        )
        del lm_head_w, sel_proj_w, final_norm_w

        # Solve closed-form subspace ridge per tensor on dev and patch ONLY accepted .svh tensors in place.
        num_layers = int(getattr(r_cfg, "num_hidden_layers", 1))
        final_layer_prefix = f"layers.{max(0, num_layers - 1)}."
        out_mult = float(getattr(r_cfg, "output_multiplier", 1.0))
        softcap = float(getattr(r_cfg, "final_logit_softcapping", 0.0))

        n_w = int(weights.numel())
        ctx_w_idx = (
            torch.tensor([i for i in ctx_weight_indices if i < n_w], dtype=torch.long)
            if ctx_weight_indices
            else None
        )
        pred_w_idx = (
            torch.tensor([i for i in pred_weight_indices if i < n_w], dtype=torch.long)
            if pred_weight_indices
            else None
        )
        ctx_weights = (
            weights[ctx_w_idx] if (ctx_w_idx is not None and ctx_w_idx.numel() > 0) else weights
        )
        pred_weights = (
            weights[pred_w_idx] if (pred_w_idx is not None and pred_w_idx.numel() > 0) else weights
        )
        if (
            not used_draft_ref_logits
            and r_pred_hidden_chunks
            and lm_head_dev is not None
            and pred_w_idx is not None
            and pred_w_idx.numel() > 0
        ):
            r_pred_h = torch.cat(r_pred_hidden_chunks, dim=0)
            t_flat = t_probs.reshape(-1, t_probs.shape[-1])
            n_match = min(int(r_pred_h.shape[0]), int(pred_w_idx.numel()))
            if n_match > 0 and int(t_flat.shape[0]) > int(pred_w_idx[:n_match].max().item()):
                t_pred_sel = t_flat[pred_w_idx[:n_match]].to(device=dev, dtype=torch.float32)
                d_chunks: list[torch.Tensor] = []
                with torch.no_grad():
                    for r0 in range(0, n_match, 64):
                        r1 = min(r0 + 64, n_match)
                        h_c = r_pred_h[r0:r1].to(device=dev, dtype=torch.float32)
                        h_c = _apply_rms_weight(h_c, None, norm_eps, weight_override=final_norm_dev)
                        lg_c = F.linear(h_c, lm_head_dev) * out_mult
                        if softcap > 0.0:
                            lg_c = torch.tanh(lg_c / softcap) * softcap
                        d_chunks.append(lg_c)
                d_ref_pred = torch.cat(d_chunks, dim=0)
                pred_weights, w_diag = compute_survival_weighted_token_weights(
                    t_pred_sel,
                    draft_ref_logits=d_ref_pred,
                    block_size=eff_block_size,
                    return_diagnostics=True,
                )
                pred_weights = pred_weights.cpu()
                used_draft_ref_logits = True
                del t_pred_sel, d_chunks, d_ref_pred
            r_pred_hidden_chunks.clear()

        # Precompute shard updates grouped by shard file (single fsync per shard).
        updates_by_shard: dict[Path, dict[str, torch.Tensor]] = {}
        accepted_keys: list[str] = []
        gains: list[float] = []
        checked = 0
        header_cache: dict[Path, tuple[dict[str, Any], int]] = {}

        try:
            for mk in mod_keys:
                svh_key = f"{mk}.svh"
                if not r_outs.get(mk) or not q_outs.get(mk):
                    continue
                hr = torch.cat(r_outs[mk], dim=0)
                hq = torch.cat(q_outs[mk], dim=0)
                mk_w = ctx_weights if mk.endswith((".k_proj", ".v_proj")) else pred_weights
                n_min = min(int(hr.shape[0]), int(hq.shape[0]), int(mk_w.numel()))
                if n_min < 8:
                    continue
                hr_d = hr[:n_min].to(device=dev, dtype=torch.float32)
                hq_d = hq[:n_min].to(device=dev, dtype=torch.float32)
                wt_d = mk_w[:n_min].to(device=dev, dtype=torch.float32)
                checked += 1

                shard_p = svh_map[svh_key]
                with safe_open(str(shard_p), framework="pt", device="cpu") as f:
                    base_svh = f.get_tensor(svh_key).clone()
                base_d = base_svh.to(device=dev)

                is_final_resid = mk.startswith(final_layer_prefix) and mk.endswith(
                    (".o_proj", ".down_proj")
                )
                if lm_head_dev is not None and hr_d.shape[-1] == lm_head_dev.shape[-1]:
                    new_svh_d, info = solve_subspace_draft_ridge(
                        hq_d,
                        hr_d,
                        lm_head_dev,
                        wt_d,
                        selector_hidden_proj=sel_proj_dev,
                        base_scale=base_d,
                        top_k=top_k,
                        selector_eta=selector_eta,
                        output_multiplier=out_mult,
                        final_logit_softcapping=softcap,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        val_fraction=val_fraction,
                        apply_post_rmsnorm=is_final_resid,
                        norm_weight=final_norm_dev if is_final_resid else None,
                        norm_eps=norm_eps,
                    )
                    rel_gain = float(info["rel_gain"])
                    acc = bool(info["accepted"])
                else:
                    # For projected dims (e.g. GQA k_proj/v_proj != hidden_size), run weighted diagonal ridge.
                    sw = torch.sqrt(wt_d.clamp(min=1e-8)).unsqueeze(-1)
                    val_n = max(1, int(round(n_min * float(val_fraction))))
                    tr_n = n_min - val_n
                    new_svh_d, r_info = solve_diagonal_ridge_fp16(
                        hq_d[:tr_n] * sw[:tr_n],
                        hr_d[:tr_n] * sw[:tr_n],
                        base_scale=base_d,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        eval_y_quant=hq_d[tr_n:] * sw[tr_n:],
                        eval_y_ref=hr_d[tr_n:] * sw[tr_n:],
                    )
                    acc = bool(r_info.get("accepted", False))
                    vb = float(r_info.get("before_mse", 0.0) or 0.0)
                    va = float(r_info.get("after_mse", vb) or vb)
                    rel_gain = (vb - va) / max(vb, 1e-18)

                new_svh = new_svh_d.detach().cpu()
                del hr_d, hq_d, wt_d, base_d, new_svh_d
                if acc and not torch.equal(new_svh, base_svh):
                    updates_by_shard.setdefault(shard_p, {})[svh_key] = new_svh
                    accepted_keys.append(svh_key)
                    gains.append(rel_gain)
        finally:
            del lm_head_dev, sel_proj_dev, final_norm_dev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        patched_total = 0
        for shard_p, upd in updates_by_shard.items():
            patched_total += patch_tensors_in_place_batched(shard_p, upd, header_cache=header_cache)

        return {
            "applied": True,
            "accepted": patched_total > 0,
            "mode": "draft_subspace_ridge_svh",
            "reason": "patched" if patched_total > 0 else "no_val_improvement",
            "tensors_checked": checked,
            "tensors_accepted": patched_total,
            "patched_keys": accepted_keys,
            "mean_rel_gain": round(sum(gains) / len(gains), 6) if gains else 0.0,
            "block_size": eff_block_size,
            "target_weights_mean": float(weights.mean().item()),
            "target_weights_ess": w_diag["effective_sample_size"],
            "mean_overlap": w_diag["mean_overlap"],
            "mean_tv": w_diag["mean_tv"],
            "used_draft_ref_logits": used_draft_ref_logits,
            "suh_untouched_invariant": True,
            "mask_block_polish": True,
        }
    except Exception as exc:
        return {
            "applied": False,
            "accepted": False,
            "mode": "draft_subspace_ridge_svh",
            "reason": f"skipped: {exc}",
            "tensors_checked": 0,
            "tensors_accepted": 0,
        }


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
