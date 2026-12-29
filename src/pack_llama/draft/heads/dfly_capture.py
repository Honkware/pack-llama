"""DFlash-2 prefill Hessian capture runner."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..recipe import is_protected_drafter_tensor, resolve_drafter_profile
from .dflash_opt import compute_draft_hout_diag_from_grads, recommend_hreg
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
    shrink_hessian_toward_diag,
)
from .mtp import assert_no_wiki_c4_drafter_rows


def capture_draft_hessians_prefill(
    target_dir: Path | str,
    draft_dir: Path | str,
    hess_dir: Path | str,
    token_rows: Sequence[torch.Tensor],
    *,
    target_layer_ids: Sequence[int] | None = None,
    tap_shift: int | None = None,
    block_size: int = 16,
    min_full_rank_ratio: float = 4.0,
    skip_fc_hin: bool = True,
    shrink_method: str = "oas",
    token_weights: Sequence[torch.Tensor] | None = None,
    target_logits_by_row: Sequence[torch.Tensor] | None = None,
    row_sources: Sequence[Any] | None = None,
    compute_hout: bool = False,
    selector_eta: float = 0.25,
    top_k: int = 16,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Batched prefill target-coupled H_in (and optional hout_diag) capture for DFlash-2.

    Fixes vs naive draft capture:
    - Enforces 0% Wiki/C4 rows when ``row_sources`` metadata/texts are supplied.
    - Resolves ``tap_shift`` directly from the drafter config (0 for DFlash-2, 1 for DFlash-1).
    - Extracts target hidden taps via ``d_model.verifier_params_for(t_model)``
      (``export_state_layers``) when supported, falling back strictly to
      ``getattr(mod, "layer_idx", None)`` (never raw ``fwd_modules`` list indices).
    - Handles ``input_layer.aux_norms`` and ``input_embedding_scale`` when present.
    - Runs exact full block attention (q_norm, k_norm, RoPE, SDPA over ``[ctx_k, q_k]``) so
      ``o_proj`` and all downstream post-attention MLP residuals are exact across every layer.
    - Applies analytical OAS shrinkage (variance-preserving diagonal target + effective-rank
      adaptive ridge) to prevent rank-deficient Marchenko-Pastur overfitting.
    - Optionally weights H_in accumulation by survival/acceptance ``token_weights`` and exports
      exact per-tensor ``hout_diag`` via survival-weighted top-K KL against target logits plus
      real ``CandidateSelector`` transition CE for stock ``exllamav3 -hess <dir> -h1 --out_scales yaqa``.
    """
    if row_sources is not None:
        assert_no_wiki_c4_drafter_rows(row_sources)

    import gc

    from exllamav3 import Cache, Config, Model
    from exllamav3.modules import Linear
    from safetensors.torch import save_file

    from ...ldlq.hessian import pack_upper_tri

    h_root = Path(hess_dir)
    h_root.mkdir(parents=True, exist_ok=True)
    prof = resolve_drafter_profile(draft_dir)
    d_cfg = Config.from_directory(str(draft_dir))
    resolved_shift = int(getattr(d_cfg, "tap_shift", 0)) if tap_shift is None else int(tap_shift)
    tids = tuple(
        int(x)
        for x in (target_layer_ids if target_layer_ids is not None else prof.target_layer_ids)
    )
    if not tids:
        raise ValueError(f"no target_layer_ids resolved for {draft_dir}")
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    stride = max(1, int(block_size))

    # Build config-only draft model (0 VRAM) so Pass 1 can query verifier_params_for(t_model).
    d_model = Model.from_config(d_cfg)

    # Pre-select evenly spaced subset (up to 64 rows) for differentiable hout_diag capture.
    n_input_rows = len(token_rows)
    max_hout_rows = 64
    if compute_hout and n_input_rows > 0:
        if n_input_rows <= max_hout_rows:
            pre_hout_set = set(range(n_input_rows))
        else:
            pre_hout_set = {
                int(round(i * (n_input_rows - 1) / float(max_hout_rows - 1)))
                for i in range(max_hout_rows)
            }
    else:
        pre_hout_set = set()

    # Pass 1: batched prefill through target model to collect exact aux_hidden_states + mask embed on CPU.
    t_cfg = Config.from_directory(str(target_dir))
    t_model = Model.from_config(t_cfg)
    max_seq = max(int(r.shape[-1]) for r in token_rows)
    t_cache = Cache(t_model, max_num_tokens=max(2048, max_seq), max_batch_size=1)
    t_model.load()
    verifier_params, ordered_export_keys = _resolve_verifier_export_params(
        d_model, t_model, tids, tap_shift=resolved_shift
    )
    export_set = set(verifier_params.get("export_state_layers", ()))
    int_taps = [e for e in export_set if isinstance(e, int)]
    max_int_tap = max(int_taps) if int_taps else None
    taps_by_row: list[torch.Tensor] = []
    embeds_by_row: list[torch.Tensor] = []
    captured_target_logits: dict[int, torch.Tensor] = {}
    lm_head_weight: torch.Tensor | None = None
    mask_embed_cpu: torch.Tensor | None = None
    mask_token_id = int(getattr(d_cfg, "mask_token_id", 0))
    embed_modules = 1
    if len(getattr(t_model, "modules", ())) > 1:
        second_key = str(getattr(t_model.modules[1], "key", ""))
        if second_key.endswith("embed_norm"):
            embed_modules = 2
    try:
        if compute_hout and getattr(t_model, "logit_layer_idx", None) is not None:
            lm_mod = t_model.modules[t_model.logit_layer_idx]
            lm_head_weight = _extract_linear_weight_oi(
                lm_mod, dtype=torch.float16, device_out="cpu"
            )

        with torch.no_grad():
            # Compute exact target mask_token_id embedding for [anchor, mask x (block_size-1)] blocks.
            m_ids = torch.tensor([[mask_token_id]], dtype=torch.long, device="cpu")
            m_x: Any = m_ids
            m_params: dict[str, Any] = {"input_ids": m_ids}
            for e_mod in t_model.modules[:embed_modules]:
                m_x = e_mod.prepare_for_device(m_x, m_params)
                m_x = e_mod.forward(m_x, m_params)
            if torch.is_tensor(m_x):
                mask_embed_cpu = m_x.detach().to(torch.float16).cpu()

            for row_idx, row in enumerate(token_rows):
                ids = row.reshape(1, -1).to(dtype=torch.long, device="cpu")
                want_t_logits = (
                    compute_hout
                    and target_logits_by_row is None
                    and lm_head_weight is not None
                    and row_idx in pre_hout_set
                    and int(ids.shape[1]) > 1
                )
                params: dict[str, Any] = {"input_ids": ids, **verifier_params}
                params["export_state_layers"] = set(export_set)
                x = ids
                row_taps: dict[int | tuple[int, int], torch.Tensor] = {}
                deferred_keys: list[int | tuple[int, int]] = []
                for step_i, step in enumerate(t_model.fwd_modules):
                    mod, inst = (
                        (step[0], step[1]) if isinstance(step, tuple) else (step.module, step)
                    )
                    params["layer_instance"] = inst
                    exp_list_before = params.get("export_states")
                    prev_exp_len = len(exp_list_before) if exp_list_before is not None else 0
                    x = mod.prepare_for_device(x, params)
                    x = mod.forward(x, params)
                    if step_i == (embed_modules - 1) and torch.is_tensor(x):
                        embeds_by_row.append(x.detach().to(torch.float16).cpu())
                    match_key = _match_export_layer_key(mod, inst, export_set)
                    exp_list_after = params.get("export_states")
                    cur_exp_len = len(exp_list_after) if exp_list_after is not None else 0
                    if cur_exp_len > prev_exp_len and exp_list_after is not None:
                        for new_state in exp_list_after[prev_exp_len:]:
                            if match_key is not None and match_key not in row_taps:
                                row_taps[match_key] = new_state.detach().to(torch.float16).cpu()
                            elif deferred_keys:
                                d_key = deferred_keys.pop(0)
                                row_taps[d_key] = new_state.detach().to(torch.float16).cpu()
                    elif match_key is not None:
                        if params.get("_gr_export_next") is not None:
                            deferred_keys.append(match_key)
                        elif torch.is_tensor(x):
                            row_taps[match_key] = x.detach().to(torch.float16).cpu()

                    raw_lid = getattr(mod, "layer_idx", None)
                    if (
                        not want_t_logits
                        and not deferred_keys
                        and (
                            len(row_taps) == len(export_set)
                            or (
                                raw_lid is not None
                                and max_int_tap is not None
                                and len(export_set) == len(int_taps)
                                and int(raw_lid) >= max_int_tap
                                and len(row_taps) > 0
                            )
                        )
                    ):
                        break

                if (
                    want_t_logits
                    and lm_head_weight is not None
                    and torch.is_tensor(x)
                    and x.ndim == 3
                ):
                    b_len_r = int(ids.shape[1])
                    p0_g = min(b_len_r // 2, max(0, b_len_r - stride))
                    blk_len_g = min(stride, b_len_r - p0_g)
                    if blk_len_g > 1 and int(x.shape[-1]) == int(lm_head_weight.shape[0]):
                        captured_target_logits[row_idx] = (
                            x[:, p0_g + 1 : p0_g + blk_len_g, :].detach().to(torch.float16).cpu()
                        )

                ordered = [row_taps[k] for k in ordered_export_keys if k in row_taps]
                if not ordered and params.get("export_states"):
                    ordered = [s.detach().to(torch.float16).cpu() for s in params["export_states"]]
                if not ordered:
                    raise RuntimeError(
                        f"no target layer taps matched export_state_layers={sorted(map(str, export_set))}"
                    )
                taps_by_row.append(torch.cat(ordered, dim=-1).contiguous())
    finally:
        t_model.unload()
        del t_model, t_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pass 2: batched forward through BF16 drafter using exact masked blocks and context RoPE.
    d_model.load()
    all_linears: dict[str, Any] = {}
    linears: dict[str, Any] = {}
    protected_tensors: list[str] = []
    stack = list(d_model.modules)
    while stack:
        m = stack.pop()
        if isinstance(m, Linear):
            k = str(getattr(m, "key", ""))
            if k:
                all_linears[k] = m
            if k and is_protected_drafter_tensor(k):
                protected_tensors.append(k)
            elif k and not (skip_fc_hin and k == "fc"):
                linears[k] = m
        stack.extend(getattr(m, "modules", []))

    h_acc: dict[str, torch.Tensor] = {}
    cpu_bufs: dict[str, list[torch.Tensor]] = {}
    cpu_buf_rows: dict[str, int] = {}
    cpu_flush_rows = 1024
    w_counts: dict[str, float] = {}
    t_counts: dict[str, int] = {}
    hout_acc: dict[str, torch.Tensor] = {}
    hout_counts: dict[str, int] = {}
    orig_fwds: dict[str, Any] = {}
    current_row_w: list[torch.Tensor | None] = [None]

    def _flush_cpu_buf(k_name: str) -> None:
        chunks = cpu_bufs.get(k_name)
        if not chunks:
            return
        buf = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        h_acc[k_name].addmm_(buf.T, buf)
        chunks.clear()
        cpu_buf_rows[k_name] = 0

    # Keep large (e.g. 18944x18944) H_in accumulators on GPU when free VRAM has >= 6 GiB headroom
    # (400x faster than CPU addmm_); otherwise fall back to buffered CPU accumulation.
    gpu_budget = 0
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        head_reserve = (
            (lm_head_weight.numel() * 2) if (compute_hout and lm_head_weight is not None) else 0
        )
        gpu_budget = max(0, int(free_b) - head_reserve - 6 * (1024**3))
    gpu_used_acc = 0

    for k, lin in sorted(linears.items()):
        in_f = int(lin.in_features)
        mat_bytes = in_f * in_f * 4
        if dev.type == "cuda" and (in_f <= 8192 or (gpu_used_acc + mat_bytes <= gpu_budget)):
            acc_dev = str(dev)
            gpu_used_acc += mat_bytes
        else:
            acc_dev = "cpu"
        h_acc[k] = torch.zeros((in_f, in_f), dtype=torch.float32, device=acc_dev)
        if acc_dev == "cpu":
            cpu_bufs[k] = []
            cpu_buf_rows[k] = 0
        w_counts[k] = 0.0
        t_counts[k] = 0
        orig_fwds[k] = lin.forward

        def _make_hook(fn: Any, k_name: str, a_dev: str) -> Any:
            def _hook(x_in: Any, params_in: Any = None, **kwargs: Any) -> Any:
                if torch.is_tensor(x_in) and x_in.ndim >= 2:
                    xf = x_in.detach().reshape(-1, x_in.shape[-1]).float()
                    n_rows = int(xf.shape[0])
                    if n_rows > 0:
                        rw = current_row_w[0]
                        if rw is not None and rw.numel() == n_rows:
                            wf = rw.to(device=xf.device, dtype=torch.float32).clamp(min=0.0)
                            xs = xf * torch.sqrt(wf).unsqueeze(-1)
                            w_sum = float(wf.sum().item())
                        else:
                            xs = xf
                            w_sum = float(n_rows)
                        if a_dev == "cpu":
                            cpu_bufs[k_name].append(xs.cpu())
                            cpu_buf_rows[k_name] += n_rows
                            if cpu_buf_rows[k_name] >= cpu_flush_rows:
                                _flush_cpu_buf(k_name)
                        else:
                            h_acc[k_name].addmm_(xs.T, xs)
                        w_counts[k_name] += w_sum
                        t_counts[k_name] += n_rows
                return fn(x_in, **kwargs) if params_in is None else fn(x_in, params_in, **kwargs)

            return _hook

        lin.forward = _make_hook(orig_fwds[k], k, acc_dev)

    blocks = [
        m for m in getattr(d_model, "modules", []) if hasattr(m, "attn") and hasattr(m, "mlp")
    ]
    final_norm = next(
        (m for m in reversed(getattr(d_model, "modules", [])) if getattr(m, "key", "") == "norm"),
        None,
    )
    sel_mod = getattr(d_model, "selector", None)
    sel_proj_w: torch.Tensor | None = None
    sel_pred_cb: torch.Tensor | None = None
    sel_succ_cb: torch.Tensor | None = None
    if sel_mod is not None:
        if hasattr(sel_mod, "hidden_proj"):
            sel_proj_w = _extract_linear_weight_oi(
                sel_mod.hidden_proj, dtype=torch.float32, device_out=dev
            )
        elif hasattr(sel_mod, "hidden_projection"):
            sel_proj_w = _extract_linear_weight_oi(
                sel_mod.hidden_projection, dtype=torch.float32, device_out=dev
            )
        raw_pred = getattr(sel_mod, "pred_codebook", None)
        if raw_pred is None:
            raw_pred = getattr(sel_mod, "predecessor_codebook", None)
        raw_succ = getattr(sel_mod, "succ_codebook", None)
        if raw_succ is None:
            raw_succ = getattr(sel_mod, "successor_codebook", None)
        if isinstance(raw_pred, torch.Tensor) and isinstance(raw_succ, torch.Tensor):
            sel_pred_cb = raw_pred.detach()
            sel_succ_cb = raw_succ.detach()
    sel_softcap_mode = str(getattr(d_cfg, "selector_softcap_mode", "before_correction"))

    input_layer = getattr(d_model, "input_layer", None)
    emb_scale = (
        float(getattr(input_layer, "input_embedding_scale", 1.0))
        if input_layer is not None
        else 1.0
    )
    aux_norms = list(getattr(input_layer, "aux_norms", ())) if input_layer is not None else []
    n_taps = len(tids)
    out_mult = float(getattr(d_cfg, "output_multiplier", 1.0))
    softcap = float(getattr(d_cfg, "final_logit_softcapping", 0.0))

    # Learned mask_embedding (if shipped by drafter) overrides target embedding table row.
    learned_mask_emb = (
        getattr(input_layer, "mask_embedding", None) if input_layer is not None else None
    )
    if isinstance(learned_mask_emb, torch.Tensor):
        mask_vec = learned_mask_emb.detach().to(device=dev, dtype=torch.float32).reshape(1, 1, -1)
    elif mask_embed_cpu is not None:
        mask_vec = mask_embed_cpu.to(device=dev, dtype=torch.float32).reshape(1, 1, -1) * emb_scale
    else:
        mask_vec = None

    # Evenly spaced subset (up to 64 rows) for differentiable hout_diag capture.
    n_total_rows = len(taps_by_row)
    max_hout_rows = 64
    if compute_hout and lm_head_weight is not None and blocks and n_total_rows > 0:
        if n_total_rows <= max_hout_rows:
            hout_rows = list(range(n_total_rows))
        else:
            hout_rows = sorted(
                {
                    int(round(i * (n_total_rows - 1) / float(max_hout_rows - 1)))
                    for i in range(max_hout_rows)
                }
            )
    else:
        hout_rows = []

    autograd_weights: dict[str, torch.Tensor] = {}
    head_d: torch.Tensor | None = None
    stride = max(1, int(block_size))

    def _prepare_row_ctx_and_q(
        taps_t: torch.Tensor, emb_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ch = taps_t.to(device=dev, dtype=torch.float16)
        if aux_norms and len(aux_norms) == n_taps and ch.shape[-1] % n_taps == 0:
            chunks = ch.chunk(n_taps, dim=-1)
            normed_chunks = [
                _apply_rms_weight(c_part, an).to(torch.float16)
                for c_part, an in zip(chunks, aux_norms, strict=True)
            ]
            ch = torch.cat(normed_chunks, dim=-1)
        qi = emb_t.to(device=dev, dtype=torch.float32) * emb_scale
        rmv = mask_vec if mask_vec is not None else qi[:, :1, :]
        return ch, qi, rmv

    try:
        # Pass 2a: exact [anchor, mask x (B-1)] H_in capture across all rows (no autograd weight copies yet).
        for row_idx, (taps, emb) in enumerate(zip(taps_by_row, embeds_by_row, strict=True)):
            row_w = (
                token_weights[row_idx].detach().reshape(-1)
                if (token_weights is not None and row_idx < len(token_weights))
                else None
            )
            ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(taps, emb)
            b_len = int(q_in.shape[1])

            with torch.no_grad():
                current_row_w[0] = row_w if (row_w is not None and row_w.numel() == b_len) else None
                if input_layer is not None:
                    proj_h = input_layer.proj.forward(ctx_h, {}, out_dtype=torch.half)
                    norm_h = input_layer.norm.forward(proj_h, {}, out_dtype=torch.half)
                else:
                    norm_h = ctx_h

                # Context K/V projections with exact k_norm + RoPE at position 0 (dflash.py:195-206).
                cur_ctx_k: list[torch.Tensor] = []
                cur_ctx_v: list[torch.Tensor] = []
                for blk in blocks:
                    attn = blk.attn
                    num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                    head_dim = int(getattr(attn, "head_dim", norm_h.shape[-1] // max(1, num_kv)))
                    ck = attn.k_proj.forward(norm_h, {}).view(
                        norm_h.shape[0], norm_h.shape[1], num_kv, head_dim
                    )
                    cv = attn.v_proj.forward(norm_h, {}).view(
                        norm_h.shape[0], norm_h.shape[1], num_kv, head_dim
                    )
                    ck = _apply_k_rope_ctx(attn, ck, position_offset=0).to(cv.dtype)
                    cur_ctx_k.append(ck)
                    cur_ctx_v.append(cv)

                # Propagate each masked block [anchor_p0, mask x (block_size-1)] independently
                # through ALL draft layers attending to ctx_k/v[:, :p0+1].
                for p0 in range(0, b_len, stride):
                    p1 = min(p0 + stride, b_len)
                    blk_len = p1 - p0
                    current_row_w[0] = (
                        row_w[p0:p1] if (row_w is not None and row_w.numel() == b_len) else None
                    )
                    x_blk = _build_masked_draft_block(
                        q_in[:, p0 : p0 + 1, :], row_mask_vec, blk_len
                    )
                    for b_idx, blk in enumerate(blocks):
                        layer_type = (
                            d_cfg.layer_types[b_idx]
                            if b_idx < len(getattr(d_cfg, "layer_types", ()))
                            else "full_attention"
                        )
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        ck_slice = cur_ctx_k[b_idx][:, : p0 + 1, :, :]
                        cv_slice = cur_ctx_v[b_idx][:, : p0 + 1, :, :]
                        x_blk = _dflash2_block_attention_forward(
                            blk,
                            x_blk,
                            ck_slice,
                            cv_slice,
                            position_offset=p0,
                            is_causal=is_causal,
                        )

            if (row_idx + 1) % 32 == 0 or (row_idx + 1) == n_total_rows:
                print(
                    f"[pack-llama] draft hess capture: {row_idx + 1}/{n_total_rows} rows",
                    file=sys.stderr,
                    flush=True,
                )

        for k_name in list(cpu_bufs):
            _flush_cpu_buf(k_name)

        # Offload GPU H_in accumulators to CPU before allocating autograd weights for Pass 2b (~7+ GB freed).
        if hout_rows:
            for k_name in list(h_acc.keys()):
                if h_acc[k_name].device.type != "cpu":
                    h_acc[k_name] = h_acc[k_name].cpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            assert lm_head_weight is not None
            head_d = lm_head_weight.to(device=dev, dtype=torch.float16)
            ag_dtype = torch.float16 if dev.type == "cuda" else torch.float32
            for lk, lmod in all_linears.items():
                if "candidate_selector" in lk:
                    continue
                w_oi = _extract_linear_weight_oi(lmod, dtype=ag_dtype, device_out=dev)
                if w_oi is not None:
                    autograd_weights[lk] = w_oi

            # Pass 2b: differentiable pure-PyTorch hout_diag pass on evenly spaced mid-sequence masked blocks.
            for h_idx, row_idx in enumerate(hout_rows):
                ctx_h, q_in, row_mask_vec = _prepare_row_ctx_and_q(
                    taps_by_row[row_idx], embeds_by_row[row_idx]
                )
                b_len = int(q_in.shape[1])
                p0_g = min(b_len // 2, max(0, b_len - stride))
                blk_len_g = min(stride, b_len - p0_g)
                if blk_len_g <= 1:
                    continue
                captured_q_refs: dict[str, torch.Tensor] = {}
                captured_ctx_refs: dict[str, torch.Tensor] = {}
                with torch.enable_grad():
                    ctx_slice = ctx_h[:, : p0_g + 1, :].detach().float().requires_grad_(True)
                    if input_layer is not None and "fc" in autograd_weights:
                        w_fc = autograd_weights["fc"]
                        proj_hg = F.linear(ctx_slice.to(w_fc.dtype), w_fc).float()
                        if proj_hg.requires_grad:
                            captured_ctx_refs["fc"] = proj_hg
                        norm_hg = _apply_rms_weight(proj_hg, input_layer.norm)
                    else:
                        norm_hg = ctx_slice

                    x_blk_g = (
                        _build_masked_draft_block(
                            q_in[:, p0_g : p0_g + 1, :],
                            row_mask_vec,
                            blk_len_g,
                        )
                        .detach()
                        .requires_grad_(True)
                    )
                    xg_cur = x_blk_g
                    for b_idx, blk in enumerate(blocks):
                        attn = blk.attn
                        num_kv = int(getattr(attn, "num_kv_heads", getattr(attn, "num_q_heads", 1)))
                        head_dim = int(
                            getattr(attn, "head_dim", norm_hg.shape[-1] // max(1, num_kv))
                        )
                        k_key = str(getattr(attn.k_proj, "key", ""))
                        v_key = str(getattr(attn.v_proj, "key", ""))
                        wk = autograd_weights.get(k_key)
                        wv = autograd_weights.get(v_key)
                        if wk is None or wv is None:
                            continue
                        ck_flat = F.linear(norm_hg.to(wk.dtype), wk).float()
                        cv_flat = F.linear(norm_hg.to(wv.dtype), wv).float()
                        if k_key and ck_flat.requires_grad:
                            captured_ctx_refs[k_key] = ck_flat
                        if v_key and cv_flat.requires_grad:
                            captured_ctx_refs[v_key] = cv_flat
                        ck_g = _apply_k_rope_ctx(
                            attn,
                            ck_flat.view(1, p0_g + 1, num_kv, head_dim),
                            position_offset=0,
                        )
                        cv_g = cv_flat.view(1, p0_g + 1, num_kv, head_dim)
                        layer_type = (
                            d_cfg.layer_types[b_idx]
                            if b_idx < len(getattr(d_cfg, "layer_types", ()))
                            else "full_attention"
                        )
                        is_causal = (
                            bool(getattr(d_cfg, "is_causal", True))
                            if layer_type == "sliding_attention"
                            else bool(getattr(d_cfg, "is_causal", False) or False)
                        )
                        xg_cur = _dflash2_block_autograd_forward(
                            blk,
                            xg_cur,
                            ck_g,
                            cv_g,
                            autograd_weights,
                            captured_q_refs,
                            position_offset=p0_g,
                            is_causal=is_causal,
                        )

                    # Match dflash2.py:340: score ONLY predicted positions 1..block_size-1 (never row 0 anchor).
                    h_post_pred = _apply_rms_weight(xg_cur[:, 1:, :], final_norm)
                    t_logits_g: torch.Tensor | None = None
                    if target_logits_by_row is not None and row_idx < len(target_logits_by_row):
                        raw_tl = target_logits_by_row[row_idx]
                        if raw_tl.ndim == 2:
                            raw_tl = raw_tl.unsqueeze(0)
                        if int(raw_tl.shape[1]) == b_len:
                            t_logits_g = raw_tl[:, p0_g + 1 : p0_g + blk_len_g, :]
                        elif int(raw_tl.shape[1]) == (blk_len_g - 1):
                            t_logits_g = raw_tl
                    elif row_idx in captured_target_logits:
                        t_logits_g = captured_target_logits[row_idx]

                    row_ids_g = token_rows[row_idx].reshape(-1)
                    anc_id_g = row_ids_g[p0_g : p0_g + 1] if int(row_ids_g.numel()) > p0_g else None
                    nxt_ids_g = (
                        row_ids_g[p0_g + 1 : p0_g + blk_len_g].unsqueeze(0)
                        if int(row_ids_g.numel()) >= (p0_g + blk_len_g)
                        else None
                    )
                    rw_pred_g: torch.Tensor | None = None
                    if token_weights is not None and row_idx < len(token_weights):
                        rw_full = token_weights[row_idx].detach().reshape(-1)
                        if int(rw_full.numel()) >= (p0_g + blk_len_g):
                            rw_pred_g = rw_full[p0_g + 1 : p0_g + blk_len_g]

                    loss_total, _ = _compute_dflash2_hout_loss(
                        h_post_pred,
                        head_d,
                        out_mult=out_mult,
                        softcap=softcap,
                        top_k=top_k,
                        target_logits=t_logits_g,
                        row_token_weights=rw_pred_g,
                        block_size=stride,
                        selector_eta=selector_eta,
                        sel_proj_w=sel_proj_w,
                        pred_codebook=sel_pred_cb,
                        succ_codebook=sel_succ_cb,
                        anchor_ids=anc_id_g,
                        next_token_ids=nxt_ids_g,
                        selector_softcap_mode=sel_softcap_mode,
                    )

                    merged_refs = dict(captured_q_refs)
                    merged_refs.update(captured_ctx_refs)
                    diags = compute_draft_hout_diag_from_grads(merged_refs, loss_total)
                    for dk, dv in diags.items():
                        if not torch.isfinite(dv).all():
                            continue
                        if dk not in hout_acc:
                            hout_acc[dk] = dv.clone()
                            hout_counts[dk] = 1
                        else:
                            hout_acc[dk].add_(dv)
                            hout_counts[dk] += 1
                    captured_q_refs.clear()
                    captured_ctx_refs.clear()
                if (h_idx + 1) % 16 == 0 or (h_idx + 1) == len(hout_rows):
                    print(
                        f"[pack-llama] draft hout_diag capture: {h_idx + 1}/{len(hout_rows)} rows ({len(hout_acc)} tensors)",
                        file=sys.stderr,
                        flush=True,
                    )
    finally:
        autograd_weights.clear()
        head_d = None
        for k, fn in orig_fwds.items():
            linears[k].forward = fn
        d_model.unload()
        del d_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta: dict[str, Any] = {}
    all_keys = sorted(set(h_acc.keys()) | set(hout_acc.keys()))
    for k in all_keys:
        n_tok = t_counts.get(k, 0)
        w_tot = w_counts.get(k, 0.0)
        has_hin = k in h_acc and n_tok > 0 and w_tot > 0.0
        has_hout = k in hout_acc and hout_counts.get(k, 0) > 0
        if not has_hin and not has_hout:
            continue
        payload: dict[str, torch.Tensor] = {}
        entry: dict[str, Any] = {"has_hout_diag": has_hout}
        if has_hin:
            m_mean = (h_acc[k] / float(w_tot)).cpu()
            shrunk, s_info = shrink_hessian_toward_diag(
                m_mean,
                n_tok,
                min_full_rank_ratio=min_full_rank_ratio,
                method=shrink_method,
            )
            payload["hin"] = pack_upper_tri(shrunk)
            entry.update(
                {
                    "n_tokens": n_tok,
                    "weighted_tokens": round(float(w_tot), 2),
                    "dim": int(shrunk.shape[0]),
                    **s_info,
                }
            )
            del m_mean, shrunk
        if has_hout:
            payload["hout_diag"] = (hout_acc[k] / float(hout_counts[k])).contiguous().cpu()
        save_file(payload, str(h_root / f"{k}.safetensors"))
        meta[k] = entry
        del payload

    meta["_summary"] = {
        "tap_shift": resolved_shift,
        "target_layer_ids": list(tids),
        "shrink_method": shrink_method,
        "skip_fc_hin": bool(skip_fc_hin),
        "compute_hout": bool(compute_hout),
        "hout_tensors": sum(
            1
            for k, v in meta.items()
            if not k.startswith("_") and isinstance(v, dict) and v.get("has_hout_diag")
        ),
        "recommended_hreg": recommend_hreg(meta),
        "num_tensors": len([k for k in meta if not k.startswith("_")]),
        "protected_tensors": sorted(set(protected_tensors)),
    }
    (h_root / "_draft_hess_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return meta
