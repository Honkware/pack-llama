"""Activation + VJP CountSketch calibration probe runner."""

from __future__ import annotations

import gc
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..yaqa.moe_hout import is_gdn_recurrent_in_key
from .probe_metrics import (
    _build_countsketch_cpu,
    _discover_moe_routers,
    _extract_layer_idx,
    _extract_logits,
    _extract_router_topk,
    _finalize_cov,
    _forward_accepts_kwarg,
    _infer_layer_types,
    _infer_num_layers,
    _is_excluded_non_text_module,
    _is_target_probe_linear,
    _load_model_from_dir,
    _normalize_batch_item,
    _resolve_image_token_id,
    _single_thread_blas_for_small_rank,
    project_to_common_subspace,
    select_probe_layers,
)
from .solver import solve_optimal_cal_mix


def run_activation_vjp_probe(
    model_or_dir: Any,
    pool_batches: Mapping[str, Sequence[Any]],
    probe_batches: Mapping[str, Sequence[Any]],
    *,
    arch: str = "dense",
    multimodal_batches: Mapping[str, Sequence[Any]] | None = None,
    processor: Any = None,
    image_token_id: int | None = None,
    alpha_vis: float = 0.10,
    max_rows_per_bucket: int = 16,
    max_seq_len: int = 1024,
    subspace_rank: int = 256,
    max_cov_dim: int = 1024,
    device: torch.device | str | None = None,
    layer_types: Sequence[str] | None = None,
    total_cal_tokens: float = 262144.0,
    prior_weights: dict[str, float] | None = None,
    **solver_kwargs: Any,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run an activation-only VJP probe and solve the optimal calibration mix.

    Freezes every model parameter (``requires_grad_(False)``), enables
    ``inputs_embeds.requires_grad_(True)``, hooks ``attn_o``, ``mlp_in`` (``H_in``
    only), and ``mlp_down`` (``H_in`` and ``H_out``) on 6-8 stratified probe layers
    (excluding GDN ``in_proj_qkv`` / ``in_proj_z`` and redundant ``up_proj``),
    applies a deterministic shared CountSketch whenever feature dimension exceeds
    ``max_cov_dim``, attaches zero-FLOP MoE router forward hooks across all MoE
    layers, runs 1-sample real-FIM Sketch A, downweights visual patch tokens by
    ``alpha_vis``, projects covariances to the top-``subspace_rank`` common
    subspace with exact isotropic tail scalars, and delegates to
    ``calibrate.solve_optimal_cal_mix``.
    """
    if not pool_batches:
        raise ValueError("pool_batches must be non-empty")
    if not probe_batches:
        raise ValueError("probe_batches must be non-empty")

    eff_max_dim: int | None = (
        max(int(max_cov_dim), int(subspace_rank), 64) if int(max_cov_dim) > 0 else None
    )

    owns_model = isinstance(model_or_dir, (str, Path))
    if owns_model:
        eff_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        model = _load_model_from_dir(model_or_dir, eff_device)
    else:
        model = model_or_dir
        if device is not None:
            eff_device = torch.device(device)
        else:
            first_p = next(model.parameters(), None)
            eff_device = first_p.device if first_p is not None else torch.device("cpu")

    orig_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
    for p in model.parameters():
        orig_req_grad.append((p, bool(p.requires_grad)))
        p.requires_grad_(False)
        if p.grad is not None:
            p.grad = None

    was_training = bool(model.training)
    model.eval()

    hooked_specs: list[tuple[int, str, str, torch.nn.Module]] = []
    routers: list[tuple[int, str, torch.nn.Module]] = []
    embed_mod: torch.nn.Module | None = None
    _run_bucket: Any = None
    sketch_cpu_cache: dict[tuple[str, str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    sketch_dev_cache: dict[
        tuple[str, str, int, int, torch.device, torch.dtype],
        tuple[torch.Tensor, torch.Tensor],
    ] = {}

    def _get_device_countsketch(
        mod_name: str,
        side: str,
        dim: int,
        sketch_dim: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev_key = (mod_name, side, dim, sketch_dim, dev, dtype)
        cached = sketch_dev_cache.get(dev_key)
        if cached is not None:
            return cached
        cpu_key = (mod_name, side, dim, sketch_dim)
        cpu_pair = sketch_cpu_cache.get(cpu_key)
        if cpu_pair is None:
            cpu_pair = _build_countsketch_cpu(mod_name, side, dim, sketch_dim)
            sketch_cpu_cache[cpu_key] = cpu_pair
        b_idx = cpu_pair[0].to(device=dev)
        b_sign = cpu_pair[1].to(device=dev, dtype=dtype)
        pair = (b_idx, b_sign)
        sketch_dev_cache[dev_key] = pair
        return pair

    try:
        num_layers = _infer_num_layers(model)
        eff_layer_types = (
            layer_types if layer_types is not None else _infer_layer_types(model, num_layers)
        )
        eff_image_token_id = _resolve_image_token_id(model, image_token_id)
        probe_layers = select_probe_layers(arch, num_layers, layer_types=eff_layer_types)
        probe_layer_set = set(probe_layers)

        for mod_name, mod in model.named_modules():
            role = _is_target_probe_linear(mod_name, mod)
            if role is None:
                continue
            l_idx = _extract_layer_idx(mod_name)
            if l_idx is None:
                l_idx = 0
            if l_idx not in probe_layer_set:
                continue
            hooked_specs.append((l_idx, role, mod_name, mod))

        if not hooked_specs:
            # Fallback for ultra-minimal mocks lacking layer indices in module names.
            for mod_name, mod in model.named_modules():
                if (
                    isinstance(mod, torch.nn.Linear)
                    and not is_gdn_recurrent_in_key(mod_name)
                    and not _is_excluded_non_text_module(mod_name)
                ):
                    hooked_specs.append((0, "mlp_down", mod_name, mod))
            probe_layers = [0]

        active_layers = sorted({l_idx for l_idx, _role, _nm, _m in hooked_specs})
        routers = _discover_moe_routers(model)

        get_emb_fn = getattr(model, "get_input_embeddings", None)
        embed_mod = get_emb_fn() if callable(get_emb_fn) else None
        if not isinstance(embed_mod, torch.nn.Module):
            embed_mod = next(
                (m for m in model.modules() if isinstance(m, torch.nn.Embedding)), None
            )
        accepts_inputs_embeds = embed_mod is not None and _forward_accepts_kwarg(
            model, "inputs_embeds"
        )
        accepts_input_ids = _forward_accepts_kwarg(model, "input_ids")
        accepts_use_cache = _forward_accepts_kwarg(model, "use_cache")

        def _run_bucket(
            bucket_name: str, items: Sequence[Any], mm_items: Sequence[Any] | None, seed_base: int
        ) -> dict[str, Any]:
            rows: list[dict[str, Any]] = []
            max_rows = max(1, int(max_rows_per_bucket))
            for item in list(items)[:max_rows]:
                rows.append(
                    _normalize_batch_item(
                        item,
                        max_seq_len=max_seq_len,
                        image_token_id=eff_image_token_id,
                        alpha_vis=alpha_vis,
                        processor=processor,
                        is_multimodal=False,
                    )
                )
            if mm_items:
                for item in list(mm_items)[:max_rows]:
                    rows.append(
                        _normalize_batch_item(
                            item,
                            max_seq_len=max_seq_len,
                            image_token_id=eff_image_token_id,
                            alpha_vis=alpha_vis,
                            processor=processor,
                            is_multimodal=True,
                        )
                    )

            # Per-module on-device accumulators transferred to CPU once at bucket end.
            h_in_sum: dict[str, torch.Tensor] = {}
            h_in_w_t: dict[str, torch.Tensor] = {}
            h_in_cnt: dict[str, int] = {}
            h_in_dim: dict[str, int] = {}

            h_out_sum: dict[str, torch.Tensor] = {}
            h_out_w_t: dict[str, torch.Tensor] = {}
            h_out_cnt: dict[str, int] = {}
            h_out_dim: dict[str, int] = {}

            router_counts_t: dict[str, torch.Tensor] = {}
            visual_tokens = 0
            total_tokens = 0
            cur_tok_w: list[torch.Tensor | None] = [None]

            def _accum_gram(
                raw_t: torch.Tensor,
                tw_flat: torch.Tensor | None,
                mod_name: str,
                side: str,
                sum_dict: dict[str, torch.Tensor],
                w_dict: dict[str, torch.Tensor],
                cnt_dict: dict[str, int],
                dim_dict: dict[str, int],
            ) -> None:
                d_orig = int(raw_t.shape[-1])
                x2d = raw_t.detach().reshape(-1, d_orig)
                n_t = int(x2d.shape[0])
                use_sketch = eff_max_dim is not None and d_orig > eff_max_dim
                acc_dtype = (
                    torch.float32 if (use_sketch or x2d.device.type != "cpu") else torch.float64
                )
                x = x2d.to(dtype=acc_dtype)
                if tw_flat is not None and tw_flat.numel() == n_t:
                    w_vec = tw_flat.to(device=x.device, dtype=acc_dtype).clamp(min=0.0)
                else:
                    w_vec = torch.ones((n_t,), device=x.device, dtype=acc_dtype)
                w_sum = w_vec.sum()
                xw = x * torch.sqrt(w_vec).unsqueeze(-1)
                if use_sketch:
                    assert eff_max_dim is not None
                    m_dim = eff_max_dim
                    b_idx, b_sign = _get_device_countsketch(
                        mod_name, side, d_orig, m_dim, x.device, acc_dtype
                    )
                    xw_s = torch.zeros((n_t, m_dim), device=x.device, dtype=acc_dtype)
                    xw_s.index_add_(1, b_idx, xw * b_sign)
                    gram = xw_s.T @ xw_s
                    cov_dim = m_dim
                else:
                    gram = xw.T @ xw
                    cov_dim = d_orig

                if mod_name not in sum_dict:
                    sum_dict[mod_name] = gram
                    w_dict[mod_name] = w_sum.to(dtype=torch.float64)
                    cnt_dict[mod_name] = n_t
                    dim_dict[mod_name] = cov_dim
                else:
                    sum_dict[mod_name].add_(gram)
                    w_dict[mod_name].add_(w_sum.to(dtype=torch.float64))
                    cnt_dict[mod_name] += n_t

            def _make_probe_hook(mod_name: str, *, capture_out: bool):
                def _fwd(_mod: torch.nn.Module, inp: tuple[Any, ...], out: Any) -> None:
                    tw_flat = cur_tok_w[0]
                    if inp and isinstance(inp[0], torch.Tensor):
                        _accum_gram(
                            inp[0],
                            tw_flat,
                            mod_name,
                            "in",
                            h_in_sum,
                            h_in_w_t,
                            h_in_cnt,
                            h_in_dim,
                        )

                    if not capture_out:
                        return
                    y = out[0] if isinstance(out, tuple) else out
                    if isinstance(y, torch.Tensor) and y.requires_grad:

                        def _bwd(grad: torch.Tensor) -> None:
                            _accum_gram(
                                grad,
                                tw_flat,
                                mod_name,
                                "out",
                                h_out_sum,
                                h_out_w_t,
                                h_out_cnt,
                                h_out_dim,
                            )

                        y.register_hook(_bwd)

                return _fwd

            def _make_router_hook(router_name: str):
                def _rhook(_mod: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                    tk, n_e = _extract_router_topk(out)
                    if tk is None or n_e <= 0:
                        return
                    n_t = int(tk.shape[0])
                    tw_flat = cur_tok_w[0]
                    if tw_flat is not None and tw_flat.numel() == n_t:
                        w_tok = (
                            tw_flat.detach()
                            .to(device=tk.device, dtype=torch.float64)
                            .clamp(min=0.0)
                        )
                    else:
                        w_tok = torch.ones((n_t,), device=tk.device, dtype=torch.float64)
                    counts = router_counts_t.get(router_name)
                    if counts is None or int(counts.numel()) != n_e:
                        counts = torch.zeros((n_e,), device=tk.device, dtype=torch.float64)
                        router_counts_t[router_name] = counts
                    for slot in range(int(tk.shape[1])):
                        counts.index_add_(0, tk[:, slot].reshape(-1), w_tok)

                return _rhook

            def _force_embed_grad(_m: torch.nn.Module, _inp: tuple[Any, ...], out: Any) -> Any:
                if isinstance(out, torch.Tensor) and out.is_floating_point():
                    # Clone after requires_grad_(True) so in-place VLM visual scatter
                    # (inputs_embeds[mask] = image_embeds) operates on a non-leaf tensor.
                    return out.detach().requires_grad_(True).clone()
                return out

            handles: list[Any] = []
            for _l_idx, role, mod_name, mod in hooked_specs:
                handles.append(
                    mod.register_forward_hook(
                        _make_probe_hook(mod_name, capture_out=(role != "mlp_in"))
                    )
                )
            for _l_idx, r_name, r_mod in routers:
                handles.append(r_mod.register_forward_hook(_make_router_hook(r_name)))

            embed_hook_handle = None
            if not accepts_inputs_embeds and embed_mod is not None:
                embed_hook_handle = embed_mod.register_forward_hook(_force_embed_grad)
                handles.append(embed_hook_handle)

            try:
                for r_idx, row in enumerate(rows):
                    ids = row["input_ids"].to(eff_device)
                    tw = row["token_weights"].to(eff_device).reshape(-1)
                    cur_tok_w[0] = tw
                    visual_tokens += int(row["visual_count"])
                    total_tokens += int(row["total_count"])

                    call_kw: dict[str, Any] = {}
                    for k, v in row["extra_kwargs"].items():
                        if _forward_accepts_kwarg(model, k):
                            call_kw[k] = v.to(eff_device) if isinstance(v, torch.Tensor) else v
                    if accepts_use_cache:
                        call_kw["use_cache"] = False

                    def _call_with_input_ids(
                        kw_map: dict[str, Any] = call_kw, tok_ids: torch.Tensor = ids
                    ) -> Any:
                        tmp_handle = None
                        if embed_hook_handle is None and embed_mod is not None:
                            tmp_handle = embed_mod.register_forward_hook(_force_embed_grad)
                        try:
                            if accepts_input_ids:
                                return model(input_ids=tok_ids, **kw_map)
                            return model(tok_ids, **kw_map)
                        finally:
                            if tmp_handle is not None:
                                tmp_handle.remove()

                    if (
                        accepts_inputs_embeds
                        and embed_mod is not None
                        and "pixel_values" not in call_kw
                    ):
                        emb = embed_mod(ids).detach().clone().requires_grad_(True)
                        try:
                            out = model(inputs_embeds=emb, **call_kw)
                        except (ValueError, TypeError):
                            out = _call_with_input_ids()
                    else:
                        out = _call_with_input_ids()

                    logits = _extract_logits(out)
                    if not logits.requires_grad:
                        continue
                    vocab = int(logits.shape[-1])
                    logits_f = logits.detach().reshape(-1, vocab).float()
                    probs = torch.softmax(logits_f, dim=-1)
                    gen = torch.Generator(device=probs.device).manual_seed(seed_base + r_idx)
                    sampled = torch.multinomial(probs, 1, generator=gen)
                    # 1-sample real-FIM Sketch A score gradient: probs - one_hot(sampled).
                    # Per-token weight w_t is applied as sqrt(w_t) inside H_in/H_out so
                    # covariance contributions scale linearly by w_t (alpha_vis for visual tokens).
                    probs.scatter_add_(
                        -1, sampled, torch.full_like(sampled, -1.0, dtype=probs.dtype)
                    )
                    grad_logits = probs.reshape(logits.shape).to(logits.dtype)
                    logits.backward(grad_logits, retain_graph=False)
                    del out, logits, logits_f, probs, sampled, grad_logits
            finally:
                cur_tok_w[0] = None
                for h in handles:
                    h.remove()

            # Transfer on-device accumulators to CPU float64 once per bucket in hooked order.
            mod_names = [nm for _li, _rl, nm, _m in hooked_specs]
            h_in_w = {nm: float(t.detach().cpu().item()) for nm, t in h_in_w_t.items()}
            h_out_w = {nm: float(t.detach().cpu().item()) for nm, t in h_out_w_t.items()}
            router_counts = {rn: t.detach().cpu().numpy() for rn, t in router_counts_t.items()}
            h_in_keys = [nm for nm in mod_names if nm in h_in_sum]
            h_in_covs = [
                _finalize_cov(h_in_sum.get(nm), h_in_w.get(nm, 0.0), h_in_dim.get(nm, 1))
                for nm in h_in_keys
            ]
            h_out_keys = [nm for nm in mod_names if nm in h_out_sum]
            h_out_covs = [
                _finalize_cov(h_out_sum.get(nm), h_out_w.get(nm, 0.0), h_out_dim.get(nm, 1))
                for nm in h_out_keys
            ]
            h_in_sum.clear()
            h_in_w_t.clear()
            h_out_sum.clear()
            h_out_w_t.clear()
            router_counts_t.clear()

            return {
                "bucket": bucket_name,
                "h_in_keys": h_in_keys,
                "h_in_covs": dict(zip(h_in_keys, h_in_covs, strict=True)),
                "h_in_counts": dict(h_in_cnt),
                "h_in_weight_sums": dict(h_in_w),
                "h_out_keys": h_out_keys,
                "h_out_covs": dict(zip(h_out_keys, h_out_covs, strict=True)),
                "h_out_counts": dict(h_out_cnt),
                "h_out_weight_sums": dict(h_out_w),
                "router_counts": router_counts,
                "visual_tokens": visual_tokens,
                "total_tokens": total_tokens,
            }

        pool_names = sorted(pool_batches.keys())
        probe_names = sorted(probe_batches.keys())
        mm_map = dict(multimodal_batches) if multimodal_batches is not None else {}

        pool_res = {
            name: _run_bucket(name, pool_batches[name], mm_map.get(name), seed_base=1000 + i * 97)
            for i, name in enumerate(pool_names)
        }
        probe_res = {
            name: _run_bucket(name, probe_batches[name], mm_map.get(name), seed_base=5000 + i * 97)
            for i, name in enumerate(probe_names)
        }

        # Verify activation-only VJP invariant: no parameter ever receives a .grad tensor.
        params_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
        if params_with_grad > 0:
            raise RuntimeError(
                f"Activation-only VJP violated: {params_with_grad} parameter(s) have non-None .grad"
            )

        # Intersect hooked module keys present across all pools and probes.
        common_in_keys = sorted(
            set.intersection(*(set(pool_res[k]["h_in_keys"]) for k in pool_names))
            & set.intersection(*(set(probe_res[m]["h_in_keys"]) for m in probe_names))
        )
        if not common_in_keys:
            raise RuntimeError("No common hooked modules captured H_in across pools and probes")

        common_out_keys = sorted(
            set.intersection(*(set(pool_res[k]["h_out_keys"]) for k in pool_names))
            & set.intersection(*(set(probe_res[m]["h_out_keys"]) for m in probe_names))
        )
        common_out_set = set(common_out_keys)

        # Compute explicit top-r common subspace projections and exact tail scalars per hooked module.
        subspace_tail_scalars: dict[str, dict[str, float]] = {}
        for mod_key in common_in_keys:
            all_mats = [pool_res[k]["h_in_covs"][mod_key] for k in pool_names] + [
                probe_res[m]["h_in_covs"][mod_key] for m in probe_names
            ]
            _proj, tails, _vr = project_to_common_subspace(all_mats, rank=subspace_rank)
            all_labels = [f"pool:{k}" for k in pool_names] + [f"probe:{m}" for m in probe_names]
            subspace_tail_scalars[mod_key] = {
                lbl: float(t) for lbl, t in zip(all_labels, tails.tolist(), strict=True)
            }

        pool_covs = {k: [pool_res[k]["h_in_covs"][mk] for mk in common_in_keys] for k in pool_names}
        probe_covs = {
            m: [probe_res[m]["h_in_covs"][mk] for mk in common_in_keys] for m in probe_names
        }

        pool_hout_covs: dict[str, list[np.ndarray]] | None = None
        probe_hout_covs: dict[str, list[np.ndarray]] | None = None
        if common_out_set:
            # Neutral 1x1 unit covariance for H_in-only modules (e.g. mlp_in gate_proj)
            # preserves full 2-sided Kronecker solving on attn_o and mlp_down modules.
            unit_hout = np.ones((1, 1), dtype=np.float64)
            pool_hout_covs = {
                k: [
                    pool_res[k]["h_out_covs"][mk] if mk in common_out_set else unit_hout
                    for mk in common_in_keys
                ]
                for k in pool_names
            }
            probe_hout_covs = {
                m: [
                    probe_res[m]["h_out_covs"][mk] if mk in common_out_set else unit_hout
                    for mk in common_in_keys
                ]
                for m in probe_names
            }

        # Aggregate MoE router counts across all MoE layers if present.
        pool_expert_counts: dict[str, np.ndarray] | None = None
        probe_expert_weights: np.ndarray | None = None
        if routers:
            all_router_names = sorted(
                set().union(*(pool_res[k]["router_counts"].keys() for k in pool_names))
            )
            if all_router_names:
                pool_expert_counts = {
                    k: np.concatenate(
                        [
                            pool_res[k]["router_counts"][rn]
                            for rn in all_router_names
                            if rn in pool_res[k]["router_counts"]
                        ]
                    )
                    for k in pool_names
                }
                sizes = {arr.size for arr in pool_expert_counts.values()}
                if len(sizes) == 1 and next(iter(sizes)) > 0:
                    probe_parts = []
                    for rn in all_router_names:
                        accs = [
                            probe_res[m]["router_counts"][rn]
                            for m in probe_names
                            if rn in probe_res[m]["router_counts"]
                        ]
                        if accs:
                            probe_parts.append(sum(accs))
                    if len(probe_parts) == len(all_router_names):
                        pw = np.concatenate(probe_parts)
                        if pw.size == next(iter(sizes)) and float(pw.sum()) > 1e-18:
                            probe_expert_weights = pw
                else:
                    pool_expert_counts = None

        with _single_thread_blas_for_small_rank(subspace_rank):
            opt_weights, solver_diag = solve_optimal_cal_mix(
                pool_covs,
                probe_covs,
                pool_hout_covs=pool_hout_covs,
                probe_hout_covs=probe_hout_covs,
                pool_expert_counts=pool_expert_counts,
                probe_expert_weights=probe_expert_weights,
                total_cal_tokens=total_cal_tokens,
                prior_weights=prior_weights,
                subspace_rank=subspace_rank,
                **solver_kwargs,
            )

        vis_total = sum(pool_res[k]["visual_tokens"] for k in pool_names) + sum(
            probe_res[m]["visual_tokens"] for m in probe_names
        )
        tok_total = sum(pool_res[k]["total_tokens"] for k in pool_names) + sum(
            probe_res[m]["total_tokens"] for m in probe_names
        )
        ref_pool = pool_names[0]
        diagnostics: dict[str, Any] = {
            "solver_diag": solver_diag,
            "probe_layers": active_layers,
            "selected_probe_layers": probe_layers,
            "hooked_modules": [nm for _li, _rl, nm, _m in hooked_specs],
            "hooked_module_roles": {nm: rl for _li, rl, nm, _m in hooked_specs},
            "num_moe_layers_hooked": len(routers),
            "h_in_cov_shapes": {
                mk: list(pool_res[ref_pool]["h_in_covs"][mk].shape) for mk in common_in_keys
            },
            "h_out_cov_shapes": {
                mk: list(pool_res[ref_pool]["h_out_covs"][mk].shape) for mk in common_out_keys
            },
            "h_in_counts": {
                **{f"pool:{k}": pool_res[k]["h_in_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_in_counts"] for m in probe_names},
            },
            "h_in_weight_sums": {
                **{f"pool:{k}": pool_res[k]["h_in_weight_sums"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_in_weight_sums"] for m in probe_names},
            },
            "h_out_counts": {
                **{f"pool:{k}": pool_res[k]["h_out_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_out_counts"] for m in probe_names},
            },
            "h_out_weight_sums": {
                **{f"pool:{k}": pool_res[k]["h_out_weight_sums"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["h_out_weight_sums"] for m in probe_names},
            },
            "router_counts": {
                **{f"pool:{k}": pool_res[k]["router_counts"] for k in pool_names},
                **{f"probe:{m}": probe_res[m]["router_counts"] for m in probe_names},
            },
            "subspace_rank": int(subspace_rank),
            "max_cov_dim": int(max_cov_dim),
            "effective_max_cov_dim": int(eff_max_dim) if eff_max_dim is not None else 0,
            "subspace_tail_scalars": subspace_tail_scalars,
            "alpha_vis": float(alpha_vis),
            "visual_token_count": int(vis_total),
            "total_token_count": int(tok_total),
            "params_with_grad": int(params_with_grad),
        }
        return opt_weights, diagnostics
    finally:
        sketch_dev_cache.clear()
        sketch_cpu_cache.clear()
        if owns_model:
            orig_req_grad.clear()
            hooked_specs.clear()
            routers.clear()
            embed_mod = None
            _run_bucket = None
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            for p, was_rg in orig_req_grad:
                p.requires_grad_(was_rg)
                if p.grad is not None:
                    p.grad = None
            if was_training:
                model.train()


__all__ = [
    "project_to_common_subspace",
    "run_activation_vjp_probe",
    "select_probe_layers",
]
