"""Closed-form diagonal ridge polish, quadratic FP16 ULP snapping, and MoE router ridge alignment."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch

from ..core.contract import load_shard_map, patch_tensors_in_place_batched


def _select_ulp_fp16_quadratic(
    opt_val: torch.Tensor,
    quad_a: torch.Tensor,
    lin_b: torch.Tensor,
) -> torch.Tensor:
    """Select exact FP16 value in {prev_ulp, nearest, next_ulp} minimizing a*s^2 - 2*b*s."""
    s0 = opt_val.to(torch.float16)
    s_lo = torch.nextafter(s0, torch.full_like(s0, float("-inf")))
    s_hi = torch.nextafter(s0, torch.full_like(s0, float("inf")))
    calc_dt = opt_val.dtype
    a = quad_a.to(calc_dt)
    b = lin_b.to(calc_dt)
    inf_val = torch.full_like(a, float("inf"))

    def _loss(s16: torch.Tensor) -> torch.Tensor:
        sf = s16.to(calc_dt)
        ok = torch.isfinite(sf)
        safe = torch.where(ok, sf, torch.zeros_like(sf))
        return torch.where(ok, a * safe * safe - 2.0 * b * safe, inf_val)

    l_lo = _loss(s_lo)
    l_0 = _loss(s0)
    l_hi = _loss(s_hi)
    best = torch.where(l_lo < l_0, s_lo, s0)
    best_l = torch.minimum(l_lo, l_0)
    return torch.where(l_hi < best_l, s_hi, best)


def solve_diagonal_ridge_fp16(
    y_quant: torch.Tensor,
    y_ref: torch.Tensor,
    base_scale: torch.Tensor | None = None,
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 0.0,
    eval_y_quant: torch.Tensor | None = None,
    eval_y_ref: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form per-channel diagonal ridge scale polish with FP16 ULP choice and rollback gate.

    Solves min ||y_ref - y_quant * m||^2 + lambda * ||m - 1||^2 in FP64 (with scale-invariant
    lambda scaled by mean channel energy). When base_scale is FP16, picks exact optimal FP16 ULP
    per channel. Accepts strictly only when evaluation MSE improves (by min_rel_gain when > 0).
    """
    yq_2d = y_quant.detach().reshape(-1, y_quant.shape[-1])
    yr_2d = y_ref.detach().to(device=yq_2d.device).reshape(-1, y_ref.shape[-1])
    if yq_2d.shape != yr_2d.shape:
        raise ValueError(
            f"y_quant shape {tuple(yq_2d.shape)} must match y_ref shape {tuple(yr_2d.shape)}"
        )
    n_rows, dim = yq_2d.shape
    dev = yq_2d.device
    chunk_rows = 4096

    energy = torch.zeros((dim,), dtype=torch.float64, device=dev)
    cross = torch.zeros((dim,), dtype=torch.float64, device=dev)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        yq_c = yq_2d[r0:r1].to(torch.float64)
        yr_c = yr_2d[r0:r1].to(torch.float64)
        energy.add_(yq_c.square().sum(dim=0))
        cross.add_((yq_c * yr_c).sum(dim=0))

    mean_e = float(energy.mean().item())
    lam = max(0.0, float(ridge_lambda)) * max(mean_e, 1e-12)
    step = max(0.0, float(max_rel_step))

    m_raw = torch.where(
        energy > 1e-24,
        (cross + lam) / (energy + lam).clamp(min=1e-24),
        torch.ones_like(energy),
    )
    m_clamped = torch.clamp(m_raw, min=1.0 - step, max=1.0 + step)

    if base_scale is None:
        orig_out = torch.ones((dim,), dtype=y_quant.dtype, device=y_quant.device)
        cand_out = m_clamped.to(dtype=y_quant.dtype, device=y_quant.device)
        mult = cand_out.to(device=dev, dtype=torch.float64)
    else:
        b_orig = base_scale.detach()
        b64 = b_orig.to(device=dev, dtype=torch.float64).reshape(dim)
        zero_mask = b64.abs() <= 1e-30
        s_cont = torch.where(zero_mask, torch.zeros_like(b64), b64 * m_clamped)
        if b_orig.dtype == torch.float16:
            safe_b = torch.where(zero_mask, torch.ones_like(b64), b64)
            # In terms of s = b * m with ridge penalty lam * (m - 1)^2:
            # quad_a = (energy + lam) / b^2, lin_b = (cross + lam) / b.
            quad_a = torch.where(
                zero_mask, torch.zeros_like(energy), (energy + lam) / (safe_b * safe_b)
            )
            lin_b = torch.where(zero_mask, torch.zeros_like(cross), (cross + lam) / safe_b)
            s_ulp = _select_ulp_fp16_quadratic(s_cont, quad_a, lin_b)
            s_ulp = torch.where(zero_mask.to(s_ulp.device), torch.zeros_like(s_ulp), s_ulp)
            cand_out = s_ulp.to(device=b_orig.device).reshape(b_orig.shape)
        else:
            cand_out = s_cont.to(device=b_orig.device, dtype=b_orig.dtype).reshape(b_orig.shape)
        orig_out = b_orig
        safe_b = torch.where(zero_mask, torch.ones_like(b64), b64)
        mult = torch.where(
            zero_mask,
            torch.ones_like(b64),
            cand_out.to(device=dev, dtype=torch.float64).reshape(dim) / safe_b,
        )

    if eval_y_quant is not None and eval_y_ref is not None:
        ev_q_2d = eval_y_quant.detach().to(device=dev).reshape(-1, dim)
        ev_r_2d = eval_y_ref.detach().to(device=dev).reshape(-1, dim)
    else:
        ev_q_2d = yq_2d
        ev_r_2d = yr_2d

    ev_rows = ev_q_2d.shape[0]
    ev_denom = float(max(1, ev_rows * dim))
    before_sse = torch.zeros((), dtype=torch.float64, device=dev)
    after_sse = torch.zeros((), dtype=torch.float64, device=dev)
    mult_row = mult.unsqueeze(0)
    for r0 in range(0, ev_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, ev_rows)
        eq_c = ev_q_2d[r0:r1].to(torch.float64)
        er_c = ev_r_2d[r0:r1].to(torch.float64)
        before_sse.add_((eq_c - er_c).square().sum())
        after_sse.add_((eq_c * mult_row - er_c).square().sum())

    before_mse = float(before_sse.item() / ev_denom)
    after_mse = float(after_sse.item() / ev_denom)
    gain_margin = max(0.0, float(min_rel_gain))
    if gain_margin > 0.0:
        accepted = before_mse > 0.0 and after_mse < before_mse * (1.0 - gain_margin)
    else:
        accepted = after_mse < before_mse

    meta = {
        "accepted": 1.0 if accepted else 0.0,
        "before_mse": before_mse,
        "after_mse": after_mse if accepted else before_mse,
        "candidate_mse": after_mse,
        "mean_mult": float(mult.mean().item()),
    }
    return (cand_out if accepted else orig_out), meta


def run_closed_form_block_ridge_polish(
    blocks: Iterable[dict[str, Any]],
    *,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
) -> dict[str, Any]:
    """Stream blocks through closed-form diagonal ridge polish with zero autograd."""
    accepted_blocks = 0
    rejected_blocks = 0
    before_list: list[float] = []
    after_list: list[float] = []
    per_block: list[dict[str, Any]] = []

    for idx, blk in enumerate(blocks):
        name = str(blk.get("name", f"block_{idx}"))
        new_scale, meta = solve_diagonal_ridge_fp16(
            blk["y_quant_train"],
            blk["y_ref_train"],
            blk.get("base_scale"),
            ridge_lambda=ridge_lambda,
            max_rel_step=max_rel_step,
            eval_y_quant=blk.get("y_quant_val"),
            eval_y_ref=blk.get("y_ref_val"),
        )
        ok = bool(meta["accepted"] > 0.5)
        if ok:
            accepted_blocks += 1
            apply_fn = blk.get("apply_fn")
            if callable(apply_fn):
                apply_fn(new_scale)
        else:
            rejected_blocks += 1
        before_list.append(meta["before_mse"])
        after_list.append(meta["after_mse"])
        per_block.append({"name": name, "accepted": ok, **meta})

    total = accepted_blocks + rejected_blocks
    mean_before = sum(before_list) / float(total) if total else 0.0
    mean_after = sum(after_list) / float(total) if total else 0.0
    return {
        "accepted_blocks": accepted_blocks,
        "rejected_blocks": rejected_blocks,
        "total_blocks": total,
        "mean_mse_before": mean_before,
        "mean_mse_after": mean_after,
        "per_block": per_block,
    }


def run_exl3_block_ridge_polish(
    out_dir: Path | str,
    ref_dir: Path | str,
    *,
    batches: Sequence[torch.Tensor],
    num_train: int | None = None,
    ridge_lambda: float = 1e-2,
    max_rel_step: float = 0.05,
    min_rel_gain: float = 1e-4,
    target_suffixes: tuple[str, ...] = (".o_proj", ".out_proj", ".down_proj", ".w2"),
    align_routers: bool = True,
    router_ridge_lambda: float = 1e-1,
    router_max_rel_frob: float = 0.05,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Module-streamed closed-form block ridge polish (< 4 GB VRAM) patching svh and MoE routers in-place."""
    import gc

    from exllamav3 import Config, Model
    from exllamav3.modules import Linear
    from safetensors import safe_open

    out_path = Path(out_dir)
    ref_path = Path(ref_dir)
    seqs = [b.detach().to(dtype=torch.long, device="cpu") for b in batches]
    if len(seqs) < 2:
        return {
            "applied": False,
            "accepted": False,
            "accepted_blocks": 0,
            "rejected_blocks": 0,
            "total_blocks": 0,
            "accepted_routers": 0,
            "rejected_routers": 0,
            "per_router": [],
            "patched_shards": [],
            "reason": "need at least 2 calibration batches for train/val ridge split",
        }
    n_train = (
        max(1, min(int(num_train), len(seqs) - 1))
        if num_train is not None
        else max(1, min(len(seqs) - 1, int(round(len(seqs) * 0.75))))
    )
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    def _clear(*, force: bool = False) -> None:
        if not force:
            if dev.type != "cuda" or not torch.cuda.is_available():
                return
            free_b, total_b = torch.cuda.mem_get_info(dev)
            if total_b > 0 and free_b * 4 >= total_b:
                return
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _keep_cap_on_gpu() -> bool:
        if dev.type != "cuda" or not torch.cuda.is_available():
            return False
        free_b, _total_b = torch.cuda.mem_get_info(dev)
        return free_b >= 4 * 1024**3

    def _find_targets(module: Any) -> dict[str, Any]:
        targets: dict[str, Any] = {}
        stack = [module]
        while stack:
            m = stack.pop()
            if isinstance(m, Linear):
                key = str(getattr(m, "key", ""))
                if ".experts." in key and key.endswith((".w2", ".down_proj")):
                    continue
                if any(key.endswith(sfx) for sfx in target_suffixes):
                    targets[key] = m
            stack.extend(getattr(m, "modules", []))
        return targets

    def _find_routers(module: Any) -> dict[str, tuple[Any, int]]:
        routers: dict[str, tuple[Any, int]] = {}
        stack = [module]
        while stack:
            m = stack.pop()
            rg = getattr(m, "routing_gate", None)
            if rg is not None and (
                isinstance(rg, Linear)
                or (hasattr(rg, "key") and callable(getattr(rg, "forward", None)))
            ):
                rkey = str(getattr(rg, "key", ""))
                if rkey and f"{rkey}.weight" in shard_map and f"{rkey}.trellis" not in shard_map:
                    top_k = max(1, int(getattr(m, "num_experts_per_tok", 2)))
                    routers[rkey] = (rg, top_k)
            stack.extend(getattr(m, "modules", []))
        return routers

    def _run_rows(
        module: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        instance: Any,
        capture_keys: set[str] | None,
        *,
        router_capture_keys: set[str] | None = None,
        cap_on_gpu: bool = False,
    ) -> tuple[list[Any], dict[str, list[torch.Tensor]], dict[str, list[torch.Tensor]]]:
        captured: dict[str, list[torch.Tensor]] = (
            {k: [] for k in capture_keys} if capture_keys else {}
        )
        captured_rx: dict[str, list[torch.Tensor]] = (
            {k: [] for k in router_capture_keys} if router_capture_keys else {}
        )
        orig_fwds: list[tuple[Any, Any]] = []
        if capture_keys:
            tmap = _find_targets(module)
            for key in capture_keys:
                lin = tmap.get(key)
                if lin is None:
                    continue
                orig_fwd = lin.forward
                orig_fwds.append((lin, orig_fwd))

                def _make_wrap(fn: Any, k_name: str, keep_gpu: bool) -> Any:
                    def _wrap(
                        x: torch.Tensor,
                        params: dict[str, Any],
                        out_dtype: torch.dtype | None = None,
                    ) -> torch.Tensor:
                        y = fn(x, params, out_dtype) if out_dtype is not None else fn(x, params)
                        cap_dt = (
                            torch.bfloat16
                            if y.dtype in (torch.float32, torch.bfloat16)
                            else torch.float16
                        )
                        y_cap = y.detach().to(cap_dt)
                        if not keep_gpu and y_cap.device.type != "cpu":
                            y_cap = y_cap.cpu()
                        captured[k_name].append(y_cap)
                        return y

                    return _wrap

                lin.forward = _make_wrap(orig_fwd, key, cap_on_gpu)

        if router_capture_keys:
            rmap = _find_routers(module)
            for rkey in router_capture_keys:
                pair = rmap.get(rkey)
                if pair is None:
                    continue
                rlin = pair[0]
                orig_rfwd = rlin.forward
                orig_fwds.append((rlin, orig_rfwd))

                def _make_rwrap(fn: Any, k_name: str, keep_gpu: bool) -> Any:
                    def _rwrap(
                        x: torch.Tensor,
                        params: dict[str, Any],
                        out_dtype: torch.dtype | None = None,
                    ) -> torch.Tensor:
                        cap_dt = (
                            torch.bfloat16
                            if x.dtype in (torch.float32, torch.bfloat16)
                            else torch.float16
                        )
                        x_cap = x.detach().to(cap_dt)
                        if not keep_gpu and x_cap.device.type != "cpu":
                            x_cap = x_cap.cpu()
                        captured_rx[k_name].append(x_cap)
                        return fn(x, params, out_dtype) if out_dtype is not None else fn(x, params)

                    return _rwrap

                rlin.forward = _make_rwrap(orig_rfwd, rkey, cap_on_gpu)

        next_states: list[Any] = []
        try:
            for r in range(len(states)):
                params = params_rows[r]
                params.setdefault("input_ids", seqs[r])
                params["layer_instance"] = instance
                x = module.prepare_for_device(states[r], params)
                y = module.forward(x, params)
                if torch.is_tensor(y):
                    y = y.detach().cpu() if y.device.type != "cpu" else y.detach().clone()
                next_states.append(y)
                del x
        finally:
            for lin, orig_fwd in orig_fwds:
                lin.forward = orig_fwd
        return next_states, captured, captured_rx

    shard_map = load_shard_map(out_path)
    ref_cfg: Any = None
    q_cfg: Any = None
    ref_model: Any = None
    q_model: Any = None
    ref_states: list[Any] = []
    q_states: list[Any] = []
    accepted_updates: dict[str, torch.Tensor] = {}
    accepted_blocks = 0
    rejected_blocks = 0
    accepted_routers = 0
    rejected_routers = 0
    before_list: list[float] = []
    after_list: list[float] = []
    per_tensor: list[dict[str, Any]] = []
    per_router: list[dict[str, Any]] = []

    exl3_mod: Any = None
    prev_int8_mode: Any = None
    with suppress(Exception):
        from exllamav3.modules.quant import exl3 as _exl3_mod

        exl3_mod = _exl3_mod

        if hasattr(exl3_mod, "int8_prefill_mode"):
            prev_int8_mode = exl3_mod.int8_prefill_mode
            exl3_mod.int8_prefill_mode = 0

    try:
        ref_cfg = Config.from_directory(str(ref_path))
        ref_model = Model.from_config(ref_cfg)
        q_cfg = Config.from_directory(str(out_path))
        q_model = Model.from_config(q_cfg)

        ref_steps = ref_model.fwd_modules
        q_steps = q_model.fwd_modules
        n_steps = min(len(ref_steps), len(q_steps))

        ref_params: list[dict[str, Any]] = [{} for _ in seqs]
        q_params: list[dict[str, Any]] = [{} for _ in seqs]
        ref_states = [ref_model.prepare_inputs(r, p) for r, p in zip(seqs, ref_params, strict=True)]
        q_states = [q_model.prepare_inputs(r, p) for r, p in zip(seqs, q_params, strict=True)]

        with torch.inference_mode():
            for idx in range(n_steps):
                if idx == n_steps - 1:
                    break
                ref_mod, ref_inst, _ = ref_steps[idx]
                q_mod, q_inst, _ = q_steps[idx]

                ref_targets = _find_targets(ref_mod)
                q_targets = _find_targets(q_mod)
                common_keys = sorted(
                    k for k in ref_targets if k in q_targets and f"{k}.svh" in shard_map
                )
                cap_set = set(common_keys) if common_keys else None

                ref_routers = _find_routers(ref_mod) if align_routers else {}
                q_routers = _find_routers(q_mod) if align_routers else {}
                common_router_keys = (
                    sorted(rk for rk in ref_routers if rk in q_routers) if align_routers else []
                )
                router_cap_set = set(common_router_keys) if common_router_keys else None
                cap_gpu = _keep_cap_on_gpu() if (cap_set or router_cap_set) else False

                ref_cfg.stc.begin_deferred_load()
                ref_mod.load(dev if not ref_mod.caps.get("prefer_cpu") else "cpu")
                ref_cfg.stc.end_deferred_load()
                ref_states, ref_cap, ref_rx = _run_rows(
                    ref_mod,
                    ref_states,
                    ref_params,
                    ref_inst,
                    cap_set,
                    router_capture_keys=router_cap_set,
                    cap_on_gpu=cap_gpu,
                )
                ref_mod.unload()
                ref_cfg.stc.close()
                _clear()

                q_cfg.stc.begin_deferred_load()
                q_mod.load(dev if not q_mod.caps.get("prefer_cpu") else "cpu")
                q_cfg.stc.end_deferred_load()
                q_params_before = [dict(p) for p in q_params]
                new_q_states, q_cap, q_rx = _run_rows(
                    q_mod,
                    q_states,
                    q_params,
                    q_inst,
                    cap_set,
                    router_capture_keys=router_cap_set,
                    cap_on_gpu=cap_gpu,
                )

                layer_changed = False
                for key in common_keys:
                    q_lin = q_targets[key]
                    inner = getattr(q_lin, "inner", q_lin)
                    svh = getattr(inner, "svh", None)
                    if (
                        svh is None
                        or len(ref_cap.get(key, [])) < len(seqs)
                        or len(q_cap.get(key, [])) < len(seqs)
                    ):
                        continue
                    yr_tr = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in ref_cap[key][:n_train]], dim=0
                    )
                    yq_tr = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in q_cap[key][:n_train]], dim=0
                    )
                    yr_va = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in ref_cap[key][n_train:]], dim=0
                    )
                    yq_va = torch.cat(
                        [t.reshape(-1, svh.numel()) for t in q_cap[key][n_train:]], dim=0
                    )

                    new_svh, meta = solve_diagonal_ridge_fp16(
                        yq_tr.to(dev),
                        yr_tr.to(dev),
                        base_scale=svh,
                        ridge_lambda=ridge_lambda,
                        max_rel_step=max_rel_step,
                        min_rel_gain=min_rel_gain,
                        eval_y_quant=yq_va.to(dev),
                        eval_y_ref=yr_va.to(dev),
                    )
                    ok = bool(meta["accepted"] > 0.5)
                    if ok:
                        accepted_blocks += 1
                        layer_changed = True
                        svh_16 = new_svh.detach().to(torch.float16).cpu()
                        accepted_updates[f"{key}.svh"] = svh_16
                        svh.copy_(svh_16.to(device=svh.device, dtype=svh.dtype))
                    else:
                        rejected_blocks += 1
                    before_list.append(meta["before_mse"])
                    after_list.append(meta["after_mse"])
                    per_tensor.append({"key": key, "accepted": ok, **meta})

                for rkey in common_router_keys:
                    q_rlin, top_k = q_routers[rkey]
                    inner = getattr(q_rlin, "inner", q_rlin)
                    w_de = getattr(inner, "weight", None)
                    if (
                        not isinstance(w_de, torch.Tensor)
                        or w_de.ndim != 2
                        or len(ref_rx.get(rkey, [])) < len(seqs)
                        or len(q_rx.get(rkey, [])) < len(seqs)
                    ):
                        continue
                    r_tkey = f"{rkey}.weight"
                    rel_shard = shard_map[r_tkey]
                    with safe_open(str(out_path / rel_shard), framework="pt", device="cpu") as sf:
                        disk_t = sf.get_tensor(r_tkey)
                    if disk_t.ndim != 2:
                        continue
                    e_disk, d_disk = int(disk_t.shape[0]), int(disk_t.shape[1])
                    disk_dtype = disk_t.dtype
                    if (
                        w_de.shape[0] >= d_disk
                        and w_de.shape[1] >= e_disk
                        and w_de.shape != (e_disk, d_disk)
                    ):
                        is_transposed = True
                        w_ed = w_de[:d_disk, :e_disk].T.contiguous()
                    elif w_de.shape == (e_disk, d_disk):
                        is_transposed = False
                        w_ed = w_de.contiguous()
                    elif w_de.shape[0] >= d_disk and w_de.shape[1] >= e_disk:
                        # Square [E, D] == [D, E]: compare directly against on-disk [E, D] tensor.
                        is_transposed = bool(
                            torch.allclose(w_de.detach().float().cpu().T, disk_t.float(), atol=1e-3)
                            and not torch.allclose(
                                w_de.detach().float().cpu(), disk_t.float(), atol=1e-3
                            )
                        )
                        w_ed = (w_de.T if is_transposed else w_de).contiguous()
                    else:
                        continue

                    xr_tr = torch.cat(
                        [t.reshape(-1, t.shape[-1])[..., :d_disk] for t in ref_rx[rkey][:n_train]],
                        dim=0,
                    )
                    xq_tr = torch.cat(
                        [t.reshape(-1, t.shape[-1])[..., :d_disk] for t in q_rx[rkey][:n_train]],
                        dim=0,
                    )
                    xr_va = torch.cat(
                        [t.reshape(-1, t.shape[-1])[..., :d_disk] for t in ref_rx[rkey][n_train:]],
                        dim=0,
                    )
                    xq_va = torch.cat(
                        [t.reshape(-1, t.shape[-1])[..., :d_disk] for t in q_rx[rkey][n_train:]],
                        dim=0,
                    )

                    new_w_ed, rmeta = align_moe_router_ridge(
                        w_ed.to(dev),
                        xq_tr.to(dev),
                        xr_tr.to(dev),
                        x_quant_val=xq_va.to(dev),
                        x_ref_val=xr_va.to(dev),
                        top_k=top_k,
                        ridge_lambda=router_ridge_lambda,
                        max_rel_frob=router_max_rel_frob,
                    )
                    r_ok = bool(rmeta["accepted"] > 0.5)
                    if r_ok:
                        accepted_routers += 1
                        layer_changed = True
                        w_disk_new = new_w_ed.detach().to(dtype=disk_dtype).cpu().contiguous()
                        accepted_updates[r_tkey] = w_disk_new
                        if is_transposed:
                            w_de[:d_disk, :e_disk].copy_(
                                new_w_ed.T.to(device=w_de.device, dtype=w_de.dtype)
                            )
                        else:
                            w_de.copy_(new_w_ed.to(device=w_de.device, dtype=w_de.dtype))
                    else:
                        rejected_routers += 1
                    per_router.append({"key": rkey, "kind": "router", "accepted": r_ok, **rmeta})

                if layer_changed:
                    q_params = q_params_before
                    new_q_states, _, _ = _run_rows(q_mod, q_states, q_params, q_inst, None)
                q_states = new_q_states
                ref_cap.clear()
                q_cap.clear()
                ref_rx.clear()
                q_rx.clear()
                q_mod.unload()
                q_cfg.stc.close()
                _clear()
    finally:
        if exl3_mod is not None and prev_int8_mode is not None:
            exl3_mod.int8_prefill_mode = prev_int8_mode
        for mdl in (ref_model, q_model):
            if mdl is not None:
                with suppress(Exception):
                    mdl.unload()
        for cfg_obj in (ref_cfg, q_cfg):
            if cfg_obj is not None and hasattr(cfg_obj, "stc"):
                with suppress(Exception):
                    cfg_obj.stc.close()
        ref_states.clear()
        q_states.clear()
        _clear(force=True)

    by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for tkey, tensor in accepted_updates.items():
        rel = shard_map[tkey]
        by_shard.setdefault(rel, {})[tkey] = tensor

    header_cache: dict[Path, tuple[dict[str, Any], int]] = {}
    for rel, updates in by_shard.items():
        patch_tensors_in_place_batched(out_path / rel, updates, header_cache=header_cache)

    total = accepted_blocks + rejected_blocks
    any_accepted = (accepted_blocks + accepted_routers) > 0
    return {
        "applied": any_accepted,
        "accepted": any_accepted,
        "accepted_blocks": accepted_blocks,
        "rejected_blocks": rejected_blocks,
        "total_blocks": total,
        "accepted_routers": accepted_routers,
        "rejected_routers": rejected_routers,
        "num_seqs": len(seqs),
        "num_train": n_train,
        "num_val": len(seqs) - n_train,
        "mean_mse_before": sum(before_list) / float(total) if total else 0.0,
        "mean_mse_after": sum(after_list) / float(total) if total else 0.0,
        "patched_shards": sorted(by_shard.keys()),
        "reason": "ridge_improved" if any_accepted else "no_improving_blocks",
        "per_tensor": per_tensor,
        "per_router": per_router,
    }


def _topk_agreement(z_a: torch.Tensor, z_b: torch.Tensor, top_k: int) -> float:
    k = max(1, min(int(top_k), z_a.shape[-1]))
    tk_a = torch.topk(z_a, k=k, dim=-1).indices
    tk_b = torch.topk(z_b, k=k, dim=-1).indices
    matches = (tk_a.unsqueeze(-1) == tk_b.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1)
    return float((matches / float(k)).mean().item())


def align_moe_router_ridge(
    router_weight: torch.Tensor,
    x_quant_train: torch.Tensor,
    x_ref_train: torch.Tensor,
    *,
    x_quant_val: torch.Tensor | None = None,
    x_ref_val: torch.Tensor | None = None,
    top_k: int = 2,
    ridge_lambda: float = 1e-1,
    max_rel_frob: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Closed-form ridge alignment of an MoE router matrix [E, D] to suppress expert flips.

    Solves (X_q^T X_q + lam * I) dW^T = X_q^T (X_ref W^T - X_q W^T) in FP64, clamps relative
    Frobenius norm of dW, and accepts strictly only when held-out top-k routing agreement does
    not decrease and logit MSE improves.
    """
    if router_weight.ndim != 2:
        raise ValueError(f"router_weight must be 2D [E, D], got {tuple(router_weight.shape)}")
    n_exp, d_in = router_weight.shape
    w64 = router_weight.detach().to(torch.float64)
    dev = w64.device
    xq_2d = x_quant_train.detach().to(device=dev).reshape(-1, d_in)
    xr_2d = x_ref_train.detach().to(device=dev).reshape(-1, d_in)
    if xq_2d.shape != xr_2d.shape:
        raise ValueError(
            f"x_quant_train {tuple(xq_2d.shape)} must match x_ref_train {tuple(xr_2d.shape)}"
        )

    chunk_rows = 4096
    use_f32_mm = dev.type == "cuda"
    mm_dt = torch.float32 if use_f32_mm else torch.float64
    w_mm_t = w64.to(mm_dt).T
    gram = torch.zeros((d_in, d_in), dtype=torch.float64, device=dev)
    rhs = torch.zeros((d_in, n_exp), dtype=torch.float64, device=dev)
    n_rows = xq_2d.shape[0]
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        xq_c = xq_2d[r0:r1].to(mm_dt)
        xr_c = xr_2d[r0:r1].to(mm_dt)
        res_c = (xr_c - xq_c) @ w_mm_t
        gram.add_((xq_c.T @ xq_c).to(torch.float64))
        rhs.add_((xq_c.T @ res_c).to(torch.float64))

    gram = 0.5 * (gram + gram.T)
    mean_diag = max(float(torch.diagonal(gram).mean().item()), 1e-12)
    damp = max(float(ridge_lambda) * mean_diag, 1e-12)
    gram.diagonal().add_(damp)

    try:
        l_mat, info = torch.linalg.cholesky_ex(gram)
        if int(info.item()) == 0:
            dw_t = torch.cholesky_solve(rhs, l_mat)
        else:
            dw_t = torch.linalg.solve(gram, rhs)
    except RuntimeError:
        dw_t = torch.linalg.lstsq(gram, rhs).solution

    dw = dw_t.T
    w_norm = float(torch.linalg.norm(w64).item())
    dw_norm = float(torch.linalg.norm(dw).item())
    cap = max(0.0, float(max_rel_frob)) * w_norm
    if cap > 0.0 and dw_norm > cap:
        dw = dw * (cap / max(dw_norm, 1e-24))
    elif cap == 0.0:
        dw = torch.zeros_like(dw)

    w_cand = (w64 + dw).to(dtype=router_weight.dtype, device=router_weight.device)
    wc64 = w_cand.detach().to(device=dev, dtype=torch.float64)
    wc_mm_t = wc64.to(mm_dt).T

    if x_quant_val is not None and x_ref_val is not None:
        ev_xq_2d = x_quant_val.detach().to(device=dev).reshape(-1, d_in)
        ev_xr_2d = x_ref_val.detach().to(device=dev).reshape(-1, d_in)
    else:
        ev_xq_2d = xq_2d
        ev_xr_2d = xr_2d

    ev_rows = ev_xq_2d.shape[0]
    agree_b_sum = 0.0
    agree_a_sum = 0.0
    mse_b_sse = torch.zeros((), dtype=torch.float64, device=dev)
    mse_a_sse = torch.zeros((), dtype=torch.float64, device=dev)
    for r0 in range(0, ev_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, ev_rows)
        weight_r = float(r1 - r0)
        exq_c = ev_xq_2d[r0:r1].to(mm_dt)
        exr_c = ev_xr_2d[r0:r1].to(mm_dt)
        ez_ref = exr_c @ w_mm_t
        ez_bef = exq_c @ w_mm_t
        ez_aft = exq_c @ wc_mm_t
        agree_b_sum += _topk_agreement(ez_bef, ez_ref, top_k=top_k) * weight_r
        agree_a_sum += _topk_agreement(ez_aft, ez_ref, top_k=top_k) * weight_r
        mse_b_sse.add_((ez_bef.to(torch.float64) - ez_ref.to(torch.float64)).square().sum())
        mse_a_sse.add_((ez_aft.to(torch.float64) - ez_ref.to(torch.float64)).square().sum())

    denom_r = float(max(1, ev_rows))
    denom_e = float(max(1, ev_rows * n_exp))
    agree_before = agree_b_sum / denom_r
    agree_after = agree_a_sum / denom_r
    mse_before = float(mse_b_sse.item() / denom_e)
    mse_after = float(mse_a_sse.item() / denom_e)
    accepted = (agree_after >= agree_before) and (mse_after < mse_before)

    meta = {
        "accepted": 1.0 if accepted else 0.0,
        "topk_agreement_before": agree_before,
        "topk_agreement_after": agree_after if accepted else agree_before,
        "topk_agreement_cand": agree_after,
        "logit_mse_before": mse_before,
        "logit_mse_after": mse_after if accepted else mse_before,
        "logit_mse_cand": mse_after,
        "rel_frob_step": float(torch.linalg.norm(wc64 - w64).item() / max(w_norm, 1e-24)),
        "num_experts": float(n_exp),
    }
    return (w_cand if accepted else router_weight), meta
