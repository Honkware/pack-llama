"""EXL3-native O(1)-layer activation streaming for H_out diagonal sensitivity."""

from __future__ import annotations

import gc
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .milp import (
    _EMPIRICAL_EXL3_RD,
    _EXPERT_IDX_RE,
    VALID_EXL3_BITS,
    TensorGroupSens,
    _move_tensor_tree,
)
from .shaped_ldlq import _load_mod_deferred
from .shaped_pullback import (
    _act_and_deriv_sq,
    _apply_norm_2d,
    _collapse_state_2d,
    _compute_exact_logit_fisher_diag,
    _get_exl3_linear_weight,
    _is_exl3_linear_like,
    _match_vector_len,
    _norm_weight_vec,
    _pullback_linear_diag,
    _sanitize_hout_diag,
)


def measure_hout_diag_exl3_native(
    ref_dir: Path | str,
    input_batches: Sequence[Any],
    *,
    hout_dir: Path | str | None = None,
    allowed_bits: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0),
    exclude_substrings: tuple[str, ...] = (
        "lm_head",
        "embed_tokens",
        "vision_tower",
        "visual",
        "multi_modal_projector",
    ),
    device: str | Any | None = None,
    model_factory: Any | None = None,
) -> list[TensorGroupSens]:
    """Compute per-output-channel hout_diag using only exllamav3 + PyTorch (zero transformers dependency).

    Streams 1 module at a time (<12 GB VRAM), computes the exact analytical logit-KL Fisher
    diagonal wrt the final residual in vocab chunks, and pulls per-channel Fisher sensitivities
    backward through every Attention, GatedDeltaNet, Mamba2, dense MLP, and MoE BlockSparseMLP
    (including MXFP4 packed weights and cold-expert median imputation). Writes `<key>.safetensors`
    containing `"hout_diag"` into `hout_dir` for `exllamav3 --out_scales yaqa`.
    """
    import torch
    from safetensors.torch import save_file

    if not input_batches:
        raise ValueError("input_batches must be non-empty")

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )

    eval_seqs: list[Any] = []
    for b in input_batches:
        t = (
            (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long))
            .detach()
            .to(dtype=torch.long, device="cpu")
        )
        eval_seqs.append(t if t.ndim == 2 else t.unsqueeze(0))

    if model_factory is not None:
        built = model_factory(ref_dir)
        if isinstance(built, tuple) and len(built) == 2:
            cfg, model = built
        else:
            cfg, model = None, built
    else:
        from exllamav3 import Config, Model

        cfg = Config.from_directory(str(ref_dir))
        model = Model.from_config(cfg)

    steps = list(getattr(model, "fwd_modules", None) or getattr(model, "modules", []))
    if not steps:
        raise RuntimeError("exllamav3 model has no forward modules")
    logit_idx = int(getattr(model, "logit_layer_idx", len(steps) - 1))
    if logit_idx < 0 or logit_idx >= len(steps):
        logit_idx = len(steps) - 1

    def _unpack_step(step: Any) -> tuple[Any, Any]:
        if isinstance(step, tuple):
            return step[0], step[1]
        return getattr(step, "module", step), step

    def _close_stc() -> None:
        if cfg is not None and hasattr(cfg, "stc") and cfg.stc is not None:
            cfg.stc.close()

    def _clone_state(st: Any) -> Any:
        return (
            st.detach().to("cpu").clone()
            if torch.is_tensor(st)
            else _move_tensor_tree(st, "cpu", clone=True)
        )

    def _is_excluded(key: str) -> bool:
        return any(sub in key for sub in exclude_substrings)

    def _walk_linears(root: Any) -> list[Any]:
        out: list[Any] = []
        seen: set[int] = set()

        def _rec(m: Any) -> None:
            if m is None or id(m) in seen:
                return
            seen.add(id(m))
            if _is_exl3_linear_like(m):
                out.append(m)
            for ch in getattr(m, "modules", ()) or ():
                _rec(ch)
            for attr in (
                "attn",
                "mlp",
                "shared_experts",
                "qsa_indexer",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "g_proj",
                "z_proj",
                "f_proj",
                "qkv_proj",
                "qkvz_proj",
                "in_proj",
                "latent_in",
                "latent_out",
            ):
                sub = getattr(m, attr, None)
                if sub is not None and id(sub) not in seen:
                    _rec(sub)
            for list_attr in ("gates", "ups", "downs"):
                lst = getattr(m, list_attr, None)
                if isinstance(lst, (list, tuple)):
                    for item in lst:
                        if item is not None and id(item) not in seen:
                            _rec(item)

        _rec(root)
        return out

    # Pass 1: clean layer-streamed forward saving lightweight CPU inputs per step and exact logit Fisher at logit_idx.
    eval_params: list[dict[str, Any]] = [{} for _ in eval_seqs]
    cur: list[Any] = [s for s in eval_seqs]
    inputs_by_step: dict[int, list[Any]] = {}
    g_h_norm: Any | None = None
    g_lm_head: Any | None = None

    cfg_stc = getattr(cfg, "stc", None)
    with torch.no_grad():
        for step_idx in range(logit_idx + 1):
            mod, inst = _unpack_step(steps[step_idx])
            if step_idx > 0:
                inputs_by_step[step_idx] = [_clone_state(x) for x in cur]
            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                if step_idx == logit_idx:
                    g_h_norm, g_lm_head = _compute_exact_logit_fisher_diag(mod, cur, dev)
                else:
                    nxt: list[Any] = []
                    for r in range(len(cur)):
                        p_r = eval_params[r]
                        p_r.setdefault("input_ids", eval_seqs[r])
                        p_r["layer_instance"] = inst
                        if dev.type == "cuda":
                            p_r.setdefault("attn_mode", "flash_attn_nc")
                        x_in = (
                            mod.prepare_for_device(_clone_state(cur[r]), p_r)
                            if hasattr(mod, "prepare_for_device")
                            else _clone_state(cur[r]).to(dev)
                        )
                        y_out = mod.forward(x_in, p_r)
                        nxt.append(_clone_state(y_out))
                        del x_in
                    cur = nxt
            finally:
                mod.unload()
                _close_stc()
    del cur

    if g_h_norm is None:
        raise RuntimeError("failed to compute analytical logit Fisher diagonal")

    hout_root = Path(hout_dir) if hout_dir is not None else None
    if hout_root is not None:
        hout_root.mkdir(parents=True, exist_ok=True)

    raw_sens: dict[str, float] = {}
    linear_shapes: dict[str, tuple[int, int]] = {}
    recorded_keys: set[str] = set()

    def _record_linear(
        lin: Any,
        diag: Any,
        *,
        x_energy: float = 1.0,
        shared_src_path: Path | None = None,
        clean_override: Any | None = None,
    ) -> Path | None:
        import os

        key = str(getattr(lin, "key", ""))
        if not key or key in recorded_keys or _is_excluded(key):
            return None
        if getattr(lin, "qmap", None) is None and not key.endswith("lm_head"):
            return None
        out_f = int(lin.out_features)
        in_f = int(lin.in_features)
        clean = clean_override if clean_override is not None else _sanitize_hout_diag(diag, out_f)
        dst_path: Path | None = None
        if hout_root is not None:
            dst_path = hout_root / f"{key}.safetensors"
            if shared_src_path is not None and shared_src_path.is_file():
                if dst_path.exists() or dst_path.is_symlink():
                    dst_path.unlink()
                try:
                    os.link(shared_src_path, dst_path)
                except OSError:
                    save_file({"hout_diag": clean}, str(dst_path))
            else:
                save_file({"hout_diag": clean}, str(dst_path))
        raw_sens[key] = max(float(clean.sum().item()) * max(float(x_energy), 1e-12), 1e-18)
        linear_shapes[key] = (in_f, out_f)
        recorded_keys.add(key)
        return dst_path

    # Optionally record lm_head if caller did not exclude it.
    head_mod, _ = _unpack_step(steps[logit_idx])
    if g_lm_head is not None and _is_exl3_linear_like(head_mod):
        _record_linear(head_mod, g_lm_head)

    def _process_dense_mlp(mlp: Any, g_out_res: Any, x_mlp_2d: Any | None) -> Any:
        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        g_in_total = torch.zeros_like(g_out_res)
        x_e = (
            float(x_mlp_2d.square().mean().item())
            if x_mlp_2d is not None and x_mlp_2d.numel() > 0
            else 1.0
        )

        n_slices = max(len(downs), len(ups), len(gates))
        for si in range(n_slices):
            down = downs[si] if si < len(downs) else None
            up = ups[si] if si < len(ups) else None
            gate = gates[si] if si < len(gates) else None

            g_act = None
            if down is not None:
                _record_linear(down, g_out_res, x_energy=x_e)
                w_d = _get_exl3_linear_weight(down)
                if w_d is not None:
                    g_act = _pullback_linear_diag(w_d.to(dev), g_out_res)
                    del w_d
            if g_act is None:
                dim_act = (
                    int(up.out_features)
                    if up is not None
                    else (int(gate.out_features) if gate is not None else int(g_out_res.numel()))
                )
                g_act = torch.full(
                    (dim_act,), float(g_out_res.mean().item()), dtype=torch.float32, device=dev
                )

            mult_up = None
            mult_gate = None
            if x_mlp_2d is not None and x_mlp_2d.numel() > 0 and up is not None:
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(x_mlp_2d.shape[-1]):
                    u_up = x_mlp_2d @ w_u.to(dev).float()
                    if gate is not None:
                        w_g = _get_exl3_linear_weight(gate)
                        if w_g is not None and int(w_g.shape[0]) == int(x_mlp_2d.shape[-1]):
                            u_gate = x_mlp_2d @ w_g.to(dev).float()
                            val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                            mult_up = val_sq.mean(dim=0)
                            mult_gate = (deriv_sq * u_up.square()).mean(dim=0)
                            del u_gate, val_sq, deriv_sq, w_g
                    else:
                        _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                        mult_up = deriv_sq.mean(dim=0)
                        del deriv_sq
                    del u_up, w_u

            def _floor_mult(m: Any | None, target_n: int) -> Any:
                if m is None:
                    return torch.ones((target_n,), dtype=torch.float32, device=dev)
                mf = _match_vector_len(m, target_n).to(dev)
                pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                return mf.clamp(min=max(med * 0.05, 1e-6))

            if up is not None:
                g_up = _match_vector_len(g_act, int(up.out_features)).to(dev) * _floor_mult(
                    mult_up, int(up.out_features)
                )
                _record_linear(up, g_up, x_energy=x_e)
                w_u = _get_exl3_linear_weight(up)
                if w_u is not None and int(w_u.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_u.to(dev), g_up)
                    del w_u
            if gate is not None:
                g_gate = _match_vector_len(g_act, int(gate.out_features)).to(dev) * _floor_mult(
                    mult_gate, int(gate.out_features)
                )
                _record_linear(gate, g_gate, x_energy=x_e)
                w_g = _get_exl3_linear_weight(gate)
                if w_g is not None and int(w_g.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_g.to(dev), g_gate)
                    del w_g

        return g_in_total

    def _process_moe_mlp(
        mlp: Any, g_out_res: Any, x_mlp_2d: Any | None, x_alt_2d: Any | None
    ) -> Any:
        g_in_total = torch.zeros_like(g_out_res)

        # Shared experts (if present) output directly to residual.
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            g_in_total += _process_dense_mlp(shared, g_out_res, x_mlp_2d)

        x_moe = x_alt_2d if x_alt_2d is not None else x_mlp_2d
        x_e = (
            float(x_moe.square().mean().item()) if x_moe is not None and x_moe.numel() > 0 else 1.0
        )

        # Latent output projection (e.g. NemoChonk routed_expert_up_proj: [latent, hidden]).
        latent_out = getattr(mlp, "latent_out", None)
        if latent_out is not None and _is_exl3_linear_like(latent_out):
            _record_linear(latent_out, g_out_res, x_energy=x_e)
            w_lo = _get_exl3_linear_weight(latent_out)
            g_exp_out = (
                _pullback_linear_diag(w_lo.to(dev), g_out_res) if w_lo is not None else g_out_res
            )
            del w_lo
        else:
            g_exp_out = g_out_res

        # Optional latent input projection + norm for expert activation statistics.
        latent_in = getattr(mlp, "latent_in", None)
        lat_norm = getattr(mlp, "routed_latent_norm", None)
        x_exp_in = x_moe
        if x_moe is not None and latent_in is not None and _is_exl3_linear_like(latent_in):
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(x_moe.shape[-1]):
                x_exp_in = x_moe @ w_li.to(dev).float()
                x_exp_in, _ = _apply_norm_2d(lat_norm, x_exp_in)
                del w_li

        gates = list(getattr(mlp, "gates", None) or ())
        ups = list(getattr(mlp, "ups", None) or ())
        downs = list(getattr(mlp, "downs", None) or ())
        num_exp = max(len(downs), len(ups), len(gates))
        if num_exp == 0:
            return g_in_total

        act_fn = str(getattr(mlp, "activation_fn", "silu"))
        act_limit = getattr(mlp, "act_limit", None)
        has_gates = len(gates) == num_exp and all(g is not None for g in gates)

        # Route calibration tokens to identify active experts (cold experts get active median imputation).
        tokens_by_exp: dict[int, Any] = {}
        router = getattr(mlp, "routing_gate", None) or getattr(mlp, "gate", None)
        if x_moe is not None and x_moe.numel() > 0 and router is not None:
            w_r = _get_exl3_linear_weight(router)
            if (
                w_r is not None
                and int(w_r.shape[0]) == int(x_moe.shape[-1])
                and int(w_r.shape[1]) >= num_exp
            ):
                r_logits = x_moe @ w_r[:, :num_exp].to(dev).float()
                k_top = max(1, min(int(getattr(mlp, "num_experts_per_tok", 1) or 1), num_exp))
                topk_idx = torch.topk(r_logits, k=k_top, dim=-1).indices
                for e_id in range(num_exp):
                    tok_mask = (topk_idx == e_id).any(dim=-1)
                    if bool(tok_mask.any().item()):
                        tokens_by_exp[e_id] = torch.nonzero(tok_mask, as_tuple=False).squeeze(-1)
                del r_logits, topk_idx, w_r

        active_mult_up: dict[int, Any] = {}
        active_mult_gate: dict[int, Any] = {}
        if x_exp_in is not None and x_exp_in.numel() > 0 and tokens_by_exp:
            for e_id, t_idxs in tokens_by_exp.items():
                up_e = ups[e_id] if e_id < len(ups) else None
                if up_e is None:
                    continue
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is None or int(w_ue.shape[0]) != int(x_exp_in.shape[-1]):
                    continue
                xe = x_exp_in.index_select(0, t_idxs)
                u_up = xe @ w_ue.to(dev).float()
                del w_ue
                if has_gates:
                    w_ge = _get_exl3_linear_weight(gates[e_id])
                    if w_ge is not None and int(w_ge.shape[0]) == int(xe.shape[-1]):
                        u_gate = xe @ w_ge.to(dev).float()
                        val_sq, deriv_sq = _act_and_deriv_sq(u_gate, act_fn, act_limit)
                        active_mult_up[e_id] = val_sq.mean(dim=0).detach().cpu()
                        active_mult_gate[e_id] = (
                            (deriv_sq * u_up.square()).mean(dim=0).detach().cpu()
                        )
                        del u_gate, val_sq, deriv_sq, w_ge
                else:
                    _, deriv_sq = _act_and_deriv_sq(u_up, act_fn, act_limit)
                    active_mult_up[e_id] = deriv_sq.mean(dim=0).detach().cpu()
                    del deriv_sq
                del u_up, xe

        med_mult_up = (
            torch.stack(list(active_mult_up.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_up
            else None
        )
        med_mult_gate = (
            torch.stack(list(active_mult_gate.values()), dim=0).median(dim=0).values.to(dev)
            if active_mult_gate
            else None
        )

        exp_in_dim = (
            int(ups[0].in_features) if ups and ups[0] is not None else int(g_out_res.numel())
        )
        g_exp_in_acc = torch.zeros((exp_in_dim,), dtype=torch.float32, device=dev)
        shared_down_cache: dict[int, tuple[Any, Path | None]] = {}

        for e_id in range(num_exp):
            down_e = downs[e_id] if e_id < len(downs) else None
            up_e = ups[e_id] if e_id < len(ups) else None
            gate_e = gates[e_id] if has_gates else None

            g_interm = None
            if down_e is not None:
                d_out = int(down_e.out_features)
                cached_down = shared_down_cache.get(d_out)
                if cached_down is None:
                    clean_down = _sanitize_hout_diag(g_exp_out, d_out)
                    master_path = _record_linear(
                        down_e, g_exp_out, x_energy=x_e, clean_override=clean_down
                    )
                    shared_down_cache[d_out] = (clean_down, master_path)
                else:
                    clean_down, master_path = cached_down
                    _record_linear(
                        down_e,
                        g_exp_out,
                        x_energy=x_e,
                        shared_src_path=master_path,
                        clean_override=clean_down,
                    )
                w_de = _get_exl3_linear_weight(down_e)
                if w_de is not None:
                    g_interm = _pullback_linear_diag(w_de.to(dev), g_exp_out)
                    del w_de
            if g_interm is None and up_e is not None:
                g_interm = torch.full(
                    (int(up_e.out_features),),
                    float(g_exp_out.mean().item()),
                    dtype=torch.float32,
                    device=dev,
                )

            if up_e is not None and g_interm is not None:
                m_u = active_mult_up[e_id].to(dev) if e_id in active_mult_up else med_mult_up
                if m_u is not None:
                    mf = _match_vector_len(m_u, int(up_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev) * mf.clamp(
                        min=max(med * 0.05, 1e-6)
                    )
                else:
                    g_up_e = _match_vector_len(g_interm, int(up_e.out_features)).to(dev)
                _record_linear(up_e, g_up_e, x_energy=x_e)
                w_ue = _get_exl3_linear_weight(up_e)
                if w_ue is not None and int(w_ue.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ue.to(dev), g_up_e)
                    del w_ue

            if gate_e is not None and g_interm is not None:
                m_g = active_mult_gate[e_id].to(dev) if e_id in active_mult_gate else med_mult_gate
                if m_g is not None:
                    mf = _match_vector_len(m_g, int(gate_e.out_features)).to(dev)
                    pos = mf[torch.isfinite(mf) & (mf > 0.0)]
                    med = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(
                        dev
                    ) * mf.clamp(min=max(med * 0.05, 1e-6))
                else:
                    g_gate_e = _match_vector_len(g_interm, int(gate_e.out_features)).to(dev)
                _record_linear(gate_e, g_gate_e, x_energy=x_e)
                w_ge = _get_exl3_linear_weight(gate_e)
                if w_ge is not None and int(w_ge.shape[0]) == exp_in_dim:
                    g_exp_in_acc += _pullback_linear_diag(w_ge.to(dev), g_gate_e)
                    del w_ge

        g_exp_in_mean = g_exp_in_acc / float(max(num_exp, 1))
        if latent_in is not None and _is_exl3_linear_like(latent_in):
            w_ln = _norm_weight_vec(lat_norm, dev)
            g_lat_in = (
                g_exp_in_mean * (w_ln * w_ln)
                if (w_ln is not None and w_ln.numel() == g_exp_in_mean.numel())
                else g_exp_in_mean
            )
            _record_linear(latent_in, g_lat_in, x_energy=x_e)
            w_li = _get_exl3_linear_weight(latent_in)
            if w_li is not None and int(w_li.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_li.to(dev), g_lat_in)
                del w_li
        elif exp_in_dim == int(g_in_total.numel()):
            g_in_total += g_exp_in_mean

        return g_in_total

    def _process_attn_or_mixer(attn: Any, g_out_res: Any, x_attn_2d: Any | None) -> Any:
        g_in_total = torch.zeros_like(g_out_res)
        x_e = (
            float(x_attn_2d.square().mean().item())
            if x_attn_2d is not None and x_attn_2d.numel() > 0
            else 1.0
        )

        o_proj = getattr(attn, "o_proj", None)
        g_inner = None
        if o_proj is not None and _is_exl3_linear_like(o_proj):
            _record_linear(o_proj, g_out_res, x_energy=x_e)
            w_o = _get_exl3_linear_weight(o_proj)
            if w_o is not None:
                g_inner = _pullback_linear_diag(w_o.to(dev), g_out_res)
                del w_o

        # Mamba2-style in_proj + o_proj mixer
        in_proj = getattr(attn, "in_proj", None)
        if in_proj is not None and _is_exl3_linear_like(in_proj) and g_inner is not None:
            out_f = int(in_proj.out_features)
            d_in_m = int(g_inner.numel())
            if out_f >= 2 * d_in_m:
                mean_g = float(g_inner.mean().item())
                tail = torch.full((out_f - 2 * d_in_m,), mean_g, dtype=torch.float32, device=dev)
                g_inproj = torch.cat((g_inner, g_inner, tail), dim=0)
            else:
                g_inproj = _match_vector_len(g_inner, out_f).to(dev)
            _record_linear(in_proj, g_inproj, x_energy=x_e)
            w_ip = _get_exl3_linear_weight(in_proj)
            if w_ip is not None and int(w_ip.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_ip.to(dev), g_inproj)
                del w_ip
            return g_in_total

        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        v_proj = getattr(attn, "v_proj", None)
        z_proj = getattr(attn, "z_proj", None)
        g_proj = getattr(attn, "g_proj", None)
        qkv_proj = getattr(attn, "qkv_proj", None)
        qkvz_proj = getattr(attn, "qkvz_proj", None)

        if g_inner is None:
            g_inner = g_out_res

        # Output gate (z_proj in GatedDeltaNet or g_proj in Attention/GDN).
        for gate_lin in (z_proj, g_proj):
            if gate_lin is not None and _is_exl3_linear_like(gate_lin):
                g_z_lin = _match_vector_len(g_inner, int(gate_lin.out_features)).to(dev)
                _record_linear(gate_lin, g_z_lin, x_energy=x_e)
                w_z = _get_exl3_linear_weight(gate_lin)
                if w_z is not None and int(w_z.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_z.to(dev), g_z_lin)
                    del w_z

        # Determine head geometry for V / Q / K projection pullbacks.
        num_q_heads = int(getattr(attn, "num_q_heads", getattr(attn, "num_v_heads", 0)) or 0)
        num_kv_heads = int(
            getattr(attn, "num_kv_heads", getattr(attn, "num_k_heads", num_q_heads)) or 0
        )
        head_dim = int(getattr(attn, "head_dim", getattr(attn, "v_head_dim", 0)) or 0)
        k_head_dim = int(getattr(attn, "k_head_dim", head_dim) or head_dim)
        if num_q_heads <= 0 or head_dim <= 0 or num_q_heads * head_dim != int(g_inner.numel()):
            num_q_heads = 1
            head_dim = int(g_inner.numel())
            num_kv_heads = 1
            k_head_dim = head_dim

        # V projection: exact GQA-grouped sum (or tiled for GDP num_householder > 1).
        g_v_vec = None
        if v_proj is not None and _is_exl3_linear_like(v_proj):
            v_out = int(v_proj.out_features)
            if v_out == int(g_inner.numel()):
                g_v_vec = g_inner
            elif (
                num_kv_heads > 0
                and num_q_heads % num_kv_heads == 0
                and num_kv_heads * head_dim == v_out
            ):
                gqa = num_q_heads // num_kv_heads
                g_v_vec = g_inner.view(num_kv_heads, gqa, head_dim).sum(dim=1).reshape(v_out)
            elif v_out % int(g_inner.numel()) == 0:
                mult = v_out // int(g_inner.numel())
                g_v_vec = (
                    g_inner.view(num_q_heads, 1, head_dim)
                    .expand(num_q_heads, mult, head_dim)
                    .reshape(v_out)
                )
            else:
                g_v_vec = _match_vector_len(g_inner, v_out).to(dev)
            _record_linear(v_proj, g_v_vec, x_energy=x_e)
            w_v = _get_exl3_linear_weight(v_proj)
            if w_v is not None and int(w_v.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_v.to(dev), g_v_vec)
                del w_v

        head_sens = g_inner.view(num_q_heads, head_dim).mean(dim=1)  # [num_q_heads]

        def _col_energy(lin: Any) -> Any | None:
            w = _get_exl3_linear_weight(lin)
            if w is None:
                return None
            if (
                x_attn_2d is not None
                and x_attn_2d.numel() > 0
                and int(w.shape[0]) == int(x_attn_2d.shape[-1])
            ):
                y = x_attn_2d @ w.to(dev).float()
                e = y.square().mean(dim=0)
                del y
            else:
                e = w.to(dev).float().square().mean(dim=0)
            del w
            med = float(torch.median(e[e > 0]).item()) if bool((e > 0).any().item()) else 1.0
            return e.clamp(min=max(med * 0.05, 1e-6))

        # Q and K projections: per-head Fisher sensitivity weighted by partner channel energy.
        q_e = _col_energy(q_proj) if (q_proj is not None and _is_exl3_linear_like(q_proj)) else None
        k_e = _col_energy(k_proj) if (k_proj is not None and _is_exl3_linear_like(k_proj)) else None

        if q_proj is not None and _is_exl3_linear_like(q_proj):
            q_out = int(q_proj.out_features)
            if q_out % num_q_heads == 0:
                q_hd = q_out // num_q_heads
                g_q = head_sens.unsqueeze(1).expand(num_q_heads, q_hd).reshape(q_out)
                if (
                    k_e is not None
                    and num_kv_heads > 0
                    and num_q_heads % num_kv_heads == 0
                    and int(k_e.numel()) == num_kv_heads * q_hd
                ):
                    gqa = num_q_heads // num_kv_heads
                    k_exp = (
                        k_e.view(num_kv_heads, 1, q_hd)
                        .expand(num_kv_heads, gqa, q_hd)
                        .reshape(q_out)
                    )
                    g_q = g_q * k_exp
            else:
                g_q = torch.full(
                    (q_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev
                )
            _record_linear(q_proj, g_q, x_energy=x_e)
            w_q = _get_exl3_linear_weight(q_proj)
            if w_q is not None and int(w_q.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_q.to(dev), g_q)
                del w_q

        if k_proj is not None and _is_exl3_linear_like(k_proj):
            k_out = int(k_proj.out_features)
            if num_kv_heads > 0 and num_q_heads % num_kv_heads == 0:
                kv_sens = head_sens.view(num_kv_heads, num_q_heads // num_kv_heads).sum(dim=1)
            else:
                kv_sens = head_sens
            if int(kv_sens.numel()) > 0 and k_out % int(kv_sens.numel()) == 0:
                k_hd = k_out // int(kv_sens.numel())
                g_k = kv_sens.unsqueeze(1).expand(int(kv_sens.numel()), k_hd).reshape(k_out)
                if (
                    q_e is not None
                    and num_kv_heads > 0
                    and num_q_heads % num_kv_heads == 0
                    and int(q_e.numel()) == num_q_heads * k_hd
                ):
                    q_grp = (
                        q_e.view(num_kv_heads, num_q_heads // num_kv_heads, k_hd)
                        .mean(dim=1)
                        .reshape(k_out)
                    )
                    g_k = g_k * q_grp
            else:
                g_k = torch.full(
                    (k_out,), float(head_sens.mean().item()), dtype=torch.float32, device=dev
                )
            _record_linear(k_proj, g_k, x_energy=x_e)
            w_k = _get_exl3_linear_weight(k_proj)
            if w_k is not None and int(w_k.shape[0]) == int(g_in_total.numel()):
                g_in_total += _pullback_linear_diag(w_k.to(dev), g_k)
                del w_k

        # Fused QKV / QKVZ (e.g. GatedDeltaNet)
        for fused in (qkv_proj, qkvz_proj):
            if fused is not None and _is_exl3_linear_like(fused):
                f_out = int(fused.out_features)
                k_dim = num_kv_heads * k_head_dim
                v_dim = int(g_inner.numel())
                parts_f: list[Any] = []
                if fused is qkv_proj and f_out == 2 * k_dim + v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                    ]
                elif fused is qkvz_proj and f_out == 2 * k_dim + 2 * v_dim:
                    hs_mean = float(head_sens.mean().item())
                    parts_f = [
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        torch.full((k_dim,), hs_mean, dtype=torch.float32, device=dev),
                        g_inner,
                        g_inner,
                    ]
                g_f = (
                    torch.cat(parts_f, dim=0)
                    if parts_f
                    else _match_vector_len(g_inner, f_out).to(dev)
                )
                _record_linear(fused, g_f, x_energy=x_e)
                w_f = _get_exl3_linear_weight(fused)
                if w_f is not None and int(w_f.shape[0]) == int(g_in_total.numel()):
                    g_in_total += _pullback_linear_diag(w_f.to(dev), g_f)
                    del w_f

        return g_in_total

    # Pass 2: backward layer-streamed sensitivity pullback.
    g_resid = g_h_norm.detach().cpu()

    with torch.no_grad():
        for step_idx in range(logit_idx - 1, -1, -1):
            mod, _inst = _unpack_step(steps[step_idx])
            in_states = inputs_by_step.pop(step_idx, None)
            if hasattr(mod, "vocab_size"):
                continue

            sub_linears = _walk_linears(mod)
            has_norm_weight = hasattr(mod, "rms_norm_eps") or hasattr(mod, "eps")
            if not sub_linears and not has_norm_weight:
                continue

            _load_mod_deferred(mod, dev, cfg_stc)
            try:
                g_dev = g_resid.to(dev)
                x_step_2d = _collapse_state_2d(in_states)
                if x_step_2d is not None:
                    x_step_2d = x_step_2d.to(dev)

                # Standalone final norm (RMSNorm / LayerNorm)
                if not sub_linears and has_norm_weight:
                    _, j_norm_sq = _apply_norm_2d(mod, x_step_2d)
                    if j_norm_sq is not None and j_norm_sq.numel() == g_dev.numel():
                        g_dev = g_dev * j_norm_sq
                    elif _norm_weight_vec(mod, dev) is not None:
                        wf = _norm_weight_vec(mod, dev)
                        if wf is not None and wf.numel() == g_dev.numel():
                            g_dev = g_dev * (wf * wf)
                    g_resid = g_dev.detach().cpu()
                    continue

                g_branch = torch.zeros_like(g_dev)

                # MLP / MoE sublayer
                mlp = getattr(mod, "mlp", None)
                if mlp is not None:
                    g_mlp_out = g_dev
                    mlp_post = getattr(mod, "mlp_post_norm", None)
                    w_mp = _norm_weight_vec(mlp_post, dev)
                    if w_mp is not None and w_mp.numel() == g_mlp_out.numel():
                        g_mlp_out = g_mlp_out * (w_mp * w_mp)

                    x_mlp_2d, j_mlp_norm = _apply_norm_2d(getattr(mod, "mlp_norm", None), x_step_2d)
                    x_alt_2d = None
                    if getattr(mod, "alt_mlp_norm", None) is not None and x_step_2d is not None:
                        x_alt_2d, _ = _apply_norm_2d(mod.alt_mlp_norm, x_step_2d)

                    is_moe = (
                        int(getattr(mlp, "num_experts", 0) or 0) > 1
                        or getattr(mlp, "latent_in", None) is not None
                        or getattr(mlp, "shared_experts", None) is not None
                    )
                    if is_moe:
                        g_in_mlp = _process_moe_mlp(mlp, g_mlp_out, x_mlp_2d, x_alt_2d)
                    else:
                        g_in_mlp = _process_dense_mlp(mlp, g_mlp_out, x_mlp_2d)
                    if j_mlp_norm is not None and j_mlp_norm.numel() == g_in_mlp.numel():
                        g_in_mlp = g_in_mlp * j_mlp_norm
                    g_branch += g_in_mlp

                # Attention / Mixer sublayer
                attn = getattr(mod, "attn", None)
                if attn is not None:
                    g_attn_out = g_dev
                    attn_post = getattr(mod, "attn_post_norm", None)
                    w_ap = _norm_weight_vec(attn_post, dev)
                    if w_ap is not None and w_ap.numel() == g_attn_out.numel():
                        g_attn_out = g_attn_out * (w_ap * w_ap)

                    x_attn_2d, j_attn_norm = _apply_norm_2d(
                        getattr(mod, "attn_norm", None), x_step_2d
                    )
                    g_in_attn = _process_attn_or_mixer(attn, g_attn_out, x_attn_2d)
                    if j_attn_norm is not None and j_attn_norm.numel() == g_in_attn.numel():
                        g_in_attn = g_in_attn * j_attn_norm
                    g_branch += g_in_attn

                # Generic sweep for any remaining quantizable Linear (e.g. DSAIndexer, MLA, custom heads)
                x_e_step = (
                    float(x_step_2d.square().mean().item())
                    if x_step_2d is not None and x_step_2d.numel() > 0
                    else 1.0
                )
                for lin in sub_linears:
                    lkey = str(getattr(lin, "key", ""))
                    if not lkey or lkey in recorded_keys or _is_excluded(lkey):
                        continue
                    if getattr(lin, "qmap", None) is None:
                        continue
                    out_f = int(lin.out_features)
                    if out_f == int(g_dev.numel()):
                        g_lin = g_dev
                    else:
                        w_l = _get_exl3_linear_weight(lin)
                        if w_l is not None:
                            col_e = w_l.to(dev).float().square().mean(dim=0)
                            mean_ce = max(float(col_e.mean().item()), 1e-12)
                            g_lin = (col_e / mean_ce) * float(g_dev.mean().item())
                            del w_l
                        else:
                            g_lin = torch.full(
                                (out_f,),
                                float(g_dev.mean().item()),
                                dtype=torch.float32,
                                device=dev,
                            )
                    _record_linear(lin, g_lin, x_energy=x_e_step)

                # Propagate residual Fisher diagonal backward with bounded branch gain, preserving RMS.
                rms_before = float(g_dev.square().mean().clamp(min=1e-30).sqrt().item())
                mean_r = max(float(g_dev.mean().item()), 1e-30)
                mean_b = float(g_branch.mean().item())
                if math.isfinite(mean_b) and mean_b > 0.0:
                    scale_b = min(1.0, 0.25 * mean_r / mean_b)
                    g_dev = g_dev + scale_b * g_branch
                    rms_after = float(g_dev.square().mean().clamp(min=1e-30).sqrt().item())
                    if math.isfinite(rms_after) and rms_after > 0.0:
                        g_dev = g_dev * (rms_before / rms_after)
                g_mean_new = float(g_dev.mean().item())
                if g_mean_new > 1e6:
                    g_dev = g_dev * (1e6 / g_mean_new)
                elif 0.0 < g_mean_new < 1e-6:
                    g_dev = g_dev * (1e-6 / g_mean_new)
                g_resid = g_dev.detach().cpu()
            finally:
                mod.unload()
                _close_stc()

    if hout_root is not None and raw_sens:
        (hout_root / "_fisher_sens.json").write_text(
            json.dumps(raw_sens, indent=2) + "\n", encoding="utf-8"
        )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    valid_bits = tuple(sorted(set(float(b) for b in allowed_bits if float(b) in VALID_EXL3_BITS)))
    if not valid_bits:
        valid_bits = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)

    med_sens = float(np.median(list(raw_sens.values()))) if raw_sens else 1.0
    groups: list[TensorGroupSens] = []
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
