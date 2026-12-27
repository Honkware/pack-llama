"""Block KL disaggregation, two-level tensor MILP, and MoE hybrid recipe builders."""

from __future__ import annotations

import gc
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..specs import ModelTopology
from .milp import (
    _EMPIRICAL_EXL3_RD,
    _EXPERT_IDX_RE,
    _STANDARD_EXL3_BITS,
    VALID_EXL3_BITS,
    AllocationSolution,
    TensorGroupSens,
    _apply_hybrid_full_attn_floor,
    _move_tensor_tree,
    default_allowed_bits,
    generate_recipe,
    solve_joint_milp,
    write_recipe_yaml,
)
from .sensitivity import (
    _evict_module_weights_to_meta,
    _find_decoder_layer_list,
    _find_final_norm,
    _find_input_embedding,
    _find_output_head,
    _init_empty_parameters,
    _instantiate_hf_model_meta,
    _is_non_text_module_name,
    _load_hf_model_resident,
    _materialize_module_weights,
    _SafetensorsWeightReader,
    _set_nested_attr,
)


def _block_group_key(linear_name: str) -> str:
    """Group decoder linears into coarse functional blocks (layer.self_attn / layer.mlp / layer.conv / layer.experts)."""
    parts = linear_name.split(".")
    if len(parts) >= 4 and parts[0] == "model" and parts[1] == "layers":
        # e.g. model.layers.0.self_attn.q_proj -> model.layers.0.self_attn
        # e.g. model.layers.2.feed_forward.experts.3.w1 -> model.layers.2.feed_forward.experts
        if len(parts) >= 5 and parts[4] == "experts":
            return ".".join(parts[:5])
        return ".".join(parts[:4])
    if (
        len(parts) >= 5
        and parts[0] == "model"
        and parts[1] == "language_model"
        and parts[2] == "layers"
    ):
        # e.g. model.language_model.layers.0.self_attn.q_proj -> model.language_model.layers.0.self_attn
        # e.g. model.language_model.layers.2.feed_forward.experts.3.w1 -> model.language_model.layers.2.feed_forward.experts
        if len(parts) >= 6 and parts[5] == "experts":
            return ".".join(parts[:6])
        return ".".join(parts[:5])
    if "layers" in parts:
        l_idx = parts.index("layers")
        if l_idx + 3 < len(parts) and parts[l_idx + 1].isdigit():
            if l_idx + 4 < len(parts) and parts[l_idx + 3] == "experts":
                return ".".join(parts[: l_idx + 4])
            return ".".join(parts[: l_idx + 3])
    return linear_name


def disaggregate_block_kl_to_tensors(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    *,
    exact_tensor_kl: dict[str, float] | None = None,
    block_key_fn: Any = _block_group_key,
    damp_power: float = 0.5,
) -> dict[str, float]:
    """Disaggregate exact block-level E2E KL across member linears via Fisher distortion weights.

    When all members of a block are present in `exact_tensor_kl`, those exact measurements are used directly.
    """
    members_by_block: dict[str, list[str]] = {}
    for name in tensor_numels:
        members_by_block.setdefault(block_key_fn(name), []).append(name)

    exact = exact_tensor_kl or {}
    dp = float(damp_power)
    out: dict[str, float] = {}
    for bkey, members in members_by_block.items():
        if all(m in exact for m in members):
            for m in members:
                out[m] = max(float(exact[m]), 1e-12)
            continue
        b_val = max(float(block_kl.get(bkey, 1e-9)), 1e-12)
        if dp != 1.0:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) ** dp for m in members}
        else:
            raw_w = {m: max(float(tensor_fisher_sens.get(m, 1e-12)), 1e-12) for m in members}
        w_sum = sum(raw_w.values())
        for m in members:
            out[m] = max(b_val * (raw_w[m] / max(w_sum, 1e-18)), 1e-12)
    return out


def gate_lm_head_bits(
    kl_k6: float,
    kl_k8: float,
    head_numel: int,
    marginal_kl_per_bit: float,
    *,
    min_rel_margin: float = 0.05,
) -> int:
    """Return 6 if saving 2 bits/param on lm_head beats its KL cost inside the decoder budget, else 8."""
    head_cost = max(0.0, float(kl_k6) - float(kl_k8))
    decoder_gain = 2.0 * float(max(0, head_numel)) * max(0.0, float(marginal_kl_per_bit))
    return 6 if decoder_gain > head_cost * (1.0 + max(0.0, float(min_rel_margin))) else 8


def build_two_level_tensor_milp_recipe(
    block_kl: dict[str, float],
    tensor_numels: dict[str, int],
    tensor_fisher_sens: dict[str, float],
    target_bpw: float,
    *,
    probe_bpw: float = 2.5,
    head_bits: int = 8,
    exact_tensor_kl: dict[str, float] | None = None,
    long_block_kl: dict[str, float] | None = None,
    allowed_bits: tuple[float, ...] | None = None,
    topo: ModelTopology | None = None,
    out_path: Path | str | None = None,
    lambda_long: float = 0.15,
    long_nonreg_eps: float = 0.02,
    damp_power: float = 0.5,
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Build per-tensor EXL3 recipe via two-level exact-block + Fisher-disaggregated HiGHS MILP."""
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")
    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    tensor_kl = disaggregate_block_kl_to_tensors(
        block_kl,
        tensor_numels,
        tensor_fisher_sens,
        exact_tensor_kl=exact_tensor_kl,
        damp_power=damp_power,
    )
    long_tensor_kl = (
        disaggregate_block_kl_to_tensors(
            long_block_kl, tensor_numels, tensor_fisher_sens, damp_power=damp_power
        )
        if long_block_kl is not None
        else None
    )

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    groups: list[TensorGroupSens] = []
    for name, numel in tensor_numels.items():
        base_kl = tensor_kl[name]
        t_bits = _apply_hybrid_full_attn_floor(name, valid_bits, float(target_bpw), topo)
        kl_map = {
            float(b): base_kl
            * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
            for b in valid_bits
        }
        long_map = None
        if long_tensor_kl is not None:
            l_base = long_tensor_kl[name]
            long_map = {
                float(b): l_base
                * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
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
                numel=int(numel),
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=t_bits,
                coupled_group=coupled,
            )
        )

    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
        lambda_long=float(lambda_long) if long_tensor_kl is not None else 0.0,
        long_nonreg_eps=float(long_nonreg_eps),
    )
    recipe = generate_recipe(
        sol.bits_by_group,
        head_bits=int(sol.head_bits),
        topo=topo,
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol, tensor_kl


def _estimate_ref_bf16_bytes(ref_dir: Path | str) -> int:
    """Estimate total checkpoint bytes from safetensors files on disk without loading weights."""
    root = Path(ref_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            import json

            wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            shards = sorted({root / str(v) for v in wmap.values()})
        except Exception:
            shards = sorted(root.glob("*.safetensors"))
    else:
        shards = sorted(root.glob("*.safetensors"))
    return sum(p.stat().st_size for p in shards if p.is_file())


def _measure_block_kl_exl3_streamed(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    all_seqs: Sequence[Any],
    n_short: int,
    *,
    dev: Any,
    chunk_size: int,
    max_wave_gb: float,
) -> tuple[dict[str, float], dict[str, float] | None, dict[str, int], dict[str, list[str]]]:
    """Fan-out wave layer-streamed block-KL measurement using exllamav3 Module streaming."""
    import torch
    import torch.nn.functional as F
    from exllamav3 import Config, Model
    from exllamav3.modules import Linear

    from ..polish import _chunked_kl_per_token, load_shard_map

    def _find_exl3_linears(module: Any) -> dict[str, Any]:
        out: dict[str, Any] = {}
        stack = [module]
        while stack:
            m = stack.pop()
            if isinstance(m, Linear):
                key = str(getattr(m, "key", ""))
                if key:
                    out[key] = m
            stack.extend(getattr(m, "modules", []))
        return out

    def _clear_bc_handles(module: Any) -> list[tuple[Any, Any]]:
        saved_bc: list[tuple[Any, Any]] = []
        stack = [module]
        while stack:
            m = stack.pop()
            if getattr(m, "bc", None) is not None:
                saved_bc.append((m, m.bc))
                m.bc = None
            stack.extend(getattr(m, "modules", []))
        return saved_bc

    def _clone_state(st: Any) -> Any:
        return (
            st.detach().to("cpu").clone()
            if torch.is_tensor(st)
            else _move_tensor_tree(st, "cpu", clone=True)
        )

    def _run_module_rows(
        mod: Any,
        inst: Any,
        states: list[Any],
        params_rows: list[dict[str, Any]],
        seqs: Sequence[Any],
    ) -> list[Any]:
        out_states: list[Any] = []
        for r in range(len(states)):
            params = params_rows[r]
            params.setdefault("input_ids", seqs[r])
            params["layer_instance"] = inst
            x_in = mod.prepare_for_device(_clone_state(states[r]), params)
            y_out = mod.forward(x_in, params)
            out_states.append(_clone_state(y_out))
            del x_in
        return out_states

    def _kl_from_logits(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
        s = student_logits.to(torch.float32)
        t = teacher_logits.to(torch.float32)
        log_t = F.log_softmax(t, dim=-1)
        log_s = F.log_softmax(s, dim=-1)
        return (torch.exp(log_t) * (log_t - log_s)).sum(dim=-1)

    seqs_cpu = [
        (b if torch.is_tensor(b) else torch.as_tensor(b, dtype=torch.long))
        .detach()
        .to(dtype=torch.long, device="cpu")
        for b in all_seqs
    ]
    seqs_cpu = [s if s.ndim == 2 else s.unsqueeze(0) for s in seqs_cpu]
    n_long = len(seqs_cpu) - n_short

    probe_shard_map = load_shard_map(probe_exl3_dir)
    ref_cfg = Config.from_directory(str(ref_dir))
    ref_model = Model.from_config(ref_cfg)
    probe_cfg = Config.from_directory(str(probe_exl3_dir))
    probe_model = Model.from_config(probe_cfg)
    try:
        ref_steps = ref_model.fwd_modules
        probe_steps = probe_model.fwd_modules
        logit_idx = int(getattr(ref_model, "logit_layer_idx", len(ref_steps) - 1))
        if logit_idx <= 0 or logit_idx >= len(ref_steps):
            logit_idx = len(ref_steps) - 1

        cur_params: list[dict[str, Any]] = [{} for _ in seqs_cpu]
        cur_states: list[Any] = [
            ref_model.prepare_inputs(s, p) for s, p in zip(seqs_cpu, cur_params, strict=True)
        ]

        # Pass 0: clean reference sweep, caching inputs only at steps that own probe-quantized blocks.
        saved_step_states: dict[int, list[Any]] = {}
        block_specs: list[tuple[int, str, list[str]]] = []
        tensor_numels: dict[str, int] = {}
        block_to_linears: dict[str, list[str]] = {}

        with torch.inference_mode():
            for idx in range(logit_idx):
                ref_mod, ref_inst, _ = ref_steps[idx]
                ref_lins = _find_exl3_linears(ref_mod)
                step_blocks: dict[str, list[str]] = {}
                for k, lin in ref_lins.items():
                    if (
                        not k
                        or "lm_head" in k
                        or "embed_tokens" in k
                        or _is_non_text_module_name(k)
                    ):
                        continue
                    if f"{k}.trellis" in probe_shard_map:
                        bkey = _block_group_key(k)
                        step_blocks.setdefault(bkey, []).append(k)
                        tensor_numels[k] = int(lin.in_features) * int(lin.out_features)
                if step_blocks:
                    saved_step_states[idx] = [_clone_state(s) for s in cur_states]
                    for bkey, keys in step_blocks.items():
                        block_specs.append((idx, bkey, keys))
                        block_to_linears[bkey] = keys

                load_dev = "cpu" if ref_mod.caps.get("prefer_cpu") else dev
                ref_cfg.stc.begin_deferred_load()
                ref_mod.load(load_dev)
                ref_cfg.stc.end_deferred_load()
                try:
                    cur_states = _run_module_rows(
                        ref_mod, ref_inst, cur_states, cur_params, seqs_cpu
                    )
                finally:
                    ref_mod.unload()
                    ref_cfg.stc.close()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            teacher_h = [_clone_state(s) for s in cur_states]

            per_block_bytes = sum(
                int(t.numel() * t.element_size()) for t in teacher_h if torch.is_tensor(t)
            )
            max_wave_bytes = max(1, int(float(max_wave_gb) * (1024**3)))
            wave_size = max(1, max_wave_bytes // max(per_block_bytes, 1))

            block_kl: dict[str, float] = {}
            long_block_kl: dict[str, float] | None = {} if n_long > 0 else None

            for w_start in range(0, len(block_specs), wave_size):
                wave = block_specs[w_start : w_start + wave_size]
                min_step = min(item[0] for item in wave)
                wave_by_step: dict[int, list[tuple[str, list[str]]]] = {}
                for s_idx, bkey, keys in wave:
                    wave_by_step.setdefault(s_idx, []).append((bkey, keys))

                active_states: dict[str, tuple[list[Any], list[dict[str, Any]]]] = {}
                for idx in range(min_step, logit_idx):
                    if not active_states and idx not in wave_by_step:
                        continue
                    ref_mod, ref_inst, _ = ref_steps[idx]
                    load_dev = "cpu" if ref_mod.caps.get("prefer_cpu") else dev
                    ref_cfg.stc.begin_deferred_load()
                    ref_mod.load(load_dev)
                    ref_cfg.stc.end_deferred_load()
                    try:
                        # Advance already-perturbed branches through the clean reference layer.
                        for bkey in list(active_states.keys()):
                            b_states, b_params = active_states[bkey]
                            next_states = _run_module_rows(
                                ref_mod, ref_inst, b_states, b_params, seqs_cpu
                            )
                            active_states[bkey] = (next_states, b_params)

                        # Fork new perturbed branches at this step using probe LinearEXL3 inner weights.
                        targets = wave_by_step.get(idx)
                        if targets:
                            probe_mod, _, _ = probe_steps[idx]
                            probe_cfg.stc.begin_deferred_load()
                            probe_mod.load(load_dev)
                            probe_cfg.stc.end_deferred_load()
                            saved_bc = _clear_bc_handles(ref_mod)
                            try:
                                ref_lins = _find_exl3_linears(ref_mod)
                                probe_lins = _find_exl3_linears(probe_mod)
                                for bkey, keys in targets:
                                    swapped: list[tuple[Any, Any]] = []
                                    for k in keys:
                                        r_lin = ref_lins.get(k)
                                        p_lin = probe_lins.get(k)
                                        if r_lin is not None and p_lin is not None:
                                            swapped.append((r_lin, r_lin.inner))
                                            r_lin.inner = p_lin.inner
                                    try:
                                        b_params = [{} for _ in seqs_cpu]
                                        for s_row, p_row in zip(seqs_cpu, b_params, strict=True):
                                            ref_model.prepare_inputs(s_row, p_row)
                                        b_states = _run_module_rows(
                                            ref_mod,
                                            ref_inst,
                                            saved_step_states[idx],
                                            b_params,
                                            seqs_cpu,
                                        )
                                        active_states[bkey] = (b_states, b_params)
                                    finally:
                                        for r_lin, orig_inner in swapped:
                                            r_lin.inner = orig_inner
                            finally:
                                for m, orig_bc in saved_bc:
                                    m.bc = orig_bc
                                probe_mod.unload()
                                probe_cfg.stc.close()
                    finally:
                        ref_mod.unload()
                        ref_cfg.stc.close()

                # Evaluate exact forward KL once for all perturbed branches in this wave.
                lm_head, lm_inst, _ = ref_steps[logit_idx]
                head_dev = "cpu" if lm_head.caps.get("prefer_cpu") else dev
                ref_cfg.stc.begin_deferred_load()
                lm_head.load(head_dev)
                ref_cfg.stc.end_deferred_load()
                try:
                    head_inner = getattr(lm_head, "inner", None)
                    fast_w = getattr(head_inner, "weight", None)
                    use_fast_chunked = (
                        isinstance(fast_w, torch.Tensor)
                        and fast_w.ndim == 2
                        and getattr(head_inner, "bias", None) is None
                        and float(getattr(lm_head, "post_scale", 1.0)) == 1.0
                    )
                    if use_fast_chunked and fast_w is not None:
                        # exllamav3 LinearFP16 stores weight transposed as [in_features, out_features].
                        lm_head_w = fast_w.T.contiguous().to(head_dev)
                        pre_scale = float(getattr(lm_head, "pre_scale", 1.0))
                        softcap = float(getattr(lm_head, "softcap", 0.0))
                        for bkey, (b_states, _) in active_states.items():
                            short_kls: list[float] = []
                            long_kls: list[float] = []
                            for r in range(len(seqs_cpu)):
                                kl_val = (
                                    _chunked_kl_per_token(
                                        b_states[r].to(head_dev),
                                        teacher_h[r].to(head_dev),
                                        lm_head_w,
                                        chunk_size=chunk_size,
                                        output_multiplier=pre_scale,
                                        final_logit_softcapping=softcap,
                                    )
                                    .mean()
                                    .item()
                                )
                                if r < n_short:
                                    short_kls.append(kl_val)
                                else:
                                    long_kls.append(kl_val)
                            block_kl[bkey] = max(
                                float(sum(short_kls) / max(1, len(short_kls))), 1e-9
                            )
                            if long_block_kl is not None and long_kls:
                                long_block_kl[bkey] = max(
                                    float(sum(long_kls) / max(1, len(long_kls))), 1e-9
                                )
                        del lm_head_w
                    else:
                        for bkey, (b_states, _b_params) in active_states.items():
                            short_kls = []
                            long_kls = []
                            for r in range(len(seqs_cpu)):
                                hs = b_states[r].to(head_dev)
                                ht = teacher_h[r].to(head_dev)
                                hs_flat = hs.reshape(-1, hs.shape[-1])
                                ht_flat = ht.reshape(-1, ht.shape[-1])
                                n_tok = int(hs_flat.shape[0])
                                step = max(1, int(chunk_size))
                                tok_sum = 0.0
                                for pos in range(0, n_tok, step):
                                    p_s = {"input_ids": seqs_cpu[r], "layer_instance": lm_inst}
                                    p_t = {"input_ids": seqs_cpu[r], "layer_instance": lm_inst}
                                    ls = lm_head.forward(
                                        hs_flat[pos : pos + step].unsqueeze(0), p_s
                                    ).squeeze(0)
                                    lt = lm_head.forward(
                                        ht_flat[pos : pos + step].unsqueeze(0), p_t
                                    ).squeeze(0)
                                    tok_sum += float(_kl_from_logits(ls, lt).sum().item())
                                kl_val = tok_sum / max(1, n_tok)
                                if r < n_short:
                                    short_kls.append(kl_val)
                                else:
                                    long_kls.append(kl_val)
                            block_kl[bkey] = max(
                                float(sum(short_kls) / max(1, len(short_kls))), 1e-9
                            )
                            if long_block_kl is not None and long_kls:
                                long_block_kl[bkey] = max(
                                    float(sum(long_kls) / max(1, len(long_kls))), 1e-9
                                )
                finally:
                    lm_head.unload()
                    ref_cfg.stc.close()
                active_states.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return block_kl, long_block_kl, tensor_numels, block_to_linears
    finally:
        for cfg_obj in (ref_cfg, probe_cfg):
            with suppress(Exception):
                cfg_obj.stc.close()
        del ref_model, probe_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _measure_block_kl_hf_streamed(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    all_seqs: Sequence[Any],
    n_short: int,
    *,
    dev: Any,
    load_dt: Any,
    chunk_size: int,
    max_wave_gb: float,
    model_factory: Any | None = None,
) -> tuple[dict[str, float], dict[str, float] | None, dict[str, int], dict[str, list[str]]]:
    """Fan-out wave layer-streamed block-KL measurement using HF meta skeleton + safetensors streaming."""
    import torch
    from safetensors import safe_open

    from ..polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        load_shard_map,
    )

    if model_factory is not None:
        with _init_empty_parameters():
            model = model_factory(ref_dir)
    else:
        model = _instantiate_hf_model_meta(ref_dir)

    reader = _SafetensorsWeightReader(ref_dir)
    probe_root = Path(probe_exl3_dir)
    probe_shard_map = load_shard_map(probe_root)
    probe_cache: dict[str, dict[str, torch.Tensor]] = {}

    def _load_probe_key(key: str) -> torch.Tensor | None:
        rel = probe_shard_map.get(key)
        if rel is None:
            return None
        if rel not in probe_cache:
            with safe_open(str(probe_root / rel), framework="pt", device="cpu") as f:
                probe_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
        return probe_cache[rel].get(key)

    handles: list[Any] = []
    orig_layer_fwds: list[tuple[Any, Any]] = []
    try:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        found_layers = _find_decoder_layer_list(model)
        if found_layers is None:
            raise RuntimeError("could not locate decoder layer list for layer-streamed block_kl")
        layers_prefix, layer_list = found_layers
        emb_prefix, emb_mod, emb_weight_key = _find_input_embedding(model)
        _head_prefix, head_mod = _find_output_head(model)
        if head_mod is None or not hasattr(head_mod, "weight"):
            raise RuntimeError("could not locate lm_head for layer-streamed block_kl")
        final_norm = _find_final_norm(model)
        layer_prefixes = tuple(f"{layers_prefix}.{i}" for i in range(len(layer_list)))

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

        eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
        lm_head_w = head_mod.weight.detach().to(device=dev, dtype=load_dt).clone()

        # Discover probe-quantized blocks inside each decoder layer.
        block_specs: list[tuple[int, str, list[tuple[str, torch.nn.Linear]]]] = []
        tensor_numels: dict[str, int] = {}
        block_to_linears: dict[str, list[str]] = {}
        for l_idx, layer_mod in enumerate(layer_list):
            l_prefix = f"{layers_prefix}.{l_idx}"
            l_blocks: dict[str, list[tuple[str, torch.nn.Linear]]] = {}
            for sub_name, sub_mod in layer_mod.named_modules():
                if not isinstance(sub_mod, torch.nn.Linear):
                    continue
                full_name = f"{l_prefix}.{sub_name}" if sub_name else l_prefix
                if (
                    "lm_head" in full_name
                    or "embed_tokens" in full_name
                    or _is_non_text_module_name(full_name)
                ):
                    continue
                if f"{full_name}.trellis" in probe_shard_map:
                    bkey = _block_group_key(full_name)
                    l_blocks.setdefault(bkey, []).append((full_name, sub_mod))
                    tensor_numels[full_name] = int(sub_mod.weight.numel())
            for bkey, members in l_blocks.items():
                block_specs.append((l_idx, bkey, members))
                block_to_linears[bkey] = [lname for lname, _ in members]

        n_seq = len(all_seqs)
        n_long = n_seq - n_short
        saved_inputs: dict[
            int, list[tuple[bool, torch.Tensor, tuple[Any, ...], dict[str, Any]]]
        ] = {i: [] for i in range(len(layer_list))}
        teacher_h: list[torch.Tensor] = []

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
                return output

            handles.append(emb_mod.register_forward_pre_hook(_emb_pre))
            handles.append(emb_mod.register_forward_hook(_emb_post))

        for l_idx, layer_mod in enumerate(layer_list):
            orig_fwd = layer_mod.forward
            orig_layer_fwds.append((layer_mod, orig_fwd))
            l_prefix = f"{layers_prefix}.{l_idx}"

            def _make_capture_fwd(idx: int, blk: Any, blk_prefix: str, ofn: Any):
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

                    saved_inputs[idx].append(
                        (
                            use_kw,
                            h_raw.detach().to("cpu").clone(),
                            _move_tensor_tree(other_args, "cpu", clone=True),
                            _move_tensor_tree(other_kwargs, "cpu", clone=True),
                        )
                    )
                    _materialize_module_weights(
                        blk,
                        blk_prefix,
                        reader,
                        device=dev,
                        dtype=load_dt,
                        embed_weight_key=emb_weight_key,
                    )
                    try:
                        out = ofn(*args, **kwargs)
                    finally:
                        _evict_module_weights_to_meta(blk)
                    if idx == len(layer_list) - 1:
                        h_last = out[0] if isinstance(out, (tuple, list)) else out
                        if final_norm is not None:
                            h_last = final_norm(h_last)
                        teacher_h.append(h_last.detach().to("cpu").clone())
                    return out

                return _wrapped

            layer_mod.forward = _make_capture_fwd(l_idx, layer_mod, l_prefix, orig_fwd)

        with torch.no_grad():
            for seq in all_seqs:
                ids = (seq if torch.is_tensor(seq) else torch.as_tensor(seq, dtype=torch.long)).to(
                    dev
                )
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                model(ids)

        # Remove capture wrappers before fan-out wave replay.
        for h in handles:
            h.remove()
        handles.clear()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        orig_layer_fwds.clear()

        per_block_bytes = sum(int(t.numel() * t.element_size()) for t in teacher_h)
        max_wave_bytes = max(1, int(float(max_wave_gb) * (1024**3)))
        wave_size = max(1, max_wave_bytes // max(per_block_bytes, 1))

        block_kl: dict[str, float] = {}
        long_block_kl: dict[str, float] | None = {} if n_long > 0 else None

        with torch.no_grad():
            for w_start in range(0, len(block_specs), wave_size):
                wave = block_specs[w_start : w_start + wave_size]
                min_layer = min(item[0] for item in wave)
                wave_by_layer: dict[int, list[tuple[str, list[tuple[str, torch.nn.Linear]]]]] = {}
                for l_idx, bkey, members in wave:
                    wave_by_layer.setdefault(l_idx, []).append((bkey, members))

                active_states: dict[str, list[torch.Tensor]] = {}
                for l_idx in range(min_layer, len(layer_list)):
                    if not active_states and l_idx not in wave_by_layer:
                        continue
                    blk = layer_list[l_idx]
                    l_prefix = f"{layers_prefix}.{l_idx}"
                    _materialize_module_weights(
                        blk,
                        l_prefix,
                        reader,
                        device=dev,
                        dtype=load_dt,
                        embed_weight_key=emb_weight_key,
                    )
                    try:
                        # Advance existing perturbed branches through clean layer l_idx.
                        for bkey in list(active_states.keys()):
                            next_h: list[torch.Tensor] = []
                            for r in range(n_seq):
                                use_kw, _h_clean, o_args, o_kwargs = saved_inputs[l_idx][r]
                                h_dev = active_states[bkey][r].to(dev)
                                a_dev = _move_tensor_tree(o_args, dev)
                                kw_dev = _move_tensor_tree(o_kwargs, dev)
                                out = (
                                    blk(*a_dev, hidden_states=h_dev, **kw_dev)
                                    if use_kw
                                    else blk(h_dev, *a_dev, **kw_dev)
                                )
                                h_out = out[0] if isinstance(out, (tuple, list)) else out
                                next_h.append(h_out.detach().to("cpu").clone())
                            active_states[bkey] = next_h

                        # Fork new perturbed branches at layer l_idx using reconstructed probe weights.
                        for bkey, members in wave_by_layer.get(l_idx, ()):
                            saved_w: list[tuple[torch.nn.Linear, torch.Tensor]] = []
                            for lname, lin in members:
                                trellis = _load_probe_key(f"{lname}.trellis")
                                suh = _load_probe_key(f"{lname}.suh")
                                svh = _load_probe_key(f"{lname}.svh")
                                if trellis is None or suh is None or svh is None:
                                    continue
                                k_bits = float(trellis.shape[2]) / 16.0
                                mcg = _load_probe_key(f"{lname}.mcg") is not None
                                mul1 = (_load_probe_key(f"{lname}.mul1") is not None) or (not mcg)
                                w_unit = _reconstruct_exl3_unit_weight(
                                    trellis.to(dev),
                                    suh.to(dev),
                                    k_bits=k_bits,
                                    mcg=mcg,
                                    mul1=mul1,
                                )
                                w_q = (
                                    w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)
                                ).to(lin.weight.dtype)
                                saved_w.append((lin, lin.weight.data.detach().clone()))
                                lin.weight.data.copy_(w_q)
                            try:
                                next_h = []
                                for r in range(n_seq):
                                    use_kw, h_clean, o_args, o_kwargs = saved_inputs[l_idx][r]
                                    h_dev = h_clean.to(dev)
                                    a_dev = _move_tensor_tree(o_args, dev)
                                    kw_dev = _move_tensor_tree(o_kwargs, dev)
                                    out = (
                                        blk(*a_dev, hidden_states=h_dev, **kw_dev)
                                        if use_kw
                                        else blk(h_dev, *a_dev, **kw_dev)
                                    )
                                    h_out = out[0] if isinstance(out, (tuple, list)) else out
                                    next_h.append(h_out.detach().to("cpu").clone())
                                active_states[bkey] = next_h
                            finally:
                                for lin, orig_w in saved_w:
                                    lin.weight.data.copy_(orig_w)
                    finally:
                        _evict_module_weights_to_meta(blk)

                # Compute exact forward KL for every perturbed branch in this wave.
                for bkey, h_list in active_states.items():
                    short_kls: list[float] = []
                    long_kls: list[float] = []
                    for r in range(n_seq):
                        h_s = h_list[r].to(dev)
                        if final_norm is not None:
                            h_s = final_norm(h_s)
                        h_t = teacher_h[r].to(dev)
                        kl_val = (
                            _chunked_kl_per_token(
                                h_s,
                                h_t,
                                lm_head_w,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                            )
                            .mean()
                            .item()
                        )
                        if r < n_short:
                            short_kls.append(kl_val)
                        else:
                            long_kls.append(kl_val)
                    block_kl[bkey] = max(float(sum(short_kls) / max(1, len(short_kls))), 1e-9)
                    if long_block_kl is not None and long_kls:
                        long_block_kl[bkey] = max(
                            float(sum(long_kls) / max(1, len(long_kls))), 1e-9
                        )
                active_states.clear()

        return block_kl, long_block_kl, tensor_numels, block_to_linears
    finally:
        for h in handles:
            h.remove()
        for layer_mod, orig_fwd in orig_layer_fwds:
            layer_mod.forward = orig_fwd
        probe_cache.clear()
        reader.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def measure_exact_block_kl_recipe(
    ref_dir: Path | str,
    probe_exl3_dir: Path | str,
    eval_batches: Sequence[Any],
    target_bpw: float,
    *,
    probe_bpw: float = 2.5,
    head_bits: int = 8,
    allowed_bits: tuple[float, ...] | None = None,
    out_path: Path | str | None = None,
    chunk_size: int = 4096,
    long_eval_batches: Sequence[Any] | None = None,
    tensor_fisher_sens: dict[str, float] | None = None,
    lambda_long: float = 0.15,
    long_nonreg_eps: float = 0.02,
    device: str | Any | None = None,
    streaming: bool | str = "auto",
    max_wave_gb: float = 6.0,
    model_factory: Any | None = None,
    topo: ModelTopology | None = None,
) -> tuple[dict[str, Any], AllocationSolution, dict[str, float]]:
    """Measure exact single-block E2E KL perturbation from a probe EXL3 checkpoint and solve HiGHS MILP.

    Swaps one functional block (e.g., layer.self_attn, layer.mlp, layer.conv, layer.experts) at a time
    from `probe_exl3_dir` into the BF16 reference model, measures true softcap-aware end-to-end Forward KL,
    and optionally disaggregates to per-tensor linear MILP with dual-horizon `long_eval_batches`.
    When `streaming="auto"` (default) and the BF16 reference does not fit comfortably in free VRAM,
    automatically switches to fan-out wave layer streaming (< 8 GB VRAM).
    """
    import torch
    from safetensors import safe_open

    from ..polish import (
        _chunked_kl_per_token,
        _extract_logit_scaling,
        _reconstruct_exl3_unit_weight,
        load_shard_map,
    )

    if allowed_bits is None:
        allowed_bits = default_allowed_bits(target_bpw)

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    if dev.type == "cuda":
        load_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        load_dt = torch.float32 if model_factory is not None else torch.float16

    if isinstance(streaming, bool):
        use_streaming = streaming
    elif streaming == "streaming":
        use_streaming = True
    elif streaming == "resident":
        use_streaming = False
    elif streaming == "auto":
        use_streaming = False
        if dev.type == "cuda" and torch.cuda.is_available():
            ref_bytes = _estimate_ref_bf16_bytes(ref_dir)
            if ref_bytes > 0:
                free_bytes, _total_bytes = torch.cuda.mem_get_info(dev)
                req_bytes = int(1.2 * ref_bytes) + 4 * (1024**3)
                use_streaming = free_bytes < req_bytes
    else:
        raise ValueError(
            f"Unsupported streaming={streaming!r}; expected bool, 'auto', 'resident', or 'streaming'"
        )

    block_kl: dict[str, float]
    long_block_kl: dict[str, float] | None
    tensor_numels: dict[str, int]
    block_to_linears: dict[str, list[str]]

    if use_streaming:
        all_seqs = list(eval_batches) + (list(long_eval_batches) if long_eval_batches else [])
        n_short = len(eval_batches)
        used_exl3 = False
        if model_factory is None:
            try:
                import exllamav3  # noqa: F401

                block_kl, long_block_kl, tensor_numels, block_to_linears = (
                    _measure_block_kl_exl3_streamed(
                        ref_dir,
                        probe_exl3_dir,
                        all_seqs,
                        n_short,
                        dev=dev,
                        chunk_size=chunk_size,
                        max_wave_gb=max_wave_gb,
                    )
                )
                used_exl3 = True
            except ImportError:
                used_exl3 = False
            except Exception:
                used_exl3 = False
        if not used_exl3:
            block_kl, long_block_kl, tensor_numels, block_to_linears = (
                _measure_block_kl_hf_streamed(
                    ref_dir,
                    probe_exl3_dir,
                    all_seqs,
                    n_short,
                    dev=dev,
                    load_dt=load_dt,
                    chunk_size=chunk_size,
                    max_wave_gb=max_wave_gb,
                    model_factory=model_factory,
                )
            )
    else:
        root = Path(probe_exl3_dir)
        shard_map = load_shard_map(root)
        shard_cache: dict[str, dict[str, torch.Tensor]] = {}

        def _load_key(key: str) -> torch.Tensor | None:
            rel = shard_map.get(key)
            if rel is None:
                return None
            if rel not in shard_cache:
                with safe_open(str(root / rel), framework="pt", device="cpu") as f:
                    shard_cache[rel] = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118
            return shard_cache[rel].get(key)

        if model_factory is not None:
            model = model_factory(ref_dir).to(dev)
            reader = _SafetensorsWeightReader(ref_dir)
            try:
                _emb_p, _emb_m, emb_wkey = _find_input_embedding(model)
                _materialize_module_weights(
                    model,
                    "",
                    reader,
                    device=dev,
                    dtype=load_dt,
                    embed_weight_key=emb_wkey,
                )
            finally:
                reader.close()
        else:
            model = _load_hf_model_resident(
                ref_dir,
                dtype=load_dt,
                device_map={"": dev},
                trust_remote_code=True,
            )
        model.eval()
        eff_out_mult, eff_softcap = _extract_logit_scaling(getattr(model, "config", None))
        _hp, head_mod = _find_output_head(model)
        if head_mod is None or not hasattr(head_mod, "weight"):
            raise RuntimeError("could not locate lm_head for block_kl measurement")
        lm_head_w = head_mod.weight.detach().to(load_dt).to(dev).clone()

        def _get_pre_head(mdl: Any, batch: torch.Tensor) -> torch.Tensor:
            ids = (batch if batch.ndim == 2 else batch.unsqueeze(0)).to(dev)
            base = getattr(mdl, "model", getattr(mdl, "transformer", None))
            if base is not None:
                out = base(input_ids=ids, use_cache=False)
                return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            try:
                out = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
                if hasattr(out, "hidden_states") and out.hidden_states is not None:
                    return out.hidden_states[-1]
            except TypeError:
                pass
            found_l = _find_decoder_layer_list(mdl)
            if found_l is None:
                raise RuntimeError("could not extract pre-head hidden state for resident block_kl")
            captured: list[torch.Tensor] = []
            h_pre = head_mod.register_forward_pre_hook(
                lambda _m, inp: captured.append(inp[0]) if inp and torch.is_tensor(inp[0]) else None
            )
            try:
                mdl(ids)
            finally:
                h_pre.remove()
            if not captured:
                raise RuntimeError("lm_head pre-hook did not capture pre-head hidden states")
            return captured[-1]

        with torch.no_grad():
            teacher_h = [
                _get_pre_head(model, b).detach().to(torch.float16).cpu() for b in eval_batches
            ]
            teacher_h_long = (
                [
                    _get_pre_head(model, b).detach().to(torch.float16).cpu()
                    for b in long_eval_batches
                ]
                if long_eval_batches
                else None
            )

        # Collect quantized linear modules grouped by functional block.
        blocks: dict[str, list[tuple[str, torch.nn.Linear]]] = {}
        tensor_numels = {}
        for name, mod in model.named_modules():
            if not name or "lm_head" in name or "embed_tokens" in name:
                continue
            if isinstance(mod, torch.nn.Linear) and f"{name}.trellis" in shard_map:
                blocks.setdefault(_block_group_key(name), []).append((name, mod))
                tensor_numels[name] = int(mod.weight.numel())
        block_to_linears = {
            bkey: [lname for lname, _ in members] for bkey, members in blocks.items()
        }

        block_kl = {}
        long_block_kl = {} if (long_eval_batches and teacher_h_long is not None) else None
        with torch.no_grad():
            for bkey, members in blocks.items():
                saved: list[tuple[torch.nn.Linear, torch.Tensor]] = []
                for lname, lin in members:
                    trellis = _load_key(f"{lname}.trellis")
                    suh = _load_key(f"{lname}.suh")
                    svh = _load_key(f"{lname}.svh")
                    if trellis is None or suh is None or svh is None:
                        continue
                    k_bits = float(trellis.shape[2]) / 16.0
                    mcg = _load_key(f"{lname}.mcg") is not None
                    mul1 = (_load_key(f"{lname}.mul1") is not None) or (not mcg)
                    w_unit = _reconstruct_exl3_unit_weight(
                        trellis.to(dev),
                        suh.to(dev),
                        k_bits=k_bits,
                        mcg=mcg,
                        mul1=mul1,
                    )
                    w_q = (w_unit * svh.to(device=dev, dtype=torch.float16).unsqueeze(1)).to(
                        lin.weight.dtype
                    )
                    saved.append((lin, lin.weight.data.detach().clone()))
                    lin.weight.data.copy_(w_q)

                kls = []
                for idx, b in enumerate(eval_batches):
                    h_s = _get_pre_head(model, b)
                    h_t = teacher_h[idx].to(dev)
                    kls.append(
                        _chunked_kl_per_token(
                            h_s,
                            h_t,
                            lm_head_w,
                            chunk_size=chunk_size,
                            output_multiplier=eff_out_mult,
                            final_logit_softcapping=eff_softcap,
                        )
                        .mean()
                        .item()
                    )
                block_kl[bkey] = max(float(sum(kls) / max(1, len(kls))), 1e-9)

                if (
                    long_block_kl is not None
                    and long_eval_batches is not None
                    and teacher_h_long is not None
                ):
                    lkls = []
                    for idx, b in enumerate(long_eval_batches):
                        h_s = _get_pre_head(model, b)
                        h_t = teacher_h_long[idx].to(dev)
                        lkls.append(
                            _chunked_kl_per_token(
                                h_s,
                                h_t,
                                lm_head_w,
                                chunk_size=chunk_size,
                                output_multiplier=eff_out_mult,
                                final_logit_softcapping=eff_softcap,
                            )
                            .mean()
                            .item()
                        )
                    long_block_kl[bkey] = max(float(sum(lkls) / max(1, len(lkls))), 1e-9)

                for lin, orig_w in saved:
                    lin.weight.data.copy_(orig_w)

        shard_cache.clear()
        del model, lm_head_w, teacher_h, teacher_h_long
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if tensor_fisher_sens is not None:
        recipe, sol, _ = build_two_level_tensor_milp_recipe(
            block_kl,
            tensor_numels,
            tensor_fisher_sens,
            float(target_bpw),
            probe_bpw=float(probe_bpw),
            head_bits=int(head_bits),
            long_block_kl=long_block_kl,
            allowed_bits=allowed_bits,
            topo=topo,
            out_path=out_path,
            lambda_long=lambda_long,
            long_nonreg_eps=long_nonreg_eps,
        )
        return recipe, sol, block_kl

    probe_scale = _EMPIRICAL_EXL3_RD.get(float(probe_bpw), 4.0 ** (-(float(probe_bpw) - 2.5)))
    valid_bits = tuple(b for b in allowed_bits if b in VALID_EXL3_BITS) or _STANDARD_EXL3_BITS

    groups: list[TensorGroupSens] = []
    for bkey, lnames in block_to_linears.items():
        numel = sum(int(tensor_numels[lname]) for lname in lnames)
        base_kl = block_kl[bkey]
        kl_map = {
            float(b): base_kl
            * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
            for b in valid_bits
        }
        long_map = None
        if long_block_kl is not None:
            l_base = long_block_kl[bkey]
            long_map = {
                float(b): l_base
                * (_EMPIRICAL_EXL3_RD.get(float(b), 4.0 ** (-(float(b) - 2.5))) / probe_scale)
                for b in valid_bits
            }
        groups.append(
            TensorGroupSens(
                name=bkey,
                numel=numel,
                kl_by_bits=kl_map,
                long_kl_by_bits=long_map,
                allowed_bits=valid_bits,
            )
        )

    sol = solve_joint_milp(
        groups,
        target_bpw=float(target_bpw),
        default_head_bits=int(head_bits),
        lambda_long=float(lambda_long) if long_block_kl is not None else 0.0,
        long_nonreg_eps=float(long_nonreg_eps),
    )

    # Expand block bitrates back to individual linear tensor names for stock exllamav3 -rcp YAML.
    linear_bits: dict[str, float] = {}
    for bkey, bval in sol.bits_by_group.items():
        for lname in block_to_linears.get(bkey, ()):
            linear_bits[lname] = float(bval)

    recipe = generate_recipe(
        linear_bits,
        head_bits=int(sol.head_bits),
        target_bpw=float(target_bpw),
    )
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    return recipe, sol, block_kl


def build_moe_hybrid_recipe(
    tensor_numels: dict[str, int],
    target_bpw: float,
    *,
    head_bits: int = 8,
    attn_bits: float = 5.0,
    conv_bits: float = 4.0,
    dense_mlp_bits: float = 4.0,
    expert_base_bits: float | None = None,
    expert_floor_bits: float | None = None,
    out_path: Path | str | None = None,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Build an exact-budget MoE/hybrid allocation recipe promoting tiny shared layers to 4-5 bpw.

    Works for any sparse MoE or hybrid Conv/Attention + MoE model (e.g., LFM2-MoE, Qwen3-MoE,
    Mixtral, DeepSeek). Keeps early and late MoE expert layers at `expert_base_bits` and trims
    center MoE expert layers down to `expert_floor_bits` only until total bits <= target_bpw budget.
    """
    if not tensor_numels:
        raise ValueError("tensor_numels must be non-empty")

    base_b = float(
        expert_base_bits if expert_base_bits is not None else round(float(target_bpw) * 2.0) / 2.0
    )
    default_floor = (
        1.0
        if float(target_bpw) < 1.85
        else (1.5 if float(target_bpw) < 2.5 else max(2.0, base_b - 0.5))
    )
    floor_b = float(expert_floor_bits if expert_floor_bits is not None else default_floor)
    total_numel = sum(int(v) for v in tensor_numels.values())
    budget_bits = float(total_numel) * float(target_bpw)

    bits: dict[str, float] = {}
    expert_layers: dict[int, list[str]] = {}
    for name in tensor_numels:
        low = name.lower()
        if ".experts." in low or "block_sparse_moe.experts" in low:
            parts = name.split(".")
            lidx = 0
            for idx, tok in enumerate(parts[:-1]):
                if tok == "layers" and parts[idx + 1].isdigit():
                    lidx = int(parts[idx + 1])
                    break
            expert_layers.setdefault(lidx, []).append(name)
            bits[name] = base_b
        elif ".self_attn." in low or ".attn." in low or ".mixer." in low:
            bits[name] = float(attn_bits)
        elif ".conv." in low or "linear_attn" in low or "mamba" in low:
            bits[name] = float(conv_bits)
        else:
            bits[name] = float(dense_mlp_bits)

    cur_bits = sum(int(tensor_numels[n]) * bits[n] for n in tensor_numels)
    trimmed_layers: list[int] = []
    if expert_layers and cur_bits > budget_bits and floor_b < base_b:
        layer_ids = sorted(expert_layers.keys())
        mid = 0.5 * (layer_ids[0] + layer_ids[-1])
        trim_order = sorted(layer_ids, key=lambda idx: abs(idx - mid))
        for lidx in trim_order:
            if cur_bits <= budget_bits:
                break
            for n in expert_layers[lidx]:
                cur_bits -= int(tensor_numels[n]) * (bits[n] - floor_b)
                bits[n] = floor_b
            trimmed_layers.append(lidx)

    eff_bpw = cur_bits / max(1, total_numel)
    hist: dict[str, int] = {}
    for v in bits.values():
        hist[str(v)] = hist.get(str(v), 0) + 1
    recipe = generate_recipe(bits, head_bits=int(head_bits), target_bpw=float(target_bpw))
    if out_path is not None:
        write_recipe_yaml(recipe, out_path)
    info = {
        "hist": hist,
        "trimmed_expert_layers": sorted(trimmed_layers),
        "total_tensors": len(bits),
        "effective_bpw": eff_bpw,
    }
    return recipe, eff_bpw, info
