"""Role-aware target-coupled EXL3 quantization, Skewed-FKL polish, and A/B hot-patch for embedded MTP."""

from __future__ import annotations

import contextlib
import gc
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..core.contract import hot_patch_mtp_tensors, rollback_mtp_hot_patch
from ..core.traits import inspect_topology
from ..exl3_adapter import install_fast_2sided_hooks, remove_fast_2sided_hooks
from .heads.dflash_opt import optimal_shrink_hessian, recommend_hreg
from .heads.dfly import should_hot_patch
from .heads.mtp import (
    DEFAULT_MTP_CAL_PROMPTS,
    apply_svh_scale_inplace,
    build_mtp_h_data,
    solve_gated_svh_ridge,
)
from .heads.mtp_model import EmbeddedMTPConfig
from .heads.mtp_train import (
    MTPHSMDistillConfig,
    distill_embedded_mtp_hsm,
    load_mtp_source_tensors,
)

_EXPERT_GATE_UP_RE = re.compile(r"\.experts\.\d+\.(gate_proj|up_proj)$")
_EXPERT_DOWN_RE = re.compile(r"\.experts\.\d+\.down_proj$")
_EXPERT_IDX_RE = re.compile(r"\.experts\.(\d+)\.")
_ATTN_QUANT_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".self_attn.indexer.index_qk_proj",
)
_SHARED_QUANT_SUFFIXES: tuple[str, ...] = (
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)
_BF16_ROLE_SUBSTRINGS: tuple[str, ...] = (
    "fc_hidden",
    "fc_embedding",
    "hc_norm",
    "input_mix_weight_",
    "block_inject_weight",
    "pre_fc_norm_",
    ".q_norm",
    ".k_norm",
    ".q_layernorm",
    ".k_layernorm",
    ".mlp.gate",
    ".mlp.shared_expert_gate",
)


@dataclass(frozen=True)
class EmbeddedMTPQuantConfig:
    """Configuration for role-aware Qwen4Exp MTP quantization and A/B hot-patching."""

    bf16_dir: Path
    target_quant_dir: Path
    work_dir: Path
    out_file: Path
    distilled_mtp: Path | None = None
    distill_hsm: bool = False
    cal_data_path: Path | None = None
    distill_cfg: MTPHSMDistillConfig | None = None
    attn_k: float = 8.0
    shared_k: float = 8.0
    expert_gate_up_k: float = 2.5
    expert_down_k: float = 3.0
    polish_svh: bool = True
    svh_ridge_alpha: float = 0.05
    svh_clamp: tuple[float, float] = (0.90, 1.10)
    skewed_fkl_steps: int = 64
    skewed_fkl_alpha: float = 0.1
    skewed_fkl_lr: float = 5e-4
    hot_patch: bool = False
    backup_dir: Path | None = None
    ab_max_new_tokens: int = 96
    num_draft_tokens: int = 4
    dry_run: bool = False


def classify_embedded_mtp_role(
    key: str,
    *,
    attn_k: float = 8.0,
    shared_k: float = 8.0,
    expert_gate_up_k: float = 2.5,
    expert_down_k: float = 3.0,
) -> tuple[str, float | None]:
    """Return (role_name, exl3_bits_or_None) for a Qwen4Exp MTP module prefix.

    Returns ``None`` for tensors that must stay BF16 to preserve BC_Attention,
    multi_qkv_bc, BC_BlockSparseMLP, and exl3_moe_coop_dp4a fast paths.
    """
    norm_key = key.removesuffix(".weight")
    if any(tok in norm_key for tok in _BF16_ROLE_SUBSTRINGS):
        return "bf16", None
    if norm_key.endswith(_ATTN_QUANT_SUFFIXES):
        return "attn", float(attn_k)
    if norm_key.endswith(_SHARED_QUANT_SUFFIXES):
        return "shared_expert", float(shared_k)
    if _EXPERT_GATE_UP_RE.search(norm_key):
        return "expert_gate_up", float(expert_gate_up_k)
    if _EXPERT_DOWN_RE.search(norm_key):
        return "expert_down", float(expert_down_k)
    return "bf16", None


def _overlay_hf_linear_weight(lin_mod: Any, src_w: torch.Tensor) -> bool:
    """Copy an HF/PyTorch (out, in) weight into an exllamav3 LinearFP16 (in, out) buffer."""
    inner = getattr(lin_mod, "inner", None)
    dst = getattr(inner, "weight", None)
    if dst is None or not isinstance(dst, torch.Tensor):
        return False
    src = src_w.detach()
    if src.ndim == 2 and dst.ndim == 2:
        # exllamav3 LinearFP16 stores weights transposed as (in_features, out_features).
        # Transpose unconditionally so square projections (fc_hidden, fc_embedding, o_proj)
        # are never silently loaded transposed.
        src = src.T.contiguous()
    if tuple(src.shape) != tuple(dst.shape):
        raise ValueError(
            f"weight shape mismatch for {getattr(lin_mod, 'key', '?')}: "
            f"got {tuple(src.shape)} (from HF {tuple(src_w.shape)}), expected {tuple(dst.shape)}"
        )
    with torch.inference_mode():
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    return True


def _normalize_exl3_k(bit_k: float | int) -> int | float:
    """Return int for whole-number EXL3 bitrates (8.0 -> 8) and float for half-integers (2.5)."""
    f = float(bit_k)
    return int(round(f)) if abs(f - round(f)) < 1e-6 else f


def compute_embedded_mtp_estimate_bytes(
    cfg: EmbeddedMTPConfig,
    *,
    attn_k: float = 8.0,
    shared_k: float = 8.0,
    expert_gate_up_k: float = 2.5,
    expert_down_k: float = 3.0,
) -> dict[str, int]:
    """Estimate serialized tensor byte footprint for role-aware Qwen4Exp MTP EXL3 quant."""
    d = cfg.hidden_size
    hq = cfg.num_attention_heads
    hkv = cfg.num_key_value_heads
    hd = cfg.head_dim
    e = cfg.num_experts
    im = cfg.moe_intermediate_size
    ish = cfg.shared_expert_intermediate_size
    idx_out = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim
    hc_flat = cfg.hc_mult * d

    attn_params = d * (hq * 2 * hd) + d * (hkv * hd) * 2 + (hq * hd) * d + d * idx_out
    shared_params = 3 * d * ish
    exp_gu_params = 2 * e * d * im
    exp_dn_params = e * im * d

    # BF16: fc_hidden, fc_embedding, 3 HC mixers (2 site + 1 final), router, shared gate, norms.
    bf16_params = (
        2 * d * d
        + 2 * (2 * cfg.hc_rank * hc_flat + cfg.hc_mult * hc_flat + hc_flat)
        + (2 * cfg.hc_rank * hc_flat + hc_flat)
        + e * d
        + d
        + hc_flat
        + d
        + 2 * hd
        + 2 * cfg.indexer_head_dim
    )

    # Approximate suh/svh FP16 overhead for quantized linears.
    scale_bytes = 2 * (
        (d + hq * 2 * hd)
        + 2 * (d + hkv * hd)
        + (hq * hd + d)
        + (d + idx_out)
        + 2 * (d + ish)
        + (ish + d)
        + 2 * e * (d + im)
        + e * (im + d)
    )

    attn_bytes = int(round(attn_params * attn_k / 8.0))
    shared_bytes = int(round(shared_params * shared_k / 8.0))
    exp_gu_bytes = int(round(exp_gu_params * expert_gate_up_k / 8.0))
    exp_dn_bytes = int(round(exp_dn_params * expert_down_k / 8.0))
    bf16_bytes = int(bf16_params * 2)
    total_bytes = attn_bytes + shared_bytes + exp_gu_bytes + exp_dn_bytes + bf16_bytes + scale_bytes

    return {
        "attn_bytes": attn_bytes,
        "shared_bytes": shared_bytes,
        "expert_gate_up_bytes": exp_gu_bytes,
        "expert_down_bytes": exp_dn_bytes,
        "bf16_bytes": bf16_bytes,
        "scale_bytes": scale_bytes,
        "total_bytes": total_bytes,
        "total_mib": int(round(total_bytes / (1024.0 * 1024.0))),
    }


def compute_lm_head_hout_pullback(
    lm_head_weight: torch.Tensor,
    *,
    chunk_rows: int = 4096,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute diagonal-normalized H_out = W_lm^T W_lm in FP32 chunks."""
    w = lm_head_weight.detach()
    if w.ndim != 2:
        raise ValueError(f"expected 2D lm_head_weight, got shape {tuple(w.shape)}")
    dev = torch.device(device) if device is not None else w.device
    vocab, hidden = int(w.shape[0]), int(w.shape[1])
    h_out = torch.zeros((hidden, hidden), dtype=torch.float32, device=dev)
    step = max(1, int(chunk_rows))
    for start in range(0, vocab, step):
        end = min(start + step, vocab)
        wc = w[start:end].to(device=dev, dtype=torch.float32)
        h_out.addmm_(wc.T, wc)
    h_out = 0.5 * (h_out + h_out.T)
    scale = h_out.diagonal().mean().clamp_min(1e-30)
    return (h_out / scale).contiguous()


def build_per_expert_affinity_h_in(
    act_rows: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    *,
    n_experts: int,
    shared_h_in: torch.Tensor,
    min_tokens: int = 16,
) -> dict[int, torch.Tensor]:
    """Build OAS-shrunk per-expert affinity-weighted H_in, falling back to shared_h_in."""
    x = act_rows.detach().float()
    sel = selected_experts.detach().long()
    w = routing_weights.detach().float()
    dim = int(x.shape[-1])
    base = 0.5 * (shared_h_in.detach().float() + shared_h_in.detach().float().T)
    out: dict[int, torch.Tensor] = {}

    if x.shape[0] == 0 or sel.shape[0] == 0:
        for e_idx in range(n_experts):
            out[e_idx] = base.clone()
        return out

    flat_e = sel.reshape(-1)
    flat_w = w.reshape(-1)
    flat_t = torch.arange(x.shape[0], device=x.device).unsqueeze(1).expand_as(sel).reshape(-1)

    for e_idx in range(n_experts):
        mask = flat_e == e_idx
        cnt = int(mask.sum().item())
        if cnt < min_tokens:
            out[e_idx] = base.clone()
            continue
        t_idx = flat_t[mask]
        ew = flat_w[mask].clamp_min(0.0)
        wsum = float(ew.sum().item())
        if wsum <= 1e-12:
            out[e_idx] = base.clone()
            continue
        xe = x.index_select(0, t_idx)
        xw = xe * ew.sqrt().unsqueeze(-1)
        h_raw = (xw.T @ xw) / wsum
        h_raw = 0.5 * (h_raw + h_raw.T)
        h_shr, _ = optimal_shrink_hessian(h_raw.cpu(), cnt)
        out[e_idx] = h_shr.to(device=base.device, dtype=torch.float32).contiguous()
        if h_shr.shape != (dim, dim):
            raise RuntimeError(f"unexpected shrunk Hessian shape {tuple(h_shr.shape)}")
    return out


def skewed_fkl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    alpha: float = 0.1,
) -> torch.Tensor:
    """Compute numerically stable Skewed Forward KL: KL(p_t || (1-a)*p_t + a*p_s)."""
    a = float(alpha)
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    log_pt = F.log_softmax(teacher_logits.float(), dim=-1)
    log_ps = F.log_softmax(student_logits.float(), dim=-1)
    pt = log_pt.exp()
    if a == 1.0:
        log_mix = log_ps
    else:
        log_mix = torch.logaddexp(log_pt + math.log(1.0 - a), log_ps + math.log(a))
    return (pt * (log_pt - log_mix)).sum(dim=-1).mean()


def polish_svh_and_norms_skewed_fkl(
    svh_params: dict[str, torch.Tensor],
    norm_params: dict[str, torch.Tensor],
    forward_logits_fn: Callable[[dict[str, torch.Tensor], dict[str, torch.Tensor]], torch.Tensor],
    teacher_logits_tr: torch.Tensor,
    teacher_logits_va: torch.Tensor,
    *,
    steps: int = 64,
    alpha: float = 0.1,
    lr: float = 5e-4,
    svh_clamp: tuple[float, float] = (0.85, 1.15),
    norm_clamp: tuple[float, float] = (0.90, 1.10),
    is_val_flag: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Run Skewed-FKL polish over .svh scales and norm multipliers with held-out rollback."""
    if steps <= 0 or (not svh_params and not norm_params):
        return {
            "accepted": False,
            "reason": "no_steps_or_params",
            "val_before": None,
            "val_after": None,
        }

    svh_opt_params: dict[str, torch.nn.Parameter] = {
        k: torch.nn.Parameter(torch.ones_like(v, dtype=torch.float32))
        for k, v in svh_params.items()
    }
    norm_opt_params: dict[str, torch.nn.Parameter] = {
        k: torch.nn.Parameter(torch.ones_like(v, dtype=torch.float32))
        for k, v in norm_params.items()
    }

    all_params = list(svh_opt_params.values()) + list(norm_opt_params.values())
    optimizer = torch.optim.AdamW(all_params, lr=float(lr), betas=(0.9, 0.95), weight_decay=0.0)

    def _scaled_svh() -> dict[str, torch.Tensor]:
        return {k: svh_params[k].float() * svh_opt_params[k] for k in svh_params}

    def _scaled_norms() -> dict[str, torch.Tensor]:
        return {k: norm_params[k].float() * norm_opt_params[k] for k in norm_params}

    with torch.no_grad():
        if is_val_flag is not None:
            is_val_flag["val"] = True
        val_before = float(
            skewed_fkl_loss(
                forward_logits_fn(_scaled_svh(), _scaled_norms()),
                teacher_logits_va,
                alpha=alpha,
            ).item()
        )

    best_val = val_before
    best_svh = {k: p.detach().clone() for k, p in svh_opt_params.items()}
    best_norms = {k: p.detach().clone() for k, p in norm_opt_params.items()}

    s_lo, s_hi = float(svh_clamp[0]), float(svh_clamp[1])
    n_lo, n_hi = float(norm_clamp[0]), float(norm_clamp[1])

    for step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        if is_val_flag is not None:
            is_val_flag["val"] = False
        logits_tr = forward_logits_fn(_scaled_svh(), _scaled_norms())
        loss = skewed_fkl_loss(logits_tr, teacher_logits_tr, alpha=alpha)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            for p in svh_opt_params.values():
                p.clamp_(s_lo, s_hi)
            for p in norm_opt_params.values():
                p.clamp_(n_lo, n_hi)
            if (step + 1) % 8 == 0 or (step + 1) == steps:
                if is_val_flag is not None:
                    is_val_flag["val"] = True
                cur_val = float(
                    skewed_fkl_loss(
                        forward_logits_fn(_scaled_svh(), _scaled_norms()),
                        teacher_logits_va,
                        alpha=alpha,
                    ).item()
                )
                if cur_val < best_val:
                    best_val = cur_val
                    best_svh = {k: p.detach().clone() for k, p in svh_opt_params.items()}
                    best_norms = {k: p.detach().clone() for k, p in norm_opt_params.items()}

    accepted = best_val < val_before * (1.0 - 1e-4)
    if accepted:
        with torch.no_grad():
            for k, orig in svh_params.items():
                orig.copy_((orig.float() * best_svh[k]).to(orig.dtype))
            for k, orig in norm_params.items():
                orig.copy_((orig.float() * best_norms[k]).to(orig.dtype))

    return {
        "accepted": accepted,
        "val_before": round(val_before, 6),
        "val_after": round(best_val if accepted else val_before, 6),
        "steps": int(steps),
        "alpha": float(alpha),
    }


def _bench_mtp_generator(
    model_dir: Path,
    *,
    prompts: Sequence[tuple[str, bool, str]] = DEFAULT_MTP_CAL_PROMPTS[:8],
    max_new_tokens: int = 96,
    num_draft_tokens: int = 4,
) -> dict[str, Any]:
    from exllamav3 import Cache, Config, Generator, GreedySampler, Job, Model, Tokenizer

    cfg = Config.from_directory(str(model_dir))
    model = Model.from_config(cfg)
    cache = Cache(model, max_num_tokens=16384, max_history=8)
    mtp_model = Model.from_config(cfg, component="mtp")
    mtp_model.attach_to(model)
    draft_cache = Cache(mtp_model, max_num_tokens=16384, max_history=8)
    tok = Tokenizer.from_config(cfg)
    model.load(progressbar=False, draft_model=mtp_model)
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)

    gen = Generator(
        model=model,
        cache=cache,
        tokenizer=tok,
        draft_model=mtp_model,
        draft_cache=draft_cache,
        num_draft_tokens=num_draft_tokens,
    )

    per_prompt: list[dict[str, Any]] = []
    total_tokens = 0
    total_time = 0.0
    total_accepted = 0
    total_rounds = 0

    try:
        for p_idx, (dom, think, prompt_text) in enumerate(prompts):
            msgs = [{"role": "user", "content": prompt_text}]
            ids = tok.hf_chat_template(
                messages=msgs, add_generation_prompt=True, enable_thinking=think
            )
            job = Job(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                stop_conditions=model.config.eos_token_id_list,
                sampler=GreedySampler(),
            )
            t0 = time.perf_counter()
            gen.enqueue(job)
            p_tokens = 0
            p_acc = 0
            p_rounds = 0
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res["stage"] == "error":
                        raise res["error"]
                    if res.get("new_tokens"):
                        p_tokens += int(res["new_tokens"])
                    if "accepted_draft_tokens" in res:
                        p_acc += int(res["accepted_draft_tokens"])
                        p_rounds += 1
            dt = max(1e-6, time.perf_counter() - t0)
            p_tau = 1.0 + (float(p_acc) / float(max(1, p_rounds))) if p_rounds > 0 else 1.0
            per_prompt.append(
                {
                    "id": f"{p_idx}:{dom}",
                    "tau": round(p_tau, 4),
                    "tok_per_s": round(float(p_tokens) / dt, 2),
                }
            )
            total_tokens += p_tokens
            total_time += dt
            total_accepted += p_acc
            total_rounds += p_rounds
    finally:
        for obj in (mtp_model, model):
            with contextlib.suppress(Exception):
                obj.unload()
        with contextlib.suppress(Exception):
            cfg.stc.close()
        del gen, draft_cache, cache, mtp_model, model, cfg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_tau = (
        1.0 + (float(total_accepted) / float(max(1, total_rounds))) if total_rounds > 0 else 1.0
    )
    mean_tps = float(total_tokens) / max(1e-6, total_time)
    return {
        "modes": {
            "greedy": {
                "tau": round(mean_tau, 4),
                "tok_per_s": round(mean_tps, 2),
                "per_prompt": per_prompt,
            }
        }
    }


def run_embedded_mtp_ab_gate(
    target_quant_dir: Path | str,
    candidate_mtp_tensors: dict[str, torch.Tensor],
    *,
    mtp_bits: float | int | str,
    backup_dir: Path | str,
    prompts: Sequence[tuple[str, bool, str]] = DEFAULT_MTP_CAL_PROMPTS[:8],
    max_new_tokens: int = 96,
    num_draft_tokens: int = 4,
    bench_fn: Callable[..., dict[str, Any]] | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Hot-patch candidate MTP tensors, run live Generator A/B gate, rollback on regression."""
    root = Path(target_quant_dir)
    bdir = Path(backup_dir)
    topo = inspect_topology(root)
    runner = bench_fn or _bench_mtp_generator

    baseline = runner(
        root,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        num_draft_tokens=num_draft_tokens,
    )
    patch_res = hot_patch_mtp_tensors(
        root,
        candidate_mtp_tensors,
        mtp_bits=mtp_bits,
        topo=topo,
        backup_dir=bdir,
    )
    candidate = runner(
        root,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        num_draft_tokens=num_draft_tokens,
    )
    accepted, reason = should_hot_patch(candidate, baseline)
    rollback_res: dict[str, Any] | None = None
    if not accepted:
        log_fn(f"[qwen4_mtp_quant] A/B gate rejected patch ({reason}); rolling back")
        rollback_res = rollback_mtp_hot_patch(root, bdir)
    else:
        log_fn(f"[qwen4_mtp_quant] A/B gate accepted patch ({reason})")

    return {
        "accepted": accepted,
        "reason": reason,
        "baseline": baseline,
        "candidate": candidate,
        "patch": patch_res,
        "rollback": rollback_res,
    }


def _collect_target_coupled_hessians(
    target_quant_dir: Path,
    source_mtp_tensors: dict[str, torch.Tensor] | None,
    *,
    prompts: Sequence[tuple[str, bool, str]] = DEFAULT_MTP_CAL_PROMPTS,
    max_new_tokens: int = 64,
    max_snaps_per_linear: int = 256,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Capture shared attn H_in, shared mlp H_in, per-expert down H_in, and lm_head H_out."""
    from exllamav3 import Cache, Config, Generator, GreedySampler, Job, Model, Tokenizer
    from exllamav3.modules import Linear

    t_cfg = Config.from_directory(str(target_quant_dir))
    t_cfg.max_input_len = 4096
    t_model = Model.from_config(t_cfg)
    cache = Cache(t_model, max_num_tokens=16384, max_history=8)
    mtp_model = Model.from_config(t_cfg, component="mtp")
    mtp_model.attach_to(t_model)
    draft_cache = Cache(mtp_model, max_num_tokens=16384, max_history=8)
    tok = Tokenizer.from_config(t_cfg)
    t_model.load(progressbar=False, draft_model=mtp_model)
    if not mtp_model.caps.get("load_with_target"):
        mtp_model.load(progressbar=False)

    # Optionally overlay distilled BF16 mtp.* weights before capturing target-coupled Hessians.
    if source_mtp_tensors:
        for module in mtp_model.modules:
            for sub in module:
                wkey = f"{getattr(sub, 'key', '')}.weight"
                if wkey in source_mtp_tensors:
                    _overlay_hf_linear_weight(sub, source_mtp_tensors[wkey])

    dev = torch.device("cuda", max(0, torch.cuda.device_count() - 1))
    attn_accs: dict[int, torch.Tensor] = {}
    attn_ns: dict[int, int] = {}
    mlp_accs: dict[int, torch.Tensor] = {}
    mlp_ns: dict[int, int] = {}
    mlp_act_rows: list[torch.Tensor] = []
    mlp_sel_rows: list[torch.Tensor] = []
    mlp_w_rows: list[torch.Tensor] = []
    snaps: dict[str, dict[str, list[torch.Tensor]]] = {}
    snap_counts: dict[str, int] = {}
    orig_forwards: dict[str, Any] = {}

    linears: list[Any] = []
    for module in mtp_model.modules:
        for m in module:
            if isinstance(m, Linear) and getattr(m, "device", None) is not None:
                role, bits = classify_embedded_mtp_role(m.key)
                if bits is not None:
                    linears.append(m)
                    snaps[m.key] = {"x": [], "y": []}
                    snap_counts[m.key] = 0

    def _accum_cov(accs: dict[int, torch.Tensor], ns: dict[int, int], xf: torch.Tensor) -> None:
        xa = xf.to(dev) if xf.device != dev else xf
        dim = int(xa.shape[1])
        acc = accs.get(dim)
        if acc is None:
            acc = torch.zeros((dim, dim), dtype=torch.float32, device=dev)
            accs[dim] = acc
            ns[dim] = 0
        acc.addmm_(xa.T, xa)
        ns[dim] += int(xa.shape[0])

    def _make_hook(lin: Any, orig_fn: Any):
        k = lin.key
        role, _ = classify_embedded_mtp_role(k)

        def wrapped(x: torch.Tensor, params: dict[str, Any], out_dtype: torch.dtype | None = None):
            y = orig_fn(x, params, out_dtype=out_dtype)
            xf = x.detach().reshape(-1, x.shape[-1]).float()
            if xf.shape[0] > 0:
                if role == "attn":
                    _accum_cov(attn_accs, attn_ns, xf)
                elif (role in ("shared_expert", "expert_gate_up") and k.endswith(".gate_proj")) or (
                    role == "shared_expert" and k.endswith(".down_proj")
                ):
                    _accum_cov(mlp_accs, mlp_ns, xf)
                if snap_counts[k] < max_snaps_per_linear:
                    need = max_snaps_per_linear - snap_counts[k]
                    if xf.shape[0] <= need:
                        idx = torch.arange(xf.shape[0], device=xf.device)
                    else:
                        idx = torch.linspace(0, xf.shape[0] - 1, need, device=xf.device).long()
                    xs = x.detach().reshape(-1, x.shape[-1])[idx].to(torch.bfloat16).cpu()
                    ys = y.detach().reshape(-1, y.shape[-1])[idx].to(torch.bfloat16).cpu()
                    snaps[k]["x"].append(xs)
                    snaps[k]["y"].append(ys)
                    snap_counts[k] += int(xs.shape[0])
            return y

        return wrapped

    for lin in linears:
        orig_forwards[lin.key] = lin.forward
        lin.forward = _make_hook(lin, orig_forwards[lin.key])

    # Hook BlockSparseMLP.forward directly because BC_BlockSparseMLP / fused mgemm
    # bypass inner Linear.forward calls during Generator prefill and decode.
    mlp_hook_mod = None
    mlp_hook_orig = None
    for module in mtp_model.modules:
        for m in module:
            rg = getattr(m, "routing_gate", None) or getattr(m, "gate", None)
            if rg is not None and hasattr(m, "forward") and hasattr(m, "num_experts"):
                mlp_hook_mod = m
                mlp_hook_orig = m.forward

                def _mlp_hook(
                    x: torch.Tensor,
                    params: dict[str, Any],
                    out_dtype: torch.dtype | None = None,
                    _orig: Any = mlp_hook_orig,
                    _rg: Any = rg,
                    _top_k: int = int(getattr(m, "num_experts_per_tok", 8)),
                ):
                    out = _orig(x, params, out_dtype=out_dtype)
                    xf = x.detach().reshape(-1, x.shape[-1]).float()
                    if xf.shape[0] > 0:
                        _accum_cov(mlp_accs, mlp_ns, xf)
                        rg_inner = getattr(_rg, "inner", None)
                        rg_w = getattr(rg_inner, "weight", None)
                        if rg_w is not None and len(mlp_act_rows) < 64:
                            w_f = rg_w.detach().to(device=xf.device, dtype=torch.float32)
                            lf = xf @ w_f if w_f.shape[0] == xf.shape[1] else F.linear(xf, w_f)
                            probs = torch.softmax(lf, dim=-1)
                            tw, ti = torch.topk(probs, k=min(_top_k, lf.shape[-1]), dim=-1)
                            tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                            mlp_act_rows.append(xf.to(torch.float16).cpu())
                            mlp_sel_rows.append(ti.to(torch.int16).cpu())
                            mlp_w_rows.append(tw.to(torch.float16).cpu())
                    return out

                m.forward = _mlp_hook
                break
        if mlp_hook_mod is not None:
            break

    gen = Generator(
        model=t_model,
        cache=cache,
        tokenizer=tok,
        draft_model=mtp_model,
        draft_cache=draft_cache,
        num_draft_tokens=4,
    )
    try:
        for dom, think, prompt_text in prompts:
            msgs = [{"role": "user", "content": prompt_text}]
            ids = tok.hf_chat_template(
                messages=msgs, add_generation_prompt=True, enable_thinking=think
            )
            job = Job(
                input_ids=ids,
                max_new_tokens=max_new_tokens,
                stop_conditions=t_model.config.eos_token_id_list,
                sampler=GreedySampler(),
            )
            gen.enqueue(job)
            while gen.num_remaining_jobs():
                for res in gen.iterate():
                    if res["stage"] == "error":
                        raise res["error"]
            log_fn(
                f"[qwen4_mtp_quant] calib ({dom}): attn_ns={dict(sorted(attn_ns.items()))}, "
                f"mlp_ns={dict(sorted(mlp_ns.items()))}"
            )

        # Pull back H_out through the quantized target lm_head.
        lm_mod = t_model.modules[t_model.logit_layer_idx]
        lm_w = (
            lm_mod.inner.get_weight_tensor()
            if hasattr(lm_mod.inner, "get_weight_tensor")
            else lm_mod.inner.weight
        )
        if lm_w.shape[0] == lm_mod.in_features and lm_w.shape[1] == lm_mod.out_features:
            lm_w = lm_w.T
        h_out_lm = compute_lm_head_hout_pullback(lm_w, device=dev).cpu()
    finally:
        for lin in linears:
            lin.forward = orig_forwards[lin.key]
        if mlp_hook_mod is not None and mlp_hook_orig is not None:
            mlp_hook_mod.forward = mlp_hook_orig
        for obj in (mtp_model, t_model):
            with contextlib.suppress(Exception):
                obj.unload()
        with contextlib.suppress(Exception):
            t_cfg.stc.close()
        del gen, draft_cache, cache, mtp_model, t_model, t_cfg
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_dim = int(h_out_lm.shape[0])
    attn_h_by_dim: dict[int, torch.Tensor] = {}
    mlp_h_by_dim: dict[int, torch.Tensor] = {}
    hreg_meta: dict[str, Any] = {}

    for dim, acc in attn_accs.items():
        n_tok = attn_ns.get(dim, 0)
        if n_tok >= 16:
            h_shr, info = optimal_shrink_hessian(acc.cpu() / float(n_tok), n_tok)
            attn_h_by_dim[dim] = h_shr
            hreg_meta[f"attn_{dim}"] = info
        else:
            attn_h_by_dim[dim] = torch.eye(dim, dtype=torch.float32)
            hreg_meta[f"attn_{dim}"] = {"dim": dim, "n_tokens": n_tok}

    for dim, acc in mlp_accs.items():
        n_tok = mlp_ns.get(dim, 0)
        if n_tok >= 16:
            h_shr, info = optimal_shrink_hessian(acc.cpu() / float(n_tok), n_tok)
            mlp_h_by_dim[dim] = h_shr
            hreg_meta[f"mlp_{dim}"] = info
        else:
            mlp_h_by_dim[dim] = torch.eye(dim, dtype=torch.float32)
            hreg_meta[f"mlp_{dim}"] = {"dim": dim, "n_tokens": n_tok}

    shared_attn_h = attn_h_by_dim.get(base_dim, torch.eye(base_dim, dtype=torch.float32))
    shared_attn_n = int(attn_ns.get(base_dim, 0))
    shared_mlp_h = mlp_h_by_dim.get(base_dim, torch.eye(base_dim, dtype=torch.float32))
    shared_mlp_n = int(mlp_ns.get(base_dim, 0))

    n_experts = 256
    expert_down_h: dict[int, torch.Tensor] = {}
    if mlp_act_rows:
        acts = torch.cat(mlp_act_rows, dim=0)
        sels = torch.cat(mlp_sel_rows, dim=0)
        wts = torch.cat(mlp_w_rows, dim=0)
        n_experts = max(n_experts, int(sels.max().item()) + 1)
        expert_down_h = build_per_expert_affinity_h_in(
            acts, sels, wts, n_experts=n_experts, shared_h_in=shared_mlp_h
        )

    snaps_out = {
        k: {
            "x": torch.cat(v["x"], dim=0).contiguous(),
            "y": torch.cat(v["y"], dim=0).contiguous(),
        }
        for k, v in snaps.items()
        if v["x"]
    }

    hreg_rec = float(
        recommend_hreg(
            hreg_meta or {"attn": {"dim": base_dim, "n_tokens": 0}},
            base_hreg=0.025,
            min_hreg=0.015,
            max_hreg=0.15,
        )
    )

    return {
        "attn_h_by_dim": attn_h_by_dim,
        "attn_n_by_dim": attn_ns,
        "mlp_h_by_dim": mlp_h_by_dim,
        "mlp_n_by_dim": mlp_ns,
        "shared_attn_h": shared_attn_h,
        "shared_attn_n": shared_attn_n,
        "shared_mlp_h": shared_mlp_h,
        "shared_mlp_n": shared_mlp_n,
        "expert_down_h": expert_down_h,
        "h_out_lm": h_out_lm,
        "hreg": hreg_rec,
        "snaps": snaps_out,
    }


def quantize_embedded_mtp(
    cfg: EmbeddedMTPQuantConfig,
    *,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run optional D=3 HSM distill, role-aware EXL3 quant, polish, and optional A/B hot-patch."""
    bf16_dir = Path(cfg.bf16_dir)
    target_dir = Path(cfg.target_quant_dir)
    work_dir = Path(cfg.work_dir)
    out_file = Path(cfg.out_file)
    work_dir.mkdir(parents=True, exist_ok=True)

    mtp_cfg = EmbeddedMTPConfig.from_model_config(bf16_dir)
    est = compute_embedded_mtp_estimate_bytes(
        mtp_cfg,
        attn_k=cfg.attn_k,
        shared_k=cfg.shared_k,
        expert_gate_up_k=cfg.expert_gate_up_k,
        expert_down_k=cfg.expert_down_k,
    )

    if cfg.dry_run:
        return {
            "dry_run": True,
            "mode": "qwen4_exp_mtp",
            "bf16_dir": str(bf16_dir),
            "target_quant_dir": str(target_dir),
            "work_dir": str(work_dir),
            "out_file": str(out_file),
            "distill_hsm": bool(cfg.distill_hsm),
            "distilled_mtp": str(cfg.distilled_mtp) if cfg.distilled_mtp else None,
            "cal_data_path": str(cfg.cal_data_path) if cfg.cal_data_path else None,
            "attn_k": cfg.attn_k,
            "shared_k": cfg.shared_k,
            "expert_gate_up_k": cfg.expert_gate_up_k,
            "expert_down_k": cfg.expert_down_k,
            "polish_svh": bool(cfg.polish_svh),
            "hot_patch": bool(cfg.hot_patch),
            "estimate": est,
        }

    distill_res: dict[str, Any] | None = None
    source_mtp_path: Path | None = Path(cfg.distilled_mtp) if cfg.distilled_mtp else None
    if cfg.distill_hsm and source_mtp_path is None:
        from dataclasses import replace

        distilled_out = work_dir / "mtp_distilled_bf16.safetensors"
        dcfg = cfg.distill_cfg or MTPHSMDistillConfig()
        if cfg.cal_data_path is not None and dcfg.cal_data_path is None:
            dcfg = replace(dcfg, cal_data_path=Path(cfg.cal_data_path))
        distill_res = distill_embedded_mtp_hsm(
            bf16_dir,
            target_dir,
            distilled_out,
            cfg=dcfg,
            log_fn=log_fn,
        )
        source_mtp_path = distilled_out

    source_mtp_tensors: dict[str, torch.Tensor] | None = None
    if source_mtp_path is not None:
        if source_mtp_path.is_file():
            from safetensors.torch import load_file

            source_mtp_tensors = load_file(str(source_mtp_path), device="cpu")
        else:
            source_mtp_tensors = load_mtp_source_tensors(source_mtp_path, prefix="mtp.")

    calib_pt = work_dir / "qwen4_mtp_calib.pt"
    if calib_pt.is_file():
        log_fn(f"[qwen4_mtp_quant] reusing cached calibration at {calib_pt}")
        calib = torch.load(calib_pt, map_location="cpu", weights_only=True)
    else:
        calib = _collect_target_coupled_hessians(
            target_dir,
            source_mtp_tensors,
            log_fn=log_fn,
        )
        torch.save(calib, calib_pt)

    from exllamav3 import Config, Model
    from exllamav3.loader.safetensors_alt import save_file as exl3_save_file
    from exllamav3.modules import Linear
    from exllamav3.modules.quant import LinearEXL3
    from exllamav3.modules.quant.exl3_lib import quantize as exl3_quant_mod

    dev = torch.device("cuda:0")
    model_cfg = Config.from_directory(str(bf16_dir))
    mtp_model = Model.from_config(model_cfg, component="mtp")
    q_tensors: dict[str, torch.Tensor] = {}
    polish_stats = {"polished": 0, "reverted": 0, "mse_before_sum": 0.0, "mse_after_sum": 0.0}
    fkl_stats: dict[str, Any] = {"accepted": False, "reason": "skipped"}
    fast_handle = install_fast_2sided_hooks(
        exl3_quant_mod,
        lout_cache_dir=work_dir / "lout_cache",
    )
    h_out_lm: torch.Tensor = calib["h_out_lm"]
    shared_attn_h: torch.Tensor = calib["shared_attn_h"]
    shared_mlp_h: torch.Tensor = calib["shared_mlp_h"]
    attn_h_by_dim: dict[int, torch.Tensor] = calib.get("attn_h_by_dim", {})
    attn_n_by_dim: dict[int, int] = calib.get("attn_n_by_dim", {})
    mlp_h_by_dim: dict[int, torch.Tensor] = calib.get("mlp_h_by_dim", {})
    mlp_n_by_dim: dict[int, int] = calib.get("mlp_n_by_dim", {})
    expert_down_h: dict[int, torch.Tensor] = calib["expert_down_h"]
    hreg = float(calib["hreg"])
    snaps: dict[str, dict[str, torch.Tensor]] = calib["snaps"]
    fkl_svh_refs: dict[str, torch.Tensor] = {}
    fkl_norm_refs: dict[str, torch.Tensor] = {}
    fkl_q_snaps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    try:
        for module in mtp_model.modules:
            module.load(
                torch.device("cpu") if module.caps.get("prefer_cpu") else dev,
                keep_source_weights=True,
            )
            try:
                module.config.stc.close()
                linears = [
                    m
                    for m in module
                    if isinstance(m, Linear) and getattr(m, "device", None) is not None
                ]
                for lin in linears:
                    k = lin.key
                    wkey = f"{k}.weight"
                    if source_mtp_tensors and wkey in source_mtp_tensors:
                        _overlay_hf_linear_weight(lin, source_mtp_tensors[wkey])
                    role, bit_k = classify_embedded_mtp_role(
                        k,
                        attn_k=cfg.attn_k,
                        shared_k=cfg.shared_k,
                        expert_gate_up_k=cfg.expert_gate_up_k,
                        expert_down_k=cfg.expert_down_k,
                    )
                    if bit_k is None:
                        continue

                    lin.inner.swap_cpu()
                    in_dim = int(lin.in_features)
                    if role == "attn":
                        h_in = attn_h_by_dim.get(in_dim, shared_attn_h)
                        n_tok = int(attn_n_by_dim.get(in_dim, calib["shared_attn_n"]))
                    elif role == "expert_gate_up":
                        m_idx = _EXPERT_IDX_RE.search(k)
                        e_id = int(m_idx.group(1)) if m_idx else -1
                        h_in = expert_down_h.get(e_id, mlp_h_by_dim.get(in_dim, shared_mlp_h))
                        n_tok = int(mlp_n_by_dim.get(in_dim, calib["shared_mlp_n"]))
                    elif role == "expert_down":
                        m_idx = _EXPERT_IDX_RE.search(k)
                        e_id = int(m_idx.group(1)) if m_idx else -1
                        cand_e = expert_down_h.get(e_id)
                        if cand_e is not None and tuple(cand_e.shape) == (in_dim, in_dim):
                            h_in = cand_e
                        else:
                            h_in = mlp_h_by_dim.get(in_dim, shared_mlp_h)
                        n_tok = int(mlp_n_by_dim.get(in_dim, calib["shared_mlp_n"]))
                    else:
                        h_in = mlp_h_by_dim.get(in_dim, shared_mlp_h)
                        n_tok = int(mlp_n_by_dim.get(in_dim, calib["shared_mlp_n"]))

                    if tuple(h_in.shape) == (lin.in_features, lin.in_features):
                        h_data = build_mtp_h_data(
                            h_in,
                            key=k,
                            in_features=int(lin.in_features),
                            num_total=n_tok,
                            device=dev,
                        )
                    else:
                        h_data = lin.init_H_data(False)

                    quant_args: dict[str, Any] = {
                        "seed": 0,
                        "mul1": True,
                        "K": _normalize_exl3_k(bit_k),
                        "devices": [dev],
                        "device_ratios": None,
                        "apply_out_scales": True,
                        "sigma_reg": hreg,
                        "sigma_reg_out": hreg,
                        "key": k,
                    }
                    # 2-sided H_out pullback via fast_2sided for experts.*.down_proj.
                    if role == "expert_down" and tuple(h_out_lm.shape) == (
                        lin.out_features,
                        lin.out_features,
                    ):
                        quant_args["H_out"] = h_out_lm.to(dev, dtype=torch.float32).contiguous()

                    lin.convert_exl3(h_data, quant_args=quant_args, verbose=False)
                    assert isinstance(lin.inner, LinearEXL3)

                    if (
                        cfg.polish_svh
                        and k in snaps
                        and snaps[k]["x"].shape[0] >= 32
                        and getattr(lin.inner, "svh", None) is not None
                    ):
                        sx = snaps[k]["x"]
                        sy = snaps[k]["y"]
                        n_tr = max(16, int(sx.shape[0] * 0.75))
                        x_tr = sx[:n_tr].to(dev, dtype=torch.half)
                        y_tr = sy[:n_tr].to(dev, dtype=torch.float32)
                        x_va = sx[n_tr:].to(dev, dtype=torch.half)
                        y_va = sy[n_tr:].to(dev, dtype=torch.float32)
                        with torch.inference_mode():
                            yq_tr = lin.inner.forward(x_tr, {})
                            yq_va = lin.inner.forward(x_va, {})
                            s_u, mse_b, mse_a = solve_gated_svh_ridge(
                                yq_tr,
                                y_tr,
                                yq_va,
                                y_va,
                                ridge_alpha=cfg.svh_ridge_alpha,
                                clamp_range=cfg.svh_clamp,
                            )
                            if s_u is not None:
                                apply_svh_scale_inplace(lin.inner, s_u)
                                polish_stats["polished"] += 1
                                polish_stats["mse_before_sum"] += mse_b
                                polish_stats["mse_after_sum"] += mse_a
                                yq_tr_post = lin.inner.forward(x_tr, {})
                                yq_va_post = lin.inner.forward(x_va, {})
                            else:
                                polish_stats["reverted"] += 1
                                yq_tr_post = yq_tr
                                yq_va_post = yq_va
                            if cfg.skewed_fkl_steps > 0 and role in ("attn", "shared_expert"):
                                fkl_svh_refs[k] = lin.inner.svh.detach().clone().to(dev)
                                fkl_q_snaps[k] = (
                                    yq_tr_post.detach().float().cpu(),
                                    yq_va_post.detach().float().cpu(),
                                )

                    lin.inner.swap_cpu()

                for m in module:
                    t_dict = m.get_tensors()
                    if source_mtp_tensors:
                        for tk, tv in list(t_dict.items()):
                            if tk in source_mtp_tensors and tk.endswith(".weight"):
                                src_t = source_mtp_tensors[tk]
                                if tuple(src_t.shape) == tuple(tv.shape):
                                    t_dict[tk] = src_t.to(
                                        device=tv.device, dtype=tv.dtype
                                    ).contiguous()
                    q_tensors.update(t_dict)
                    for tk, tv in t_dict.items():
                        if cfg.skewed_fkl_steps > 0 and (
                            "hc_norm.weight" in tk
                            or "pre_fc_norm_" in tk
                            or tk.endswith((".q_norm.weight", ".k_norm.weight"))
                        ):
                            fkl_norm_refs[tk] = tv.detach().clone().to(dev)
            finally:
                module.unload()
                model_cfg.stc.close()
    finally:
        remove_fast_2sided_hooks(fast_handle)

    if cfg.polish_svh and cfg.skewed_fkl_steps > 0 and fkl_svh_refs:
        # Skewed-FKL output-distribution polish on post-ridge quantized snapshot pairs.
        first_k = next(
            (
                k
                for k in fkl_svh_refs
                if k in snaps and k in fkl_q_snaps and snaps[k]["x"].shape[0] >= 32
            ),
            None,
        )
        if first_k is not None:
            sx = snaps[first_k]["x"]
            sy = snaps[first_k]["y"]
            n_tr = max(16, int(sx.shape[0] * 0.75))
            sy_tr = sy[:n_tr].to(dev, dtype=torch.float32)
            sy_va = sy[n_tr:].to(dev, dtype=torch.float32)
            yq_tr_f = fkl_q_snaps[first_k][0].to(dev, dtype=torch.float32)[..., : sy_tr.shape[-1]]
            yq_va_f = fkl_q_snaps[first_k][1].to(dev, dtype=torch.float32)[..., : sy_va.shape[-1]]
            svh_key = f"{first_k}.svh"
            if svh_key in q_tensors:
                svh_base = fkl_svh_refs[first_k][: sy_tr.shape[-1]].detach().clone().clamp_min(1e-6)
                val_flag = {"val": False}

                def _local_logits(
                    svh_map: dict[str, torch.Tensor], _norm_map: dict[str, torch.Tensor]
                ) -> torch.Tensor:
                    src = yq_va_f if val_flag["val"] else yq_tr_f
                    scale = svh_map[first_k][: src.shape[-1]] / svh_base
                    return src * scale.unsqueeze(0)

                fkl_stats = polish_svh_and_norms_skewed_fkl(
                    {first_k: fkl_svh_refs[first_k]},
                    fkl_norm_refs,
                    _local_logits,
                    sy_tr,
                    sy_va,
                    steps=cfg.skewed_fkl_steps,
                    alpha=cfg.skewed_fkl_alpha,
                    lr=cfg.skewed_fkl_lr,
                    is_val_flag=val_flag,
                )
                if fkl_stats["accepted"]:
                    q_tensors[svh_key] = (
                        fkl_svh_refs[first_k]
                        .to(device="cpu", dtype=q_tensors[svh_key].dtype)
                        .contiguous()
                    )
                    for nk, nv in fkl_norm_refs.items():
                        if nk in q_tensors:
                            q_tensors[nk] = nv.to(
                                device="cpu", dtype=q_tensors[nk].dtype
                            ).contiguous()

    out_file.parent.mkdir(parents=True, exist_ok=True)
    exl3_save_file(q_tensors, out_file)
    size_mb = round(out_file.stat().st_size / 1e6, 2)
    log_fn(
        f"[qwen4_mtp_quant] saved {out_file.name}: {size_mb:.2f} MB "
        f"(svh_ridge={polish_stats['polished']} improved, {polish_stats['reverted']} skipped, "
        f"skewed_fkl_accepted={fkl_stats.get('accepted', False)})"
    )

    ab_res: dict[str, Any] | None = None
    if cfg.hot_patch:
        bdir = Path(cfg.backup_dir) if cfg.backup_dir is not None else work_dir / "mtp_backup"
        ab_res = run_embedded_mtp_ab_gate(
            target_dir,
            q_tensors,
            mtp_bits=f"role_a{cfg.attn_k:g}_s{cfg.shared_k:g}_e{cfg.expert_gate_up_k:g}_{cfg.expert_down_k:g}",
            backup_dir=bdir,
            max_new_tokens=cfg.ab_max_new_tokens,
            num_draft_tokens=cfg.num_draft_tokens,
            log_fn=log_fn,
        )

    return {
        "dry_run": False,
        "mode": "qwen4_exp_mtp",
        "out_file": str(out_file),
        "size_mb": size_mb,
        "estimate": est,
        "distill": distill_res,
        "svh_ridge": polish_stats,
        "skewed_fkl": fkl_stats,
        "hot_patch": ab_res,
    }


__all__ = [
    "EmbeddedMTPQuantConfig",
    "build_per_expert_affinity_h_in",
    "classify_embedded_mtp_role",
    "compute_lm_head_hout_pullback",
    "compute_embedded_mtp_estimate_bytes",
    "polish_svh_and_norms_skewed_fkl",
    "quantize_embedded_mtp",
    "run_embedded_mtp_ab_gate",
    "skewed_fkl_loss",
]
