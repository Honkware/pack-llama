"""Recipe compilation, convert.py argv builders, resume detection, and SC cal packs."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path

import torch

from ..allocate import (
    TensorGroupSens,
    _apply_hybrid_full_attn_floor,
    default_allowed_bits,
    shrink_per_tensor_alpha,
    solve_joint_milp,
)
from ..contract import (
    CODEBOOK_LOCK,
    min_cal_seqlen,
)
from ..specs import (
    ModelTopology,
)
from .hooks import QuantJobConfig


def _format_yaml_recipe(
    entries: list[tuple[str, float]],
    *,
    head_bits: float,
    target_bpw: float | None = None,
    mtp_bits: float | None = None,
    vision_bits: int | None = None,
    comment_header: str = "",
) -> str:
    lines: list[str] = []
    if comment_header:
        for line in comment_header.splitlines():
            lines.append(f"# {line}")
    if target_bpw is not None:
        lines.append(f"target_bpw: {target_bpw:g}")
    lines.append(f"head_bits: {head_bits:g}")
    if mtp_bits is not None:
        lines.append(f"mtp_bits: {mtp_bits:g}")
    if vision_bits is not None:
        lines.append(f"vision_bits: {vision_bits}")
    lines.append("tensors:")
    for key, b in entries:
        lines.append(f'  "{key}": {b:g}')
    return "\n".join(lines) + "\n"


def _load_rfn_probe_map(
    rfn_probe: Path | str | None,
) -> tuple[float | None, dict[str, tuple[float, float, float | None]]]:
    """Load stock sc_rfn_probe.py JSON into (global_anchor_k, {tensor_key: (rfn, numel, K)})."""
    if rfn_probe is None:
        return None, {}
    p = Path(rfn_probe)
    if not p.is_file():
        return None, {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    anchor_k = raw.get("bpw") or raw.get("anchor_k")
    anchor_k_f = float(anchor_k) if anchor_k is not None else None
    out: dict[str, tuple[float, float, float | None]] = {}
    tensors = raw.get("tensors")
    if isinstance(tensors, dict):
        for k, v in tensors.items():
            if isinstance(v, dict) and v.get("rfn", 0.0) > 0:
                kv = v.get("K", v.get("k", anchor_k_f))
                out[str(k)] = (
                    float(v["rfn"]),
                    float(v.get("numel", 1.0)),
                    float(kv) if kv is not None else None,
                )
            elif isinstance(v, (int, float)) and float(v) > 0:
                out[str(k)] = (float(v), 1.0, anchor_k_f)
    elif isinstance(raw.get("results"), list):
        for r in raw["results"]:
            k = str(r.get("key", ""))
            rfn_v = float(r.get("rfn", 0.0) or 0.0)
            if k and rfn_v > 0:
                kv = r.get("K", r.get("k", anchor_k_f))
                out[k] = (
                    rfn_v,
                    float(r.get("numel", 1.0)),
                    float(kv) if kv is not None else None,
                )
    return anchor_k_f, out


def _sc_allowed_bits(target_bpw: float) -> tuple[float, ...]:
    """Widened EXL3 candidate bitrates matching EXL3-SCP headroom (2.0..8.0 at 4.0 bpw)."""
    tb = float(target_bpw)
    pool = (
        (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
        if tb <= 1.85
        else (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
    )
    lo = max(pool[0], round((tb - 2.0) * 2.0) / 2.0)
    bits = tuple(b for b in pool if lo <= b <= 8.0)
    return bits if len(bits) >= 2 else default_allowed_bits(tb)


def compile_recipe_from_sc_measure(
    sc_measure_path: Path | str,
    target_bpw: float,
    topo: ModelTopology,
    *,
    default_head_bits: int = 8,
    mtp_bits: float | None = None,
    vision_bits: float | None = None,
    bit_ratio: float = 1.0 / 1.96,
    alpha_shrinkage: float | None = None,
    rfn_probe: Path | str | None = None,
    optimize_head_bits: bool = False,
) -> tuple[str, dict[str, float]]:
    """Compile stock exllamav3 YAML recipe from sc_measure/shaped_sens JSON via pack-llama HiGHS MILP.

    Enforces QSA/DSA index_qk_proj pinned to K=8, hybrid global NoPE full-attention floors,
    MultiLinear gate/up lockstep (K_gate == K_up), GDP3 sibling coupling, uniform MoE expert
    coupling, per-tensor RFN anchors (analytical or --rfn-probe), CRN-aware Empirical-Bayes
    shrunk R-D slopes with piecewise low-bit steepening, optional joint head_bits optimization,
    and grouped `members` expansion into per-tensor overrides.
    """
    raw = json.loads(Path(sc_measure_path).read_text(encoding="utf-8"))
    results = raw.get("results", [])
    if not results:
        raise ValueError(f"no measurement results found in {sc_measure_path}")

    probe_k, probe_map = _load_rfn_probe_map(rfn_probe)

    per_tensor_raw_alpha: list[float | None] = []
    valid_alphas: list[float] = []
    any_crn = False
    max_draws = 1
    for r in results:
        if r.get("crn_levels"):
            any_crn = True
        lvls = r.get("levels", [])
        draws_here = {int(lv.get("draw", 0)) for lv in lvls}
        max_draws = max(max_draws, len(draws_here))
        raw_a: float | None = None
        if len(lvls) >= 2:
            l0, l1 = lvls[0], lvls[-1]
            if (
                l0.get("kld", 0.0) > 0
                and l1.get("kld", 0.0) > 0
                and l0.get("rfn_actual", 0.0) > 0
                and l1.get("rfn_actual", 0.0) > 0
                and l0["rfn_actual"] != l1["rfn_actual"]
            ):
                raw_a = math.log(l0["kld"] / l1["kld"]) / math.log(
                    l0["rfn_actual"] / l1["rfn_actual"]
                )
                if math.isfinite(raw_a):
                    valid_alphas.append(raw_a)
        per_tensor_raw_alpha.append(raw_a)
    median_alpha = sorted(valid_alphas)[len(valid_alphas) // 2] if valid_alphas else 2.0
    median_alpha = max(1.2, min(2.6, median_alpha))
    eff_shrink = (
        float(alpha_shrinkage)
        if alpha_shrinkage is not None
        else (0.5 if (any_crn or max_draws >= 2) else 0.90)
    )
    base_allowed = _sc_allowed_bits(target_bpw)

    gdp3_parents = {
        str(r["key"]).rsplit(".", 1)[0]
        for r in results
        if str(r["key"]).endswith(".o_gate_proj") and "." in str(r["key"])
    }
    groups: list[TensorGroupSens] = []
    members_by_key: dict[str, list[str]] = {}
    for r, raw_a in zip(results, per_tensor_raw_alpha, strict=True):
        key = str(r["key"])
        numel = int(r["numel"])
        lvls = r.get("levels", [])
        members = [str(m) for m in r.get("members", [])] if r.get("members") else []
        if members:
            members_by_key[key] = members

        alpha_t = shrink_per_tensor_alpha(raw_a, median_alpha, shrinkage=eff_shrink, lo=1.2, hi=2.6)
        alpha_low = max(alpha_t, 2.35)
        log_s = [
            math.log(lv["kld"] / (lv["rfn_actual"] ** alpha_t))
            for lv in lvls
            if lv.get("kld", 0.0) > 0 and lv.get("rfn_actual", 0.0) > 0
        ]
        sens = math.exp(sum(log_s) / len(log_s)) if log_s else 1e-9

        # Resolve per-tensor RFN anchor: explicit rfn_probe (RMS member pooling) > JSON anchor_rfn > default.
        ref_k = float(r.get("anchor_k", 3.0))
        ref_rfn = float(r.get("anchor_rfn", 0.145))
        if probe_map:
            if key in probe_map:
                pv, _, pk = probe_map[key]
                ref_rfn = pv
                if pk is not None:
                    ref_k = pk
                elif probe_k is not None:
                    ref_k = probe_k
            elif members:
                hits = [probe_map[m] for m in members if m in probe_map]
                if hits:
                    base_pk = hits[0][2] if hits[0][2] is not None else probe_k
                    if base_pk is not None:
                        ref_k = base_pk
                    num_sq = 0.0
                    den_w = 0.0
                    for rv, nw, mk in hits:
                        adj_rv = rv * (bit_ratio ** (ref_k - mk)) if mk is not None else rv
                        num_sq += (adj_rv**2) * nw
                        den_w += nw
                    if den_w > 0:
                        ref_rfn = math.sqrt(num_sq / den_w)

        is_head = r.get("qbits_key") == "head_bits" or key.endswith("lm_head")
        is_nemochonk = "nemochonk" in topo.arch.lower() or topo.activation_fn == "squared_relu"
        is_idx = (not is_nemochonk) and ("index_qk_proj" in key or "indexer" in key)
        pinned = 8.0 if (topo.has_qsa_indexer and is_idx) else None

        if pinned is not None:
            allowed: tuple[float, ...] = (pinned,)
        elif is_head:
            if optimize_head_bits:
                allowed = (4.0, 5.0, 6.0, 7.0, 8.0)
            else:
                pinned = float(default_head_bits)
                allowed = (pinned,)
        else:
            key_allowed = _apply_hybrid_full_attn_floor(key, base_allowed, float(target_bpw), topo)
            if key_allowed != base_allowed:
                allowed = key_allowed
            elif members:
                tightened = [
                    m_allowed
                    for mname in members
                    if (
                        m_allowed := _apply_hybrid_full_attn_floor(
                            mname, base_allowed, float(target_bpw), topo
                        )
                    )
                    != base_allowed
                ]
                allowed = min(tightened, key=min) if tightened else key_allowed
            else:
                allowed = key_allowed

        kl_map: dict[float, float] = {}
        for b in allowed:
            rfn_b = ref_rfn * (bit_ratio ** (b - ref_k))
            if b < 2.0 and b < ref_k:
                kl_map[b] = sens * (ref_rfn**alpha_t) * ((rfn_b / max(ref_rfn, 1e-12)) ** alpha_low)
            else:
                kl_map[b] = sens * (rfn_b**alpha_t)

        coupled: str | None = None
        parent_k, _, leaf_k = key.rpartition(".")
        if parent_k in gdp3_parents and leaf_k in ("q_proj", "k_proj", "v_proj", "o_gate_proj"):
            coupled = f"{parent_k}.gdp3_qkvg"
        elif ".experts" in key and (key.endswith(".gate_proj") or key.endswith(".up_proj")):
            coupled = key.rsplit(".", 1)[0] + ".gate_up"
        elif ".experts" in key and (key.endswith(".w1") or key.endswith(".w3")):
            coupled = key.rsplit(".", 1)[0] + ".w1_w3"
        elif key.endswith(".mlp.gate_proj") or key.endswith(".mlp.up_proj"):
            coupled = key.rsplit(".", 1)[0] + ".gate_up"

        groups.append(
            TensorGroupSens(
                name=key,
                numel=numel,
                kl_by_bits=kl_map,
                allowed_bits=allowed,
                is_head=is_head,
                pinned_bits=pinned,
                coupled_group=coupled,
            )
        )

    sol = solve_joint_milp(groups, target_bpw, default_head_bits=default_head_bits)
    entries: list[tuple[str, float]] = []
    bits_expanded: dict[str, float] = dict(sol.bits_by_group)
    for g in groups:
        if g.is_head:
            continue
        b_val = sol.bits_by_group[g.name]
        if g.name in members_by_key:
            for mname in members_by_key[g.name]:
                entries.append((mname, b_val))
                bits_expanded[mname] = b_val
        else:
            entries.append((g.name, b_val))

    yaml_text = _format_yaml_recipe(
        entries,
        head_bits=float(sol.head_bits),
        target_bpw=float(target_bpw),
        mtp_bits=mtp_bits,
        vision_bits=int(vision_bits) if vision_bits is not None else None,
        comment_header=(
            f"pack-llama v2 HiGHS MILP recipe ({topo.arch}, target={target_bpw:g} bpw, "
            f"med_alpha={median_alpha:.3f}, shrink={eff_shrink:.2f})"
        ),
    )
    return yaml_text, bits_expanded


def _snap_valid_exl3_bit(bits: float) -> int | float:
    """Snap any bitrate to the nearest valid stock exllamav3 mul1 rate (int 1-8/16, or 1.5/2.5/3.5)."""
    valid = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0)
    best = min(valid, key=lambda v: (abs(v - float(bits)), -v))
    return int(best) if best.is_integer() else best


def build_launch_recipe(
    topo: ModelTopology,
    target_bpw: float,
    *,
    head_bits: float | None = None,
    mtp_bits: float = 3.0,
    vision_bits: int = 6,
) -> str:
    """Build trait-driven stock exllamav3 YAML recipe with bitrate-calibrated structural floors."""
    hb = _snap_valid_exl3_bit(8.0 if head_bits is None else head_bits)
    base_b = _snap_valid_exl3_bit(target_bpw)
    is_nemochonk = "nemochonk" in topo.arch.lower() or topo.activation_fn == "squared_relu"
    entries: list[tuple[str, float]] = [("*", base_b)]

    if topo.has_qsa_indexer and not is_nemochonk:
        entries.append(("*.self_attn.indexer.index_qk_proj", 8.0))
        entries.append(("*.index_qk_proj", 8.0))

    if topo.is_moe:
        attn_floor = _snap_valid_exl3_bit(
            min(8.0, max(3.5 if target_bpw < 2.0 else 4.0, target_bpw + 2.0))
        )
        if target_bpw <= 1.85:
            gu_b, dn_b = 1.5, 1.5
        elif target_bpw <= 2.0:
            gu_b, dn_b = 1.5, 2.0
        elif target_bpw <= 2.6:
            gu_b, dn_b = 2.0, 2.5
        elif target_bpw <= 3.2:
            gu_b, dn_b = 2.5, 3.5
        elif target_bpw <= 4.15:
            gu_b, dn_b = 3.5, 4.0
        else:
            gu_b, dn_b = 4.0, 5.0

        if is_nemochonk:
            # NemoChonk (exllamav3 v1.7.5) uses .mixer.* (GDP + sparse MQA), .ffn.shared_w1/w2,
            # and unquantized DSAIndexer (qmap=None).
            latent_b = 6.0 if target_bpw <= 2.0 else 8.0
            entries.append(("*.mixer.*", attn_floor))
            if topo.has_shared_expert:
                entries.append(("*.ffn.shared_w1", attn_floor))
                entries.append(("*.ffn.shared_w2", attn_floor))
            entries.extend(
                [
                    ("*.ffn.routed_expert_down_proj", latent_b),
                    ("*.ffn.routed_expert_up_proj", latent_b),
                    ("*.ffn.experts.*.w1", gu_b),
                    ("*.ffn.experts.*.w2", dn_b),
                ]
            )
        else:
            entries.append(("*.self_attn.*", attn_floor))
            if topo.has_gdn_or_mamba:
                entries.extend(
                    [
                        ("*.linear_attn.in_proj_qkv", attn_floor),
                        ("*.linear_attn.in_proj_z", attn_floor),
                        ("*.linear_attn.out_proj", attn_floor),
                    ]
                )
            if topo.has_shared_expert:
                entries.append(("*.mlp.shared_expert.*", attn_floor))
            if topo.activation_fn == "squared_relu":
                entries.extend(
                    [
                        ("*.ffn.routed_expert_down_proj", 8.0),
                        ("*.ffn.routed_expert_up_proj", 8.0),
                        ("*.ffn.experts.*.w1", gu_b),
                        ("*.ffn.experts.*.w2", dn_b),
                    ]
                )
            else:
                entries.extend(
                    [
                        ("*.mlp.experts.*.gate_proj", gu_b),
                        ("*.mlp.experts.*.up_proj", gu_b),
                        ("*.mlp.experts.*.down_proj", dn_b),
                    ]
                )
    elif topo.nope_layers or topo.is_hybrid:
        slide_b = 4 if target_bpw <= 4.1 else 5
        nope_b = 5 if target_bpw <= 4.1 else 6
        # Never blindly drop MLP projections below base_b without real sc_measure KL curves
        mlp_gu = base_b
        mlp_dn = base_b
        entries.extend(
            [
                ("*.self_attn.*", slide_b),
                ("*.mlp.gate_proj", mlp_gu),
                ("*.mlp.up_proj", mlp_gu),
                ("*.mlp.down_proj", mlp_dn),
            ]
        )
        for l_idx in topo.nope_layers:
            entries.append((f"*.layers.{l_idx}.self_attn.*", nope_b))
    else:
        mlp_gu = base_b
        mlp_dn = base_b
        attn_b = _snap_valid_exl3_bit(min(8.0, target_bpw + 1.0))
        entries.extend(
            [
                ("*.self_attn.*", attn_b),
                ("*.mlp.gate_proj", mlp_gu),
                ("*.mlp.up_proj", mlp_gu),
                ("*.mlp.down_proj", mlp_dn),
            ]
        )

    return _format_yaml_recipe(
        entries,
        head_bits=hb,
        target_bpw=target_bpw,
        mtp_bits=mtp_bits if topo.has_mtp else None,
        vision_bits=vision_bits if topo.has_vision else None,
        comment_header=f"pack-llama v2 trait-driven recipe ({topo.arch}, target={target_bpw:g} bpw)",
    )


_STANDARD_CAL_MAX_TOKENS = 524288


def _resolve_effective_cal_rows(
    cal_rows: int,
    cal_cols: int,
    cal_data: Path | str | None,
    *,
    max_tokens: int = _STANDARD_CAL_MAX_TOKENS,
    log_clamp: bool = True,
) -> int:
    """Clamp bundled standard_cal_data rows so cal_rows * cal_cols stays within corpus token budget."""
    from ..calibrate import resolve_effective_cal_rows

    return resolve_effective_cal_rows(
        cal_rows, cal_cols, cal_data, max_tokens=max_tokens, log_clamp=log_clamp
    )


def build_convert_argv(cfg: QuantJobConfig, topo: ModelTopology) -> list[str]:
    """Build stock exllamav3 convert.py CLI arguments enforcing all pack-llama v2 invariants."""
    cal_cols = max(cfg.cal_cols, min_cal_seqlen(topo))
    cal_rows = _resolve_effective_cal_rows(cfg.cal_rows, cal_cols, cfg.cal_data)
    argv = [
        "-i",
        str(cfg.in_dir),
        "-w",
        str(cfg.work_dir),
        "-o",
        str(cfg.out_dir),
        "-cb",
        CODEBOOK_LOCK,
        "-ss",
        str(cfg.shard_size_mb),
        "-cr",
        str(cal_rows),
        "-cc",
        str(cal_cols),
        "-d",
        cfg.devices,
        "-eb",
        str(cfg.embed_bits),
    ]
    if cfg.no_swap:
        argv.append("--no_swap")
    if cfg.resume:
        argv.append("-r")
    if cfg.recipe_path is not None:
        if cfg.explicit_bits:
            argv.extend(["-b", f"{cfg.target_bpw:g}"])
        argv.extend(["-rcp", str(cfg.recipe_path)])
        if cfg.head_bits is not None:
            argv.extend(["-hb", f"{cfg.head_bits:g}"])
    else:
        hb = 6.0 if cfg.head_bits is None else cfg.head_bits
        argv.extend(["-b", f"{cfg.target_bpw:g}", "-hb", f"{hb:g}"])
    if topo.has_vision:
        argv.extend(["-vb", str(cfg.vision_bits)])
    if topo.has_mtp:
        argv.extend(["-mb", f"{cfg.mtp_bits:g}"])
    if cfg.ngram_file is not None:
        argv.extend(["-ngf", str(cfg.ngram_file)])
    elif cfg.ngram_bits is not None:
        argv.extend(["-ngb", str(cfg.ngram_bits)])
    if cfg.cal_data is not None:
        argv.extend(["-cd", str(cfg.cal_data)])
    if cfg.hessians_dir is not None:
        argv.extend(["-hess", str(cfg.hessians_dir), "--out_scales", str(cfg.out_scales or "auto")])
        if cfg.hessians_one_sided:
            argv.append("-h1")
        elif cfg.hessians_reg is not None:
            argv.extend(["-hreg", f"{float(cfg.hessians_reg):g}"])
    else:
        argv.extend(["--out_scales", str(cfg.out_scales or "auto")])
    if topo.is_moe and cfg.moe_affinity_eps > 0.0:
        argv.extend(["-mae", f"{cfg.moe_affinity_eps:g}", "-mar", str(cfg.moe_affinity_rows)])
    return argv


def _detect_existing_convert_ckpt(work_dir: Path) -> bool:
    """Return True if work_dir holds a resumable exllamav3 convert.py checkpoint."""
    args_path = work_dir / "args.json"
    if not args_path.is_file():
        return False
    for sub in ("ckpt", "ckpt_new", "ckpt_old"):
        job_path = work_dir / sub / "job.json"
        if not job_path.is_file():
            continue
        try:
            data = json.loads(job_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and int(data.get("next_module_idx", 0)) > 0:
                return True
        except Exception:
            continue
    return False


def _build_resume_convert_argv(cfg: QuantJobConfig) -> list[str]:
    """Build minimal convert.py -r argv so exllamav3 loads frozen args.json without override errors."""
    argv = [
        "-w",
        str(cfg.work_dir),
        "-r",
        "-d",
        cfg.devices,
        "-ss",
        str(cfg.shard_size_mb),
    ]
    if cfg.no_swap:
        argv.append("--no_swap")
    return argv


def _resolve_cached_ngram_file(
    prep_dir: Path | None, target_bpw: float, ngram_bits: int | None
) -> Path | None:
    """Look up a previously quantized Engram table in prep_dir/ngram_cache for the same K."""
    if prep_dir is None:
        return None
    k = int(ngram_bits) if ngram_bits is not None else int(round(float(target_bpw)))
    cand = Path(prep_dir) / "ngram_cache" / f"ngram_K{k}.safetensors"
    return cand if cand.is_file() and cand.stat().st_size > 0 else None


def _store_cached_ngram_file(
    out_dir: Path, prep_dir: Path | None, target_bpw: float, ngram_bits: int | None
) -> Path | None:
    """Hardlink (or copy) out_dir/ngram_embedding.safetensors into prep_dir/ngram_cache for cross-bitrate reuse."""
    if prep_dir is None:
        return None
    src = Path(out_dir) / "ngram_embedding.safetensors"
    if not src.is_file() or src.stat().st_size == 0:
        return None
    k = int(ngram_bits) if ngram_bits is not None else int(round(float(target_bpw)))
    cache_dir = Path(prep_dir) / "ngram_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"ngram_K{k}.safetensors"
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return dst
    tmp = cache_dir / f".ngram_K{k}.{os.getpid()}.tmp"
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


def _cleanup_convert_work_scratch(work_dir: Path, out_dir: Path) -> list[str]:
    """Delete dead convert.py qtensors/ and ckpt* scratch after out_dir is verified."""
    if not (out_dir / "config.json").is_file() or not any(out_dir.glob("*.safetensors")):
        return []
    removed: list[str] = []
    for sub in ("qtensors", "ckpt", "ckpt_old", "ckpt_new"):
        p = work_dir / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(sub)
    return removed


def _load_auto_cal_rows(
    in_dir: Path,
    cal_data: Path | None,
    *,
    max_rows: int = 32,
    max_cols: int = 1024,
    tokenizer_dir: Path | None = None,
) -> list[torch.Tensor]:
    """Load calibration rows from -cd safetensors (respecting optional lengths) or bundled exllamav3 corpus."""
    from ..calibrate import load_auto_cal_rows

    return load_auto_cal_rows(
        in_dir,
        cal_data,
        max_rows=max_rows,
        max_cols=max_cols,
        tokenizer_dir=tokenizer_dir,
        max_tokens=_STANDARD_CAL_MAX_TOKENS,
    )


def _build_mixed_sc_cal_pack(
    in_dir: Path,
    sc_trace_path: Path,
    out_path: Path,
    *,
    general_fraction: float = 0.15,
) -> Path:
    """Blend (1 - general_fraction) self-gen trace rows with general standard_cal_data rows."""
    frac = max(0.0, min(0.5, float(general_fraction)))
    if frac <= 0.0 or not sc_trace_path.is_file():
        return sc_trace_path
    from safetensors.torch import load_file as _st_load
    from safetensors.torch import save_file as _st_save

    sc_t = _st_load(str(sc_trace_path))
    ids = sc_t.get("input_ids")
    if ids is None:
        ids = next(iter(sc_t.values()))
    n_total, seq_len = int(ids.shape[0]), int(ids.shape[1])
    n_gen = max(1, min(n_total - 1, int(round(n_total * frac))))
    _pkg__load_auto_cal_rows = sys.modules.get("pack_llama.runner")
    _fn__load_auto_cal_rows = getattr(
        _pkg__load_auto_cal_rows, "_load_auto_cal_rows", _load_auto_cal_rows
    )
    gen_rows = _fn__load_auto_cal_rows(in_dir, None, max_rows=n_gen, max_cols=seq_len)
    if not gen_rows:
        return sc_trace_path
    padded_gen: list[torch.Tensor] = []
    gen_lens: list[int] = []
    for gr in gen_rows[:n_gen]:
        r = gr.reshape(1, -1).to(dtype=ids.dtype, device="cpu")
        if r.shape[1] < seq_len:
            pad = torch.zeros((1, seq_len - r.shape[1]), dtype=ids.dtype)
            gen_lens.append(int(r.shape[1]))
            r = torch.cat([r, pad], dim=1)
        else:
            r = r[:, :seq_len]
            gen_lens.append(seq_len)
        padded_gen.append(r)
    n_gen_eff = len(padded_gen)
    n_sc_eff = max(1, n_total - n_gen_eff)
    mix_ids = torch.cat([ids[:n_sc_eff].cpu(), *padded_gen], dim=0).contiguous()
    save_dict: dict[str, torch.Tensor] = {"input_ids": mix_ids}
    if isinstance(sc_t.get("lengths"), torch.Tensor):
        sc_lens = sc_t["lengths"][:n_sc_eff].cpu().to(torch.int64)
        g_lens_t = torch.tensor(gen_lens, dtype=torch.int64)
        save_dict["lengths"] = torch.cat([sc_lens, g_lens_t], dim=0).contiguous()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _st_save(save_dict, str(out_path))
    return out_path
