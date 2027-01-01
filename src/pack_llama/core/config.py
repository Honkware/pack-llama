"""Effort presets, YAML run-config loader/validator, strict precedence merge, and auto-emitted run config writer."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any, Literal

import yaml

from .specs import QuantJobConfig

EffortLevel = Literal["fast", "standard", "max"]
EFFORT_CHOICES: tuple[str, ...] = ("fast", "standard", "max", "high")

EFFORT_PRESETS: dict[EffortLevel, dict[str, Any]] = {
    "fast": {
        "auto_hout": False,
        "cal_rows": 128,
        "polish_mode": "off",
        "enable_sign_search": False,
        "sign_search_trials": 0,
        "kron_refit_rounds": 1,
        "use_block_kl_alloc": False,
        "polish_stage5_mode": "fast",
    },
    "standard": {
        "auto_hout": False,
        "cal_rows": 250,
        "polish_mode": "auto",
        "enable_sign_search": False,
        "sign_search_trials": 0,
        "kron_refit_rounds": 2,
        "use_block_kl_alloc": False,
        "polish_stage5_mode": "fast",
    },
    "max": {
        "auto_hout": False,
        "cal_rows": 250,
        "polish_mode": "auto",
        "enable_sign_search": True,
        "sign_search_trials": 8,
        "kron_refit_rounds": 3,
        "use_block_kl_alloc": True,
        "polish_stage5_mode": "full",
    },
}

ALLOWED_TOP_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "effort",
        "model",
        "work_dir",
        "out_dir",
        "devices",
        "bits",
        "head_bits",
        "embed_bits",
        "vision_bits",
        "mtp_bits",
        "ngram_bits",
        "ngram_file",
        "shard_size_mb",
        "prep_dir",
        "cal",
        "alloc",
        "encode",
        "polish",
        "eptp",
        "runtime",
    }
)

ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "cal": frozenset(
        {
            "rows",
            "cols",
            "data",
            "polish_val_data",
            "stock_cal",
            "feed_cold_experts",
            "harvest_dead_neurons",
            "collect_lm_head_diag",
            "hz_weighted_hin",
            "hz_weight_gamma",
            "hz_max_in_dim",
        }
    ),
    "alloc": frozenset(
        {
            "recipe",
            "hessians_dir",
            "one_sided_hout",
            "out_scales",
            "hessians_reg",
            "auto_hout",
            "probe_bpw",
            "mode",
            "hout_pr_target",
            "hout_rho_max",
            "hout_diag_cap",
        }
    ),
    "encode": frozenset(
        {
            "salience_suh",
            "sinkhorn_fisher",
            "slab_out_scales",
            "kron_refit",
            "kron_refit_rounds",
            "sign_search",
            "sign_search_trials",
            "cholesky_cache",
            "hot_first",
            "fp16_gauge_balance",
            "moe_affinity_eps",
            "sigma_reg_out_floor",
            "enable_up_down_fold",
            "enable_ssm_norm_fold",
            "enable_rms_norm_fold",
            "hz_hin_beta",
            "fastkron",
        }
    ),
    "polish": frozenset(
        {
            "mode",
            "norms",
            "ulp_snap",
            "huber_delta",
            "conf_gamma",
            "auto_polish_mix",
            "onpolicy_frac",
            "disable_onq",
            "train_data",
            "general_val",
            "max_general_regress",
            "polish_from",
            "polish_resume",
            "polish_ckpt_every",
        }
    ),
    "eptp": frozenset(
        {
            "enabled",
            "max_tensors",
            "min_kl_share",
            "zero_step",
            "clip_ratio",
            "patience",
            "use_tile_cd",
            "general_val_guard",
        }
    ),
    "runtime": frozenset(
        {"no_swap", "resume", "checkpoint_interval", "stop_after", "telemetry_jsonl"}
    ),
}

BUILT_IN_DEFAULTS: dict[str, Any] = {
    "effort": "standard",
    "model": None,
    "work_dir": None,
    "out_dir": None,
    "devices": "0",
    "bits": None,
    "head_bits": None,
    "embed_bits": 16,
    "vision_bits": 6,
    "mtp_bits": 3.0,
    "ngram_bits": None,
    "ngram_file": None,
    "shard_size_mb": 8192,
    "prep_dir": None,
    "cal_rows": 250,
    "cal_cols": 2048,
    "cal_data": None,
    "polish_val_data": None,
    "stock_cal": False,
    "feed_cold_experts": True,
    "harvest_dead_neurons": False,
    "collect_lm_head_diag": True,
    "hz_weighted_hin": False,
    "hz_weight_gamma": 0.5,
    "hz_max_in_dim": 8192,
    "recipe": None,
    "hessians_dir": None,
    "one_sided_hout": False,
    "out_scales": "auto",
    "hessians_reg": 0.10,
    "auto_hout": False,
    "probe_bpw": 2.5,
    "alloc_mode": "auto",
    "hout_pr_target": 0.05,
    "hout_rho_max": 0.95,
    "hout_diag_cap": 16.0,
    "salience_suh": False,
    "sinkhorn_fisher": False,
    "slab_out_scales": True,
    "kron_refit": True,
    "kron_refit_rounds": 2,
    "sign_search": False,
    "sign_search_trials": 0,
    "cholesky_cache": True,
    "hot_first": True,
    "fp16_gauge_balance": True,
    "moe_affinity_eps": 0.01,
    "sigma_reg_out_floor": 0.05,
    "enable_up_down_fold": False,
    "enable_ssm_norm_fold": True,
    "enable_rms_norm_fold": False,
    "hz_hin_beta": 0.5,
    "fastkron": False,
    "polish_mode": "auto",
    "polish_norms": True,
    "polish_ulp_snap": True,
    "polish_huber_delta": 0.0,
    "polish_conf_gamma": 0.0,
    "auto_polish_mix": True,
    "polish_onpolicy_frac": None,
    "disable_onq": False,
    "polish_train_data": None,
    "polish_general_val": None,
    "polish_max_general_regress": None,
    "polish_from": None,
    "polish_resume": False,
    "polish_ckpt_every": 16,
    "eptp_enabled": False,
    "eptp_max_tensors": 48,
    "eptp_min_kl_share": 0.75,
    "eptp_zero_step": False,
    "eptp_clip_ratio": 0.75,
    "eptp_patience": 8,
    "eptp_use_tile_cd": False,
    "eptp_general_val_guard": True,
    "no_swap": False,
    "checkpoint_interval": None,
    "resume": False,
    "stop_after": None,
    "telemetry_jsonl": None,
}

# Map (section, key) -> flat internal key.
_SECTION_TO_FLAT: dict[tuple[str, str], str] = {
    ("cal", "rows"): "cal_rows",
    ("cal", "cols"): "cal_cols",
    ("cal", "data"): "cal_data",
    ("cal", "polish_val_data"): "polish_val_data",
    ("cal", "stock_cal"): "stock_cal",
    ("cal", "feed_cold_experts"): "feed_cold_experts",
    ("cal", "harvest_dead_neurons"): "harvest_dead_neurons",
    ("cal", "collect_lm_head_diag"): "collect_lm_head_diag",
    ("cal", "hz_weighted_hin"): "hz_weighted_hin",
    ("cal", "hz_weight_gamma"): "hz_weight_gamma",
    ("cal", "hz_max_in_dim"): "hz_max_in_dim",
    ("alloc", "recipe"): "recipe",
    ("alloc", "hessians_dir"): "hessians_dir",
    ("alloc", "one_sided_hout"): "one_sided_hout",
    ("alloc", "out_scales"): "out_scales",
    ("alloc", "hessians_reg"): "hessians_reg",
    ("alloc", "auto_hout"): "auto_hout",
    ("alloc", "probe_bpw"): "probe_bpw",
    ("alloc", "mode"): "alloc_mode",
    ("alloc", "hout_pr_target"): "hout_pr_target",
    ("alloc", "hout_rho_max"): "hout_rho_max",
    ("alloc", "hout_diag_cap"): "hout_diag_cap",
    ("encode", "salience_suh"): "salience_suh",
    ("encode", "sinkhorn_fisher"): "sinkhorn_fisher",
    ("encode", "slab_out_scales"): "slab_out_scales",
    ("encode", "kron_refit"): "kron_refit",
    ("encode", "kron_refit_rounds"): "kron_refit_rounds",
    ("encode", "sign_search"): "sign_search",
    ("encode", "sign_search_trials"): "sign_search_trials",
    ("encode", "cholesky_cache"): "cholesky_cache",
    ("encode", "hot_first"): "hot_first",
    ("encode", "fp16_gauge_balance"): "fp16_gauge_balance",
    ("encode", "moe_affinity_eps"): "moe_affinity_eps",
    ("encode", "sigma_reg_out_floor"): "sigma_reg_out_floor",
    ("encode", "enable_up_down_fold"): "enable_up_down_fold",
    ("encode", "enable_ssm_norm_fold"): "enable_ssm_norm_fold",
    ("encode", "enable_rms_norm_fold"): "enable_rms_norm_fold",
    ("encode", "hz_hin_beta"): "hz_hin_beta",
    ("encode", "fastkron"): "fastkron",
    ("polish", "mode"): "polish_mode",
    ("polish", "norms"): "polish_norms",
    ("polish", "ulp_snap"): "polish_ulp_snap",
    ("polish", "huber_delta"): "polish_huber_delta",
    ("polish", "conf_gamma"): "polish_conf_gamma",
    ("polish", "auto_polish_mix"): "auto_polish_mix",
    ("polish", "onpolicy_frac"): "polish_onpolicy_frac",
    ("polish", "disable_onq"): "disable_onq",
    ("polish", "train_data"): "polish_train_data",
    ("polish", "general_val"): "polish_general_val",
    ("polish", "max_general_regress"): "polish_max_general_regress",
    ("polish", "polish_from"): "polish_from",
    ("polish", "polish_resume"): "polish_resume",
    ("polish", "polish_ckpt_every"): "polish_ckpt_every",
    ("eptp", "enabled"): "eptp_enabled",
    ("eptp", "max_tensors"): "eptp_max_tensors",
    ("eptp", "min_kl_share"): "eptp_min_kl_share",
    ("eptp", "zero_step"): "eptp_zero_step",
    ("eptp", "clip_ratio"): "eptp_clip_ratio",
    ("eptp", "patience"): "eptp_patience",
    ("eptp", "use_tile_cd"): "eptp_use_tile_cd",
    ("eptp", "general_val_guard"): "eptp_general_val_guard",
    ("runtime", "no_swap"): "no_swap",
    ("runtime", "checkpoint_interval"): "checkpoint_interval",
    ("runtime", "resume"): "resume",
    ("runtime", "stop_after"): "stop_after",
    ("runtime", "telemetry_jsonl"): "telemetry_jsonl",
}


def normalize_effort(value: str | None) -> EffortLevel:
    """Normalize effort level, mapping legacy alias 'high' to 'max'."""
    if value is None:
        return "standard"
    v = str(value).strip().lower()
    if v == "high":
        return "max"
    if v in ("fast", "standard", "max"):
        return v  # type: ignore[return-value]
    raise ValueError(f"Unknown effort level {value!r}; expected one of: fast, standard, max, high")


def validate_and_flatten_config(raw: Any, *, source: str = "<config>") -> dict[str, Any]:
    """Validate a YAML config mapping against the schema and return flat key-value overrides."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: expected a YAML mapping at top level")

    unknown_top = sorted(k for k in raw if k not in ALLOWED_TOP_KEYS)
    if unknown_top:
        raise ValueError(
            f"{source}: unknown config key(s): {', '.join(str(k) for k in unknown_top)}"
        )

    if "schema_version" in raw and raw["schema_version"] != 1:
        raise ValueError(
            f"{source}: unsupported schema_version={raw['schema_version']!r} (expected 1)"
        )

    flat: dict[str, Any] = {}
    for key, val in raw.items():
        if key == "schema_version":
            continue
        if key in ALLOWED_SECTION_KEYS:
            if val is None:
                continue
            if not isinstance(val, dict):
                raise ValueError(f"{source}: section '{key}' must be a mapping")
            allowed_sub = ALLOWED_SECTION_KEYS[key]
            unknown_sub = sorted(sk for sk in val if sk not in allowed_sub)
            if unknown_sub:
                raise ValueError(
                    f"{source}: unknown key(s) in '{key}': {', '.join(str(sk) for sk in unknown_sub)}"
                )
            for sk, sv in val.items():
                flat[_SECTION_TO_FLAT[(key, sk)]] = sv
        elif key == "effort":
            flat["effort"] = normalize_effort(val)
        else:
            flat[key] = val

    if "polish_mode" in flat and flat["polish_mode"] is not None:
        pm = str(flat["polish_mode"]).strip().lower()
        if pm not in ("auto", "off", "ridge", "fast", "full", "deep"):
            raise ValueError(f"{source}: invalid polish.mode={flat['polish_mode']!r}")
        flat["polish_mode"] = pm

    if "alloc_mode" in flat and flat["alloc_mode"] is not None:
        am = str(flat["alloc_mode"]).strip().lower()
        if am not in ("auto", "shaped", "probe"):
            raise ValueError(f"{source}: invalid alloc.mode={flat['alloc_mode']!r}")
        flat["alloc_mode"] = am

    if "out_scales" in flat and flat["out_scales"] is not None:
        os_mode = str(flat["out_scales"]).strip().lower()
        if os_mode not in ("auto", "yaqa", "always", "never"):
            raise ValueError(f"{source}: invalid alloc.out_scales={flat['out_scales']!r}")
        flat["out_scales"] = os_mode

    if "polish_onpolicy_frac" in flat and flat["polish_onpolicy_frac"] is not None:
        frac = float(flat["polish_onpolicy_frac"])
        if not (0.0 <= frac <= 1.0):
            raise ValueError(
                f"{source}: invalid polish.onpolicy_frac={flat['polish_onpolicy_frac']!r} (expected 0.0..1.0)"
            )
        flat["polish_onpolicy_frac"] = frac

    return flat


def load_run_config(path: Path | str) -> dict[str, Any]:
    """Load and validate a pack-llama YAML config file into flat overrides."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return validate_and_flatten_config(data, source=str(cfg_path))


def _preset_to_flat(effort: EffortLevel) -> dict[str, Any]:
    p = EFFORT_PRESETS[effort]
    return {
        "effort": effort,
        "auto_hout": bool(p["auto_hout"]),
        "cal_rows": int(p["cal_rows"]),
        "polish_mode": str(p["polish_mode"]),
        "sign_search": bool(p["enable_sign_search"]),
        "sign_search_trials": int(p["sign_search_trials"]),
        "kron_refit_rounds": int(p["kron_refit_rounds"]),
    }


def merge_config_and_cli(
    yaml_cfg: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge settings with strict precedence: defaults < effort preset < YAML config < CLI flags."""
    y_flat = dict(yaml_cfg or {})
    c_flat = {k: v for k, v in (cli_overrides or {}).items() if v is not None}

    raw_effort = c_flat.get("effort", y_flat.get("effort", BUILT_IN_DEFAULTS["effort"]))
    effort = normalize_effort(raw_effort)

    resolved = dict(BUILT_IN_DEFAULTS)
    resolved.update(_preset_to_flat(effort))
    resolved.update(y_flat)
    resolved.update(c_flat)
    resolved["effort"] = effort
    return resolved


def flat_to_nested_config(resolved: dict[str, Any]) -> dict[str, Any]:
    """Serialize resolved flat settings back into the clean 1-level YAML schema."""
    return {
        "schema_version": 1,
        "effort": resolved.get("effort", "standard"),
        "model": str(resolved["model"]) if resolved.get("model") is not None else None,
        "work_dir": str(resolved["work_dir"]) if resolved.get("work_dir") is not None else None,
        "out_dir": str(resolved["out_dir"]) if resolved.get("out_dir") is not None else None,
        "devices": str(resolved.get("devices", "0")),
        "bits": float(resolved["bits"]) if resolved.get("bits") is not None else None,
        "head_bits": (
            float(resolved["head_bits"]) if resolved.get("head_bits") is not None else None
        ),
        "embed_bits": int(resolved.get("embed_bits", 16)),
        "vision_bits": int(resolved.get("vision_bits", 6)),
        "mtp_bits": float(resolved.get("mtp_bits", 3.0)),
        "ngram_bits": (
            int(resolved["ngram_bits"]) if resolved.get("ngram_bits") is not None else None
        ),
        "ngram_file": (
            str(resolved["ngram_file"]) if resolved.get("ngram_file") is not None else None
        ),
        "shard_size_mb": int(resolved.get("shard_size_mb", 8192)),
        "prep_dir": str(resolved["prep_dir"]) if resolved.get("prep_dir") is not None else None,
        "cal": {
            "rows": int(resolved.get("cal_rows", 250)),
            "cols": int(resolved.get("cal_cols", 2048)),
            "data": str(resolved["cal_data"]) if resolved.get("cal_data") is not None else None,
            "stock_cal": bool(resolved.get("stock_cal", False)),
            "feed_cold_experts": bool(resolved.get("feed_cold_experts", True)),
            "harvest_dead_neurons": bool(resolved.get("harvest_dead_neurons", False)),
            "collect_lm_head_diag": bool(resolved.get("collect_lm_head_diag", True)),
            "hz_weighted_hin": bool(resolved.get("hz_weighted_hin", False)),
            "hz_weight_gamma": float(resolved.get("hz_weight_gamma", 0.5)),
            "hz_max_in_dim": int(resolved.get("hz_max_in_dim", 8192)),
        },
        "alloc": {
            "recipe": str(resolved["recipe"]) if resolved.get("recipe") is not None else None,
            "hessians_dir": (
                str(resolved["hessians_dir"]) if resolved.get("hessians_dir") is not None else None
            ),
            "one_sided_hout": bool(resolved.get("one_sided_hout", False)),
            "out_scales": str(resolved.get("out_scales", "auto")),
            "hessians_reg": (
                float(resolved["hessians_reg"])
                if resolved.get("hessians_reg") is not None
                else None
            ),
            "auto_hout": bool(resolved.get("auto_hout", False)),
            "probe_bpw": float(resolved.get("probe_bpw", 2.5)),
            "mode": str(resolved.get("alloc_mode", "auto")),
            "hout_pr_target": float(resolved.get("hout_pr_target", 0.05)),
            "hout_rho_max": float(resolved.get("hout_rho_max", 0.95)),
            "hout_diag_cap": float(resolved.get("hout_diag_cap", 16.0)),
        },
        "encode": {
            "salience_suh": bool(resolved.get("salience_suh", False)),
            "sinkhorn_fisher": bool(resolved.get("sinkhorn_fisher", False)),
            "slab_out_scales": bool(resolved.get("slab_out_scales", True)),
            "kron_refit": bool(resolved.get("kron_refit", True)),
            "kron_refit_rounds": int(resolved.get("kron_refit_rounds", 2)),
            "sign_search": bool(resolved.get("sign_search", False)),
            "sign_search_trials": int(resolved.get("sign_search_trials", 0)),
            "cholesky_cache": bool(resolved.get("cholesky_cache", True)),
            "hot_first": bool(resolved.get("hot_first", True)),
            "fp16_gauge_balance": bool(resolved.get("fp16_gauge_balance", True)),
            "moe_affinity_eps": float(resolved.get("moe_affinity_eps", 0.01)),
            "sigma_reg_out_floor": float(resolved.get("sigma_reg_out_floor", 0.05)),
            "enable_up_down_fold": bool(resolved.get("enable_up_down_fold", False)),
            "enable_ssm_norm_fold": bool(resolved.get("enable_ssm_norm_fold", True)),
            "enable_rms_norm_fold": bool(resolved.get("enable_rms_norm_fold", False)),
            "hz_hin_beta": float(resolved.get("hz_hin_beta", 0.5)),
            "fastkron": bool(resolved.get("fastkron", False)),
        },
        "polish": {
            "mode": str(resolved.get("polish_mode", "auto")),
            "norms": bool(resolved.get("polish_norms", True)),
            "ulp_snap": bool(resolved.get("polish_ulp_snap", True)),
            "huber_delta": float(resolved.get("polish_huber_delta", 0.0)),
            "conf_gamma": float(resolved.get("polish_conf_gamma", 0.0)),
            "auto_polish_mix": bool(resolved.get("auto_polish_mix", True)),
            **(
                {"onpolicy_frac": float(resolved["polish_onpolicy_frac"])}
                if resolved.get("polish_onpolicy_frac") is not None
                else {}
            ),
            "disable_onq": bool(resolved.get("disable_onq", False)),
            "train_data": (
                str(resolved["polish_train_data"])
                if resolved.get("polish_train_data") is not None
                else None
            ),
            "general_val": (
                str(resolved["polish_general_val"])
                if resolved.get("polish_general_val") is not None
                else None
            ),
            **(
                {"max_general_regress": float(resolved["polish_max_general_regress"])}
                if resolved.get("polish_max_general_regress") is not None
                else {}
            ),
            **(
                {"polish_from": str(resolved["polish_from"])}
                if resolved.get("polish_from") is not None
                else {}
            ),
            "polish_resume": bool(resolved.get("polish_resume", False)),
            "polish_ckpt_every": int(resolved.get("polish_ckpt_every", 16)),
        },
        "eptp": {
            "enabled": bool(resolved.get("eptp_enabled", False)),
            "max_tensors": int(resolved.get("eptp_max_tensors", 48)),
            "min_kl_share": float(resolved.get("eptp_min_kl_share", 0.75)),
            "zero_step": bool(resolved.get("eptp_zero_step", False)),
            "clip_ratio": float(resolved.get("eptp_clip_ratio", 0.75)),
            "patience": int(resolved.get("eptp_patience", 8)),
            "use_tile_cd": bool(resolved.get("eptp_use_tile_cd", False)),
            "general_val_guard": bool(resolved.get("eptp_general_val_guard", True)),
        },
        "runtime": {
            "no_swap": bool(resolved.get("no_swap", False)),
            "resume": bool(resolved.get("resume", False)),
            **(
                {"checkpoint_interval": int(resolved["checkpoint_interval"])}
                if resolved.get("checkpoint_interval") is not None
                else {}
            ),
            **(
                {"stop_after": str(resolved["stop_after"])}
                if resolved.get("stop_after") is not None
                else {}
            ),
            **(
                {"telemetry_jsonl": str(resolved["telemetry_jsonl"])}
                if resolved.get("telemetry_jsonl") is not None
                else {}
            ),
        },
    }


def format_replay_command(resolved: dict[str, Any]) -> str:
    """Build a copy-pasteable pack-llama quant command matching the resolved config."""
    parts = ["pack-llama", "quant"]
    if resolved.get("model"):
        parts.extend(["-i", str(resolved["model"])])
    if resolved.get("work_dir"):
        parts.extend(["-w", str(resolved["work_dir"])])
    if resolved.get("out_dir"):
        parts.extend(["-o", str(resolved["out_dir"])])
    if resolved.get("bits") is not None:
        parts.extend(["-b", f"{float(resolved['bits']):g}"])
    if resolved.get("head_bits") is not None:
        parts.extend(["-hb", f"{float(resolved['head_bits']):g}"])
    if resolved.get("embed_bits") is not None and int(resolved["embed_bits"]) != 16:
        parts.extend(["-eb", str(int(resolved["embed_bits"]))])
    if resolved.get("vision_bits") is not None and int(resolved["vision_bits"]) != 6:
        parts.extend(["-vb", str(int(resolved["vision_bits"]))])
    if resolved.get("mtp_bits") is not None and float(resolved["mtp_bits"]) != 3.0:
        parts.extend(["-mb", f"{float(resolved['mtp_bits']):g}"])
    if resolved.get("ngram_file"):
        parts.extend(["-ngf", str(resolved["ngram_file"])])
    elif resolved.get("ngram_bits") is not None:
        parts.extend(["-ngb", str(int(resolved["ngram_bits"]))])
    if resolved.get("recipe"):
        parts.extend(["-rcp", str(resolved["recipe"])])
    if resolved.get("cal_data"):
        parts.extend(["-cd", str(resolved["cal_data"])])
    if resolved.get("hessians_dir"):
        parts.extend(["-hess", str(resolved["hessians_dir"])])
    if resolved.get("one_sided_hout", False):
        parts.append("--one-sided-hout")
    if resolved.get("out_scales") and str(resolved["out_scales"]) != "auto":
        parts.extend(["--out-scales", str(resolved["out_scales"])])
    if resolved.get("hessians_reg") is not None and float(resolved["hessians_reg"]) != 0.10:
        parts.extend(["-hreg", f"{float(resolved['hessians_reg']):g}"])
    if resolved.get("prep_dir"):
        parts.extend(["--prep-dir", str(resolved["prep_dir"])])
    if resolved.get("effort") and resolved["effort"] != "standard":
        parts.extend(["--effort", str(resolved["effort"])])
    if resolved.get("alloc_mode") and str(resolved["alloc_mode"]) != "auto":
        parts.extend(["--alloc-mode", str(resolved["alloc_mode"])])
    if resolved.get("polish_mode") and resolved["polish_mode"] != "auto":
        parts.extend(["--polish", str(resolved["polish_mode"])])
    if not resolved.get("auto_polish_mix", True):
        parts.append("--no-auto-polish-mix")
    if not resolved.get("feed_cold_experts", True):
        parts.append("--no-feed-cold-experts")
    if resolved.get("polish_onpolicy_frac") is not None:
        parts.extend(["--polish-onpolicy-frac", f"{float(resolved['polish_onpolicy_frac']):g}"])
    if resolved.get("disable_onq", False):
        parts.append("--no-onq")
    if resolved.get("auto_hout", False):
        parts.append("--adjoint-alloc")
    parts.extend(["-d", str(resolved.get("devices", "0"))])
    return shlex.join(parts)


def resolved_job_config(
    cfg: QuantJobConfig, *, effort: str, hessians_dir: Path | str | None
) -> dict[str, Any]:
    """Flat run-config values of a finished quant job, keyed as write_run_config expects."""
    return {
        "effort": effort,
        "model": cfg.in_dir,
        "work_dir": cfg.work_dir,
        "out_dir": cfg.out_dir,
        "devices": cfg.devices,
        "bits": cfg.target_bpw,
        "head_bits": cfg.head_bits,
        "embed_bits": cfg.embed_bits,
        "vision_bits": cfg.vision_bits,
        "mtp_bits": cfg.mtp_bits,
        "ngram_bits": cfg.ngram_bits,
        "ngram_file": cfg.ngram_file,
        "shard_size_mb": cfg.shard_size_mb,
        "prep_dir": cfg.prep_dir,
        "cal_rows": cfg.cal_rows,
        "cal_cols": cfg.cal_cols,
        "cal_data": cfg.cal_data,
        "stock_cal": cfg.stock_cal,
        "feed_cold_experts": cfg.feed_cold_experts,
        "recipe": cfg.recipe_path,
        "hessians_dir": hessians_dir or cfg.hessians_dir,
        "one_sided_hout": cfg.hessians_one_sided,
        "out_scales": cfg.out_scales,
        "hessians_reg": cfg.hessians_reg,
        "auto_hout": cfg.enable_adjoint_alloc,
        "probe_bpw": cfg.probe_bpw,
        "alloc_mode": cfg.alloc_mode,
        "hout_pr_target": cfg.hout_pr_target,
        "hout_rho_max": cfg.hout_rho_max,
        "hout_diag_cap": cfg.hout_diag_cap,
        "salience_suh": cfg.enable_salience_suh,
        "sinkhorn_fisher": cfg.enable_sinkhorn_fisher,
        "slab_out_scales": cfg.enable_slab_out_scales,
        "kron_refit": cfg.enable_two_sided_refit,
        "kron_refit_rounds": cfg.kron_refit_rounds,
        "sign_search": cfg.enable_sign_search,
        "sign_search_trials": cfg.sign_search_trials,
        "cholesky_cache": cfg.enable_cholesky_cache,
        "hot_first": cfg.enable_hot_first,
        "fp16_gauge_balance": cfg.enable_fp16_gauge_balance,
        "moe_affinity_eps": cfg.moe_affinity_eps,
        "sigma_reg_out_floor": cfg.sigma_reg_out_floor,
        "enable_up_down_fold": cfg.enable_up_down_fold,
        "enable_ssm_norm_fold": cfg.enable_ssm_norm_fold,
        "enable_rms_norm_fold": cfg.enable_rms_norm_fold,
        "polish_mode": cfg.polish_mode,
        "polish_norms": cfg.polish_norms,
        "polish_ulp_snap": cfg.polish_ulp_snap,
        "polish_huber_delta": cfg.polish_huber_delta,
        "polish_conf_gamma": cfg.polish_conf_gamma,
        "auto_polish_mix": cfg.auto_polish_mix,
        "polish_onpolicy_frac": cfg.polish_onpolicy_frac,
        "disable_onq": cfg.disable_onq,
        "polish_train_data": cfg.polish_train_data,
        "polish_general_val": cfg.polish_general_val,
        "polish_max_general_regress": cfg.polish_max_general_regress,
        "polish_from": cfg.polish_from,
        "polish_resume": cfg.polish_resume,
        "polish_ckpt_every": cfg.polish_ckpt_every,
        "eptp_enabled": cfg.enable_eptp,
        "eptp_max_tensors": cfg.eptp_max_tensors,
        "eptp_min_kl_share": cfg.eptp_min_kl_share,
        "eptp_zero_step": cfg.eptp_zero_step,
        "hz_max_in_dim": cfg.hz_max_in_dim,
        "no_swap": cfg.no_swap,
        "checkpoint_interval": cfg.checkpoint_interval,
        "resume": cfg.resume,
        "stop_after": cfg.stop_after,
        "telemetry_jsonl": cfg.telemetry_jsonl,
    }


def write_run_config(
    out_dir: Path | str,
    resolved: dict[str, Any],
    *,
    receipt: dict[str, Any] | None = None,
    replay_cmd: str | None = None,
) -> Path:
    """Write out_dir/pack_llama_run.yaml with replay header and resolved settings."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg_file = out_path / "pack_llama_run.yaml"
    header_lines = [
        "# pack-llama run config (auto-generated for reproducibility)",
        f"# replay: {replay_cmd or format_replay_command(resolved)}",
    ]
    if receipt:
        summary_bits = " ".join(f"{k}={v}" for k, v in receipt.items())
        header_lines.append(f"# receipt: {summary_bits}")
    body = yaml.safe_dump(flat_to_nested_config(resolved), sort_keys=False)
    cfg_file.write_text("\n".join(header_lines) + "\n" + body, encoding="utf-8")
    return cfg_file
