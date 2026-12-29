"""Reversible 2-sided LDLQ, Hadamard, vision cache, and state residency hooks for exllamav3."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any

import torch

from ..core.sym_ops import _PackedSymHandle, pack_tril_fast, unpack_tril_fast
from ..ldlq.ribbon_2s import ribbon_ldlq_2hess
from ..ldlq.state_pool import _PinnedStateSlabPool, _should_keep_state_on_gpu
from ..ldlq.unrotate import (
    _classify_reusable_module,
    _format_bits_tag,
    _free_disk_gb,
    _hash_linears_weights_blake2b,
    _infer_reusable_mod_key,
    _lout_fingerprint,
    _reusable_fingerprint_suffix,
)
from .contract_check import env_disabled


def install_fast_2sided_hooks(
    exl3_quant_mod: Any,
    convert_mod: Any | None = None,
    *,
    ribbon_width: int = 16,
    lout_cache_dir: str | Path | None = None,
    lout_cache_min_free_gb: float = 50.0,
    vision_cache_dir: str | Path | None = None,
    refit_chunk: int = 32768,
    hout_pr_target: float = 0.05,
    hout_rho_max: float = 0.95,
    hout_diag_cap: float = 16.0,
) -> dict[str, Any]:
    """Install bit-exact 2-sided YAQA acceleration hooks onto EXL3 modules.

    Returns a handle dict that can be passed to `remove_fast_2sided_hooks`.
    """
    del hout_diag_cap
    if env_disabled("PACK_LLAMA_DISABLE_FAST_2SIDED"):
        return {
            "exl3_quant_mod": exl3_quant_mod,
            "convert_mod": convert_mod,
            "originals": {},
            "conv_originals": {},
            "unrot_cache": {},
            "pinned_pool": None,
            "gpu_state_stats": {"disabled": True},
        }
    originals: dict[str, Any] = {}
    conv_originals: dict[str, Any] = {}
    cache_root = Path(lout_cache_dir) if lout_cache_dir else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    vis_root = Path(vision_cache_dir) if vision_cache_dir else None
    if vis_root is not None:
        vis_root.mkdir(parents=True, exist_ok=True)
    min_lout_free_gb = max(0.0, float(lout_cache_min_free_gb))
    pr_target_val = max(0.0, float(hout_pr_target))
    rho_max_cfg = max(0.0, min(1.0, float(hout_rho_max)))

    # 1. Hook ldlq_2hess -> ribbon_ldlq_2hess
    if hasattr(exl3_quant_mod, "ldlq_2hess"):
        originals["ldlq_2hess"] = exl3_quant_mod.ldlq_2hess

        def _fast_ldlq_2hess(weight, L_in, L_out, quant_args, pb=None):
            return ribbon_ldlq_2hess(
                weight,
                L_in,
                L_out,
                quant_args,
                pb=pb,
                quant_mod=exl3_quant_mod,
                ribbon_width=ribbon_width,
            )

        exl3_quant_mod.ldlq_2hess = _fast_ldlq_2hess

    # 2. Hook prepare_H_out -> GPU unpack + PR-targeted convex shrinkage + keep_H=False + optional L_out disk cache
    if hasattr(exl3_quant_mod, "prepare_H_out"):
        originals["prepare_H_out"] = exl3_quant_mod.prepare_H_out

        def _fast_prepare_H_out(H_out, sv, quant_args, verbose, device):
            from ..ldlq.hessian import pr_targeted_shrink_hout

            dev = torch.device(device)
            sigma_reg_out = float(
                quant_args.get("sigma_reg_out", quant_args.get("sigma_reg", 0.025))
            )
            had_n = int(getattr(exl3_quant_mod, "had_n", 128))
            key = str(quant_args.get("key") or "")
            k_bits = float(quant_args.get("K", 0.0) or 0.0)
            if (
                pr_target_val <= 0.0
                and k_bits >= 4.0
                and ".experts." not in key
                and sigma_reg_out > 0.05
            ):
                sigma_reg_out = 0.05
            eff_rho_max = min(rho_max_cfg, 1.0 / (1.0 + max(sigma_reg_out, 0.0)))
            keep_H = bool(verbose or quant_args.get("no_refit"))

            cache_file: Path | None = None
            if cache_root is not None and key and not keep_H:
                fp = _lout_fingerprint(
                    key,
                    sv,
                    sigma_reg_out,
                    had_n,
                    h_out=H_out,
                    in_dir=quant_args.get("in_dir") or quant_args.get("model_dir"),
                    pr_target=pr_target_val,
                    rho_max=eff_rho_max,
                )
                cache_file = cache_root / f"{key}.{fp}.safetensors"
                if cache_file.is_file():
                    from safetensors import safe_open

                    try:
                        with safe_open(str(cache_file), framework="pt", device="cpu") as f:
                            packed_l = f.get_tensor("lout_tril")
                        n_dim = int(H_out.shape[0])
                        if packed_l.numel() == n_dim * (n_dim + 1) // 2:
                            L_out = unpack_tril_fast(packed_l, n_dim, dev)
                            return L_out, None
                    except (OSError, RuntimeError, ValueError):
                        cache_file.unlink(missing_ok=True)

            s = sv.flatten().to(dev, torch.float32)
            if isinstance(H_out, _PackedSymHandle):
                Ho = H_out.unpack_scaled(dev, s)
            else:
                Ho = H_out.to(dev, torch.float32)
                if Ho.data_ptr() == H_out.data_ptr():
                    Ho = Ho.clone()
                Ho *= s.unsqueeze(0)
                Ho *= s.unsqueeze(1)

            exl3_quant_mod.blockwise_preapply_had_r_(Ho, had_n)
            exl3_quant_mod.blockwise_preapply_had_l_(Ho, had_n)
            if pr_target_val > 0.0:
                Ho, _rho, _pb, _pa = pr_targeted_shrink_hout(
                    Ho, pr_target=pr_target_val, rho_max=eff_rho_max, in_place=True
                )
            else:
                Ho /= Ho.diagonal().mean().clamp_min(1e-30)
                Ho.diagonal().add_(sigma_reg_out)
            L_out, Ho_kept = exl3_quant_mod.block_ldl(
                Ho,
                16,
                quant_args,
                verbose,
                debug_info={"key": f"{key}.out", "sv": sv},
                keep_H=keep_H,
            )
            L_out.diagonal().fill_(0.0)
            L_out_dev = L_out.to(dev)
            if (
                cache_file is not None
                and not cache_file.is_file()
                and _free_disk_gb(cache_file.parent) >= min_lout_free_gb
            ):
                tmp_path = cache_file.with_name(
                    f"{cache_file.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                )
                try:
                    from safetensors.torch import save_file

                    packed_l = pack_tril_fast(L_out_dev).cpu()
                    save_file({"lout_tril": packed_l}, str(tmp_path))
                    os.replace(tmp_path, cache_file)
                except (OSError, RuntimeError, ValueError):
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            Ho_ret = Ho_kept.to(dev) if Ho_kept is not None else None
            return L_out_dev, Ho_ret

        exl3_quant_mod.prepare_H_out = _fast_prepare_H_out

    if pr_target_val > 0.0 and hasattr(exl3_quant_mod, "prepare_H_out_batch"):
        orig_prep_batch = exl3_quant_mod.prepare_H_out_batch
        originals["prepare_H_out_batch"] = orig_prep_batch

        def _fast_prepare_H_out_batch(
            H_out_list, sv_list, quant_args_list, device, *, shared_H_out: bool = False
        ):
            from ..ldlq.hessian import pr_targeted_shrink_hout

            patched_qas: list[dict[str, Any]] = []
            cached_rho0: float | None = None
            for idx, (ho, sv_t, qa) in enumerate(
                zip(H_out_list, sv_list, quant_args_list, strict=True)
            ):
                qa_copy = dict(qa)
                if isinstance(ho, torch.Tensor) and ho.ndim == 2:
                    sr_out = float(qa.get("sigma_reg_out", qa.get("sigma_reg", 0.025)))
                    eff_rm = min(rho_max_cfg, 1.0 / (1.0 + max(sr_out, 0.0)))
                    if shared_H_out and idx > 0 and cached_rho0 is not None:
                        rho_i = cached_rho0
                    else:
                        s_vec = sv_t.flatten().to(device=ho.device, dtype=torch.float32)
                        ho_s = ho.float() * s_vec.unsqueeze(0) * s_vec.unsqueeze(1)
                        _unused, rho_val, _pb, _pa = pr_targeted_shrink_hout(
                            ho_s, pr_target=pr_target_val, rho_max=eff_rm, in_place=True
                        )
                        rho_i = (
                            float(rho_val)
                            if not isinstance(rho_val, torch.Tensor)
                            else float(rho_val.item())
                        )
                        if idx == 0:
                            cached_rho0 = rho_i
                    qa_copy["sigma_reg_out"] = (1.0 - rho_i) / max(rho_i, 1e-12)
                patched_qas.append(qa_copy)
            return orig_prep_batch(
                H_out_list, sv_list, patched_qas, device, shared_H_out=shared_H_out
            )

        exl3_quant_mod.prepare_H_out_batch = _fast_prepare_H_out_batch

    # 3. Hook blockwise_preapply_had_{l,r}_ -> EXL3 ext.had_{l,r}_128, and route
    # dense preapply_had_{l,r}_ loops through blockwise_preapply_had_{l,r}_ where valid.
    ext_had_r_128 = None
    ext_had_l_128 = None
    _q_ext = getattr(exl3_quant_mod, "ext", None)
    if _q_ext is not None:
        ext_had_r_128 = getattr(_q_ext, "had_r_128", None)
        ext_had_l_128 = getattr(_q_ext, "had_l_128", None)
    if ext_had_r_128 is None or ext_had_l_128 is None:
        try:
            from exllamav3.ext import exllamav3_ext as _ext

            if ext_had_r_128 is None:
                ext_had_r_128 = getattr(_ext, "had_r_128", None)
            if ext_had_l_128 is None:
                ext_had_l_128 = getattr(_ext, "had_l_128", None)
        except Exception:  # ignore: optional exllamav3_ext hadamard kernels unavailable
            pass

    if ext_had_r_128 is not None and hasattr(exl3_quant_mod, "blockwise_preapply_had_r_"):
        originals["blockwise_preapply_had_r_"] = exl3_quant_mod.blockwise_preapply_had_r_
        orig_had_r = exl3_quant_mod.blockwise_preapply_had_r_

        def _fast_blockwise_had_r_(x: torch.Tensor, had_dim: int):
            if (
                had_dim == 128
                and x.is_cuda
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.shape[-1] % 128 == 0
            ):
                x2d = x.view(-1, x.shape[-1])
                ext_had_r_128(x2d, x2d, None, None, 1.0)
                return
            return orig_had_r(x, had_dim)

        exl3_quant_mod.blockwise_preapply_had_r_ = _fast_blockwise_had_r_

    if ext_had_l_128 is not None and hasattr(exl3_quant_mod, "blockwise_preapply_had_l_"):
        originals["blockwise_preapply_had_l_"] = exl3_quant_mod.blockwise_preapply_had_l_
        orig_had_l = exl3_quant_mod.blockwise_preapply_had_l_

        def _fast_blockwise_had_l_(x: torch.Tensor, had_dim: int):
            if (
                had_dim == 128
                and x.is_cuda
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.dim() in (2, 3)
                and x.shape[-2] % 128 == 0
            ):
                ext_had_l_128(x, x, 1.0)
                return
            return orig_had_l(x, had_dim)

        exl3_quant_mod.blockwise_preapply_had_l_ = _fast_blockwise_had_l_

    if hasattr(exl3_quant_mod, "preapply_had_l_") and hasattr(
        exl3_quant_mod, "blockwise_preapply_had_l_"
    ):
        originals["preapply_had_l_"] = exl3_quant_mod.preapply_had_l_
        orig_pre_l = exl3_quant_mod.preapply_had_l_

        def _fast_preapply_had_l_(x: torch.Tensor, had_dim: int):
            if (
                had_dim == 128
                and ext_had_l_128 is not None
                and x.is_cuda
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.dim() == 2
                and x.shape[0] % 128 == 0
            ):
                exl3_quant_mod.blockwise_preapply_had_l_(x, had_dim)
                return x
            return orig_pre_l(x, had_dim)

        exl3_quant_mod.preapply_had_l_ = _fast_preapply_had_l_

    if hasattr(exl3_quant_mod, "preapply_had_r_") and hasattr(
        exl3_quant_mod, "blockwise_preapply_had_r_"
    ):
        originals["preapply_had_r_"] = exl3_quant_mod.preapply_had_r_
        orig_pre_r = exl3_quant_mod.preapply_had_r_

        def _fast_preapply_had_r_(x: torch.Tensor, had_dim: int):
            if (
                had_dim == 128
                and ext_had_r_128 is not None
                and x.is_cuda
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.shape[-1] % 128 == 0
            ):
                exl3_quant_mod.blockwise_preapply_had_r_(x, had_dim)
                return x
            return orig_pre_r(x, had_dim)

        exl3_quant_mod.preapply_had_r_ = _fast_preapply_had_r_

    # 4. Hook original_H + unrotate_H -> cache H_orig keyed on (su, H, H._version)
    unrot_lock = threading.Lock()
    unrot_cache: dict[
        tuple[int, int, int, tuple[int, ...], int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ] = {}
    unrot_order: list[tuple[int, int, int, tuple[int, ...], int]] = []

    if hasattr(exl3_quant_mod, "unrotate_H"):
        originals["unrotate_H"] = exl3_quant_mod.unrotate_H
        orig_unrotate_H = exl3_quant_mod.unrotate_H

        def _fast_unrotate_H(H: torch.Tensor, su: torch.Tensor):
            if H.is_inference() or su.is_inference():
                return orig_unrotate_H(H, su)
            dev_idx = H.device.index if H.device.type == "cuda" else -1
            h_ver = int(getattr(H, "_version", 0))
            ckey = (id(su), id(H), h_ver, tuple(H.shape), dev_idx)
            with unrot_lock:
                entry = unrot_cache.get(ckey)
                if entry is not None and entry[0] is su and entry[1] is H:
                    return entry[2]
            res = orig_unrotate_H(H, su)
            # Strong refs to (su, H) prevent id reuse while cached.
            with unrot_lock:
                if len(unrot_order) >= 2:
                    evict = unrot_order.pop(0)
                    unrot_cache.pop(evict, None)
                unrot_cache[ckey] = (su, H, res)
                unrot_order.append(ckey)
            return res

        exl3_quant_mod.unrotate_H = _fast_unrotate_H

    if hasattr(exl3_quant_mod, "original_H"):
        originals["original_H"] = exl3_quant_mod.original_H
        orig_original_H = exl3_quant_mod.original_H

        def _fast_original_H(H_data, device, cache=False):
            return orig_original_H(H_data, device, cache=cache)

        exl3_quant_mod.original_H = _fast_original_H

    # 5. Hook refit_scales -> larger default chunk (32768) so 19968-wide gate/up cache HW
    if hasattr(exl3_quant_mod, "refit_scales"):
        originals["refit_scales"] = exl3_quant_mod.refit_scales
        orig_refit = exl3_quant_mod.refit_scales

        def _fast_refit_scales(weight, weight_q, H, su, sv, *args, **kwargs):
            if "chunk" not in kwargs and len(args) < 2:
                kwargs["chunk"] = refit_chunk
            return orig_refit(weight, weight_q, H, su, sv, *args, **kwargs)

        exl3_quant_mod.refit_scales = _fast_refit_scales

    # 6. Hook convert_mod.get_H_data -> return _PackedSymHandle for packed 1D hout
    if convert_mod is not None and hasattr(convert_mod, "get_H_data"):
        conv_originals["get_H_data"] = convert_mod.get_H_data
        orig_unpack_sym = getattr(convert_mod, "unpack_sym", None)

        def _fast_get_H_data(args, linear, capture_H, state):
            from safetensors import safe_open

            hin = hout = None
            path = (
                os.path.join(args["hessians"], linear.key + ".safetensors")
                if args.get("hessians")
                else None
            )
            if path and os.path.exists(path):
                two_sided = not args.get("hessians_one_sided")
                with safe_open(path, framework="pt", device="cpu") as f:
                    keys = set(f.keys())
                    if "hin" in keys and not state:
                        t_in = f.get_tensor("hin")
                        hin = orig_unpack_sym(t_in, linear.in_features) if orig_unpack_sym else t_in
                    if "hout" in keys and two_sided:
                        t_out = f.get_tensor("hout")
                        t_diag = f.get_tensor("hout_diag") if "hout_diag" in keys else None
                        if t_out.dim() == 1 and linear.out_features >= 2048:
                            hout = _PackedSymHandle(
                                t_out,
                                linear.out_features,
                                key=linear.key,
                                diag_1d=t_diag,
                                source_path=path,
                            )
                        else:
                            hout = (
                                orig_unpack_sym(t_out, linear.out_features)
                                if orig_unpack_sym
                                else t_out
                            )
                assert hin is None or hin.shape == (linear.in_features, linear.in_features), (
                    f"{linear.key}: hin shape"
                )
                assert hout is None or hout.shape == (linear.out_features, linear.out_features), (
                    f"{linear.key}: hout shape"
                )
            if state:
                return capture_H[linear.qmap], hout
            hd = linear.init_H_data(False)
            if hin is not None:
                hd.update({"H": hin, "H_swap_device": linear.device, "count": 1})
            elif path:
                print(f" !! No precomputed Hessian for {linear.key}, quantizing uncalibrated")
            return hd, hout

        convert_mod.get_H_data = _fast_get_H_data

    # 7. Hook convert_mod uncalibrated vision_* (vision_tower, vision_adapter, vision_projection)
    # and uncalibrated lm_head for strictly bit-exact cross-bitrate reuse across multi-rung ladders.
    if (
        vis_root is not None
        and convert_mod is not None
        and hasattr(convert_mod, "save_tensor")
        and hasattr(convert_mod, "quantize_linears_single")
        and hasattr(convert_mod, "quantize_linears_parallel")
    ):
        conv_originals["save_tensor"] = convert_mod.save_tensor
        conv_originals["quantize_linears_single"] = convert_mod.quantize_linears_single
        conv_originals["quantize_linears_parallel"] = convert_mod.quantize_linears_parallel
        orig_save_tensor = convert_mod.save_tensor
        orig_ql_single = convert_mod.quantize_linears_single
        orig_ql_parallel = convert_mod.quantize_linears_parallel
        vis_lock = threading.Lock()
        skipped_vision_files: dict[str, Path] = {}
        recorded_mod_bits: dict[str, str] = {}
        recorded_weight_fps: dict[str, str] = {}
        calibrated_mod_keys: set[str] = set()

        def _resolve_target_bits_tag(
            args: dict[str, Any],
            kind: str,
            linears: list[Any] | None = None,
            strategy: Any = None,
            mod_key: str | None = None,
        ) -> str:
            if linears and isinstance(strategy, dict):
                vals: list[float] = []
                for ln in linears:
                    lk = str(getattr(ln, "key", ""))
                    if lk in strategy:
                        vals.append(float(strategy[lk]))
                if len(vals) == len(linears):
                    uniq = sorted(set(vals))
                    if len(uniq) == 1:
                        return _format_bits_tag(uniq[0])
                    mix_str = ",".join(
                        f"{k}:{v:g}"
                        for k, v in sorted(
                            (
                                str(getattr(ln, "key", "")),
                                float(strategy[str(getattr(ln, "key", ""))]),
                            )
                            for ln in linears
                        )
                    )
                    return "mix_" + hashlib.blake2b(mix_str.encode(), digest_size=8).hexdigest()
            if mod_key:
                with vis_lock:
                    if mod_key in recorded_mod_bits:
                        return recorded_mod_bits[mod_key]
                    for rec_k, rec_b in recorded_mod_bits.items():
                        if rec_k == mod_key or rec_k.startswith(mod_key + "."):
                            return rec_b
            if kind == "head":
                return _format_bits_tag(float(args.get("head_bits", 6) or 6))
            return _format_bits_tag(float(args.get("vision_bits", 0) or 0))

        def _resolve_recorded_weight_fp(mod_key: str | None) -> str:
            if not mod_key:
                return ""
            with vis_lock:
                if mod_key in recorded_weight_fps:
                    return recorded_weight_fps[mod_key]
                for rec_k, rec_w in recorded_weight_fps.items():
                    if rec_k == mod_key or rec_k.startswith(mod_key + "."):
                        return rec_w
            return ""

        def _vision_cache_subdir(
            args: dict[str, Any],
            kind: str,
            target_bits_tag: str,
            *,
            weight_digest: str = "",
        ) -> Path:
            cb = str(args.get("codebook") or "mcg")
            os_tag = str(args.get("out_scales") or "auto")
            fp_suf = _reusable_fingerprint_suffix(args, weight_digest=weight_digest)
            if kind == "head":
                hb = _format_bits_tag(float(args.get("head_bits", 6) or 6))
                sub = vis_root / f"head_b{target_bits_tag}_hb{hb}_{cb}_{os_tag}{fp_suf}"
            else:
                vb = _format_bits_tag(float(args.get("vision_bits", 0) or 0))
                sub = vis_root / f"vis_b{target_bits_tag}_vb{vb}_{cb}_{os_tag}{fp_suf}"
            sub.mkdir(parents=True, exist_ok=True)
            return sub

        def _vision_cache_file(
            args: dict[str, Any],
            mod_key: str,
            *,
            target_bits_tag: str | None = None,
            weight_digest: str | None = None,
        ) -> Path:
            kind = _classify_reusable_module(mod_key) or "vision"
            btag = (
                target_bits_tag
                if target_bits_tag is not None
                else _resolve_target_bits_tag(args, kind, mod_key=mod_key)
            )
            wfp = (
                weight_digest if weight_digest is not None else _resolve_recorded_weight_fp(mod_key)
            )
            sub = _vision_cache_subdir(args, kind, btag, weight_digest=wfp)
            return sub / f"{mod_key}.safetensors"

        def _maybe_skip_vision(args, linears, strategy, capture_H, state):
            if not linears:
                return False
            first_key = str(getattr(linears[0], "key", ""))
            kind = _classify_reusable_module(first_key)
            if kind is None:
                return False
            if not all(
                _classify_reusable_module(str(getattr(ln, "key", ""))) == kind for ln in linears
            ):
                return False
            mod_key = _infer_reusable_mod_key(first_key, kind)
            # Strictly bit-exact guard: never reuse or cache any module quantized with live
            # calibrated rung state / capture_H (applies to BOTH vision_* and lm_head).
            if capture_H is not None or state is not None:
                with vis_lock:
                    calibrated_mod_keys.add(mod_key)
                    for ln in linears:
                        lk = str(getattr(ln, "key", ""))
                        if lk:
                            calibrated_mod_keys.add(lk)
                return False
            btag = _resolve_target_bits_tag(args, kind, linears=linears, strategy=strategy)
            wfp = _hash_linears_weights_blake2b(linears)
            with vis_lock:
                calibrated_mod_keys.discard(mod_key)
                recorded_mod_bits[mod_key] = btag
                if wfp:
                    recorded_weight_fps[mod_key] = wfp
                else:
                    recorded_weight_fps.pop(mod_key, None)
                for ln in linears:
                    lk = str(getattr(ln, "key", ""))
                    if lk:
                        calibrated_mod_keys.discard(lk)
                        recorded_mod_bits[lk] = btag
                        if wfp:
                            recorded_weight_fps[lk] = wfp
                        else:
                            recorded_weight_fps.pop(lk, None)
            sub = _vision_cache_subdir(args, kind, btag, weight_digest=wfp)
            if sub.is_dir():
                for candidate in sub.glob("*.safetensors"):
                    stem = candidate.stem
                    if all(
                        str(getattr(ln, "key", "")).startswith(stem + ".")
                        or str(getattr(ln, "key", "")) == stem
                        for ln in linears
                    ):
                        with vis_lock:
                            skipped_vision_files[f"qtensors/{stem}.safetensors"] = candidate
                        return True
            cf = sub / f"{mod_key}.safetensors"
            if cf.is_file():
                with vis_lock:
                    skipped_vision_files[f"qtensors/{mod_key}.safetensors"] = cf
                return True
            return False

        def _fast_ql_single(
            args,
            linears,
            config,
            strategy,
            idx,
            devices,
            device_ratios,
            capture_H,
            state,
            out_sens=None,
        ):
            if _maybe_skip_vision(args, linears, strategy, capture_H, state):
                return
            return orig_ql_single(
                args,
                linears,
                config,
                strategy,
                idx,
                devices,
                device_ratios,
                capture_H,
                state,
                out_sens=out_sens,
            )

        def _fast_ql_parallel(
            args,
            linears,
            config,
            strategy,
            idx,
            devices,
            device_ratios,
            capture_H,
            state,
            out_sens=None,
        ):
            if _maybe_skip_vision(args, linears, strategy, capture_H, state):
                return
            return orig_ql_parallel(
                args,
                linears,
                config,
                strategy,
                idx,
                devices,
                device_ratios,
                capture_H,
                state,
                out_sens=out_sens,
            )

        def _fast_save_tensor(tensor, filename: str, args):
            if isinstance(filename, str) and filename.startswith("qtensors/"):
                mod_key = (
                    filename[len("qtensors/") : -len(".safetensors")]
                    if filename.endswith(".safetensors")
                    else filename[len("qtensors/") :]
                )
                kind = _classify_reusable_module(mod_key)
                if kind is not None:
                    with vis_lock:
                        was_calibrated = mod_key in calibrated_mod_keys or any(
                            ck.startswith(mod_key + ".") for ck in calibrated_mod_keys
                        )
                        if was_calibrated:
                            calibrated_mod_keys.discard(mod_key)
                        cached_hit = skipped_vision_files.pop(filename, None)
                    if was_calibrated and cached_hit is None:
                        return orig_save_tensor(tensor, filename, args)
                    dst = os.path.join(args["work_dir"], filename)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    cf = cached_hit if cached_hit is not None else _vision_cache_file(args, mod_key)
                    if cached_hit is not None and cf.is_file():
                        tmp_dst = f"{dst}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
                        try:
                            shutil.copy2(cf, tmp_dst)
                            os.replace(tmp_dst, dst)
                        except Exception:
                            if os.path.exists(tmp_dst):
                                os.unlink(tmp_dst)
                            raise
                        return
                    res = orig_save_tensor(tensor, filename, args)
                    if not cf.is_file() and os.path.isfile(dst):
                        tmp_cf = cf.with_name(f"{cf.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
                        try:
                            shutil.copy2(dst, tmp_cf)
                            os.replace(tmp_cf, cf)
                        except Exception:
                            if tmp_cf.exists():
                                tmp_cf.unlink(missing_ok=True)
                    return res
            return orig_save_tensor(tensor, filename, args)

        convert_mod.quantize_linears_single = _fast_ql_single
        convert_mod.quantize_linears_parallel = _fast_ql_parallel
        convert_mod.save_tensor = _fast_save_tensor

    # 8. Hook convert_mod.store_state + clear_temp_buffers to keep calibration `state`
    # GPU-resident when free VRAM > state_bytes + 24 GiB (auto-fallback to contiguous
    # pinned CPU slab pool when low VRAM or PACK_LLAMA_NO_GPU_STATE=1).
    pinned_pool = _PinnedStateSlabPool(pin_memory=True)
    gpu_state_stats: dict[str, Any] = {
        "active": False,
        "gpu_hits": 0,
        "cpu_fallbacks": 0,
        "skipped_clears": 0,
        "ran_clears": 0,
        "state_bytes_est": 0,
        "gpu_state_bytes": 0,
    }
    state_lock = threading.RLock()
    slot_ids: dict[int, int] = {}
    gpu_alloc_bytes: dict[int, int] = {}
    slot_tracked: set[int] = set()
    gpu_tracked: set[int] = set()
    next_slot_id = 0

    def _track_slot(t: torch.Tensor) -> int:
        nonlocal next_slot_id
        tid = id(t)
        if tid not in slot_ids:
            slot_ids[tid] = next_slot_id
            next_slot_id += 1
        if tid not in slot_tracked:
            slot_tracked.add(tid)

            def _drop_slot(key: int = tid) -> None:
                with state_lock:
                    slot_ids.pop(key, None)
                    slot_tracked.discard(key)

            with contextlib.suppress(TypeError):
                weakref.finalize(t, _drop_slot)
        return slot_ids[tid]

    def _track_gpu_alloc(t: torch.Tensor, nbytes: int) -> None:
        tid = id(t)
        gpu_alloc_bytes[tid] = int(nbytes)
        if tid not in gpu_tracked:
            gpu_tracked.add(tid)

            def _drop_gpu(key: int = tid) -> None:
                with state_lock:
                    gpu_alloc_bytes.pop(key, None)
                    gpu_tracked.discard(key)
                    gpu_state_stats["gpu_state_bytes"] = sum(gpu_alloc_bytes.values())

            with contextlib.suppress(TypeError):
                weakref.finalize(t, _drop_gpu)

    if convert_mod is not None and hasattr(convert_mod, "store_state"):
        conv_originals["store_state"] = convert_mod.store_state

        def _fast_store_state(rs: torch.Tensor, dst: torch.Tensor | None = None) -> torch.Tensor:
            st_dt = getattr(convert_mod, "state_dtype", None)
            if st_dt is not None and rs.is_floating_point() and rs.dim() == 4 and rs.dtype != st_dt:
                rs = rs.to(st_dt)
            rs_bytes = int(rs.numel() * rs.element_size())
            with state_lock:
                mapped_slot: int | None = _track_slot(dst) if dst is not None else None
                cum_gpu_bytes = sum(gpu_alloc_bytes.values())
                gpu_state_stats["gpu_state_bytes"] = cum_gpu_bytes
                dst_already_gpu = (
                    dst is not None
                    and dst.is_cuda
                    and dst.device == rs.device
                    and dst.shape == rs.shape
                    and dst.dtype == rs.dtype
                    and dst.is_contiguous()
                )
                est_bytes = cum_gpu_bytes if dst_already_gpu else (cum_gpu_bytes + rs_bytes)
                gpu_state_stats["state_bytes_est"] = max(
                    int(gpu_state_stats["state_bytes_est"]), est_bytes
                )

            # Reuse already-allocated matching GPU dst without double-counting its bytes.
            need_bytes = 0 if (dst_already_gpu and rs.is_cuda) else est_bytes

            if rs.is_cuda and _should_keep_state_on_gpu(need_bytes, rs.device):
                try:
                    if dst_already_gpu and dst is not None:
                        dst.copy_(rs)
                        out_gpu = dst
                    else:
                        out_gpu = rs.detach().clone()
                    with state_lock:
                        gpu_state_stats["active"] = True
                        gpu_state_stats["gpu_hits"] += 1
                        _track_gpu_alloc(out_gpu, rs_bytes)
                        gpu_state_stats["gpu_state_bytes"] = sum(gpu_alloc_bytes.values())
                    return out_gpu
                except torch.cuda.OutOfMemoryError:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # Low VRAM or PACK_LLAMA_NO_GPU_STATE=1: copy into contiguous pinned CPU pool.
            with state_lock:
                gpu_state_stats["cpu_fallbacks"] += 1
                if (
                    dst is not None
                    and dst.device.type == "cpu"
                    and dst.shape == rs.shape
                    and dst.dtype == rs.dtype
                    and dst.is_contiguous()
                ):
                    dst.copy_(rs)
                    return dst
                return pinned_pool.copy_to_cpu(rs, slot_key=mapped_slot)

        convert_mod.store_state = _fast_store_state

    if convert_mod is not None and hasattr(convert_mod, "clear_temp_buffers"):
        conv_originals["clear_temp_buffers"] = convert_mod.clear_temp_buffers
        orig_conv_clear = convert_mod.clear_temp_buffers

        def _fast_conv_clear_temp_buffers() -> None:
            with state_lock:
                is_active = bool(gpu_state_stats["active"])
            if is_active and _should_keep_state_on_gpu(0):
                with state_lock:
                    gpu_state_stats["skipped_clears"] += 1
                return
            with state_lock:
                gpu_state_stats["ran_clears"] += 1
            return orig_conv_clear()

        convert_mod.clear_temp_buffers = _fast_conv_clear_temp_buffers

    return {
        "exl3_quant_mod": exl3_quant_mod,
        "convert_mod": convert_mod,
        "originals": originals,
        "conv_originals": conv_originals,
        "unrot_cache": unrot_cache,
        "pinned_pool": pinned_pool,
        "gpu_state_stats": gpu_state_stats,
    }


def remove_fast_2sided_hooks(handle: dict[str, Any]) -> None:
    """Restore original EXL3 functions patched by `install_fast_2sided_hooks`."""
    qmod = handle.get("exl3_quant_mod")
    if qmod is not None:
        for name, fn in handle.get("originals", {}).items():
            setattr(qmod, name, fn)
    cmod = handle.get("convert_mod")
    if cmod is not None:
        for name, fn in handle.get("conv_originals", {}).items():
            setattr(cmod, name, fn)
    uc = handle.get("unrot_cache")
    if isinstance(uc, dict):
        uc.clear()
    pool = handle.get("pinned_pool")
    if pool is not None and hasattr(pool, "clear"):
        pool.clear()


__all__ = ["install_fast_2sided_hooks", "remove_fast_2sided_hooks"]
