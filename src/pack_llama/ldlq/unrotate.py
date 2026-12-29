"""Tile quantization into reusable buffers and content-addressed L_out/vision fingerprints."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import torch

from ..core.sym_ops import _HAS_TRITON, tl, triton


def _quantize_tiles_into(
    tiles: torch.Tensor,
    quant_args: dict[str, Any],
    quant_w_buf: torch.Tensor,
    quant_i_buf: torch.Tensor,
    quant_mod: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tiles reusing pre-allocated `quant_w_buf`/`quant_i_buf` when single-GPU ext is ready."""
    t_cnt = int(tiles.shape[0])
    devices = quant_args.get("devices")
    ext = getattr(quant_mod, "ext", None)
    if (
        ext is not None
        and tiles.is_cuda
        and tiles.shape[1] == 256
        and tiles.dtype == torch.float32
        and isinstance(devices, (list, tuple))
        and len(devices) == 1
        and hasattr(ext, "quantize_tiles")
        and hasattr(quant_mod, "get_temp_buffers")
        and hasattr(quant_mod, "quant_codebook")
        and hasattr(quant_mod, "frac_k")
        and quant_w_buf.shape[0] >= t_cnt
        and quant_i_buf.shape[0] >= t_cnt
    ):
        tiles_c = tiles.contiguous()
        qw_v = quant_w_buf[:t_cnt]
        qi_v = quant_i_buf[:t_cnt]
        fk = quant_mod.frac_k(quant_args["K"])
        if (
            fk is not None
            and hasattr(ext, "quantize_tiles_frac")
            and hasattr(quant_mod, "get_temp_buffers_frac")
        ):
            ka, mask = fk
            temp_costs, temp_edges = quant_mod.get_temp_buffers_frac(tiles_c.device, ka)
            ext.quantize_tiles_frac(tiles_c, qw_v, qi_v, temp_costs, temp_edges, ka, mask)
            return qw_v, qi_v
        k_val = quant_args["K"]
        mcg, mul1 = quant_mod.quant_codebook(quant_args)
        cb = 2 if mul1 else (1 if mcg else 0)
        temp_costs, temp_edges = quant_mod.get_temp_buffers(tiles_c.device, k_val, 256, cb)
        ext.quantize_tiles(tiles_c, qw_v, qi_v, temp_costs, temp_edges, k_val, mcg, mul1)
        return qw_v, qi_v
    return quant_mod.quantize_tiles_multigpu(tiles, quant_args)


def _hash_tensor_blake2b(h: Any, t: torch.Tensor) -> None:
    """Hash exact full contiguous raw bytes of `t` into a blake2b hasher without float loss."""
    h.update(f"|t:{tuple(t.shape)}:{t.dtype}|".encode())
    raw = t.detach().cpu().contiguous()
    if raw.numel() == 0:
        return
    arr = raw.view(torch.uint8).numpy()
    h.update(memoryview(arr))


def _lout_fingerprint(
    key: str,
    sv: torch.Tensor,
    sigma_reg_out: float,
    had_n: int,
    h_out: Any = None,
    *,
    in_dir: str | Path | None = None,
    pr_target: float = 0.0,
    rho_max: float = 1.0,
) -> str:
    """Collision-free blake2b fingerprint of `(key, sigma_reg_out, pr_target, rho_max, had_n, in_dir, sv, H_out)`."""
    h = hashlib.blake2b(digest_size=16)
    h.update(key.encode())
    h.update(f"|{sigma_reg_out:.12g}|{had_n}|".encode())
    if pr_target > 0.0 or rho_max < 1.0:
        h.update(f"pr:{pr_target:.8g}:{rho_max:.8g}|".encode())
    if in_dir:
        try:
            h.update(str(Path(in_dir).resolve()).encode())
        except OSError:
            h.update(str(in_dir).encode())
    h.update(b"|sv|")
    _hash_tensor_blake2b(h, sv.detach().flatten().to(torch.float32))
    if h_out is not None:
        shape = tuple(int(x) for x in getattr(h_out, "shape", ()))
        h.update(f"|hout:{shape}|".encode())
        src_path = getattr(h_out, "source_path", None)
        if src_path:
            try:
                p_res = Path(src_path).resolve()
                st = p_res.stat()
                h.update(f"|src:{p_res}:{st.st_size}:{st.st_mtime_ns}|".encode())
            except OSError:
                h.update(f"|src:{src_path}|".encode())
        if isinstance(h_out, torch.Tensor):
            _hash_tensor_blake2b(h, h_out)
        else:
            packed_t = getattr(h_out, "packed_1d", None)
            if isinstance(packed_t, torch.Tensor):
                h.update(b"|packed|")
                _hash_tensor_blake2b(h, packed_t)
            else:
                diag_t = getattr(h_out, "_diag_cache", None)
                if isinstance(diag_t, torch.Tensor):
                    h.update(b"|diag|")
                    _hash_tensor_blake2b(h, diag_t)
            diag_scale = getattr(h_out, "_diag_scale", None)
            if isinstance(diag_scale, torch.Tensor):
                h.update(b"|ds|")
                _hash_tensor_blake2b(h, diag_scale)
    return h.hexdigest()[:16]


def _free_disk_gb(path: Path) -> float:
    """Return available disk space in GB for `path` (walking up to nearest existing parent)."""
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free / 1e9


def _classify_reusable_module(key: str) -> str | None:
    """Return 'head' for lm_head, 'vision' for vision_*/vision_adapter/vision_projection, else None."""
    low = key.strip().lower()
    if not low:
        return None
    if (
        low == "lm_head"
        or low.startswith("lm_head.")
        or ".lm_head." in low
        or low.endswith(".lm_head")
    ):
        return "head"
    if (
        "vision_adapter" in low
        or "vision_projection" in low
        or "vision_" in low
        or "multi_modal_projector" in low
    ):
        return "vision"
    return None


def _infer_reusable_mod_key(first_key: str, kind: str) -> str:
    """Infer EXL3 qtensors module key from a linear key."""
    if kind == "head":
        return first_key
    parts = first_key.split(".")
    if "layers" in parts:
        li = parts.index("layers")
        if li + 1 < len(parts):
            return ".".join(parts[: li + 2])
    if (
        len(parts) <= 1
        or first_key.endswith("vision_adapter")
        or first_key.endswith("vision_projection")
    ):
        return first_key
    return ".".join(parts[:-1])


def _format_bits_tag(val: float) -> str:
    return f"{float(val):g}"


def _extract_linear_weight_tensor(ln: Any) -> torch.Tensor | None:
    """Best-effort extraction of the unquantized weight tensor from a linear or mock object."""
    inner = getattr(ln, "inner", None)
    for obj in (inner, ln):
        if obj is None:
            continue
        w = getattr(obj, "weight", None)
        if isinstance(w, torch.Tensor) and not getattr(w, "is_meta", False):
            return w
        getter = getattr(obj, "get_weight_tensor", None)
        if callable(getter):
            try:
                wt = getter()
                if isinstance(wt, torch.Tensor) and not getattr(wt, "is_meta", False):
                    return wt
            except Exception:  # ignore: best-effort weight lookup across wrapper shapes
                pass
    return None


def _hash_linears_weights_blake2b(linears: list[Any] | None) -> str:
    """Return a blake2b hex digest over all available linear weight tensors, or '' if none."""
    if not linears:
        return ""
    h = hashlib.blake2b(digest_size=16)
    found = 0
    for ln in sorted(linears, key=lambda x: str(getattr(x, "key", ""))):
        w = _extract_linear_weight_tensor(ln)
        if w is None:
            continue
        h.update(str(getattr(ln, "key", "")).encode())
        _hash_tensor_blake2b(h, w)
        found += 1
    return h.hexdigest() if found > 0 else ""


def _reusable_fingerprint_suffix(args: dict[str, Any], *, weight_digest: str = "") -> str:
    """Collision-free blake2b suffix covering model/cal/hess/reg args and optional weight digest."""
    fp_raw = args.get("cache_fingerprint")
    in_dir = args.get("in_dir") or args.get("model_dir")
    cal_data = args.get("cal_data") or args.get("cal_filename")
    hess_dir = args.get("hess_dir") or args.get("hessians")
    sigma_reg = args.get("sigma_reg")
    hreg = args.get("hreg") if args.get("hreg") is not None else args.get("sigma_reg_out")
    if (
        not fp_raw
        and not in_dir
        and not cal_data
        and not hess_dir
        and sigma_reg is None
        and hreg is None
        and not weight_digest
    ):
        return ""
    h = hashlib.blake2b(digest_size=16)

    def _add_path(tag: str, val: Any) -> None:
        h.update(f"|{tag}:".encode())
        if not val:
            return
        try:
            h.update(str(Path(val).resolve()).encode())
        except OSError:
            h.update(str(val).encode())

    if fp_raw:
        h.update(f"cfp:{fp_raw}".encode())
    _add_path("in", in_dir)
    _add_path("cal", cal_data)
    _add_path("hess", hess_dir)
    if sigma_reg is not None:
        h.update(f"|sreg:{float(sigma_reg):.12g}".encode())
    if hreg is not None:
        h.update(f"|hreg:{float(hreg):.12g}".encode())
    if weight_digest:
        h.update(f"|w:{weight_digest}".encode())
    return f"_fp{h.hexdigest()[:16]}"


if _HAS_TRITON:

    @triton.jit
    def _triton_antidiag_gather_perm(
        W_ptr,
        F_ptr,
        FB_ptr,
        perm_ptr,
        out_ptr,
        a_min,
        s,
        size_n,
        HAS_FB: tl.constexpr,
    ):
        """Fused anti-diagonal gather + add (+ optional intra-ribbon fb) + permute into (T, 256)."""
        pid = tl.cast(tl.program_id(0), tl.int64)
        offs = tl.arange(0, 256)
        offs64 = offs.to(tl.int64)
        p = tl.load(perm_ptr + offs).to(tl.int64)
        r = p >> 4
        k = p & 15
        tile_row = tl.cast(a_min, tl.int64) + pid
        tile_col = tl.cast(s, tl.int64) - tile_row
        n64 = tl.cast(size_n, tl.int64)
        off_2d = (tile_row * 16 + r) * n64 + (tile_col * 16 + k)
        val = tl.load(W_ptr + off_2d).to(tl.float32) + tl.load(F_ptr + off_2d).to(tl.float32)
        if HAS_FB:
            val = val + tl.load(FB_ptr + pid * 256 + p).to(tl.float32)
        tl.store(out_ptr + pid * 256 + offs64, val)

    @triton.jit
    def _triton_antidiag_scatter_de(
        W_ptr,
        Q_ptr,
        E_ptr,
        enc_ptr,
        qw_ptr,
        qi_ptr,
        perm_i_ptr,
        de_buf_ptr,
        a_min,
        s,
        size_n,
        tiles_n,
        WRITE_DE_BUF: tl.constexpr,
    ):
        """Fused anti-diagonal unpermute + scatter (Q, E, encoded) + dE scratch write."""
        pid = tl.cast(tl.program_id(0), tl.int64)
        offs = tl.arange(0, 256)
        offs64 = offs.to(tl.int64)
        r = offs64 >> 4
        k = offs64 & 15
        tile_row = tl.cast(a_min, tl.int64) + pid
        tile_col = tl.cast(s, tl.int64) - tile_row
        n64 = tl.cast(size_n, tl.int64)
        tn64 = tl.cast(tiles_n, tl.int64)
        off_2d = (tile_row * 16 + r) * n64 + (tile_col * 16 + k)
        pi = tl.load(perm_i_ptr + offs).to(tl.int64)
        qw_val = tl.load(qw_ptr + pid * 256 + pi).to(tl.float32)
        w_val = tl.load(W_ptr + off_2d).to(tl.float32)
        de_val = w_val - qw_val
        tl.store(Q_ptr + off_2d, qw_val)
        tl.store(E_ptr + off_2d, de_val)
        if WRITE_DE_BUF:
            tl.store(de_buf_ptr + pid * 256 + offs64, de_val)
        qi_val = tl.load(qi_ptr + pid * 256 + offs64)
        enc_off = (tile_row * tn64 + tile_col) * 256 + offs64
        tl.store(enc_ptr + enc_off, qi_val)


def _antidiag_gather_perm(
    weight: torch.Tensor,
    F_ext: torch.Tensor,
    fb_rib: torch.Tensor | None,
    perm: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor,
    a_min: int,
    s: int,
    T: int,
    out_buf: torch.Tensor,
    tmp_buf: torch.Tensor,
    *,
    use_triton: bool = True,
) -> torch.Tensor:
    """Gather `(W + F + fb)` along anti-diagonal `s` and apply `perm` into pre-allocated `out_buf[:T]`."""
    out_view = out_buf[:T]
    if (
        use_triton
        and _HAS_TRITON
        and weight.is_cuda
        and weight.dtype == torch.float32
        and F_ext.dtype == torch.float32
        and out_buf.dtype == torch.float32
    ):
        has_fb = fb_rib is not None
        fb_ptr = fb_rib if has_fb else weight
        with torch.cuda.device(weight.device):
            _triton_antidiag_gather_perm[(T,)](
                weight,
                F_ext,
                fb_ptr,
                perm,
                out_view,
                a_min=int(a_min),
                s=int(s),
                size_n=int(weight.shape[1]),
                HAS_FB=has_fb,
            )
        return out_view

    tiles_k, tiles_n = weight.shape[0] // 16, weight.shape[1] // 16
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    F4 = F_ext.view(tiles_k, 16, tiles_n, 16)
    tmp_view = tmp_buf[:T]
    torch.add(W4[a, :, c, :], F4[a, :, c, :], out=tmp_view)
    if fb_rib is not None:
        tmp_view.add_(fb_rib)
    torch.index_select(tmp_view.view(T, 256), 1, perm, out=out_view)
    return out_view


def _antidiag_scatter_de(
    weight: torch.Tensor,
    weight_q: torch.Tensor,
    E_rib: torch.Tensor,
    encoded: torch.Tensor,
    quant_w: torch.Tensor,
    quant_i: torch.Tensor,
    perm_i: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor,
    a_min: int,
    s: int,
    T: int,
    dE_buf: torch.Tensor,
    qw_tmp_buf: torch.Tensor,
    *,
    write_de_buf: bool = True,
    use_triton: bool = True,
) -> torch.Tensor:
    """Unpermute `quant_w`, scatter into `weight_q`/`E_rib`/`encoded`, and populate `dE_buf[:T]`."""
    dE_view = dE_buf[:T]
    qw_c = quant_w.contiguous()
    qi_c = quant_i.contiguous()
    if (
        use_triton
        and _HAS_TRITON
        and weight.is_cuda
        and weight.dtype == torch.float32
        and weight_q.dtype == torch.float32
        and qw_c.dtype == torch.float32
        and qi_c.dtype == encoded.dtype
    ):
        tiles_n = weight.shape[1] // 16
        with torch.cuda.device(weight.device):
            _triton_antidiag_scatter_de[(T,)](
                weight,
                weight_q,
                E_rib,
                encoded,
                qw_c,
                qi_c,
                perm_i,
                dE_view,
                a_min=int(a_min),
                s=int(s),
                size_n=int(weight.shape[1]),
                tiles_n=int(tiles_n),
                WRITE_DE_BUF=bool(write_de_buf),
            )
        return dE_view

    tiles_k, tiles_n = weight.shape[0] // 16, weight.shape[1] // 16
    W4 = weight.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    E4 = E_rib.view(tiles_k, 16, tiles_n, 16)
    qw_out = qw_tmp_buf[:T]
    torch.index_select(qw_c, 1, perm_i, out=qw_out.view(T, 256))
    Q4[a, :, c, :] = qw_out if Q4.dtype == qw_out.dtype else qw_out.to(Q4.dtype)
    encoded[a, c] = qi_c
    w_ac = W4[a, :, c, :]
    if w_ac.dtype != qw_out.dtype:
        w_ac = w_ac.to(qw_out.dtype)
    torch.sub(w_ac, qw_out, out=dE_view)
    E4[a, :, c, :] = dE_view
    return dE_view
