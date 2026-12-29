"""Opt-in 2D push 2-sided LDLQ (zero .item() syncs) and jagged multi-matrix batching."""

from __future__ import annotations

from typing import Any

import torch

from .unrotate import _antidiag_gather_perm, _antidiag_scatter_de, _quantize_tiles_into


def _ldlq_2hess_2d_push(
    weight: torch.Tensor,
    Lk: torch.Tensor,
    Ln: torch.Tensor,
    quant_args: dict[str, Any],
    pb: Any,
    *,
    quant_mod: Any,
    super_tile_b: int = 16,
    allow_transpose: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2D super-tile `B x B` anti-diagonal `S = A + C` push 2-sided LDLQ.

    Eliminates staircase zero-padding and overwrites (`~2x` fewer outer GEMM FLOPs),
    transposes automatically when `K > N` to keep `G_rib` smaller and `F_ext` reading `Ln`,
    and stores error residuals only inside a compact ring/super-tile buffer instead of full `(K, N)`.
    Expects `Lk` and `Ln` diagonals already filled with `1.0`.
    """
    device = Lk.device
    orig_k, orig_n = weight.shape
    transposed = bool(allow_transpose and orig_k > orig_n)
    if transposed:
        work_w = weight.T.contiguous()
        work_lk = Ln
        work_ln = Lk
    else:
        work_w = weight
        work_lk = Lk
        work_ln = Ln

    size_k, size_n = work_w.shape
    tiles_k, tiles_n = size_k // 16, size_n // 16
    B = max(1, min(int(super_tile_b), tiles_k, tiles_n))
    nA = (tiles_k + B - 1) // B
    nC = (tiles_n + B - 1) // B

    perm_base = quant_mod.tensor_core_perm(device).contiguous()
    if transposed:
        perm = (((perm_base & 15) << 4) | (perm_base >> 4)).contiguous()
        perm_i = torch.argsort(perm).contiguous()
    else:
        perm = perm_base
        perm_i = quant_mod.tensor_core_perm_i(device).contiguous()

    G = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    F_ext = torch.zeros((size_k, size_n), dtype=torch.float32, device=device)
    weight_q = torch.zeros_like(work_w)
    encoded = torch.zeros((tiles_k, tiles_n, 256), dtype=torch.short, device=device)

    W4 = work_w.view(tiles_k, 16, tiles_n, 16)
    Q4 = weight_q.view(tiles_k, 16, tiles_n, 16)
    F4 = F_ext.view(tiles_k, 16, tiles_n, 16)

    # Compact per-anti-diagonal super-tile ring buffers instead of full (size_k, size_n) E_rib.
    t_s_max = min(nA, nC)
    G_rib_all = torch.zeros((t_s_max, B, B, 16, 16), dtype=torch.float32, device=device)
    E_loc_all = torch.zeros((t_s_max, B, B, 16, 16), dtype=torch.float32, device=device)

    # Banded intra-super-tile blocks for vectorized bmm feedback/updates.
    Lk_band = torch.zeros((tiles_k, B, 16, 16), dtype=torch.float32, device=device)
    Ln_band = torch.zeros((tiles_n, B, 16, 16), dtype=torch.float32, device=device)
    Lk4 = work_lk.view(tiles_k, 16, tiles_k, 16)
    Ln4 = work_ln.view(tiles_n, 16, tiles_n, 16)
    for r in range(B):
        if tiles_k > r:
            idx_k = torch.arange(tiles_k - r, device=device)
            Lk_band[idx_k, r] = Lk4[idx_k + r, :, idx_k, :].transpose(-1, -2)
        if tiles_n > r:
            idx_n = torch.arange(r, tiles_n, device=device)
            Ln_band[idx_n, r] = Ln4[idx_n, :, idx_n - r, :]

    t_max = t_s_max * B
    tiles_perm_buf = torch.empty((t_max, 256), dtype=torch.float32, device=device)
    quant_w_buf = torch.empty((t_max, 256), dtype=torch.float32, device=device)
    quant_i_buf = torch.empty((t_max, 256), dtype=torch.short, device=device)
    fb_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
    qw_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
    dE_buf = torch.empty((t_max, 16, 16), dtype=torch.float32, device=device)
    upd_flat = torch.empty((t_max * 256 * B,), dtype=torch.float32, device=device)
    ar_b = torch.arange(B, device=device)

    total_super_steps = nA + nC - 1
    super_done = 0

    for S in range(total_super_steps - 1, -1, -1):
        A_min = max(0, S - (nC - 1))
        A_max = min(nA - 1, S)
        pairs: list[tuple[int, int, int, int, int, int, int, int]] = []
        max_sloc = 0
        for p_idx, A in enumerate(range(A_min, A_max + 1)):
            C = S - A
            a0, a1 = A * B, min(tiles_k, (A + 1) * B)
            c0, c1 = C * B, min(tiles_n, (C + 1) * B)
            r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
            if c1 < tiles_n:
                # Fold already-pushed horizontal G from C' > C into F_ext for this super-tile.
                F_ext[r0:r1, k0:k1].addmm_(work_lk[r0:r1, r0:r1].T, G[r0:r1, k0:k1])
            n_a, n_c = a1 - a0, c1 - c0
            G_rib_all[p_idx, :n_a, :n_c].zero_()
            pairs.append((a0, a1, c0, c1, r0, r1, k0, k1))
            if n_a + n_c - 2 > max_sloc:
                max_sloc = n_a + n_c - 2

        for s_loc in range(max_sloc, -1, -1):
            p_list: list[torch.Tensor] = []
            la_list: list[torch.Tensor] = []
            lc_list: list[torch.Tensor] = []
            a_list: list[torch.Tensor] = []
            c_list: list[torch.Tensor] = []
            max_na = 0
            max_lc = 0
            min_lc_all = B
            for p_idx, (a0, a1, c0, c1, _r0, _r1, _k0, _k1) in enumerate(pairs):
                n_a, n_c = a1 - a0, c1 - c0
                if s_loc > n_a + n_c - 2:
                    continue
                la_lo = max(0, s_loc - (n_c - 1))
                la_hi = min(n_a - 1, s_loc)
                la = ar_b[la_lo : la_hi + 1]
                lc = s_loc - la
                cnt_t = la.numel()
                p_list.append(torch.full((cnt_t,), p_idx, dtype=torch.long, device=device))
                la_list.append(la)
                lc_list.append(lc)
                a_list.append(la + a0)
                c_list.append(lc + c0)
                if n_a > max_na:
                    max_na = n_a
                cur_max_lc = s_loc - la_lo
                cur_min_lc = s_loc - la_hi
                if cur_max_lc > max_lc:
                    max_lc = cur_max_lc
                if cur_min_lc < min_lc_all:
                    min_lc_all = cur_min_lc

            if not p_list:
                continue
            p_idx_t = torch.cat(p_list, dim=0)
            la_t = torch.cat(la_list, dim=0)
            lc_t = torch.cat(lc_list, dim=0)
            a_t = torch.cat(a_list, dim=0)
            c_t = torch.cat(c_list, dim=0)
            T = int(a_t.numel())

            tiles_2d = W4[a_t, :, c_t, :] + F4[a_t, :, c_t, :]
            if s_loc < max_sloc:
                cnt_fb = min(B, max_na)
                r_vec = ar_b[:cnt_fb]
                la_grid = (la_t.unsqueeze(1) + r_vec.unsqueeze(0)).clamp(max=B - 1)
                valid_fb = (la_t.unsqueeze(1) + r_vec.unsqueeze(0)) < B
                p_grid = p_idx_t.unsqueeze(1).expand(T, cnt_fb)
                lc_grid = lc_t.unsqueeze(1).expand(T, cnt_fb)
                L_win = Lk_band[a_t, :cnt_fb].permute(0, 2, 1, 3).reshape(T, 16, 16 * cnt_fb)
                G_win = G_rib_all[p_grid, la_grid, lc_grid]
                G_win = torch.where(valid_fb.unsqueeze(-1).unsqueeze(-1), G_win, 0.0)
                fb_t = torch.bmm(L_win, G_win.reshape(T, 16 * cnt_fb, 16), out=fb_buf[:T])
                tiles_2d = tiles_2d + fb_t

            torch.index_select(tiles_2d.reshape(T, 256), 1, perm, out=tiles_perm_buf[:T])
            quant_w, quant_i = _quantize_tiles_into(
                tiles_perm_buf[:T], quant_args, quant_w_buf, quant_i_buf, quant_mod
            )
            torch.index_select(quant_w.contiguous(), 1, perm_i, out=qw_buf[:T].view(T, 256))
            qw_t = qw_buf[:T]
            Q4[a_t, :, c_t, :] = qw_t if Q4.dtype == qw_t.dtype else qw_t.to(Q4.dtype)
            encoded[a_t, c_t] = quant_i
            w_t = W4[a_t, :, c_t, :]
            if w_t.dtype != qw_t.dtype:
                w_t = w_t.to(qw_t.dtype)
            dE_t = torch.sub(w_t, qw_t, out=dE_buf[:T])
            E_loc_all[p_idx_t, la_t, lc_t] = dE_t

            # Push intra-super-tile dE horizontally into G_rib_all[p, la, lc - r] for r in 0..lc.
            w_len = min(B, max_lc + 1)
            r_u = ar_b[:w_len]
            Ln_win = Ln_band[c_t, :w_len].permute(0, 2, 1, 3).reshape(T, 16, 16 * w_len)
            upd_out = upd_flat[: T * 256 * w_len].view(T, 16, 16 * w_len)
            torch.bmm(dE_t, Ln_win, out=upd_out)
            upd_tiles = upd_out.view(T, 16, w_len, 16).permute(0, 2, 1, 3)
            lc_dst = lc_t.unsqueeze(1) - r_u.unsqueeze(0)
            if min_lc_all >= w_len - 1:
                G_rib_all[
                    p_idx_t.unsqueeze(1).expand(T, w_len),
                    la_t.unsqueeze(1).expand(T, w_len),
                    lc_dst,
                ] += upd_tiles
            else:
                # For fixed s_loc, each (p_idx, la) pair is unique, so clamped scatter is race-free.
                for r_i in range(w_len):
                    if max_lc < r_i:
                        continue
                    valid_r = (lc_t >= r_i).view(T, 1, 1)
                    lc_dst_r = (lc_t - r_i).clamp(min=0)
                    G_rib_all[p_idx_t, la_t, lc_dst_r] += torch.where(
                        valid_r, upd_tiles[:, r_i], 0.0
                    )

        # Outer horizontal & vertical dense BLAS-3 pushes for finished super-tiles on S.
        for p_idx, (a0, a1, c0, c1, r0, r1, k0, k1) in enumerate(pairs):
            n_a, n_c = a1 - a0, c1 - c0
            if k0 > 0:
                E_loc = E_loc_all[p_idx, :n_a, :n_c].permute(0, 2, 1, 3).reshape(r1 - r0, k1 - k0)
                G[r0:r1, :k0].addmm_(E_loc, work_ln[k0:k1, :k0])
            if r0 > 0:
                G_loc = G_rib_all[p_idx, :n_a, :n_c].permute(0, 2, 1, 3).reshape(r1 - r0, k1 - k0)
                G_fin = G[r0:r1, k0:k1] + G_loc if c1 < tiles_n else G_loc
                F_ext[:r0, k0:k1].addmm_(work_lk[r0:r1, :r0].T, G_fin)

        super_done += 1
        if pb:
            pb.update(min(tiles_k, super_done * tiles_k // total_super_steps))

    if transposed:
        return weight_q.T.contiguous(), encoded.transpose(0, 1).contiguous()
    return weight_q, encoded


def _jagged_bucket_key(qa: dict[str, Any], quant_mod: Any) -> tuple[float, int]:
    """Bucket key `(K, codebook_id)` for mixed-BPW / mixed-codebook jagged LDLQ."""
    k_val = float(qa.get("K", 0.0) or 0.0)
    qcb = getattr(quant_mod, "quant_codebook", None)
    if callable(qcb):
        try:
            mcg, mul1 = qcb(qa)
            cb = 2 if mul1 else (1 if mcg else 0)
            return k_val, cb
        except Exception:  # ignore: fallback to default tile bucket key
            pass
    if qa.get("mul1"):
        cb = 2
    elif qa.get("mcg"):
        cb = 1
    else:
        cb = 0
    return k_val, cb


def ldlq_2hess_jagged(
    weight_list: list[torch.Tensor],
    L_in_list: list[torch.Tensor],
    L_out_list: list[torch.Tensor],
    quant_args_list: list[dict[str, Any]] | dict[str, Any],
    pb: Any = None,
    *,
    quant_mod: Any,
    ribbon_width: int = 16,
    one_sided_fillers: list[dict[str, Any]] | None = None,
    wave_size: int | None = None,
    use_triton_antidiag: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Bit-exact jagged 2-sided LDLQ grouping projections by `(K, codebook)`.

    Each projection keeps its own `L_in,j`, `L_out,j`, `F_ext,j`, `G_j`, and `E_rib,j`
    so differing input/output dimensions and per-tensor scaled Hessians remain exact.
    Ready tiles across all projections in a `(K, codebook)` bucket are concatenated into
    one `quantize_tiles_multigpu` call per step, preventing narrow projections from starving SMs.
    Optional `one_sided_fillers` (dicts with keys `weight`, `L_in`, `quant_args`, outputting
    `weight_q` and `encoded` back into the dict) supply row-independent tail-wave filler tiles
    when `wave_size` is specified.
    """
    n_proj = len(weight_list)
    if n_proj == 0:
        return [], []
    qas = [quant_args_list] * n_proj if isinstance(quant_args_list, dict) else list(quant_args_list)
    assert len(L_in_list) == n_proj and len(L_out_list) == n_proj and len(qas) == n_proj

    buckets: dict[tuple[float, int], list[int]] = {}
    for j in range(n_proj):
        bkey = _jagged_bucket_key(qas[j], quant_mod)
        buckets.setdefault(bkey, []).append(j)

    filler_buckets: dict[tuple[float, int], list[dict[str, Any]]] = {}
    if one_sided_fillers:
        for fdict in one_sided_fillers:
            fkey = _jagged_bucket_key(fdict["quant_args"], quant_mod)
            filler_buckets.setdefault(fkey, []).append(fdict)

    out_wq: list[torch.Tensor | None] = [None] * n_proj
    out_enc: list[torch.Tensor | None] = [None] * n_proj
    w_size = int(wave_size) if wave_size is not None and int(wave_size) > 0 else 0

    for bkey, proj_idxs in buckets.items():
        bucket_qa = qas[proj_idxs[0]]
        devices = bucket_qa.get("devices", [0])
        device = L_in_list[proj_idxs[0]].device
        use_cuda = device.type == "cuda"
        stream_ctx: Any
        if use_cuda:
            for d in devices:
                torch.cuda.synchronize(d)
            stream_dev = device.index if device.index is not None else devices[0]
            stream_ctx = torch.cuda.stream(quant_mod.get_quant_stream(stream_dev))
        else:
            from contextlib import nullcontext

            stream_ctx = nullcontext()

        with stream_ctx:
            perm = quant_mod.tensor_core_perm(device).contiguous()
            perm_i = quant_mod.tensor_core_perm_i(device).contiguous()
            states: list[dict[str, Any]] = []
            saved_diags: list[tuple[torch.Tensor, torch.Tensor]] = []
            seen_ids: set[int] = set()

            try:
                for j in proj_idxs:
                    w = weight_list[j].to(device).contiguous()
                    Lk = L_in_list[j]
                    Ln = L_out_list[j]
                    sk, sn = w.shape
                    assert sk % 16 == 0 and sn % 16 == 0
                    tk, tn = sk // 16, sn // 16
                    if id(Lk) not in seen_ids:
                        saved_diags.append((Lk, Lk.diagonal().clone()))
                        Lk.diagonal().fill_(1.0)
                        seen_ids.add(id(Lk))
                    if id(Ln) not in seen_ids:
                        saved_diags.append((Ln, Ln.diagonal().clone()))
                        Ln.diagonal().fill_(1.0)
                        seen_ids.add(id(Ln))

                    M = max(1, min(int(ribbon_width), tk, tn))
                    t_max = min(tk, tn)
                    Lk_band = torch.zeros((tk, M, 16, 16), dtype=torch.float32, device=device)
                    Ln_band = torch.zeros((tn, M, 16, 16), dtype=torch.float32, device=device)
                    Lk4 = Lk.view(tk, 16, tk, 16)
                    Ln4 = Ln.view(tn, 16, tn, 16)
                    for r in range(M):
                        idx_k = torch.arange(tk - r, device=device)
                        Lk_band[idx_k, r] = Lk4[idx_k + r, :, idx_k, :].transpose(-1, -2)
                        idx_n = torch.arange(r, tn, device=device)
                        Ln_band[idx_n, r] = Ln4[idx_n, :, idx_n - r, :]

                    steps = tk + tn - 1
                    states.append(
                        {
                            "j": j,
                            "w": w,
                            "Lk": Lk,
                            "Ln": Ln,
                            "Lk_band": Lk_band,
                            "Ln_band": Ln_band,
                            "sk": sk,
                            "sn": sn,
                            "tk": tk,
                            "tn": tn,
                            "M": M,
                            "steps": steps,
                            "s_hi": steps - 1,
                            "s_lo": max(0, steps - M),
                            "u": 0,
                            "G": torch.zeros((sk, sn), dtype=torch.float32, device=device),
                            "weight_q": torch.zeros_like(w),
                            "E_rib": torch.zeros((sk, sn), dtype=torch.float32, device=device),
                            "F_ext": torch.zeros((sk, sn), dtype=torch.float32, device=device),
                            "G_rib": torch.zeros(
                                (tk, M, 16, 16), dtype=torch.float32, device=device
                            ),
                            "encoded": torch.zeros((tk, tn, 256), dtype=torch.short, device=device),
                            "tiles_perm_buf": torch.empty(
                                (t_max, 256), dtype=torch.float32, device=device
                            ),
                            "tiles_tmp_buf": torch.empty(
                                (t_max, 16, 16), dtype=torch.float32, device=device
                            ),
                            "fb_buf": torch.empty(
                                (t_max, 16, 16), dtype=torch.float32, device=device
                            ),
                            "dE_buf": torch.empty(
                                (t_max, 16, 16), dtype=torch.float32, device=device
                            ),
                            "qw_tmp_buf": torch.empty(
                                (t_max, 16, 16), dtype=torch.float32, device=device
                            ),
                            "upd_flat": torch.empty(
                                (t_max * 256 * M,), dtype=torch.float32, device=device
                            ),
                            "ar_tk": torch.arange(tk, device=device),
                            "ar_m": torch.arange(M, device=device),
                            "done": steps == 0,
                        }
                    )

                # Prepare optional 1-sided tail-wave fillers for this (K, codebook) bucket.
                f_states: list[dict[str, Any]] = []
                for fdict in filler_buckets.get(bkey, []):
                    fw = fdict["weight"].to(device).contiguous()
                    flk = fdict["L_in"]
                    if id(flk) not in seen_ids:
                        saved_diags.append((flk, flk.diagonal().clone()))
                        flk.diagonal().fill_(1.0)
                        seen_ids.add(id(flk))
                    fsk, fsn = fw.shape
                    ftk, ftn = fsk // 16, fsn // 16
                    fwq = torch.zeros_like(fw)
                    fenc = torch.zeros((ftk, ftn, 256), dtype=torch.short, device=device)
                    fE = torch.zeros((fsk, fsn), dtype=torch.float32, device=device)
                    f_row = torch.zeros((16, fsn), dtype=torch.float32, device=device)
                    f_states.append(
                        {
                            "dict": fdict,
                            "w": fw,
                            "Lk": flk,
                            "tk": ftk,
                            "tn": ftn,
                            "sn": fsn,
                            "row": ftk - 1,
                            "col_pos": 0,
                            "row_ready": False,
                            "weight_q": fwq,
                            "encoded": fenc,
                            "E": fE,
                            "F_row": f_row,
                            "row_tiles": None,
                        }
                    )

                step_counter = 0
                max_steps = max((st["steps"] for st in states), default=0)

                while any(not st["done"] for st in states):
                    chunks: list[torch.Tensor] = []
                    meta: list[tuple[dict[str, Any], Any, Any, int, int, int, int]] = []
                    total_tiles = 0

                    for st in states:
                        if st["done"]:
                            continue
                        u = st["u"]
                        s_hi = st["s_hi"]
                        s_lo = st["s_lo"]
                        if u == 0:
                            if s_hi < st["steps"] - 1:
                                c_min_all = max(0, s_lo - (st["tk"] - 1))
                                c_max_all = min(st["tn"] - 1, s_hi)
                                M = st["M"]
                                for c0 in range(c_min_all, c_max_all + 1, M):
                                    c1 = min(c_max_all + 1, c0 + M)
                                    a0 = max(0, s_lo - (c1 - 1))
                                    a1 = min(st["tk"], s_hi - c0 + 1)
                                    if a0 < a1:
                                        r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                                        torch.mm(
                                            st["Lk"][r0:, r0:r1].T,
                                            st["G"][r0:, k0:k1],
                                            out=st["F_ext"][r0:r1, k0:k1],
                                        )
                            st["G_rib"].zero_()

                        s = s_hi - u
                        a_min = max(0, s - (st["tn"] - 1))
                        a_max = min(st["tk"] - 1, s)
                        a = st["ar_tk"][a_min : a_max + 1]
                        c = s - a
                        T = a_max - a_min + 1
                        if u > 0:
                            cnt = u + 1
                            r_vec = st["ar_m"][:cnt]
                            a_grid = (a.unsqueeze(1) + r_vec.unsqueeze(0)).clamp(max=st["tk"] - 1)
                            u_grid = (u - r_vec).unsqueeze(0).expand(T, cnt)
                            L_win = (
                                st["Lk_band"][a_min : a_max + 1, :cnt]
                                .permute(0, 2, 1, 3)
                                .reshape(T, 16, 16 * cnt)
                            )
                            G_win = st["G_rib"][a_grid, u_grid].reshape(T, 16 * cnt, 16)
                            fb_rib: torch.Tensor | None = torch.bmm(
                                L_win, G_win, out=st["fb_buf"][:T]
                            )
                        else:
                            fb_rib = None

                        tiles_p = _antidiag_gather_perm(
                            st["w"],
                            st["F_ext"],
                            fb_rib,
                            perm,
                            a,
                            c,
                            a_min,
                            s,
                            T,
                            st["tiles_perm_buf"],
                            st["tiles_tmp_buf"],
                            use_triton=use_triton_antidiag,
                        )
                        chunks.append(tiles_p)
                        meta.append((st, a, c, a_min, s, T, total_tiles))
                        total_tiles += T

                    # Optional row-independent 1-sided tail-wave filler.
                    filler_slices: list[tuple[dict[str, Any], int, int, int, int]] = []
                    if w_size > 0 and f_states and (total_tiles % w_size != 0):
                        need = w_size - (total_tiles % w_size)
                        for fs in f_states:
                            while need > 0 and fs["row"] >= 0:
                                r_idx = fs["row"]
                                if not fs["row_ready"]:
                                    r0, r1 = r_idx * 16, (r_idx + 1) * 16
                                    w_row = fs["w"][r0:r1, :]
                                    if r_idx < fs["tk"] - 1:
                                        torch.mm(
                                            fs["Lk"][r1:, r0:r1].T,
                                            fs["E"][r1:, :],
                                            out=fs["F_row"],
                                        )
                                        row_sum = w_row + fs["F_row"]
                                    else:
                                        row_sum = w_row
                                    fs["row_tiles"] = (
                                        row_sum.view(16, fs["tn"], 16)
                                        .permute(1, 0, 2)
                                        .reshape(fs["tn"], 256)
                                    )
                                    fs["col_pos"] = 0
                                    fs["row_ready"] = True
                                avail = fs["tn"] - fs["col_pos"]
                                take = min(need, avail)
                                c0 = fs["col_pos"]
                                c1 = c0 + take
                                f_chunk = torch.index_select(fs["row_tiles"][c0:c1], 1, perm)
                                chunks.append(f_chunk)
                                filler_slices.append((fs, r_idx, c0, c1, total_tiles))
                                total_tiles += take
                                need -= take
                                fs["col_pos"] = c1
                                if c1 >= fs["tn"]:
                                    # Wait until scatter below writes E[r_idx] before moving row.
                                    break
                            if need <= 0:
                                break

                    cat_tiles = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
                    qw_all, qi_all = quant_mod.quantize_tiles_multigpu(cat_tiles, bucket_qa)

                    for st, a, c, a_min, s, T, off in meta:
                        rem = s - st["s_lo"]
                        dE = _antidiag_scatter_de(
                            st["w"],
                            st["weight_q"],
                            st["E_rib"],
                            st["encoded"],
                            qw_all[off : off + T],
                            qi_all[off : off + T],
                            perm_i,
                            a,
                            c,
                            a_min,
                            s,
                            T,
                            st["dE_buf"],
                            st["qw_tmp_buf"],
                            write_de_buf=rem > 0,
                            use_triton=use_triton_antidiag,
                        )
                        if rem > 0:
                            w_len = rem + 1
                            Ln_win = (
                                st["Ln_band"][c, :w_len]
                                .permute(0, 2, 1, 3)
                                .reshape(T, 16, 16 * w_len)
                            )
                            upd_out = st["upd_flat"][: T * 256 * w_len].view(T, 16, 16 * w_len)
                            torch.bmm(dE, Ln_win, out=upd_out)
                            st["G_rib"][a_min : a_min + T, st["u"] : st["u"] + w_len].add_(
                                upd_out.view(T, 16, w_len, 16).permute(0, 2, 1, 3)
                            )
                            st["u"] += 1
                        else:
                            # Ribbon finished: flush E_rib into G.
                            s_hi = st["s_hi"]
                            s_lo = st["s_lo"]
                            if s_lo > 0:
                                M = st["M"]
                                a_min_all = max(0, s_lo - (st["tn"] - 1))
                                a_max_all = min(st["tk"] - 1, s_hi)
                                for a0 in range(a_min_all, a_max_all + 1, M):
                                    a1 = min(a_max_all + 1, a0 + M)
                                    c0 = max(0, s_lo - (a1 - 1))
                                    c1 = min(st["tn"], s_hi - a0 + 1)
                                    if c0 < c1:
                                        r0, r1, k0, k1 = a0 * 16, a1 * 16, c0 * 16, c1 * 16
                                        st["G"][r0:r1, :k1].addmm_(
                                            st["E_rib"][r0:r1, k0:k1], st["Ln"][k0:k1, :k1]
                                        )
                                        st["E_rib"][r0:r1, k0:k1].zero_()
                                st["s_hi"] = s_lo - 1
                                st["s_lo"] = max(0, st["s_hi"] - M + 1)
                                st["u"] = 0
                            else:
                                st["done"] = True

                    for fs, r_idx, c0, c1, off in filler_slices:
                        take = c1 - c0
                        qw_f = torch.index_select(qw_all[off : off + take].contiguous(), 1, perm_i)
                        qw_2d = qw_f.view(take, 16, 16).permute(1, 0, 2).reshape(16, take * 16)
                        r0, r1 = r_idx * 16, (r_idx + 1) * 16
                        k0, k1 = c0 * 16, c1 * 16
                        fs["weight_q"][r0:r1, k0:k1] = qw_2d
                        fs["encoded"][r_idx, c0:c1] = qi_all[off : off + take]
                        if r_idx > 0:
                            torch.sub(fs["w"][r0:r1, k0:k1], qw_2d, out=fs["E"][r0:r1, k0:k1])
                        if c1 >= fs["tn"]:
                            fs["row"] -= 1
                            fs["col_pos"] = 0
                            fs["row_ready"] = False
                            fs["row_tiles"] = None

                    step_counter += 1
                    if pb and max_steps > 0 and step_counter % 4 == 0:
                        pb.update(min(max_steps, step_counter))

                # Finish any remaining 1-sided filler rows cleanly in full-row batches.
                for fs in f_states:
                    while fs["row"] >= 0:
                        r_idx = fs["row"]
                        r0, r1 = r_idx * 16, (r_idx + 1) * 16
                        if not fs["row_ready"]:
                            w_row = fs["w"][r0:r1, :]
                            if r_idx < fs["tk"] - 1:
                                torch.mm(fs["Lk"][r1:, r0:r1].T, fs["E"][r1:, :], out=fs["F_row"])
                                row_sum = w_row + fs["F_row"]
                            else:
                                row_sum = w_row
                            fs["row_tiles"] = (
                                row_sum.view(16, fs["tn"], 16)
                                .permute(1, 0, 2)
                                .reshape(fs["tn"], 256)
                            )
                            fs["col_pos"] = 0
                            fs["row_ready"] = True
                        c0 = fs["col_pos"]
                        c1 = fs["tn"]
                        take = c1 - c0
                        f_tiles = torch.index_select(fs["row_tiles"][c0:c1], 1, perm)
                        qw_f, qi_f = quant_mod.quantize_tiles_multigpu(
                            f_tiles, fs["dict"]["quant_args"]
                        )
                        qw_u = torch.index_select(qw_f.contiguous(), 1, perm_i)
                        qw_2d = qw_u.view(take, 16, 16).permute(1, 0, 2).reshape(16, take * 16)
                        k0, k1 = c0 * 16, c1 * 16
                        fs["weight_q"][r0:r1, k0:k1] = qw_2d
                        fs["encoded"][r_idx, c0:c1] = qi_f
                        if r_idx > 0:
                            torch.sub(fs["w"][r0:r1, k0:k1], qw_2d, out=fs["E"][r0:r1, k0:k1])
                        fs["row"] -= 1
                        fs["col_pos"] = 0
                        fs["row_ready"] = False
                        fs["row_tiles"] = None
                    fs["dict"]["weight_q"] = fs["weight_q"]
                    fs["dict"]["encoded"] = fs["encoded"]

                for st in states:
                    out_wq[st["j"]] = st["weight_q"]
                    out_enc[st["j"]] = st["encoded"]
            finally:
                for mat, d_saved in saved_diags:
                    mat.diagonal().copy_(d_saved)

        if use_cuda:
            for d in devices:
                torch.cuda.synchronize(d)

    return [t for t in out_wq if t is not None], [e for e in out_enc if e is not None]


__all__ = ["_jagged_bucket_key", "_ldlq_2hess_2d_push", "ldlq_2hess_jagged"]
