"""Reproducible CPU micro-ablations and read-only audits for Qwen4 polish and MTP ideas.

Covers four hypotheses tested on synthetic held-out train/val splits:
1. MoE router `gate.weight` and hyperconnection stream weight co-adaptation.
2. Entropy-, tail-, and confidence-weighted KL vs unweighted mean forward KL.
3. Simulated Q6/Q4 KV-cache quantization noise during polish vs FP16 qbench KLD.
4. Read-only contract audit of Qwen4 `stage_5..7` MTP post-quant alignment.

Zero production files are modified unless an idea demonstrably beats the
unweighted held-out baseline while preserving dual rollback gates.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pack_llama.draft.quant import classify_embedded_mtp_role
from pack_llama.polish.blocks import (
    GatedResidualConnection,
    MoEMLPBlock,
    evaluate_engine_gate,
    evaluate_step0_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXL3_ROOT = REPO_ROOT.parent / "exllamav3"


def _sim_quant_w(w: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """Symmetric per-row uniform fake quantization simulating low-bit EXL3 error."""
    half = float((1 << bits) - 1) / 2.0
    scale = w.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / half
    return torch.round(w / scale).clamp(-half, half) * scale


def _fake_quant_kv(t: torch.Tensor, bits: int | None) -> torch.Tensor:
    """Per-token per-head symmetric uniform fake quantization with STE."""
    if bits is None:
        return t
    half = float((1 << bits) - 1) / 2.0
    scale = t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / half
    q = torch.round(t / scale).clamp(-half, half) * scale
    return t + (q - t).detach()


def _forward_kl(
    logits_s: torch.Tensor, pt: torch.Tensor, log_pt: torch.Tensor
) -> tuple[float, float, float]:
    """Return (mean, median, p99) unweighted forward KL D_KL(p || q)."""
    kl = (pt * (log_pt - torch.log_softmax(logits_s, dim=-1))).sum(dim=-1).clamp_min(0.0)
    flat = kl.reshape(-1)
    return (
        float(flat.mean().item()),
        float(flat.median().item()),
        float(torch.quantile(flat, 0.99).item()),
    )


def _run_moe_coadaptation(
    *,
    seed: int,
    train_router: bool = False,
    train_hc: bool = False,
    n_train: int = 256,
    n_val: int = 512,
    d: int = 32,
    h_dim: int = 16,
    n_exp: int = 12,
    top_k: int = 2,
    vocab: int = 64,
    steps: int = 80,
    svh_lr: float = 2e-2,
    norm_lr: float = 1e-2,
    router_lr: float = 2e-3,
    hc_lr: float = 2e-3,
    anchor_wd: float = 1e-4,
) -> dict[str, float]:
    g = torch.Generator().manual_seed(seed)
    x_tr = torch.randn(n_train, d, generator=g)
    x_va = torch.randn(n_val, d, generator=g)
    norm_t = torch.zeros(d)
    hc_mix_t = torch.randn(d, d, generator=g) / math.sqrt(d)
    router_t = torch.randn(n_exp, d, generator=g) * (2.5 / math.sqrt(d))
    wg_t = torch.randn(n_exp, h_dim, d, generator=g) / math.sqrt(d)
    wu_t = torch.randn(n_exp, h_dim, d, generator=g) / math.sqrt(d)
    wd_t = torch.randn(n_exp, d, h_dim, generator=g) / math.sqrt(h_dim)
    lm_head = torch.randn(vocab, d, generator=g) * (3.0 / math.sqrt(d))

    def fwd(
        x: torch.Tensor,
        nw: torch.Tensor,
        hcw: torch.Tensor,
        rw: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        sg: torch.Tensor,
        su: torch.Tensor,
        sd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + nw)
        xm = F.linear(xn, hcw)
        probs = torch.softmax(F.linear(xm, rw), dim=-1)
        tw, ti = torch.topk(probs, k=top_k, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True).clamp_min(1e-12)
        gg = torch.einsum("nd,nkhd->nkh", xm, wg[ti]) * sg[ti]
        uu = torch.einsum("nd,nkhd->nkh", xm, wu[ti]) * su[ti]
        yy = torch.einsum("nkh,nkdh->nkd", F.silu(gg) * uu, wd[ti]) * sd[ti]
        out = x + 2.0 * (yy * tw.unsqueeze(-1)).sum(dim=1)
        return out @ lm_head.T, ti

    with torch.no_grad():
        oh, od = torch.ones(n_exp, h_dim), torch.ones(n_exp, d)
        lt_tr, _ = fwd(x_tr, norm_t, hc_mix_t, router_t, wg_t, wu_t, wd_t, oh, oh, od)
        lt_va, ti_t_va = fwd(x_va, norm_t, hc_mix_t, router_t, wg_t, wu_t, wd_t, oh, oh, od)
        pt_tr, lpt_tr = torch.softmax(lt_tr, -1), torch.log_softmax(lt_tr, -1)
        pt_va, lpt_va = torch.softmax(lt_va, -1), torch.log_softmax(lt_va, -1)

    # Heterogeneous quantization damage across experts (some experts severely attenuated).
    wg_q = _sim_quant_w(wg_t, 3)
    wu_q = _sim_quant_w(wu_t, 3)
    wd_q = _sim_quant_w(wd_t, 3) * torch.linspace(0.55, 1.15, n_exp).view(n_exp, 1, 1)
    bad = torch.arange(n_exp) < (n_exp // 3)
    wd_q[bad] = _sim_quant_w(wd_t[bad], 2) * 0.45

    nw = norm_t.clone().requires_grad_(True)
    hcw = hc_mix_t.clone().requires_grad_(train_hc)
    rw = router_t.clone().requires_grad_(train_router)
    sg = torch.ones(n_exp, h_dim, requires_grad=True)
    su = torch.ones(n_exp, h_dim, requires_grad=True)
    sd = torch.ones(n_exp, d, requires_grad=True)

    pg = [{"params": [sg, su, sd], "lr": svh_lr}, {"params": [nw], "lr": norm_lr}]
    if train_router:
        pg.append({"params": [rw], "lr": router_lr})
    if train_hc:
        pg.append({"params": [hcw], "lr": hc_lr})
    opt = torch.optim.AdamW(pg, weight_decay=0.0)

    with torch.no_grad():
        l0, _ = fwd(x_va, nw, hcw, rw, wg_q, wu_q, wd_q, sg, su, sd)
        base_kl, _, _ = _forward_kl(l0, pt_va, lpt_va)

    best_kl = base_kl
    best = tuple(p.detach().clone() for p in (nw, hcw, rw, sg, su, sd))
    for s in range(steps):
        opt.zero_grad()
        ls, _ = fwd(x_tr, nw, hcw, rw, wg_q, wu_q, wd_q, sg, su, sd)
        loss = (pt_tr * (lpt_tr - torch.log_softmax(ls, -1))).sum(-1).mean()
        if anchor_wd > 0.0:
            loss = loss + 0.5 * anchor_wd * (
                (sg - 1).pow(2).sum()
                + (su - 1).pow(2).sum()
                + (sd - 1).pow(2).sum()
                + (nw - norm_t).pow(2).sum()
            )
            if train_router:
                loss = loss + 0.5 * anchor_wd * (rw - router_t).pow(2).sum()
            if train_hc:
                loss = loss + 0.5 * anchor_wd * (hcw - hc_mix_t).pow(2).sum()
        loss.backward()
        opt.step()
        if (s + 1) % 20 == 0 or s == steps - 1:
            with torch.no_grad():
                lv, _ = fwd(x_va, nw, hcw, rw, wg_q, wu_q, wd_q, sg, su, sd)
                ck, _, _ = _forward_kl(lv, pt_va, lpt_va)
                if ck < best_kl:
                    best_kl = ck
                    best = tuple(p.detach().clone() for p in (nw, hcw, rw, sg, su, sd))

    nb, hb, rb, sgb, sub, sdb = best
    with torch.no_grad():
        ltr, _ = fwd(x_tr, nw, hcw, rw, wg_q, wu_q, wd_q, sg, su, sd)
        tr_last, _, _ = _forward_kl(ltr, pt_tr, lpt_tr)
        lvl, _ = fwd(x_va, nw, hcw, rw, wg_q, wu_q, wd_q, sg, su, sd)
        va_last, _, _ = _forward_kl(lvl, pt_va, lpt_va)
        lv16, ti16 = fwd(
            x_va,
            nb.half().float(),
            hb.half().float(),
            rb.half().float(),
            wg_q,
            wu_q,
            wd_q,
            sgb.half().float(),
            sub.half().float(),
            sdb.half().float(),
        )
        va_fp16, _, _ = _forward_kl(lv16, pt_va, lpt_va)
        matches = sum(
            len(set(ti16[i].tolist()) & set(ti_t_va[i].tolist())) for i in range(ti16.shape[0])
        )
        flips = 1.0 - matches / float(ti16.numel())
    return {
        "base": base_kl,
        "tr_last": tr_last,
        "va_last": va_last,
        "va_best": best_kl,
        "va_fp16": va_fp16,
        "flips": flips,
    }


def _run_kl_weighting(
    *,
    seed: int,
    mode: str,
    n_train: int = 2048,
    n_val: int = 2048,
    d: int = 32,
    vocab: int = 64,
    steps: int = 200,
    lr: float = 2e-2,
) -> dict[str, float]:
    g = torch.Generator().manual_seed(seed)
    x_tr = torch.randn(n_train, d, generator=g)
    x_va = torch.randn(n_val, d, generator=g)
    t_tr = torch.where(
        torch.rand(n_train, 1, generator=g) < 0.5, torch.tensor(0.35), torch.tensor(2.0)
    )
    t_va = torch.where(
        torch.rand(n_val, 1, generator=g) < 0.5, torch.tensor(0.35), torch.tensor(2.0)
    )
    w_t = torch.randn(vocab, d, generator=g) / math.sqrt(d)
    ch_att = torch.linspace(0.70, 1.30, vocab)
    # Regime-dependent shrinkage creates real capacity tension on shared svh scales.
    gain_tr = torch.where(t_tr < 1.0, torch.tensor(0.85), torch.tensor(0.55))
    gain_va = torch.where(t_va < 1.0, torch.tensor(0.85), torch.tensor(0.55))
    w_q = _sim_quant_w(w_t, 3) * ch_att.unsqueeze(-1)

    with torch.no_grad():
        lt_tr = (x_tr @ w_t.T) / t_tr
        lt_va = (x_va @ w_t.T) / t_va
        pt_tr, lpt_tr = torch.softmax(lt_tr, -1), torch.log_softmax(lt_tr, -1)
        h_norm_tr = -(pt_tr * lpt_tr).sum(-1) / math.log(vocab)
        maxp_tr = pt_tr.max(-1).values
        pt_va, lpt_va = torch.softmax(lt_va, -1), torch.log_softmax(lt_va, -1)

    if mode == "baseline":
        with torch.no_grad():
            ls_va = ((x_va * gain_va) @ w_q.T) / t_va
            mean, med, p99 = _forward_kl(ls_va, pt_va, lpt_va)
            return {"mean": mean, "med": med, "p99": p99}

    svh = torch.ones(vocab, requires_grad=True)
    opt = torch.optim.Adam([svh], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        ls = (((x_tr * gain_tr) @ w_q.T) * svh) / t_tr
        lqs = torch.log_softmax(ls, -1)
        if mode == "skewed_0.1":
            lmix = torch.log((0.1 * pt_tr + 0.9 * lqs.exp()).clamp_min(1e-12))
            d_tok = (pt_tr * (lpt_tr - lmix)).sum(-1)
        else:
            d_tok = (pt_tr * (lpt_tr - lqs)).sum(-1)
        if mode in ("fkl", "skewed_0.1"):
            w = torch.ones_like(d_tok)
        elif mode == "entropy_4":
            w = 1.0 + 4.0 * h_norm_tr
        elif mode == "entropy_pure":
            w = h_norm_tr.clamp_min(1e-3)
        elif mode == "tail_d05":
            w = d_tok.detach().clamp_min(1e-4).pow(0.5)
        elif mode == "tail_top20":
            thr = torch.quantile(d_tok.detach(), 0.80)
            w = torch.where(d_tok.detach() >= thr, torch.tensor(5.0), torch.tensor(1.0))
        elif mode == "conf_4":
            w = 1.0 + 4.0 * maxp_tr
        else:
            raise ValueError(f"unknown mode: {mode}")
        loss = (w * d_tok).sum() / w.sum()
        loss.backward()
        opt.step()

    with torch.no_grad():
        ls_va = (((x_va * gain_va) @ w_q.T) * svh) / t_va
        mean, med, p99 = _forward_kl(ls_va, pt_va, lpt_va)
        return {"mean": mean, "med": med, "p99": p99}


def _run_kv_polish(
    *,
    seed: int,
    train_kv_bits: int | None | str,
    bsz: int = 12,
    seq: int = 24,
    n_h: int = 4,
    hd: int = 16,
    vocab: int = 64,
    steps: int = 80,
    lr: float = 1e-2,
) -> dict[str, float]:
    g = torch.Generator().manual_seed(seed)
    d = n_h * hd
    x_tr = torch.randn(bsz, seq, d, generator=g)
    x_va = torch.randn(bsz, seq, d, generator=g)
    wq_t, wk_t, wv_t, wo_t = [torch.randn(d, d, generator=g) / math.sqrt(d) for _ in range(4)]
    lm_head = torch.randn(vocab, d, generator=g) * (2.5 / math.sqrt(d))
    qn_t, kn_t = torch.zeros(hd), torch.zeros(hd)

    def attn_fwd(
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        wo: torch.Tensor,
        sq: torch.Tensor,
        sk: torch.Tensor,
        sv: torch.Tensor,
        so: torch.Tensor,
        qn: torch.Tensor,
        kn: torch.Tensor,
        kv_bits: int | None,
    ) -> torch.Tensor:
        b, s, _ = x.shape
        q = (F.linear(x, wq) * sq).view(b, s, n_h, hd)
        k = (F.linear(x, wk) * sk).view(b, s, n_h, hd)
        v = (F.linear(x, wv) * sv).view(b, s, n_h, hd)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + qn)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + kn)
        k = _fake_quant_kv(k, kv_bits)
        v = _fake_quant_kv(v, kv_bits)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        h = F.linear(o.transpose(1, 2).reshape(b, s, d), wo) * so
        return (x + 1.5 * h) @ lm_head.T

    with torch.no_grad():
        ones = torch.ones(d)
        lt_tr = attn_fwd(x_tr, wq_t, wk_t, wv_t, wo_t, ones, ones, ones, ones, qn_t, kn_t, None)
        lt_va = attn_fwd(x_va, wq_t, wk_t, wv_t, wo_t, ones, ones, ones, ones, qn_t, kn_t, None)
        pt_tr, lpt_tr = torch.softmax(lt_tr, -1), torch.log_softmax(lt_tr, -1)
        pt_va, lpt_va = torch.softmax(lt_va, -1), torch.log_softmax(lt_va, -1)

    att = torch.linspace(0.55, 1.35, d).unsqueeze(-1)
    wq_q = _sim_quant_w(wq_t, 3) * att
    wk_q = _sim_quant_w(wk_t, 3) * att
    wv_q = _sim_quant_w(wv_t, 3) * att
    wo_q = _sim_quant_w(wo_t, 3) * att

    sq, sk, sv, so = [torch.ones(d, requires_grad=True) for _ in range(4)]
    qn, kn = torch.zeros(hd, requires_grad=True), torch.zeros(hd, requires_grad=True)
    opt = torch.optim.Adam([sq, sk, sv, so, qn, kn], lr=lr)

    def eval_all() -> dict[str, float]:
        out: dict[str, float] = {}
        with torch.no_grad():
            for tag, kb in (("fp16", None), ("q6", 6), ("q4", 4)):
                ls = attn_fwd(x_va, wq_q, wk_q, wv_q, wo_q, sq, sk, sv, so, qn, kn, kb)
                mean, _, _ = _forward_kl(ls, pt_va, lpt_va)
                out[tag] = mean
        return out

    if train_kv_bits == "skip":
        return eval_all()

    assert train_kv_bits is None or isinstance(train_kv_bits, int)
    best_all = eval_all()
    for step in range(steps):
        opt.zero_grad()
        ls = attn_fwd(x_tr, wq_q, wk_q, wv_q, wo_q, sq, sk, sv, so, qn, kn, train_kv_bits)
        loss = (pt_tr * (lpt_tr - torch.log_softmax(ls, -1))).sum(-1).mean()
        loss.backward()
        opt.step()
        if (step + 1) % 20 == 0 or step == steps - 1:
            cur = eval_all()
            if cur["fp16"] < best_all["fp16"]:
                best_all = cur
    return best_all


def test_qwen4_polish_trainable_vs_frozen_and_dual_gates() -> None:
    """Confirm router/HC projections stay frozen and dual rollback gates stay intact."""
    hc = GatedResidualConnection(
        hc_mult=2,
        hidden_size=8,
        rms_eps=1e-6,
        norm_w=torch.zeros(2, 8),
        down_w=torch.randn(4, 16),
        up_w=torch.randn(16, 4),
        inject_w=torch.randn(2, 16),
    )
    param_names = {n for n, _ in hc.named_parameters()}
    buf_names = {n for n, _ in hc.named_buffers()}
    assert param_names == {"norm_w"}
    assert {"down_w", "up_w", "inject_w"} <= buf_names

    moe = MoEMLPBlock(
        router_w=torch.randn(4, 8),
        top_k=2,
        experts=[],
        shared_expert_gate_w=torch.randn(1, 8),
    )
    assert list(moe.named_parameters()) == []
    assert {"router_w", "shared_expert_gate_w"} <= {n for n, _ in moe.named_buffers()}

    # Dual rollback gates remain strict.
    h = torch.randn(1, 4, 8)
    ok, rel = evaluate_step0_parity(h, h)
    assert ok and rel == 0.0
    bad_ok, _ = evaluate_step0_parity(h, -h)
    assert not bad_ok
    g_ok, _ = evaluate_engine_gate(0.10, 1.00, 0.095, 1.01)
    g_rej, _ = evaluate_engine_gate(0.10, 1.00, 0.100, 1.00)
    assert g_ok and not g_rej

    # Source contract: suh and bias remain frozen in _wrap_linear.
    src = (REPO_ROOT / "src" / "pack_llama" / "polish" / "blocks" / "trunk_builder.py").read_text(
        encoding="utf-8"
    )
    assert "train_suh=False" in src
    assert "train_bias=False" in src


def test_exllamav3_readonly_loader_contracts() -> None:
    """Verify stock exllamav3 loads router gate.weight directly and qbench uses no KV cache."""
    if not EXL3_ROOT.is_dir():
        pytest.skip("exllamav3 sibling checkout not present")
    qwen4_arch = (EXL3_ROOT / "exllamav3" / "architecture" / "qwen4_exp.py").read_text(
        encoding="utf-8"
    )
    assert 'key_routing_gate = "gate"' in qwen4_arch
    assert "router_dtype = torch.float" in qwen4_arch

    linear_src = (EXL3_ROOT / "exllamav3" / "modules" / "linear.py").read_text(encoding="utf-8")
    assert 'key + ".weight"' in linear_src and "float2half = True" in linear_src

    fp16_src = (EXL3_ROOT / "exllamav3" / "modules" / "quant" / "fp16.py").read_text(
        encoding="utf-8"
    )
    assert 't[f"{key}.weight"] = self.weight.T.contiguous()' in fp16_src

    engines_src = (EXL3_ROOT / "eval" / "qbench" / "engines.py").read_text(encoding="utf-8")
    exl3_cls = engines_src.split("class Exl3Backend:", 1)[1].split("class TransformersBackend:", 1)[
        0
    ]
    assert "Cache(" not in exl3_cls
    assert "q6" not in exl3_cls.lower()
    assert "q4" not in exl3_cls.lower()


def test_ablation1_router_and_hc_coadaptation_overfits() -> None:
    """Router and HC co-adaptation lower train KL but worsen held-out val KL vs frozen R/HC."""
    seeds = (0, 1, 2)
    base = [_run_moe_coadaptation(seed=s) for s in seeds]
    rout = [_run_moe_coadaptation(seed=s, train_router=True) for s in seeds]
    hc = [_run_moe_coadaptation(seed=s, train_hc=True) for s in seeds]

    def avg(rows: list[dict[str, float]], key: str) -> float:
        return sum(r[key] for r in rows) / len(rows)

    # Both router and HC fit training data harder than frozen svh+norm.
    assert avg(rout, "tr_last") < avg(base, "tr_last")
    assert avg(hc, "tr_last") < avg(base, "tr_last")
    # Un-gated held-out val KL strictly regresses for both router and HC co-adaptation.
    assert avg(rout, "va_last") > avg(base, "va_last")
    assert avg(hc, "va_last") > avg(base, "va_last")
    # Neither beats frozen baseline on held-out FP16-snapped val KL.
    assert avg(rout, "va_fp16") >= avg(base, "va_fp16") - 1e-4
    assert avg(hc, "va_fp16") >= avg(base, "va_fp16") - 1e-4


def test_ablation2_nonuniform_kl_weighting_degrades_unweighted_mean_fkl() -> None:
    """Entropy-, tail-, and conf-weighted KL strictly degrade unweighted mean forward KL."""
    seeds = (0, 1, 2, 3, 4)
    modes = (
        "baseline",
        "fkl",
        "skewed_0.1",
        "entropy_4",
        "entropy_pure",
        "tail_d05",
        "tail_top20",
        "conf_4",
    )
    results: dict[str, dict[str, float]] = {}
    for m in modes:
        rs = [_run_kl_weighting(seed=s, mode=m) for s in seeds]
        results[m] = {k: sum(r[k] for r in rs) / len(rs) for k in ("mean", "med", "p99")}

    # Optimization genuinely improves KLD strongly over unpolished baseline.
    assert results["fkl"]["mean"] < 0.5 * results["baseline"]["mean"]
    # Skewed FKL (alpha=0.1) stays within 1% of exact FKL mean.
    assert results["skewed_0.1"]["mean"] < 1.01 * results["fkl"]["mean"]
    # Unweighted forward KL is strictly optimal for unweighted mean held-out KL.
    for bad_mode in ("entropy_4", "entropy_pure", "tail_d05", "tail_top20", "conf_4"):
        assert results[bad_mode]["mean"] > results["fkl"]["mean"], (
            f"{bad_mode} mean={results[bad_mode]['mean']:.6f} <= fkl mean={results['fkl']['mean']:.6f}"
        )
    # Tail weighting sacrifices median KLD to pull down p99.
    assert results["tail_top20"]["med"] > results["fkl"]["med"]


def test_ablation3_kv_quant_noise_does_not_beat_fp16_polish() -> None:
    """Simulated Q6/Q4 KV noise during polish does not beat clean FP16 polish on FP16 KLD."""
    seeds = (0, 1, 2)
    unpol = [_run_kv_polish(seed=s, train_kv_bits="skip") for s in seeds]
    fp16_p = [_run_kv_polish(seed=s, train_kv_bits=None) for s in seeds]
    q6_p = [_run_kv_polish(seed=s, train_kv_bits=6) for s in seeds]
    q4_p = [_run_kv_polish(seed=s, train_kv_bits=4) for s in seeds]

    def avg(rows: list[dict[str, float]], key: str) -> float:
        return sum(r[key] for r in rows) / len(rows)

    assert avg(fp16_p, "fp16") < 0.75 * avg(unpol, "fp16")
    assert avg(q6_p, "fp16") >= avg(fp16_p, "fp16") - 1e-4
    assert avg(q4_p, "fp16") > avg(fp16_p, "fp16")


def test_qwen4_mtp_quant_role_and_alignment_audit() -> None:
    """Verify Qwen4 MTP role-aware BF16 guards and read-only audit invariants."""
    for key in (
        "mtp.fc_hidden.weight",
        "mtp.fc_embedding.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
    ):
        assert classify_embedded_mtp_role(key) == ("bf16", None)

    assert classify_embedded_mtp_role("mtp.layers.0.self_attn.q_proj.weight") == ("attn", 8.0)
    assert classify_embedded_mtp_role("mtp.layers.0.mlp.shared_expert.up_proj.weight") == (
        "shared_expert",
        8.0,
    )
    assert classify_embedded_mtp_role("mtp.layers.0.mlp.experts.7.gate_proj.weight") == (
        "expert_gate_up",
        2.5,
    )
    assert classify_embedded_mtp_role("mtp.layers.0.mlp.experts.7.down_proj.weight") == (
        "expert_down",
        3.0,
    )

    # Confirm known audit observations in qwen4_mtp_quant.py (read-only audit).
    src = (REPO_ROOT / "src" / "pack_llama" / "draft" / "quant.py").read_text(encoding="utf-8")
    assert "def _local_logits(" in src
    assert "_norm_map: dict[str, torch.Tensor]" in src
    assert "accepted = best_val < val_before * (1.0 - 1e-4)" in src
    assert "run_embedded_mtp_ab_gate(" in src
    assert 'quant_args["H_out"] = h_out_lm' in src
