"""Decoupled 2-GPU D=3 Hidden-State Mixing (HSM) distillation for Qwen4Exp MTP."""

from __future__ import annotations

import contextlib
import gc
import math
import os
import queue
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ..mtp_opt import assert_no_wiki_c4_drafter_rows, require_quantized_target_dir
from ..traits import read_safetensors_header
from .qwen4_mtp_model import Qwen4ExpMTPConfig, Qwen4ExpMTPModel

# Balanced multi-domain prompt pools matching 40% code/agentic, 25% math/reasoning <think>,
# 20% chat, 15% long-ctx/translation.
DOMAIN_PROMPT_POOLS: dict[str, tuple[tuple[bool, str], ...]] = {
    "code_agentic": (
        (
            False,
            "Implement a lock-free ring buffer in C++20 with cache-line padding and Acquire/Release atomics.",
        ),
        (
            False,
            "Write a Python async task scheduler supporting priority queues, cancellation, and structured error propagation.",
        ),
        (
            False,
            "Design a TypeScript AST codemod that migrates callback-based filesystem calls to async/await with error wrapping.",
        ),
        (
            True,
            "A distributed worker fleet shows intermittent deadlocks under high write contention. Walk through the exact profiling commands and SQL lock-graph queries to isolate the cycle.",
        ),
        (
            False,
            "Write a Rust trait-based binary wire protocol codec with zero-copy slice decoding and CRC32C validation.",
        ),
        (
            True,
            "Convert an incident postmortem into a strict JSON schema report including root cause, blast radius, detection lag, and concrete runbook patches.",
        ),
    ),
    "math_reasoning": (
        (
            True,
            "Prove that the Oracle Approximating Shrinkage intensity minimizes Frobenius risk for Gaussian covariance estimation in the high-dimensional regime.",
        ),
        (
            True,
            "Derive the gradient of the forward KL divergence with truncated top-K support plus exact tail mass with respect to student logits.",
        ),
        (
            True,
            "Show how partial rotary position embeddings preserve relative phase invariance in the rotated subspace while acting as content-only keys in the pass-through subspace.",
        ),
        (
            True,
            "Solve the dynamic programming recurrence for integer-bit knapsack allocation when distortion scales as 4^(-K) per parameter.",
        ),
    ),
    "chat": (
        (
            False,
            "Explain the practical differences between memory-bandwidth-bound decode and compute-bound prefill on modern GPUs in clear plain language.",
        ),
        (
            False,
            "Give me a concise checklist for reviewing a pull request that modifies atomic file replacement and safetensors index generation.",
        ),
        (
            False,
            "Compare structured logging versus distributed tracing for debugging intermittent latency spikes in an inference server.",
        ),
        (
            False,
            "Summarize how speculative decoding preserves the exact target token distribution while multiplying decode throughput.",
        ),
    ),
    "long_ctx_translation": (
        (
            False,
            "Write an encyclopedic technical overview of cache-oblivious matrix transposition, tiled GEMM microkernels, and register blocking across GPU generations.",
        ),
        (
            False,
            "Translate the following engineering specification into natural French, German, and Japanese: 'The draft head combines four uncollapsed residual streams with the next token embedding before running one sparse mixture-of-experts block.'",
        ),
        (
            False,
            "Draft a detailed architecture reference explaining paged KV caches, block tables, prefix sharing, and copy-on-write branching for speculative tree verification.",
        ),
    ),
}

DOMAIN_WEIGHTS: dict[str, float] = {
    "code_agentic": 0.40,
    "math_reasoning": 0.25,
    "chat": 0.20,
    "long_ctx_translation": 0.15,
}


@dataclass(frozen=True)
class Qwen4HSMDistillConfig:
    """Hyperparameters for decoupled 2-GPU D=3 HSM distillation."""

    total_steps: int = 256
    grad_accum: int = 16
    depths: int = 3
    depth_weights: tuple[float, ...] = (1.0, 0.8, 0.64)
    p_mix_start: float = 0.5
    p_mix_end: float = 0.8
    lr_dense: float = 1e-4
    lr_experts: float = 5e-5
    lr_router: float = 2e-5
    warmup_ratio: float = 0.05
    anchor_lambda: float = 2e-4
    max_grad_norm: float = 1.0
    chunk_size: int = 512
    top_k: int = 64
    seq_len_min: int = 1024
    seq_len_max: int = 2048
    on_policy_frac: float = 0.5
    on_policy_max_new_tokens: int = 256
    ring_slots: int = 4
    seed: int = 42
    cal_data_path: Path | None = None
    checkpoint_every_steps: int = 32


@dataclass
class DistillBatch:
    """One micro-batch streamed from GPU 0 producer to GPU 1 student."""

    input_ids: torch.Tensor
    target_hc_stack: torch.Tensor
    top_k_idx: torch.Tensor
    top_k_logprobs: torch.Tensor


class PinnedRingBuffer:
    """Bounded host ring buffer (pinned when CUDA is available) with error propagation."""

    def __init__(self, slots: int = 4) -> None:
        if slots < 1:
            raise ValueError(f"slots must be >= 1, got {slots}")
        self.slots = int(slots)
        self._queue: queue.Queue[DistillBatch | None] = queue.Queue(maxsize=self.slots)
        self._error: BaseException | None = None
        self._closed = False
        self._lock = threading.Lock()

    def put(self, batch: DistillBatch, *, pin: bool = False) -> None:
        if pin and torch.cuda.is_available():
            batch = DistillBatch(
                input_ids=batch.input_ids.pin_memory(),
                target_hc_stack=batch.target_hc_stack.pin_memory(),
                top_k_idx=batch.top_k_idx.pin_memory(),
                top_k_logprobs=batch.top_k_logprobs.pin_memory(),
            )
        self._queue.put(batch)

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            self._error = exc
            self._closed = True
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)

    def get(self) -> DistillBatch | None:
        item = self._queue.get()
        if item is None:
            with self._lock:
                if self._error is not None:
                    raise self._error
            return None
        return item


def linear_p_mix(step: int, total_steps: int, p_start: float = 0.5, p_end: float = 0.8) -> float:
    """Linearly ramp HSM Bernoulli mixing probability from p_start to p_end."""
    if total_steps <= 1:
        return float(p_end)
    frac = max(0.0, min(1.0, float(step) / float(total_steps - 1)))
    return float(p_start + frac * (p_end - p_start))


def cosine_lr_multiplier(step: int, total_steps: int, warmup_ratio: float = 0.05) -> float:
    """Linear warmup followed by cosine decay to 10% of peak LR."""
    if total_steps <= 0:
        return 1.0
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = max(0.0, min(1.0, float(step - warmup_steps) / float(denom)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def sample_domain_prompt(rng: random.Random) -> tuple[str, bool, str]:
    """Sample a (domain, enable_thinking, prompt_text) tuple per DOMAIN_WEIGHTS."""
    domains = list(DOMAIN_WEIGHTS.keys())
    weights = [DOMAIN_WEIGHTS[d] for d in domains]
    dom = rng.choices(domains, weights=weights, k=1)[0]
    think, text = rng.choice(DOMAIN_PROMPT_POOLS[dom])
    return dom, think, text


def _chunk_top_k_tail_kl(
    h_chunk: torch.Tensor,
    lm_head_w: torch.Tensor,
    idx_chunk: torch.Tensor,
    t_logp_chunk: torch.Tensor,
) -> torch.Tensor:
    logits = F.linear(h_chunk.to(lm_head_w.dtype), lm_head_w).float()
    log_z = torch.logsumexp(logits, dim=-1)
    s_topk_logits = logits.gather(-1, idx_chunk)
    s_topk_logp = s_topk_logits - log_z.unsqueeze(-1)

    t_lp = t_logp_chunk.float()
    t_p = t_lp.exp()
    s_p = s_topk_logp.exp()

    kl_topk = (t_p * (t_lp - s_topk_logp)).sum(dim=-1)
    if idx_chunk.shape[-1] >= lm_head_w.shape[0]:
        return kl_topk.sum()
    t_tail = (1.0 - t_p.sum(dim=-1)).clamp_min(0.0)
    s_tail = (1.0 - s_p.sum(dim=-1)).clamp_min(1e-7)
    kl_tail = torch.where(
        t_tail > 1e-7,
        t_tail * (t_tail.clamp_min(1e-7).log() - s_tail.log()),
        torch.zeros_like(t_tail),
    )
    return (kl_topk + kl_tail).sum()


class _ChunkedTopKTailKLFn(torch.autograd.Function):
    """Single-pass chunked exact-LogZ top-K + tail-mass KL with in-place analytical gradient.

    Eliminates backward recompute of the (chunk, vocab) lm_head projection and keeps
    lm_head GEMMs in lm_head_w.dtype (BF16 Tensor Cores on GPU) while accumulating
    logsumexp, KL, and tail scaling strictly in FP32.
    """

    @staticmethod
    def forward(
        ctx: Any,
        h_flat: torch.Tensor,
        lm_head_w: torch.Tensor,
        idx_flat: torch.Tensor,
        lp_flat: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        n_tok = int(h_flat.shape[0])
        grad_h = torch.empty_like(h_flat) if h_flat.requires_grad else None
        total_kl = h_flat.new_zeros((), dtype=torch.float32)
        step = max(1, int(chunk_size))
        w_dtype = lm_head_w.dtype
        has_vocab_tail = idx_flat.shape[-1] < lm_head_w.shape[0]

        with torch.no_grad():
            for start in range(0, n_tok, step):
                end = min(start + step, n_tok)
                hc = h_flat[start:end]
                ic = idx_flat[start:end]
                t_lp = lp_flat[start:end].float()
                t_p = t_lp.exp()

                logits = F.linear(hc.to(w_dtype), lm_head_w).float()
                log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
                s_topk_logp = logits.gather(-1, ic) - log_z
                s_p_topk = s_topk_logp.exp()

                kl_topk = (t_p * (t_lp - s_topk_logp)).sum(dim=-1)
                if has_vocab_tail:
                    t_tail = (1.0 - t_p.sum(dim=-1)).clamp_min(0.0)
                    s_tail = (1.0 - s_p_topk.sum(dim=-1)).clamp_min(1e-7)
                    kl_tail = torch.where(
                        t_tail > 1e-7,
                        t_tail * (t_tail.clamp_min(1e-7).log() - s_tail.log()),
                        torch.zeros_like(t_tail),
                    )
                    total_kl = total_kl + (kl_topk + kl_tail).sum()
                else:
                    total_kl = total_kl + kl_topk.sum()

                if grad_h is not None:
                    logits.sub_(log_z).exp_()
                    if has_vocab_tail:
                        tail_scale = torch.where(
                            t_tail > 1e-7,
                            1.0 - (t_tail / s_tail),
                            torch.ones_like(t_tail),
                        )
                        # Convert logits in-place to exact dL/d(logits):
                        #   p_s - p_t          for v in top-K
                        #   p_s * (1 - T / S)  for v not in top-K
                        logits.mul_(tail_scale.unsqueeze(-1))
                        corr = s_p_topk * (1.0 - tail_scale).unsqueeze(-1) - t_p
                        logits.scatter_add_(1, ic, corr)
                    else:
                        logits.scatter_add_(1, ic, -t_p)
                    grad_h[start:end] = (logits.to(w_dtype) @ lm_head_w).to(h_flat.dtype)

        if grad_h is not None:
            ctx.save_for_backward(grad_h)
            ctx.inv_n = 1.0 / float(n_tok)
        return total_kl / float(n_tok)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (grad_h,) = ctx.saved_tensors
        scale = grad_output.to(dtype=torch.float32) * float(ctx.inv_n)
        return (grad_h.float() * scale).to(grad_h.dtype), None, None, None, None


def compute_chunked_top_k_tail_kl_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    chunk_size: int = 512,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute exact-LogZ top-K + tail-mass forward KL loss in token chunks.

    Materializes only (chunk_size, vocab_size) logits at a time so full-vocabulary
    exact LogZ stays memory-bounded on 248k-vocab checkpoints. Uses the single-pass
    analytical gradient kernel when ``lm_head_weight`` is frozen.
    """
    dim = hidden_states.shape[-1]
    h_flat = hidden_states.reshape(-1, dim)
    idx_flat = teacher_topk_idx.reshape(-1, teacher_topk_idx.shape[-1]).long()
    lp_flat = teacher_topk_logprobs.reshape(-1, teacher_topk_logprobs.shape[-1])
    n_tok = h_flat.shape[0]
    if n_tok == 0:
        return h_flat.sum() * 0.0

    if not lm_head_weight.requires_grad:
        return _ChunkedTopKTailKLFn.apply(
            h_flat, lm_head_weight, idx_flat, lp_flat, int(chunk_size)
        )

    total_kl = h_flat.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, n_tok, step):
        end = min(start + step, n_tok)
        hc = h_flat[start:end]
        ic = idx_flat[start:end]
        lc = lp_flat[start:end]
        if use_checkpoint and hc.requires_grad:
            part = grad_checkpoint(
                _chunk_top_k_tail_kl,
                hc,
                lm_head_weight,
                ic,
                lc,
                use_reentrant=False,
            )
        else:
            part = _chunk_top_k_tail_kl(hc, lm_head_weight, ic, lc)
        total_kl = total_kl + part
    return total_kl / float(n_tok)


def build_param_groups(
    model: Qwen4ExpMTPModel,
    *,
    lr_dense: float = 1e-4,
    lr_experts: float = 5e-5,
    lr_router: float = 2e-5,
) -> list[dict[str, Any]]:
    """Split trainable MTP parameters into dense, expert, and router LR groups."""
    dense: list[nn.Parameter] = []
    experts: list[nn.Parameter] = []
    router: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            "expert_gate_weight" in name
            or "expert_up_weight" in name
            or "expert_down_weight" in name
        ):
            experts.append(param)
        elif name.endswith("mlp.gate.weight") or name.endswith("mlp.shared_expert_gate.weight"):
            router.append(param)
        else:
            dense.append(param)

    groups: list[dict[str, Any]] = []
    if dense:
        groups.append(
            {"params": dense, "lr": float(lr_dense), "base_lr": float(lr_dense), "name": "dense"}
        )
    if experts:
        groups.append(
            {
                "params": experts,
                "lr": float(lr_experts),
                "base_lr": float(lr_experts),
                "name": "experts",
            }
        )
    if router:
        groups.append(
            {
                "params": router,
                "lr": float(lr_router),
                "base_lr": float(lr_router),
                "name": "router",
            }
        )
    return groups


def snapshot_initial_params(
    model: Qwen4ExpMTPModel,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Keep a copy of trainable weights for nonzero-grad masked L2 anchoring."""
    return {
        name: param.detach()
        .to(device=device if device is not None else param.device, dtype=dtype)
        .clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def apply_masked_l2_anchor_(
    model: Qwen4ExpMTPModel,
    init_params: dict[str, torch.Tensor],
    *,
    anchor_lambda: float = 2e-4,
) -> int:
    """Add anchor_lambda * (W - W_init) into grad ONLY where grad != 0.

    Prevents unvisited sparse MoE experts from receiving spurious drift while
    regularizing active parameters toward the pretrained BF16 initialization.
    """
    if anchor_lambda <= 0.0:
        return 0
    anchored_numel = 0
    lam = float(anchor_lambda)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            ref = init_params.get(name)
            if ref is None:
                continue
            mask = param.grad.ne(0)
            if not bool(mask.any()):
                continue
            delta = (
                param.detach().float() - ref.to(device=param.device, dtype=torch.float32)
            ) * lam
            param.grad.add_(delta.to(param.grad.dtype) * mask.to(param.grad.dtype))
            anchored_numel += int(mask.sum().item())
    return anchored_numel


def load_mtp_source_tensors(
    source_dir: Path | str, prefix: str = "mtp."
) -> dict[str, torch.Tensor]:
    """Read only tensors matching ``prefix`` from safetensors shards in ``source_dir``."""
    from safetensors import safe_open

    root = Path(source_dir)
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(root.glob("*.safetensors")):
        hdr, _ = read_safetensors_header(shard)
        keys = [k for k in hdr if k != "__metadata__" and k.startswith(prefix)]
        if not keys:
            continue
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in keys:
                out[k] = f.get_tensor(k)
    return out


def _load_single_tensor_by_key(source_dir: Path, target_key: str) -> torch.Tensor:
    from safetensors import safe_open

    for shard in sorted(source_dir.glob("*.safetensors")):
        hdr, _ = read_safetensors_header(shard)
        if target_key in hdr:
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                return f.get_tensor(target_key)
    raise KeyError(f"tensor {target_key!r} not found in {source_dir}")


def _dequantize_target_lm_head(target_model: Any, out_device: torch.device) -> torch.Tensor:
    lm_head = target_model.modules[target_model.logit_layer_idx]
    inner = lm_head.inner
    if hasattr(inner, "get_weight_tensor"):
        w = inner.get_weight_tensor()
        # EXL3 Linear.get_weight_tensor() returns (in_features, out_features) in some builds.
        if w.shape[0] == lm_head.in_features and w.shape[1] == lm_head.out_features:
            w = w.T
        elif w.shape != (lm_head.out_features, lm_head.in_features):
            raise RuntimeError(
                f"unexpected lm_head weight shape {tuple(w.shape)} "
                f"for ({lm_head.out_features}, {lm_head.in_features})"
            )
    else:
        w = inner.weight
    return w.detach().to(device=out_device, dtype=torch.bfloat16).contiguous()


def _create_adamw(param_groups: list[dict[str, Any]], device: torch.device) -> torch.optim.AdamW:
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        fused=use_fused,
    )


def _load_cal_data_matrix(path: Path) -> torch.Tensor:
    """Load a 2D integer token matrix from a safetensors or .pt calibration file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cal_data_path not found: {p}")
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        data = load_file(str(p), device="cpu")
        for key in ("input_ids", "cal_data", "tokens"):
            t = data.get(key)
            if isinstance(t, torch.Tensor) and t.ndim == 2:
                return t.to(dtype=torch.long).contiguous()
        for t in data.values():
            if isinstance(t, torch.Tensor) and t.ndim == 2 and not t.is_floating_point():
                return t.to(dtype=torch.long).contiguous()
        raise ValueError(f"no 2D integer token tensor found in {p} (keys={sorted(data.keys())})")

    obj = torch.load(p, map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor) and obj.ndim == 2:
        return obj.to(dtype=torch.long).contiguous()
    if isinstance(obj, dict):
        for key in ("input_ids", "cal_data", "tokens"):
            t = obj.get(key)
            if isinstance(t, torch.Tensor) and t.ndim == 2:
                return t.to(dtype=torch.long).contiguous()
    raise ValueError(f"unsupported cal_data format in {p}")


def _sample_cal_window(
    cal_matrix: torch.Tensor,
    rng: random.Random,
    *,
    min_len: int,
    max_len: int,
) -> torch.Tensor:
    """Sample a contiguous non-repeating token window (1, L) from cal_matrix."""
    n_rows, n_cols = int(cal_matrix.shape[0]), int(cal_matrix.shape[1])
    if n_rows < 1 or n_cols < 4:
        raise ValueError(f"cal_matrix shape {tuple(cal_matrix.shape)} too small for sampling")
    eff_max = max(4, min(int(max_len), 2048, n_cols))
    eff_min = max(4, min(int(min_len), eff_max))
    win_len = rng.randint(eff_min, eff_max)
    row_idx = rng.randrange(n_rows)
    max_start = max(0, n_cols - win_len)
    start = rng.randint(0, max_start) if max_start > 0 else 0
    return cal_matrix[row_idx : row_idx + 1, start : start + win_len].contiguous()


def _target_producer_worker(
    target_quant_dir: Path,
    ring: PinnedRingBuffer,
    cfg: Qwen4HSMDistillConfig,
    num_microbatches: int,
    gpu0: torch.device,
    log_fn: Callable[[str], None],
    consumer_done: threading.Event | None = None,
) -> None:
    """Run frozen EXL3 target on GPU 0 and stream (ids, hc_stack, top64) to ring buffer."""
    from exllamav3 import Cache, Config, Generator, GreedySampler, Job, Model, Tokenizer

    t_cfg = None
    t_model = None
    cache = None
    try:
        validated_target = require_quantized_target_dir(
            target_quant_dir,
            context="_target_producer_worker",
        )
        assert validated_target is not None
        assert_no_wiki_c4_drafter_rows(list(DOMAIN_PROMPT_POOLS.keys()))
        for dom_key, pool_entries in DOMAIN_PROMPT_POOLS.items():
            assert_no_wiki_c4_drafter_rows([(dom_key, text) for _think, text in pool_entries])
        if cfg.cal_data_path is not None:
            assert_no_wiki_c4_drafter_rows([Path(cfg.cal_data_path).name])
        if gpu0.type == "cuda":
            torch.cuda.set_device(gpu0)
        cal_matrix = (
            _load_cal_data_matrix(Path(cfg.cal_data_path))
            if cfg.cal_data_path is not None
            else None
        )
        t_cfg = Config.from_directory(str(validated_target))
        t_cfg.max_input_len = max(cfg.seq_len_max, 2048)
        t_model = Model.from_config(t_cfg)
        cache = Cache(t_model, max_num_tokens=max(4096, cfg.seq_len_max * 2), max_history=8)
        tok = Tokenizer.from_config(t_cfg)
        t_model.load(progressbar=False, device=gpu0)

        gen = Generator(model=t_model, cache=cache, tokenizer=tok)
        rng = random.Random(cfg.seed)
        export_keys = {"model.language_model.hyper_connection_mixer"}

        for mb_idx in range(num_microbatches):
            use_on_policy = rng.random() < cfg.on_policy_frac
            if use_on_policy:
                if cal_matrix is not None and rng.random() < 0.5:
                    dom = "cal_prefix"
                    prefix_max = max(64, min(512, cfg.seq_len_max - cfg.on_policy_max_new_tokens))
                    ids = _sample_cal_window(cal_matrix, rng, min_len=64, max_len=prefix_max)
                else:
                    dom, think, prompt_text = sample_domain_prompt(rng)
                    msgs = [{"role": "user", "content": prompt_text}]
                    ids = tok.hf_chat_template(
                        messages=msgs, add_generation_prompt=True, enable_thinking=think
                    )
                job = Job(
                    input_ids=ids,
                    max_new_tokens=cfg.on_policy_max_new_tokens,
                    stop_conditions=t_model.config.eos_token_id_list,
                    sampler=GreedySampler(),
                )
                gen.enqueue(job)
                out_ids = ids
                while gen.num_remaining_jobs():
                    for res in gen.iterate():
                        if res["stage"] == "error":
                            raise res["error"]
                        if "token_ids" in res and res["token_ids"] is not None:
                            tok_t = res["token_ids"]
                            if tok_t.ndim == 1:
                                tok_t = tok_t.unsqueeze(0)
                            out_ids = torch.cat((out_ids, tok_t.to(out_ids.device)), dim=1)
                seq_ids = out_ids[:, : min(cfg.seq_len_max, 2048)]
            elif cal_matrix is not None:
                dom = "cal_tf"
                seq_ids = _sample_cal_window(
                    cal_matrix,
                    rng,
                    min_len=cfg.seq_len_min,
                    max_len=cfg.seq_len_max,
                )
            else:
                dom, think, prompt_text = sample_domain_prompt(rng)
                msgs = [{"role": "user", "content": prompt_text}]
                ids = tok.hf_chat_template(
                    messages=msgs, add_generation_prompt=True, enable_thinking=think
                )
                target_len = rng.randint(cfg.seq_len_min, cfg.seq_len_max)
                # Repeat prompt tokens only when no cal_data_path is supplied.
                if ids.shape[1] < target_len:
                    reps = (target_len + ids.shape[1] - 1) // max(1, ids.shape[1])
                    seq_ids = ids.repeat(1, reps)[:, :target_len]
                else:
                    seq_ids = ids[:, :target_len]

            if seq_ids.shape[1] < 4:
                continue

            with torch.inference_mode():
                # Export pre-collapse hyper_connection_mixer stream stack on GPU 0.
                # Shifted input_ids align state[t] with next token emb(ids[t+1]).
                fwd_params: dict[str, Any] = {
                    "export_state_norm_keys": export_keys,
                    "export_states": [],
                }
                logits = t_model.forward(seq_ids[:, :-1], fwd_params)
                exported = fwd_params.get("export_states") or []
                if not exported:
                    raise RuntimeError(
                        "target forward did not export model.language_model.hyper_connection_mixer state"
                    )
                hc_stack = exported[-1].to(dtype=torch.float16)
                if hc_stack.ndim == 2:
                    hc_stack = hc_stack.unsqueeze(0)
                if hc_stack.ndim == 4:
                    hc_stack = hc_stack.flatten(-2)

                # Compute teacher top-K indices and normalized log-probs over full vocab on GPU 0.
                # Align MTP step d=0 at position t: trunk state hc[t] (after x_t) + emb(x_{t+1})
                # predicts x_{t+2}, matching trunk logits[t+1] (after x_{t+1}).
                logp_full = F.log_softmax(logits[:, 1:, :].float(), dim=-1)
                topk_lp, topk_idx = torch.topk(
                    logp_full, k=min(cfg.top_k, logp_full.shape[-1]), dim=-1
                )

                batch = DistillBatch(
                    input_ids=seq_ids[:, 1:-1].to(device="cpu", dtype=torch.long).contiguous(),
                    target_hc_stack=hc_stack[:, :-1, :]
                    .to(device="cpu", dtype=torch.float16)
                    .contiguous(),
                    top_k_idx=topk_idx.to(device="cpu", dtype=torch.int32).contiguous(),
                    top_k_logprobs=topk_lp.to(device="cpu", dtype=torch.float16).contiguous(),
                )
            ring.put(batch, pin=True)
            if (mb_idx + 1) % max(1, cfg.grad_accum) == 0:
                log_fn(
                    f"[qwen4_mtp_train] producer mb={mb_idx + 1}/{num_microbatches} "
                    f"dom={dom} on_policy={use_on_policy} seq={batch.input_ids.shape[1]}"
                )
    except BaseException as exc:
        ring.fail(exc)
        return
    finally:
        ring.close()
        if consumer_done is not None:
            consumer_done.wait(timeout=600.0)
        if gpu0.type == "cuda" and torch.cuda.is_available():
            with contextlib.suppress(RuntimeError):
                torch.cuda.set_device(gpu0)
        if t_model is not None:
            with contextlib.suppress(Exception):
                t_model.unload()
        if t_cfg is not None:
            with contextlib.suppress(Exception):
                t_cfg.stc.close()
        del cache, t_model, t_cfg
        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(RuntimeError):
                torch.cuda.empty_cache()


def distill_qwen4_mtp_hsm(
    bf16_dir: Path | str,
    target_quant_dir: Path | str,
    out_file: Path | str,
    *,
    cfg: Qwen4HSMDistillConfig | None = None,
    log_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run decoupled 2-GPU D=3 HSM distillation and save distilled BF16 mtp.safetensors."""
    dcfg = cfg or Qwen4HSMDistillConfig()
    validated_target = require_quantized_target_dir(
        target_quant_dir,
        context="distill_qwen4_mtp_hsm",
    )
    assert validated_target is not None
    assert_no_wiki_c4_drafter_rows(list(DOMAIN_PROMPT_POOLS.keys()))
    for dom_key, pool_entries in DOMAIN_PROMPT_POOLS.items():
        assert_no_wiki_c4_drafter_rows([(dom_key, text) for _think, text in pool_entries])
    if dcfg.cal_data_path is not None:
        assert_no_wiki_c4_drafter_rows([Path(dcfg.cal_data_path).name])

    from exllamav3 import Config, Model
    from safetensors.torch import save_file

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError(
            "distill_qwen4_mtp_hsm requires at least 2 CUDA GPUs "
            "(GPU 0 frozen EXL3 target, GPU 1 BF16/FP32 student)"
        )

    bf16_root = Path(bf16_dir)
    target_root = validated_target
    out_path = Path(out_file)
    gpu0 = torch.device("cuda:0")
    gpu1 = torch.device("cuda:1")

    torch.manual_seed(dcfg.seed)
    t0 = time.time()

    # Load frozen BF16 embed_tokens from base BF16 dir and dequantized lm_head from target EXL3.
    embed_w = _load_single_tensor_by_key(bf16_root, "model.language_model.embed_tokens.weight").to(
        device=gpu1, dtype=torch.bfloat16
    )

    tmp_cfg = Config.from_directory(str(target_root))
    tmp_model = Model.from_config(tmp_cfg)
    try:
        lm_mod = tmp_model.modules[tmp_model.logit_layer_idx]
        lm_mod.load(gpu1)
        lm_head_w = _dequantize_target_lm_head(tmp_model, gpu1)
        lm_mod.unload()
    finally:
        tmp_cfg.stc.close()
        del tmp_model, tmp_cfg
        gc.collect()
        torch.cuda.empty_cache()

    # Initialize student Qwen4ExpMTPModel with FP32 master weights on GPU 1 from BF16 mtp.* keys.
    mtp_cfg = Qwen4ExpMTPConfig.from_model_config(bf16_root)
    student = Qwen4ExpMTPModel(mtp_cfg).to(device=gpu1, dtype=torch.float32)
    src_mtp = load_mtp_source_tensors(bf16_root, prefix="mtp.")
    missing, unexpected = student.load_from_mtp_state_dict(src_mtp)
    if missing:
        raise RuntimeError(f"missing MTP source tensors in {bf16_root}: {missing[:10]}")
    if unexpected:
        log_fn(f"[qwen4_mtp_train] ignored {len(unexpected)} unexpected mtp.* keys")

    init_params = snapshot_initial_params(student, device=torch.device("cpu"), dtype=torch.bfloat16)
    param_groups = build_param_groups(
        student,
        lr_dense=dcfg.lr_dense,
        lr_experts=dcfg.lr_experts,
        lr_router=dcfg.lr_router,
    )
    optimizer = _create_adamw(param_groups, gpu1)

    num_microbatches = dcfg.total_steps * dcfg.grad_accum
    ring = PinnedRingBuffer(slots=dcfg.ring_slots)
    consumer_done = threading.Event()
    producer = threading.Thread(
        target=_target_producer_worker,
        args=(target_root, ring, dcfg, num_microbatches, gpu0, log_fn, consumer_done),
        daemon=True,
    )
    producer.start()

    depth_weights = dcfg.depth_weights[: dcfg.depths]
    if len(depth_weights) < dcfg.depths:
        pad = [
            depth_weights[-1] * (0.8 ** (i + 1)) for i in range(dcfg.depths - len(depth_weights))
        ]
        depth_weights = tuple(list(depth_weights) + pad)

    step_losses: list[float] = []
    student.train()
    gen_rng = torch.Generator(device=gpu1).manual_seed(dcfg.seed)
    ckpt_every = int(dcfg.checkpoint_every_steps)

    def _save_atomic() -> float:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
        exported = student.export_mtp_state_dict(dtype=torch.bfloat16)
        try:
            save_file(exported, str(tmp_path), metadata={"format": "pt"})
            fd = os.open(str(tmp_path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp_path, out_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        return round(out_path.stat().st_size / 1e6, 2)

    try:
        for step in range(dcfg.total_steps):
            lr_mult = cosine_lr_multiplier(step, dcfg.total_steps, dcfg.warmup_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_mult
            p_mix = linear_p_mix(step, dcfg.total_steps, dcfg.p_mix_start, dcfg.p_mix_end)

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            valid_mbs = 0

            for _ in range(dcfg.grad_accum):
                batch = ring.get()
                if batch is None:
                    break
                inp_ids = batch.input_ids.to(device=gpu1, non_blocking=True)
                hc_stack = batch.target_hc_stack.to(
                    device=gpu1, dtype=torch.float32, non_blocking=True
                )
                topk_idx = batch.top_k_idx.to(device=gpu1, dtype=torch.long, non_blocking=True)
                topk_lp = batch.top_k_logprobs.to(
                    device=gpu1, dtype=torch.float32, non_blocking=True
                )

                with torch.no_grad():
                    tok_emb = F.embedding(inp_ids, embed_w)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hsm_outs = student.forward_hsm_depths(
                        hc_stack,
                        tok_emb,
                        depths=dcfg.depths,
                        p_mix=p_mix,
                        generator=gen_rng,
                        use_checkpoint=True,
                    )
                    loss = hc_stack.new_zeros((), dtype=torch.float32)
                    for d_idx, (_stack_out, collapsed) in enumerate(hsm_outs):
                        d_loss = compute_chunked_top_k_tail_kl_loss(
                            collapsed,
                            lm_head_w,
                            topk_idx,
                            topk_lp,
                            chunk_size=dcfg.chunk_size,
                            use_checkpoint=True,
                        )
                        loss = loss + float(depth_weights[d_idx]) * d_loss
                    scaled_loss = loss / float(dcfg.grad_accum)

                scaled_loss.backward()
                accum_loss += float(loss.detach().item())
                valid_mbs += 1

            if valid_mbs == 0:
                break

            apply_masked_l2_anchor_(student, init_params, anchor_lambda=dcfg.anchor_lambda)
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad],
                max_norm=dcfg.max_grad_norm,
            )
            optimizer.step()
            mean_loss = accum_loss / float(valid_mbs)
            step_losses.append(mean_loss)
            step_num = step + 1
            if step_num % 10 == 0 or step_num == dcfg.total_steps:
                log_fn(
                    f"[qwen4_mtp_train] step={step_num}/{dcfg.total_steps} "
                    f"loss={mean_loss:.5f} p_mix={p_mix:.3f} lr_mult={lr_mult:.3f}"
                )
            if ckpt_every > 0 and step_num % ckpt_every == 0 and step_num < dcfg.total_steps:
                ckpt_mb = _save_atomic()
                log_fn(
                    f"[qwen4_mtp_train] checkpoint saved at step={step_num}/{dcfg.total_steps} "
                    f"({ckpt_mb:.2f} MB)"
                )
    finally:
        if gpu1.type == "cuda" and torch.cuda.is_available():
            with contextlib.suppress(RuntimeError):
                torch.cuda.synchronize(gpu1)
        consumer_done.set()
        producer.join(timeout=60.0)

    size_mb = _save_atomic()
    elapsed_s = round(time.time() - t0, 1)
    log_fn(
        f"[qwen4_mtp_train] saved distilled BF16 {out_path.name}: {size_mb:.2f} MB in {elapsed_s}s"
    )

    return {
        "out_file": str(out_path),
        "size_mb": size_mb,
        "steps_completed": len(step_losses),
        "loss_initial": step_losses[0] if step_losses else None,
        "loss_final": step_losses[-1] if step_losses else None,
        "elapsed_s": elapsed_s,
    }


__all__ = [
    "DOMAIN_PROMPT_POOLS",
    "DOMAIN_WEIGHTS",
    "DistillBatch",
    "PinnedRingBuffer",
    "Qwen4HSMDistillConfig",
    "apply_masked_l2_anchor_",
    "build_param_groups",
    "compute_chunked_top_k_tail_kl_loss",
    "cosine_lr_multiplier",
    "distill_qwen4_mtp_hsm",
    "linear_p_mix",
    "load_mtp_source_tensors",
    "sample_domain_prompt",
    "snapshot_initial_params",
]
