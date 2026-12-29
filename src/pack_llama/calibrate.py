"""Tier 0: Zero-Gen multi-domain calibration builder, SC-DOpt-Cover selector, and Stage-0 cache utilities."""

from __future__ import annotations

import heapq
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from pack_llama.cal_pools import DEFAULT_STAGE1_LENGTHS, DEFAULT_STAGE5_LENGTHS

DEFAULT_MULTI_DOMAIN_PROMPTS: tuple[list[dict[str, str]], ...] = (
    # 1. Diverse chat & analytical instruction following
    [
        {
            "role": "user",
            "content": (
                "Compare write-ahead logging (WAL) and copy-on-write B-trees for crash recovery "
                "in embedded storage engines. Highlight latency, write amplification, and fsync costs."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "Write-ahead logging appends sequential delta records before mutating pages in place, "
                "yielding low commit latency with a single sequential fsync per transaction group. "
                "Copy-on-write B-trees allocate new leaf-to-root paths on every update, avoiding "
                "in-place corruption and eliminating replay on restart, but paying higher write "
                "amplification proportional to tree height on small random writes."
            ),
        },
    ],
    # 2. Explicit <think> reasoning trace (math + logic)
    [
        {
            "role": "user",
            "content": (
                "A bag has 5 red and 7 blue marbles. Two marbles are drawn without replacement. "
                "What is the exact probability they are different colors?"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "<think>\n"
                "Total marbles = 5 + 7 = 12.\n"
                "Total unordered pairs = C(12, 2) = 12 * 11 / 2 = 66.\n"
                "Pairs with one red and one blue = 5 * 7 = 35.\n"
                "Check: same color pairs = C(5, 2) + C(7, 2) = 10 + 21 = 31. 35 + 31 = 66.\n"
                "gcd(35, 66) = 1, so the fraction is already reduced.\n"
                "</think>\n"
                "The exact probability is 35/66 (approximately 0.5303)."
            ),
        },
    ],
    # 3. Python systems / numerical code
    [
        {
            "role": "user",
            "content": "Write a numerically stable Python function to compute log-sum-exp along the last axis.",
        },
        {
            "role": "assistant",
            "content": (
                "```python\n"
                "import numpy as np\n\n"
                "def logsumexp_last(x: np.ndarray) -> np.ndarray:\n"
                "    arr = np.asarray(x, dtype=np.float64)\n"
                "    m = np.max(arr, axis=-1, keepdims=True)\n"
                "    shifted = np.exp(arr - m)\n"
                "    return np.squeeze(m, axis=-1) + np.log(np.sum(shifted, axis=-1))\n"
                "```"
            ),
        },
    ],
    # 4. C++ low-level systems code
    [
        {
            "role": "user",
            "content": "Show a lock-free single-producer single-consumer ring buffer push in C++20.",
        },
        {
            "role": "assistant",
            "content": (
                "```cpp\n"
                "#include <atomic>\n"
                "#include <cstddef>\n\n"
                "template <typename T, std::size_t N>\n"
                "class SpscRing {\n"
                '    static_assert((N & (N - 1)) == 0, "N must be a power of two");\n'
                "    T buf_[N];\n"
                "    alignas(64) std::atomic<std::size_t> head_{0};\n"
                "    alignas(64) std::atomic<std::size_t> tail_{0};\n"
                "public:\n"
                "    bool try_push(const T& item) noexcept {\n"
                "        const auto t = tail_.load(std::memory_order_relaxed);\n"
                "        const auto next = (t + 1) & (N - 1);\n"
                "        if (next == head_.load(std::memory_order_acquire)) return false;\n"
                "        buf_[t] = item;\n"
                "        tail_.store(next, std::memory_order_release);\n"
                "        return true;\n"
                "    }\n"
                "};\n"
                "```"
            ),
        },
    ],
    # 5. Rust ownership & iterator code
    [
        {
            "role": "user",
            "content": "Implement a zero-copy line splitter in Rust that trims trailing CRLF.",
        },
        {
            "role": "assistant",
            "content": (
                "```rust\n"
                "pub fn clean_lines(input: &str) -> impl Iterator<Item = &str> {\n"
                "    input.split('\\n').map(|line| line.strip_suffix('\\r').unwrap_or(line))\n"
                "}\n"
                "```"
            ),
        },
    ],
    # 6. JSON tool-calling & structured schema output
    [
        {
            "role": "user",
            "content": (
                "Call the telemetry query tool to fetch p99 latency for service 'quant-worker' "
                "over the last 60 minutes and summarize the JSON response."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```json\n"
                "{\n"
                '  "tool_calls": [\n'
                "    {\n"
                '      "id": "call_01",\n'
                '      "type": "function",\n'
                '      "function": {\n'
                '        "name": "query_metrics",\n'
                '        "arguments": {\n'
                '          "service": "quant-worker",\n'
                '          "metric": "http_request_duration_ms",\n'
                '          "quantile": 0.99,\n'
                '          "window_minutes": 60\n'
                "        }\n"
                "      }\n"
                "    }\n"
                "  ]\n"
                "}\n"
                "```\n"
                "Once the tool returns the series, report the peak bucket and any threshold breaches."
            ),
        },
    ],
    # 7. Technical prose (numerical linear algebra & quantization theory)
    [
        {
            "role": "user",
            "content": (
                "Explain why Kronecker-structured Hessian approximations improve block-level "
                "weight quantization compared to isotropic diagonal damping."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "In linear layers, activation covariance H_in captures strong cross-channel "
                "correlations induced by residual streams and attention projections, while "
                "output sensitivity H_out reflects downstream Jacobian curvature. Isotropic "
                "damping ignores off-diagonal error cancellation between correlated weights, "
                "whereas Cholesky-based LDLQ feedback propagates quantization error along "
                "correlated directions so residual distortion concentrates in low-curvature modes."
            ),
        },
    ],
    # 8. Multi-step <think> debugging & verification
    [
        {
            "role": "user",
            "content": (
                "Why might an FP16 matrix multiplication produce NaN even when all weights "
                "have magnitude below 1.0?"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "<think>\n"
                "FP16 max finite value is 65504. Even if |W_ij| < 1.0, two things can overflow:\n"
                "1) Pre-scaling input activations by a large diagonal gauge |suh_i * x_i| > 65504.\n"
                "2) Accumulating a dot product of length d=8192 in FP16 without FP32 accumulation "
                "when activations have outlier channels of magnitude 100+.\n"
                "</think>\n"
                "FP16 overflows above 65504. Large diagonal input scales or outlier activations "
                "can exceed FP16 range before or during accumulation unless inputs are clamped "
                "and GEMM accumulation runs in FP32."
            ),
        },
    ],
)


def _format_prompt_for_tokenizer(
    tokenizer: Any,
    prompt: str | Sequence[dict[str, str]],
) -> str:
    """Format a prompt using tokenizer.apply_chat_template when available, with safe fallback."""
    if isinstance(prompt, str):
        messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
        plain_fallback = prompt
    else:
        messages = [dict(m) for m in prompt]
        plain_fallback = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
        )

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        has_tpl = getattr(tokenizer, "chat_template", None) is not None
        # Allow custom mock tokenizers that implement apply_chat_template without a chat_template attr.
        if has_tpl or not hasattr(tokenizer, "chat_template"):
            try:
                formatted = apply_fn(messages, tokenize=False, add_generation_prompt=False)
                if isinstance(formatted, str) and formatted:
                    return formatted
            except (TypeError, ValueError, KeyError) as exc:
                print(f"[pack-llama] warn: chat template failed: {exc}", file=sys.stderr)
    return plain_fallback


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(t) for t in ids]
    if callable(tokenizer):
        out = tokenizer(text)
        if isinstance(out, dict) and "input_ids" in out:
            return [int(t) for t in out["input_ids"]]
    raise TypeError("tokenizer must provide an encode() method or return {'input_ids': ...}")


def _pack_stream_to_rows(
    stream: list[int],
    n_rows: int,
    seq_len: int,
    *,
    dtype: torch.dtype,
    offset: int = 0,
) -> torch.Tensor:
    """Pack a flat token stream into [n_rows, seq_len] with deterministic wrap-around."""
    if n_rows <= 0:
        return torch.empty((0, seq_len), dtype=dtype)
    if not stream:
        return torch.zeros((n_rows, seq_len), dtype=dtype)
    n_tok = len(stream)
    needed = n_rows * seq_len
    start = offset % n_tok
    buf: list[int] = []
    pos = start
    while len(buf) < needed:
        take = min(needed - len(buf), n_tok - pos)
        buf.extend(stream[pos : pos + take])
        pos = 0
    return torch.tensor(buf, dtype=dtype).view(n_rows, seq_len)


def build_default_calibration_tokens(
    tokenizer: Any,
    stock_wiki_ids: torch.Tensor,
    multi_domain_prompts: Sequence[str | Sequence[dict[str, str]]] | None = None,
    mix_ratio: float = 0.20,
    supp_pool_mult: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Synergy X4 default Zero-Gen calibration pack: 80% stock / 20% multi-domain + 3x supplemental pool."""
    if stock_wiki_ids.ndim == 1:
        wiki = stock_wiki_ids.unsqueeze(0)
    elif stock_wiki_ids.ndim == 2:
        wiki = stock_wiki_ids
    else:
        raise ValueError(
            f"stock_wiki_ids must be 1D or 2D, got shape {tuple(stock_wiki_ids.shape)}"
        )

    n_rows, seq_len = int(wiki.shape[0]), int(wiki.shape[1])
    if n_rows == 0 or seq_len == 0:
        raise ValueError("stock_wiki_ids must be non-empty")

    ratio = float(min(max(mix_ratio, 0.0), 1.0))
    prompts: Sequence[str | Sequence[dict[str, str]]] = (
        DEFAULT_MULTI_DOMAIN_PROMPTS if multi_domain_prompts is None else multi_domain_prompts
    )

    eos_id = getattr(tokenizer, "eos_token_id", None)
    stream: list[int] = []
    for p in prompts:
        text = _format_prompt_for_tokenizer(tokenizer, p)
        toks = _encode_text(tokenizer, text)
        if toks:
            stream.extend(toks)
            if isinstance(eos_id, int):
                stream.append(eos_id)

    if not stream:
        # Fallback to stock tokens if prompts yielded empty stream.
        stream = wiki.detach().to("cpu").reshape(-1).tolist()

    if ratio <= 0.0:
        n_multi = 0
    elif ratio >= 1.0:
        n_multi = n_rows
    else:
        n_multi = max(1, min(n_rows, int(round(n_rows * ratio))))
    n_stock = n_rows - n_multi

    stock_part = wiki[:n_stock].detach().to("cpu").contiguous()
    multi_part = _pack_stream_to_rows(stream, n_multi, seq_len, dtype=wiki.dtype, offset=0)

    if n_stock > 0 and n_multi > 0:
        base_ids = torch.cat([stock_part, multi_part], dim=0)
    elif n_multi > 0:
        base_ids = multi_part
    else:
        base_ids = stock_part

    supp_rows = max(0, int(n_rows * supp_pool_mult))
    supp_offset = (n_multi * seq_len) % max(1, len(stream))
    supp_ids = _pack_stream_to_rows(
        stream, supp_rows, seq_len, dtype=wiki.dtype, offset=supp_offset
    )
    return base_ids, supp_ids


@dataclass(frozen=True, slots=True)
class CandidateRow:
    row_id: int
    tokens: tuple[int, ...]
    cov_sketch: np.ndarray  # [r, r] PSD CountSketched activation covariance
    outlier_peaks: np.ndarray  # [C] squared peak magnitudes on top outlier channels
    expert_counts: np.ndarray  # [E] routed expert hits (upweighted 5x on </think>/EOS)
    source_tag: str = "trace"


def _submodular_score(
    cov_sum: np.ndarray,
    peak_max: np.ndarray,
    expert_sum: np.ndarray,
    outlier_weights: np.ndarray,
    outlier_thresh: np.ndarray,
    beta: float,
    gamma: float,
) -> float:
    sign, logdet = np.linalg.slogdet(cov_sum)
    vol = float(logdet) if sign > 0 else -1e9
    cover = float(
        np.sum(outlier_weights * np.minimum(1.0, peak_max / np.maximum(outlier_thresh, 1e-12)))
    )
    moe = float(np.sum(np.log1p(expert_sum))) if expert_sum.size else 0.0
    return vol + beta * cover + gamma * moe


def select_dopt_cover(
    candidates: list[CandidateRow],
    k: int = 128,
    *,
    lam: float = 1e-2,
    beta: float = 0.5,
    gamma: float = 0.25,
    vis_expert_counts: Sequence[np.ndarray] | None = None,
    text_vis_token_ratio: float = 1.0,
    alpha_vis: float = 0.10,
) -> list[int]:
    """Minoux lazy-greedy maximization of logdet(D-opt) + COVERCAL outliers + RTAQ MoE coverage."""
    n = len(candidates)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return [c.row_id for c in candidates]

    if vis_expert_counts is not None:
        if len(vis_expert_counts) != n:
            raise ValueError(
                f"vis_expert_counts length ({len(vis_expert_counts)}) must match candidates ({n})"
            )
        ratio = float(text_vis_token_ratio)
        a_vis = float(alpha_vis)
        eff_counts: list[np.ndarray] = []
        for idx, c in enumerate(candidates):
            n_text = np.asarray(c.expert_counts, dtype=np.float64)
            n_vis = np.asarray(vis_expert_counts[idx], dtype=np.float64)
            if n_vis.shape != n_text.shape:
                raise ValueError(
                    f"vis_expert_counts[{idx}] shape {n_vis.shape} != expert_counts shape {n_text.shape}"
                )
            eff_counts.append(n_text + ratio * a_vis * n_vis)
    else:
        eff_counts = [np.asarray(c.expert_counts, dtype=np.float64) for c in candidates]

    r = candidates[0].cov_sketch.shape[0]
    n_out = candidates[0].outlier_peaks.shape[0]
    n_exp = eff_counts[0].shape[0]

    all_peaks = np.stack([c.outlier_peaks for c in candidates], axis=0)
    outlier_weights = np.max(all_peaks, axis=0)
    w_sum = float(np.sum(outlier_weights))
    if w_sum > 0:
        outlier_weights = outlier_weights / w_sum
    outlier_thresh = np.maximum(np.percentile(all_peaks, 90, axis=0), 1e-8)

    cov_sum = lam * np.eye(r, dtype=np.float64)
    peak_max = np.zeros(n_out, dtype=np.float64)
    expert_sum = np.zeros(n_exp, dtype=np.float64)
    base_score = _submodular_score(
        cov_sum, peak_max, expert_sum, outlier_weights, outlier_thresh, beta, gamma
    )

    heap: list[tuple[float, int, int]] = []
    for idx, c in enumerate(candidates):
        sc = _submodular_score(
            cov_sum + c.cov_sketch,
            np.maximum(peak_max, c.outlier_peaks),
            expert_sum + eff_counts[idx],
            outlier_weights,
            outlier_thresh,
            beta,
            gamma,
        )
        heapq.heappush(heap, (-(sc - base_score), 0, idx))

    selected: list[int] = []
    for step in range(1, k + 1):
        while heap:
            neg_gain, evaluated_at, idx = heapq.heappop(heap)
            if evaluated_at == step or not heap:
                c = candidates[idx]
                cov_sum = cov_sum + c.cov_sketch
                peak_max = np.maximum(peak_max, c.outlier_peaks)
                expert_sum = expert_sum + eff_counts[idx]
                base_score += -neg_gain
                selected.append(c.row_id)
                break
            c = candidates[idx]
            new_sc = _submodular_score(
                cov_sum + c.cov_sketch,
                np.maximum(peak_max, c.outlier_peaks),
                expert_sum + eff_counts[idx],
                outlier_weights,
                outlier_thresh,
                beta,
                gamma,
            )
            gain = new_sc - base_score
            if gain >= -heap[0][0] - 1e-12:
                cov_sum = cov_sum + c.cov_sketch
                peak_max = np.maximum(peak_max, c.outlier_peaks)
                expert_sum = expert_sum + eff_counts[idx]
                base_score = new_sc
                selected.append(c.row_id)
                break
            heapq.heappush(heap, (-gain, step, idx))
    return selected


def build_boundary_token_weights(
    rows: Sequence[Sequence[int]],
    *,
    response_starts: Sequence[int | None] | None = None,
    post_think_starts: Sequence[int | None] | None = None,
    weight: float = 4.0,
    window: int = 32,
) -> list[list[float]]:
    """Build per-token weights upweighting first ``window`` assistant response and post-</think> tokens."""
    n = len(rows)
    w_val = float(weight)
    win = int(window)
    if w_val < 0.0:
        raise ValueError(f"weight must be >= 0, got {w_val}")
    if win < 0:
        raise ValueError(f"window must be >= 0, got {win}")
    if response_starts is not None and len(response_starts) != n:
        raise ValueError(f"response_starts length ({len(response_starts)}) must match rows ({n})")
    if post_think_starts is not None and len(post_think_starts) != n:
        raise ValueError(
            f"post_think_starts length ({len(post_think_starts)}) must match rows ({n})"
        )

    out: list[list[float]] = []
    for i, row in enumerate(rows):
        row_len = len(row)
        weights = [1.0] * row_len
        if win > 0 and row_len > 0:
            if response_starts is not None:
                start = response_starts[i]
                if start is not None and start >= 0:
                    end = min(row_len, int(start) + win)
                    for j in range(int(start), end):
                        if w_val > weights[j]:
                            weights[j] = w_val
            if post_think_starts is not None:
                p_start = post_think_starts[i]
                if p_start is not None and p_start >= 0:
                    end = min(row_len, int(p_start) + win)
                    for j in range(int(p_start), end):
                        if w_val > weights[j]:
                            weights[j] = w_val
        out.append(weights)
    return out


def build_vlm_token_weights(
    rows: Sequence[Sequence[int]],
    *,
    image_token_id: int | None = None,
    visual_masks: Sequence[Sequence[bool | int]] | None = None,
    alpha_vis: float = 0.10,
) -> list[list[float]]:
    """Build per-token weights downweighting visual patch tokens by ``alpha_vis``."""
    n = len(rows)
    a_vis = float(alpha_vis)
    if a_vis < 0.0:
        raise ValueError(f"alpha_vis must be >= 0, got {a_vis}")
    if visual_masks is not None and len(visual_masks) != n:
        raise ValueError(f"visual_masks length ({len(visual_masks)}) must match rows ({n})")

    img_tok = int(image_token_id) if image_token_id is not None else None
    out: list[list[float]] = []
    for i, row in enumerate(rows):
        row_len = len(row)
        weights = [1.0] * row_len
        if img_tok is not None:
            for j, tok in enumerate(row):
                if int(tok) == img_tok:
                    weights[j] = a_vis
        if visual_masks is not None:
            mask = visual_masks[i]
            if len(mask) != row_len:
                raise ValueError(
                    f"visual_masks[{i}] length ({len(mask)}) must match row length ({row_len})"
                )
            for j, flag in enumerate(mask):
                if bool(flag):
                    weights[j] = a_vis
        out.append(weights)
    return out


def write_multiscale_cal(
    out_path: Path | str,
    rows: Sequence[Sequence[int]],
    *,
    pad_token_id: int = 0,
    max_cols: int = 8192,
    token_weights: Sequence[Sequence[float]] | None = None,
) -> Path:
    """Write stock exllamav3 cal.safetensors with native variable-length 'lengths' and optional 'token_weights'."""
    if not rows:
        raise ValueError("rows must be non-empty")
    if token_weights is not None and len(token_weights) != len(rows):
        raise ValueError(
            f"token_weights length ({len(token_weights)}) must match rows ({len(rows)})"
        )
    trimmed = [list(r[:max_cols]) for r in rows]
    cols = max(len(r) for r in trimmed)
    ids = torch.full((len(trimmed), cols), pad_token_id, dtype=torch.int32)
    lengths = torch.empty((len(trimmed),), dtype=torch.int32)
    for i, r in enumerate(trimmed):
        lengths[i] = len(r)
        if r:
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
    tensors: dict[str, torch.Tensor] = {"input_ids": ids, "lengths": lengths}
    if token_weights is not None:
        weights_t = torch.zeros((len(trimmed), cols), dtype=torch.float32)
        for i, r in enumerate(trimmed):
            w_row = list(token_weights[i][: len(r)])
            if len(w_row) != len(r):
                raise ValueError(
                    f"token_weights[{i}] length ({len(w_row)}) must match trimmed row length ({len(r)})"
                )
            if w_row:
                weights_t[i, : len(w_row)] = torch.tensor(w_row, dtype=torch.float32)
        tensors["token_weights"] = weights_t
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    return path


def pack_dual_tau_teacher(
    logits: torch.Tensor,
    *,
    top_k: int = 64,
    tau_hi: float = 1.5,
) -> dict[str, torch.Tensor]:
    """Pack un-renormalized Top-K log-probs + exact tail log-prob at tau=1.0 and tau=tau_hi."""
    x = logits.detach().to(torch.float32)
    vocab = x.shape[-1]
    k = min(top_k, vocab - 1) if vocab > 1 else 1
    top_vals, top_ids = torch.topk(x, k=k, dim=-1, largest=True, sorted=True)

    lse_t1 = torch.logsumexp(x, dim=-1)
    top_lp_t1 = top_vals - lse_t1.unsqueeze(-1)
    top_mass_t1 = torch.exp(top_lp_t1).sum(dim=-1).clamp(max=1.0 - 1e-7)
    tail_lp_t1 = torch.log1p(-top_mass_t1)

    x_hi = x / tau_hi
    lse_hi = torch.logsumexp(x_hi, dim=-1)
    top_hi_lp = (top_vals / tau_hi) - lse_hi.unsqueeze(-1)
    top_hi_mass = torch.exp(top_hi_lp).sum(dim=-1).clamp(max=1.0 - 1e-7)
    tail_lp_hi = torch.log1p(-top_hi_mass)

    return {
        "topk_ids": top_ids.to(torch.int32).contiguous(),
        "topk_logprobs_t1": top_lp_t1.to(torch.float16).contiguous(),
        "tail_logprob_t1": tail_lp_t1.to(torch.float16).contiguous(),
        "tail_logprob_thi": tail_lp_hi.to(torch.float16).contiguous(),
        "lse_t1": lse_t1.to(torch.float16).contiguous(),
        "lse_thi": lse_hi.to(torch.float16).contiguous(),
        "tau_hi": torch.tensor([tau_hi], dtype=torch.float32),
    }


def pack_sign_masks(signs: dict[str, torch.Tensor], out_path: Path | str) -> Path:
    """Bit-pack +-1 sign vectors into 1-bit uint8 tensors for Stage-0 cross-rung sharing."""
    packed: dict[str, torch.Tensor] = {}
    for key, vec in signs.items():
        bits = (vec.detach().to("cpu").flatten() >= 0).numpy().astype(np.uint8)
        n = int(bits.size)
        arr = np.packbits(bits, bitorder="little")
        packed[f"{key}.bits"] = torch.from_numpy(arr.copy())
        packed[f"{key}.len"] = torch.tensor([n], dtype=torch.int32)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(packed, str(path))
    return path


def unpack_sign_masks(path: Path | str) -> dict[str, torch.Tensor]:
    """Unpack 1-bit sign masks back to +-1.0 float32 tensors."""
    raw = load_file(str(path))
    out: dict[str, torch.Tensor] = {}
    for key in list(raw.keys()):
        if not key.endswith(".bits"):
            continue
        base = key[: -len(".bits")]
        n = int(raw[f"{base}.len"].item())
        bits = np.unpackbits(raw[key].numpy(), bitorder="little")[:n]
        out[base] = torch.from_numpy(np.where(bits > 0, 1.0, -1.0).astype(np.float32))
    return out


_DEFAULT_STANDARD_CAL_MAX_TOKENS = 786432


def resolve_effective_cal_rows(
    cal_rows: int,
    cal_cols: int,
    cal_data: Path | str | None,
    *,
    max_tokens: int = _DEFAULT_STANDARD_CAL_MAX_TOKENS,
    log_clamp: bool = True,
) -> int:
    """Clamp bundled standard_cal_data rows so cal_rows * cal_cols stays within corpus token budget."""
    import sys

    rows = max(1, int(cal_rows))
    cols = max(1, int(cal_cols))
    if cal_data is not None:
        return rows
    if rows * cols > max_tokens:
        clamped = max(32, max_tokens // cols)
        if clamped < rows:
            if log_clamp:
                print(
                    f"[pack-llama] clamping standard_cal_data cal_rows {rows} -> {clamped} "
                    f"(cal_cols={cols}, budget={max_tokens} tokens)",
                    file=sys.stderr,
                )
            return clamped
    return rows


def load_auto_cal_rows(
    in_dir: Path | str,
    cal_data: Path | str | None,
    *,
    max_rows: int = 32,
    max_cols: int = 1024,
    tokenizer_dir: Path | str | None = None,
    max_tokens: int = _DEFAULT_STANDARD_CAL_MAX_TOKENS,
    exclude_random_tail: bool = False,
    shuffle_seed: int | None = None,
) -> list[torch.Tensor]:
    """Load calibration rows from -cd safetensors (respecting optional lengths) or bundled exllamav3 corpus.

    When cal_data is None and exclude_random_tail is True, strips the trailing random_data
    bucket from exllamav3's get_default_calibration mix. When shuffle_seed is provided,
    deterministically permutes the returned rows using a CPU torch.Generator.
    """
    rows: list[torch.Tensor]
    if cal_data is not None and Path(cal_data).is_file():
        tensors = load_file(str(cal_data))
        ids = tensors.get("input_ids")
        if ids is None:
            ids = next(iter(tensors.values()))
        lengths = tensors.get("lengths")
        n_rows = min(max_rows, int(ids.shape[0]))
        rows = []
        for i in range(n_rows):
            row_len = min(max_cols, int(ids.shape[1]))
            if isinstance(lengths, torch.Tensor) and i < int(lengths.numel()):
                row_len = max(1, min(row_len, int(lengths[i].item())))
            rows.append(ids[i : i + 1, :row_len].contiguous())
    else:
        from exllamav3 import Config, Tokenizer
        from exllamav3.conversion.calibration_data import (
            get_default_calibration,
        )

        eff_rows = resolve_effective_cal_rows(
            max_rows, max_cols, cal_data=None, max_tokens=max_tokens
        )
        tok_dir = Path(tokenizer_dir) if tokenizer_dir is not None else Path(in_dir)
        cfg_obj = Config.from_directory(str(tok_dir))
        tok = Tokenizer.from_config(cfg_obj)
        rows = list(get_default_calibration({"cal_rows": eff_rows, "cal_cols": max_cols}, tok))
        if exclude_random_tail and rows:
            real_count = sum(max(1, int(w / 135 * eff_rows)) for w in (20, 20, 10, 10, 50, 5))
            if len(rows) > real_count:
                keep = max(1, min(real_count, len(rows) - 1))
                rows = rows[:keep]

    if shuffle_seed is not None and len(rows) > 1:
        gen = torch.Generator(device="cpu").manual_seed(int(shuffle_seed))
        perm = torch.randperm(len(rows), generator=gen).tolist()
        rows = [rows[idx] for idx in perm]
    return rows


_DEFAULT_ANCHOR_WEIGHTS: dict[str, float] = {
    "c4": 0.34,
    "code": 0.28,
    "multilingual": 0.16,
    "technical": 0.12,
    "wiki": 0.10,
    "tiny": 0.0,
}


def _resolve_standard_cal_data_dir(cal_data_dir: Path | None = None) -> Path:
    if cal_data_dir is not None:
        return Path(cal_data_dir)
    import exllamav3.conversion.calibration_data as _cd_mod

    return Path(_cd_mod.__file__).resolve().parent / "standard_cal_data"


def _chunk_stream_non_overlapping(stream: Sequence[int], seq_len: int) -> list[list[int]]:
    n = len(stream) // seq_len
    return [list(stream[i * seq_len : (i + 1) * seq_len]) for i in range(n)]


def _dedup_row_lists(rows: Sequence[Sequence[int]]) -> list[list[int]]:
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    for r in rows:
        t = tuple(int(x) for x in r)
        if t and t not in seen:
            seen.add(t)
            out.append(list(t))
    return out


def _normalize_anchor_weights(wiki_cap: float) -> dict[str, float]:
    w_wiki = min(max(float(wiki_cap), 0.0), 0.50)
    base = {
        "c4": _DEFAULT_ANCHOR_WEIGHTS["c4"],
        "code": _DEFAULT_ANCHOR_WEIGHTS["code"],
        "multilingual": _DEFAULT_ANCHOR_WEIGHTS["multilingual"],
        "technical": _DEFAULT_ANCHOR_WEIGHTS["technical"],
    }
    rem = max(0.0, 1.0 - w_wiki)
    base_sum = sum(base.values())
    weights = {k: (v / base_sum) * rem for k, v in base.items()}
    weights["wiki"] = w_wiki
    # Reserve small tiny slice only if non-wiki headroom exists and tiny file is present.
    tiny_share = min(0.04, weights["c4"] * 0.1)
    weights["c4"] -= tiny_share
    weights["tiny"] = tiny_share
    return weights


def load_balanced_anchor_rows(
    tokenizer: Any,
    *,
    n_rows: int,
    seq_len: int,
    wiki_cap: float = 0.10,
    seed: int = 2026,
    cal_data_dir: Path | None = None,
) -> tuple[list[list[int]], dict[str, int]]:
    """Load non-overlapping multi-domain real anchor rows (0% random_data, wiki <= wiki_cap)."""
    import random

    if n_rows <= 0 or seq_len <= 0:
        return [], {}
    data_dir = _resolve_standard_cal_data_dir(cal_data_dir)
    rng = random.Random(int(seed))
    weights = _normalize_anchor_weights(wiki_cap)

    pools: dict[str, list[list[int]]] = {}
    for name in ("c4", "code", "multilingual", "technical", "wiki", "tiny"):
        fp = data_dir / f"{name}.utf8"
        if not fp.is_file():
            pools[name] = []
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        toks = _encode_text(tokenizer, text)
        chunks = _dedup_row_lists(_chunk_stream_non_overlapping(toks, int(seq_len)))
        rng.shuffle(chunks)
        pools[name] = chunks

    # Proportional integer quotas capped by available unique chunks; redistribute any shortfall.
    quotas = {name: int(round(weights[name] * n_rows)) for name in pools}
    # Ensure total target starts at n_rows (adjust largest available pool).
    active = [name for name, ch in pools.items() if ch]
    if not active:
        return [], {}
    for name in list(quotas.keys()):
        quotas[name] = min(quotas[name], len(pools[name]))
    assigned = sum(quotas.values())
    if assigned > n_rows:
        for name in sorted(active, key=lambda k: quotas[k], reverse=True):
            if assigned <= n_rows:
                break
            drop = min(quotas[name], assigned - n_rows)
            quotas[name] -= drop
            assigned -= drop
    while assigned < n_rows:
        spare = [name for name in active if quotas[name] < len(pools[name])]
        if not spare:
            break
        # Prefer pools with largest weight/quota headroom while respecting wiki_cap ceiling.
        wiki_max = int(round(min(max(float(wiki_cap), 0.0), 0.50) * n_rows))
        non_wiki_spare = [name for name in spare if name != "wiki"]
        cand = (
            non_wiki_spare
            if non_wiki_spare
            else [name for name in spare if quotas[name] < wiki_max]
        )
        if not cand:
            break
        best = max(
            cand, key=lambda k: (weights[k] / max(1, quotas[k] + 1), len(pools[k]) - quotas[k])
        )
        quotas[best] += 1
        assigned += 1

    counts: dict[str, int] = {}
    named_selected: list[tuple[str, list[list[int]]]] = []
    for name in ("c4", "code", "multilingual", "technical", "wiki", "tiny"):
        take = quotas.get(name, 0)
        if take > 0:
            named_selected.append((name, pools[name][:take]))
            counts[name] = take
    interleaved, _labels = interleave_stratified_rows(named_selected, seed=seed)
    return interleaved, counts


def interleave_stratified_rows(
    named_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    *,
    seed: int = 2026,
) -> tuple[list[list[int]], list[str]]:
    """Deterministically shuffle each bucket and smooth-interleave so any prefix matches full mix."""
    import random

    rng = random.Random(int(seed))
    items: list[tuple[str, list[list[int]]]] = []
    for name, bucket in named_buckets:
        rows = [list(int(x) for x in r) for r in bucket if len(r) > 0]
        if rows:
            rng.shuffle(rows)
            items.append((str(name), rows))
    if not items:
        return [], []

    totals = [len(rows) for _, rows in items]
    grand_total = sum(totals)
    cursors = [0] * len(items)
    credits = [0.0] * len(items)

    out_rows: list[list[int]] = []
    out_labels: list[str] = []
    for _ in range(grand_total):
        best_i = -1
        best_cred = -1e18
        for i, total in enumerate(totals):
            if cursors[i] >= total:
                continue
            credits[i] += total / grand_total
            if credits[i] > best_cred:
                best_cred = credits[i]
                best_i = i
        if best_i < 0:
            break
        credits[best_i] -= 1.0
        name, rows = items[best_i]
        out_rows.append(rows[cursors[best_i]])
        out_labels.append(name)
        cursors[best_i] += 1
    return out_rows, out_labels


def _collect_ngram_set(rows: Sequence[Sequence[int]], ngram_n: int) -> set[tuple[int, ...]]:
    grams: set[tuple[int, ...]] = set()
    if ngram_n <= 0:
        return grams
    for row in rows:
        t = tuple(int(x) for x in row)
        if len(t) < ngram_n:
            continue
        for i in range(len(t) - ngram_n + 1):
            grams.add(t[i : i + ngram_n])
    return grams


def _count_ngram_overlap(
    ref_grams: set[tuple[int, ...]],
    rows: Sequence[Sequence[int]],
    ngram_n: int,
) -> int:
    if not ref_grams or ngram_n <= 0:
        return 0
    hits = 0
    for row in rows:
        t = tuple(int(x) for x in row)
        if len(t) < ngram_n:
            continue
        for i in range(len(t) - ngram_n + 1):
            if t[i : i + ngram_n] in ref_grams:
                hits += 1
    return hits


def _filter_disjoint_rows(
    candidates: Sequence[Sequence[int]],
    forbidden_grams: set[tuple[int, ...]],
    forbidden_rows: set[tuple[int, ...]],
    ngram_n: int,
) -> list[list[int]]:
    clean: list[list[int]] = []
    for row in candidates:
        t = tuple(int(x) for x in row)
        if not t or t in forbidden_rows:
            continue
        if (
            forbidden_grams
            and ngram_n > 0
            and len(t) >= ngram_n
            and any(t[i : i + ngram_n] in forbidden_grams for i in range(len(t) - ngram_n + 1))
        ):
            continue
        clean.append(list(t))
    return clean


def verify_cal_disjointness(
    train_rows: Sequence[Sequence[int]],
    val_rows: Sequence[Sequence[int]],
    eval_rows: Sequence[Sequence[int]] = (),
    *,
    ngram_n: int = 16,
    raise_on_overlap: bool = True,
) -> dict[str, Any]:
    """Verify zero exact duplicates and zero ngram_n-gram token overlap across train/val/eval."""
    tr_t = [tuple(int(x) for x in r) for r in train_rows]
    va_t = [tuple(int(x) for x in r) for r in val_rows]
    ev_t = [tuple(int(x) for x in r) for r in eval_rows]

    tr_set = set(tr_t)
    va_set = set(va_t)
    ev_set = set(ev_t)
    dup_train = len(tr_t) - len(tr_set)
    dup_val = len(va_t) - len(va_set)
    exact_tv = len(tr_set & va_set)
    exact_te = len(tr_set & ev_set)
    exact_ve = len(va_set & ev_set)

    tr_grams = _collect_ngram_set(tr_t, ngram_n)
    tv_hits = _count_ngram_overlap(tr_grams, va_t, ngram_n)
    te_hits = _count_ngram_overlap(tr_grams, ev_t, ngram_n)
    va_grams = _collect_ngram_set(va_t, ngram_n) if ev_t else set()
    ve_hits = _count_ngram_overlap(va_grams, ev_t, ngram_n) if ev_t else 0

    passed = (
        dup_train == 0
        and dup_val == 0
        and exact_tv == 0
        and exact_te == 0
        and exact_ve == 0
        and tv_hits == 0
        and te_hits == 0
        and ve_hits == 0
    )
    audit = {
        "unique_train": len(tr_set),
        "unique_val": len(va_set),
        "dup_train": dup_train,
        "dup_val": dup_val,
        "exact_train_val": exact_tv,
        "exact_train_eval": exact_te,
        "exact_val_eval": exact_ve,
        "train_val_16gram_hits": tv_hits,
        "train_eval_16gram_hits": te_hits,
        "val_eval_16gram_hits": ve_hits,
        "ngram_n": int(ngram_n),
        "passed": passed,
    }
    if raise_on_overlap and not passed:
        raise ValueError(f"Calibration disjointness audit failed: {audit}")
    return audit


def _assign_multiscale_lengths_aligned(
    rows: list[list[int]],
    weights: list[list[float]] | None,
    labels: list[str],
    length_distribution: Sequence[tuple[int, float]],
) -> tuple[list[list[int]], list[list[float]] | None, list[str]]:
    """Slice rows (and aligned token weights) to match length_distribution while preserving order."""
    n = len(rows)
    if n == 0:
        return [], ([] if weights is not None else None), []
    total_w = sum(max(float(w), 0.0) for _, w in length_distribution)
    if total_w <= 0.0:
        raise ValueError("length_distribution weights must sum to > 0")
    norm_dist = [(int(length), max(float(w), 0.0) / total_w) for length, w in length_distribution]

    quotas: list[tuple[int, int]] = []
    assigned = 0
    for idx, (length, frac) in enumerate(norm_dist):
        if idx == len(norm_dist) - 1:
            q = max(0, n - assigned)
        else:
            q = min(max(0, n - assigned), int(round(n * frac)))
            assigned += q
        quotas.append((length, q))

    target_lens: list[int] = [len(r) for r in rows]
    used = [False] * n
    for t_len, q in sorted(quotas, key=lambda x: x[0], reverse=True):
        if q <= 0:
            continue
        picked = 0
        # First pass: rows long enough to fill t_len cleanly from position 0.
        for i in range(n):
            if picked >= q:
                break
            if not used[i] and len(rows[i]) >= t_len:
                target_lens[i] = t_len
                used[i] = True
                picked += 1
        # Second pass: assign longest remaining unused rows, truncated to t_len.
        if picked < q:
            rem = sorted(
                (i for i in range(n) if not used[i]), key=lambda i: len(rows[i]), reverse=True
            )
            for i in rem:
                if picked >= q:
                    break
                target_lens[i] = min(len(rows[i]), t_len)
                used[i] = True
                picked += 1

    out_rows = [rows[i][: target_lens[i]] for i in range(n)]
    out_weights: list[list[float]] | None = None
    if weights is not None:
        out_weights = [weights[i][: len(out_rows[i])] for i in range(n)]
    return out_rows, out_weights, list(labels)


def _interleave_stratified_with_weights(
    named_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    *,
    row_weights: dict[tuple[int, ...], list[float]] | None = None,
    seed: int = 2026,
) -> tuple[list[list[int]], list[list[float]] | None, list[str]]:
    """Stratified interleave preserving aligned per-token weight vectors when provided."""
    rows, labels = interleave_stratified_rows(named_buckets, seed=seed)
    if row_weights is None:
        return rows, None, labels
    w_out: list[list[float]] = []
    for r in rows:
        w = row_weights.get(tuple(r))
        if w is not None and len(w) >= len(r):
            w_out.append(list(w[: len(r)]))
        else:
            w_out.append([1.0] * len(r))
    return rows, w_out, labels


def _alloc_proportional(
    total: int,
    norm_weights: dict[str, float],
    avail: dict[str, int],
) -> dict[str, int]:
    """Allocate integer quotas summing up to ``total`` respecting per-pool availability."""
    keys = sorted(avail.keys())
    if total <= 0 or not keys:
        return {k: 0 for k in keys}
    want = {k: min(int(round(total * norm_weights.get(k, 0.0))), avail[k]) for k in keys}
    assigned = sum(want.values())
    while assigned > total:
        k_big = max(keys, key=lambda k: want[k])
        want[k_big] -= 1
        assigned -= 1
    while assigned < total:
        spare = [k for k in keys if want[k] < avail[k]]
        if not spare:
            break
        k_pick = max(
            spare,
            key=lambda k: (norm_weights.get(k, 0.0) * total - want[k], avail[k] - want[k]),
        )
        want[k_pick] += 1
        assigned += 1
    return want


def build_model_adapted_cal_pack(
    out_train_path: Path | str,
    out_val_path: Path | str,
    *,
    anchor_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    on_policy_rows: Sequence[Sequence[int]],
    specialized_rows: Sequence[Sequence[int]] = (),
    specialized_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]] = (),
    length_distribution: Sequence[tuple[int, float]] | None = None,
    token_weights_map: dict[Any, Any] | None = None,
    n_train: int = 256,
    n_val: int = 32,
    max_cols: int = 4096,
    anchor_ratio: float = 0.50,
    specialized_ratio: float = 0.0,
    pad_token_id: int = 0,
    seed: int = 2026,
    eval_rows: Sequence[Sequence[int]] = (),
    ngram_n: int = 16,
) -> dict[str, Any]:
    """Build stratified-interleaved, strictly disjoint train + Stage-5 val calibration safetensors."""
    import random
    from collections import Counter

    eff_max_cols = int(max_cols)
    if length_distribution:
        eff_max_cols = max(eff_max_cols, max(int(ln) for ln, _ in length_distribution))

    rng = random.Random(int(seed))
    ev_rows_t = [tuple(int(x) for x in r[:eff_max_cols]) for r in eval_rows if len(r) > 0]
    ev_set = set(ev_rows_t)
    ev_grams = _collect_ngram_set(ev_rows_t, ngram_n)

    row_weights: dict[tuple[int, ...], list[float]] | None = (
        {} if token_weights_map is not None else None
    )

    def _register_weights(bucket_name: str, raw_rows: Sequence[Sequence[int]]) -> None:
        if row_weights is None or token_weights_map is None:
            return
        by_name = token_weights_map.get(bucket_name)
        use_seq = (
            isinstance(by_name, Sequence)
            and not isinstance(by_name, (str, bytes))
            and len(by_name) == len(raw_rows)
        )
        for idx, raw in enumerate(raw_rows):
            trimmed = [int(x) for x in raw[:eff_max_cols]]
            if len(trimmed) < 2:
                continue
            t_key = tuple(trimmed)
            if use_seq and isinstance(by_name, Sequence):
                w_src = by_name[idx]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]
            elif t_key in token_weights_map:
                w_src = token_weights_map[t_key]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]
            elif tuple(int(x) for x in raw) in token_weights_map:
                w_src = token_weights_map[tuple(int(x) for x in raw)]
                row_weights[t_key] = [float(x) for x in w_src[: len(trimmed)]]

    def _prep_pool(bucket_name: str, raw_rows: Sequence[Sequence[int]]) -> list[list[int]]:
        _register_weights(bucket_name, raw_rows)
        trimmed = [list(int(x) for x in r[:eff_max_cols]) for r in raw_rows if len(r) >= 2]
        dedup = _dedup_row_lists(trimmed)
        if ev_set or ev_grams:
            dedup = _filter_disjoint_rows(dedup, ev_grams, ev_set, ngram_n)
        rng.shuffle(dedup)
        return dedup

    anchor_pool: list[list[int]] = []
    for b_name, bucket in anchor_buckets:
        anchor_pool.extend(_prep_pool(b_name, bucket))
    if token_weights_map is not None and "anchor" in token_weights_map:
        _register_weights("anchor", anchor_pool)
    anchor_pool = _dedup_row_lists(anchor_pool)
    rng.shuffle(anchor_pool)
    on_policy_pool = _prep_pool("on_policy", on_policy_rows)

    specialized_pool: list[list[int]] = []
    if specialized_rows:
        specialized_pool.extend(_prep_pool("specialized", specialized_rows))
    for s_name, s_bucket in specialized_buckets:
        specialized_pool.extend(_prep_pool(s_name, s_bucket))
    specialized_pool = _dedup_row_lists(specialized_pool)
    rng.shuffle(specialized_pool)

    r_anc = min(max(float(anchor_ratio), 0.0), 1.0)
    r_spc = min(max(float(specialized_ratio), 0.0), 1.0 - r_anc)
    r_onp = max(0.0, 1.0 - r_anc - r_spc)
    ratio_map = {"anchor": r_anc, "on_policy": r_onp, "specialized": r_spc}

    # Reserve val slice first so val is strictly disjoint from train even under 16-gram checks.
    val_q = _alloc_proportional(
        int(n_val),
        ratio_map,
        {
            "anchor": len(anchor_pool) // 2 if n_train > 0 else len(anchor_pool),
            "on_policy": len(on_policy_pool) // 2 if n_train > 0 else len(on_policy_pool),
            "specialized": len(specialized_pool) // 2 if n_train > 0 else len(specialized_pool),
        },
    )
    va_anchor = anchor_pool[: val_q["anchor"]]
    va_onp = on_policy_pool[: val_q["on_policy"]]
    va_spc = specialized_pool[: val_q["specialized"]]

    val_rows, val_weights, val_labels = _interleave_stratified_with_weights(
        [("anchor", va_anchor), ("on_policy", va_onp), ("specialized", va_spc)],
        row_weights=row_weights,
        seed=seed + 1,
    )
    val_set = {tuple(r) for r in val_rows}
    val_grams = _collect_ngram_set(val_rows, ngram_n)

    tr_anchor_cand = _filter_disjoint_rows(
        anchor_pool[val_q["anchor"] :], val_grams, val_set, ngram_n
    )
    tr_onp_cand = _filter_disjoint_rows(
        on_policy_pool[val_q["on_policy"] :], val_grams, val_set, ngram_n
    )
    tr_spc_cand = _filter_disjoint_rows(
        specialized_pool[val_q["specialized"] :], val_grams, val_set, ngram_n
    )

    tr_q = _alloc_proportional(
        int(n_train),
        ratio_map,
        {
            "anchor": len(tr_anchor_cand),
            "on_policy": len(tr_onp_cand),
            "specialized": len(tr_spc_cand),
        },
    )
    train_rows, train_weights, train_labels = _interleave_stratified_with_weights(
        [
            ("anchor", tr_anchor_cand[: tr_q["anchor"]]),
            ("on_policy", tr_onp_cand[: tr_q["on_policy"]]),
            ("specialized", tr_spc_cand[: tr_q["specialized"]]),
        ],
        row_weights=row_weights,
        seed=seed,
    )

    # Filter out any rare cross-pool exact overlap before final write.
    seen_tr_rows: set[tuple[int, ...]] = set()
    final_tr_rows: list[list[int]] = []
    final_tr_weights: list[list[float]] | None = [] if train_weights is not None else None
    final_tr_labels: list[str] = []
    for idx, (row, lbl) in enumerate(zip(train_rows, train_labels, strict=True)):
        t = tuple(row)
        if t in seen_tr_rows:
            continue
        seen_tr_rows.add(t)
        final_tr_rows.append(row)
        final_tr_labels.append(lbl)
        if final_tr_weights is not None and train_weights is not None:
            final_tr_weights.append(train_weights[idx])

    if length_distribution:
        final_tr_rows, final_tr_weights, final_tr_labels = _assign_multiscale_lengths_aligned(
            final_tr_rows, final_tr_weights, final_tr_labels, length_distribution
        )
        val_rows, val_weights, val_labels = _assign_multiscale_lengths_aligned(
            val_rows, val_weights, val_labels, length_distribution
        )

    audit = verify_cal_disjointness(
        final_tr_rows,
        val_rows,
        ev_rows_t,
        ngram_n=ngram_n,
        raise_on_overlap=True,
    )
    write_multiscale_cal(
        out_train_path,
        final_tr_rows,
        pad_token_id=pad_token_id,
        max_cols=eff_max_cols,
        token_weights=final_tr_weights,
    )
    write_multiscale_cal(
        out_val_path,
        val_rows,
        pad_token_id=pad_token_id,
        max_cols=eff_max_cols,
        token_weights=val_weights,
    )
    return {
        "out_train": str(out_train_path),
        "out_val": str(out_val_path),
        "n_train": len(final_tr_rows),
        "n_val": len(val_rows),
        "full_mix": dict(Counter(final_tr_labels)),
        "prefix_128_mix": dict(Counter(final_tr_labels[:128])),
        "val_mix": dict(Counter(val_labels)),
        "train_length_counts": dict(Counter(len(r) for r in final_tr_rows)),
        "has_token_weights": final_tr_weights is not None,
        "disjoint_audit": audit,
    }


def build_from_solver_weights(
    out_train_path: Path | str,
    out_val_path: Path | str,
    *,
    pool_rows: Mapping[str, Sequence[Sequence[int]]],
    weights: dict[str, float],
    out_polish_train_path: Path | str | None = None,
    polish_weights: dict[str, float] | None = None,
    n_train: int = 256,
    n_val: int = 32,
    n_polish_train: int = 128,
    stage1_lengths: Sequence[tuple[int, float]] = DEFAULT_STAGE1_LENGTHS,
    stage5_lengths: Sequence[tuple[int, float]] = DEFAULT_STAGE5_LENGTHS,
    token_weights_by_pool: Mapping[str, Sequence[Sequence[float]]] | None = None,
    eval_rows: Sequence[Sequence[int]] = (),
    pad_token_id: int = 0,
    seed: int = 2026,
    ngram_n: int = 16,
) -> dict[str, Any]:
    """Build Stage-1 train/val (and optional Stage-5 polish) multiscale cal packs from solver weights."""
    import random
    from collections import Counter

    if not pool_rows:
        raise ValueError("pool_rows must be non-empty")
    if not stage1_lengths:
        raise ValueError("stage1_lengths must be non-empty")

    def _norm_w(raw_w: dict[str, float]) -> dict[str, float]:
        pos = {k: float(v) for k, v in raw_w.items() if k in pool_rows and float(v) > 0.0}
        total = sum(pos.values())
        if not pos or total <= 0.0:
            raise ValueError("weights must have positive sum over keys present in pool_rows")
        return {k: v / total for k, v in pos.items()}

    norm_w = _norm_w(weights)
    max_cols_s1 = max(int(ln) for ln, _ in stage1_lengths)
    max_cols_all = max_cols_s1
    norm_pw: dict[str, float] | None = None
    max_cols_s5 = max_cols_s1
    if out_polish_train_path is not None:
        norm_pw = _norm_w(polish_weights if polish_weights is not None else weights)
        if not stage5_lengths:
            raise ValueError("stage5_lengths must be non-empty when out_polish_train_path is set")
        max_cols_s5 = max(int(ln) for ln, _ in stage5_lengths)
        max_cols_all = max(max_cols_s1, max_cols_s5)

    rng = random.Random(int(seed))
    ev_rows_t = [tuple(int(x) for x in r[:max_cols_all]) for r in eval_rows if len(r) > 0]
    ev_set = set(ev_rows_t)
    ev_grams = _collect_ngram_set(ev_rows_t, ngram_n)

    row_weights: dict[tuple[int, ...], list[float]] | None = (
        {} if token_weights_by_pool is not None else None
    )
    clean_pools: dict[str, list[list[int]]] = {}
    for name in sorted(pool_rows.keys()):
        raw_list = pool_rows[name]
        w_list = token_weights_by_pool.get(name) if token_weights_by_pool is not None else None
        if w_list is not None and len(w_list) != len(raw_list):
            raise ValueError(
                f"token_weights_by_pool[{name!r}] length ({len(w_list)}) != pool rows ({len(raw_list)})"
            )
        trimmed_rows: list[list[int]] = []
        for idx, raw in enumerate(raw_list):
            trimmed = [int(x) for x in raw[:max_cols_all]]
            if len(trimmed) < 2:
                continue
            trimmed_rows.append(trimmed)
            if row_weights is not None and w_list is not None:
                row_weights[tuple(trimmed)] = [float(x) for x in w_list[idx][: len(trimmed)]]
        dedup = _dedup_row_lists(trimmed_rows)
        if ev_set or ev_grams:
            dedup = _filter_disjoint_rows(dedup, ev_grams, ev_set, ngram_n)
        rng.shuffle(dedup)
        clean_pools[name] = dedup

    # Reserve val slice first so Stage-1 train and Stage-5 polish stay strictly disjoint from val.
    val_avail = {
        k: (len(clean_pools[k]) // 2 if n_train > 0 else len(clean_pools[k]))
        for k in sorted(norm_w.keys())
    }
    val_q = _alloc_proportional(int(n_val), norm_w, val_avail)
    val_named = [(k, clean_pools[k][: val_q[k]]) for k in sorted(val_q.keys()) if val_q[k] > 0]
    va_rows, va_weights, va_labels = _interleave_stratified_with_weights(
        val_named, row_weights=row_weights, seed=seed + 1
    )
    va_rows, va_weights, va_labels = _assign_multiscale_lengths_aligned(
        va_rows, va_weights, va_labels, stage1_lengths
    )
    val_set = {tuple(r) for r in va_rows}
    val_grams = _collect_ngram_set(va_rows, ngram_n)

    # Filter remaining pool rows strictly against val (exact + ngram_n).
    rem_pools: dict[str, list[list[int]]] = {}
    for k in sorted(clean_pools.keys()):
        start = val_q.get(k, 0)
        rem_pools[k] = _filter_disjoint_rows(clean_pools[k][start:], val_grams, val_set, ngram_n)

    tr_avail = {k: len(rem_pools.get(k, ())) for k in sorted(norm_w.keys())}
    tr_q = _alloc_proportional(int(n_train), norm_w, tr_avail)
    tr_named = [(k, rem_pools[k][: tr_q[k]]) for k in sorted(tr_q.keys()) if tr_q[k] > 0]
    tr_rows, tr_weights, tr_labels = _interleave_stratified_with_weights(
        tr_named, row_weights=row_weights, seed=seed
    )
    # Remove any cross-pool exact duplicate before bucketing.
    seen_tr: set[tuple[int, ...]] = set()
    uniq_tr_rows: list[list[int]] = []
    uniq_tr_weights: list[list[float]] | None = [] if tr_weights is not None else None
    uniq_tr_labels: list[str] = []
    for idx, (row, lbl) in enumerate(zip(tr_rows, tr_labels, strict=True)):
        t = tuple(row)
        if t in seen_tr:
            continue
        seen_tr.add(t)
        uniq_tr_rows.append(row)
        uniq_tr_labels.append(lbl)
        if uniq_tr_weights is not None and tr_weights is not None:
            uniq_tr_weights.append(tr_weights[idx])

    uniq_tr_rows, uniq_tr_weights, uniq_tr_labels = _assign_multiscale_lengths_aligned(
        uniq_tr_rows, uniq_tr_weights, uniq_tr_labels, stage1_lengths
    )
    audit_s1 = verify_cal_disjointness(
        uniq_tr_rows, va_rows, ev_rows_t, ngram_n=ngram_n, raise_on_overlap=True
    )
    write_multiscale_cal(
        out_train_path,
        uniq_tr_rows,
        pad_token_id=pad_token_id,
        max_cols=max_cols_s1,
        token_weights=uniq_tr_weights,
    )
    write_multiscale_cal(
        out_val_path,
        va_rows,
        pad_token_id=pad_token_id,
        max_cols=max_cols_s1,
        token_weights=va_weights,
    )

    result: dict[str, Any] = {
        "out_train": str(out_train_path),
        "out_val": str(out_val_path),
        "n_train": len(uniq_tr_rows),
        "n_val": len(va_rows),
        "train_pool_counts": dict(Counter(uniq_tr_labels)),
        "val_pool_counts": dict(Counter(va_labels)),
        "train_length_counts": dict(Counter(len(r) for r in uniq_tr_rows)),
        "val_length_counts": dict(Counter(len(r) for r in va_rows)),
        "weights_used": {k: round(v, 6) for k, v in norm_w.items()},
        "has_token_weights": uniq_tr_weights is not None,
        "disjoint_audit": audit_s1,
    }

    if out_polish_train_path is not None and norm_pw is not None:
        # Prefer rows unused by Stage-1 first, then fall back to remaining val-disjoint rows.
        pol_cands: dict[str, list[list[int]]] = {}
        for k in sorted(norm_pw.keys()):
            unused = rem_pools[k][tr_q.get(k, 0) :]
            reused = rem_pools[k][: tr_q.get(k, 0)]
            pol_cands[k] = unused + reused
        pol_avail = {k: len(pol_cands[k]) for k in sorted(norm_pw.keys())}
        pol_q = _alloc_proportional(int(n_polish_train), norm_pw, pol_avail)
        pol_named = [(k, pol_cands[k][: pol_q[k]]) for k in sorted(pol_q.keys()) if pol_q[k] > 0]
        pol_rows, pol_weights, pol_labels = _interleave_stratified_with_weights(
            pol_named, row_weights=row_weights, seed=seed + 2
        )
        seen_pol: set[tuple[int, ...]] = set()
        uniq_pol_rows: list[list[int]] = []
        uniq_pol_weights: list[list[float]] | None = [] if pol_weights is not None else None
        uniq_pol_labels: list[str] = []
        for idx, (row, lbl) in enumerate(zip(pol_rows, pol_labels, strict=True)):
            t = tuple(row)
            if t in seen_pol:
                continue
            seen_pol.add(t)
            uniq_pol_rows.append(row)
            uniq_pol_labels.append(lbl)
            if uniq_pol_weights is not None and pol_weights is not None:
                uniq_pol_weights.append(pol_weights[idx])

        uniq_pol_rows, uniq_pol_weights, uniq_pol_labels = _assign_multiscale_lengths_aligned(
            uniq_pol_rows, uniq_pol_weights, uniq_pol_labels, stage5_lengths
        )
        audit_s5 = verify_cal_disjointness(
            uniq_pol_rows, va_rows, ev_rows_t, ngram_n=ngram_n, raise_on_overlap=True
        )
        write_multiscale_cal(
            out_polish_train_path,
            uniq_pol_rows,
            pad_token_id=pad_token_id,
            max_cols=max_cols_s5,
            token_weights=uniq_pol_weights,
        )
        result.update(
            {
                "out_polish_train": str(out_polish_train_path),
                "n_polish_train": len(uniq_pol_rows),
                "polish_pool_counts": dict(Counter(uniq_pol_labels)),
                "polish_length_counts": dict(Counter(len(r) for r in uniq_pol_rows)),
                "polish_weights_used": {k: round(v, 6) for k, v in norm_pw.items()},
                "polish_disjoint_audit": audit_s5,
            }
        )

    return result


def solve_optimal_cal_mix(
    pool_covs: Mapping[str, Sequence[np.ndarray]],
    probe_covs: Mapping[str, Sequence[np.ndarray]],
    *,
    pool_hout_covs: Mapping[str, Sequence[np.ndarray]] | None = None,
    probe_hout_covs: Mapping[str, Sequence[np.ndarray]] | None = None,
    layer_weights: Sequence[float] | None = None,
    pool_expert_counts: dict[str, np.ndarray] | None = None,
    pool_expert_probs: dict[str, np.ndarray] | None = None,
    probe_expert_weights: np.ndarray | None = None,
    total_cal_tokens: float = 262144.0,
    moe_shrink_tau: float = 128.0,
    prior_weights: dict[str, float] | None = None,
    lambda_prior: float = 0.03,
    delta_ood: float = 0.03,
    alpha_logdet: float = 0.0,
    gamma_moe: float = 0.10,
    min_weights: dict[str, float] | None = None,
    max_weights: dict[str, float] | None = None,
    reg_eps: float = 0.025,
    softmax_beta: float = 8.0,
    use_exact_logdet_cccp: bool = True,
    cccp_iters: int = 5,
    subspace_rank: int = 256,
    lopo_shrink: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Solve 2-sided Kronecker-Fisher minimax optimal calibration mix w* on the simplex.

    Fixes three defects in the original 1-sided prototype:
      1. Exact LDLQ geometric-mean sign: minimizes log(rho_m(w)) with +logdet(H(w))/d
         (via CCCP majorization-minimization of the concave logdet term) so exact domain
         matching H = Q_m strictly beats isotropic white noise H = I.
      2. Raw pool-scale fidelity: pre-damps each raw pool P_k = H_{k,raw} + reg_eps * s_k * I
         (divided jointly by a single shared constant s_bar) so cross-pool energy differences
         match EXL3/YAQA raw pooling exactly while scale cancels identically in rho_m(w).
      3. Uses raw simplex weights w consistently in objective and Jacobian (no wn mismatch).

    Supports optional 2-sided H_out covariances, sensitivity-weighted layer sums,
    dimensionless Empirical-Bayes MoE expert risk, isotropic OOD guard, KL-to-prior trust
    region, top-r common-basis subspace compression + exact tail scalar, Cholesky solves,
    and Leave-One-Probe-Out (LOPO) auto-shrinkage.
    """
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    _ = alpha_logdet  # Deprecated: never subtract logdet(H); exact +logdet uses CCCP.
    pool_names = sorted(pool_covs.keys())
    probe_names = sorted(probe_covs.keys())
    if not pool_names:
        raise ValueError("pool_covs must be non-empty")
    if not probe_names:
        raise ValueError("probe_covs must be non-empty")

    n_pools = len(pool_names)
    n_probes = len(probe_names)
    n_layers = len(pool_covs[pool_names[0]])
    if n_layers <= 0:
        raise ValueError("pool_covs must contain at least one layer matrix")
    for k in pool_names:
        if len(pool_covs[k]) != n_layers:
            raise ValueError(f"pool {k!r} has {len(pool_covs[k])} layers, expected {n_layers}")
    for m in probe_names:
        if len(probe_covs[m]) != n_layers:
            raise ValueError(f"probe {m!r} has {len(probe_covs[m])} layers, expected {n_layers}")

    has_hout = pool_hout_covs is not None and probe_hout_covs is not None
    if (pool_hout_covs is None) != (probe_hout_covs is None):
        raise ValueError("pool_hout_covs and probe_hout_covs must both be provided or both None")
    if has_hout:
        assert pool_hout_covs is not None and probe_hout_covs is not None
        for k in pool_names:
            if k not in pool_hout_covs or len(pool_hout_covs[k]) != n_layers:
                raise ValueError(f"pool_hout_covs[{k!r}] missing or wrong layer count")
        for m in probe_names:
            if m not in probe_hout_covs or len(probe_hout_covs[m]) != n_layers:
                raise ValueError(f"probe_hout_covs[{m!r}] missing or wrong layer count")

    if layer_weights is not None:
        lw = np.maximum(np.asarray(layer_weights, dtype=np.float64).reshape(-1), 0.0)
        if lw.size != n_layers or float(lw.sum()) <= 1e-18:
            raise ValueError("layer_weights must match n_layers and have positive sum")
        alpha_l = lw / float(lw.sum())
    else:
        alpha_l = np.full(n_layers, 1.0 / n_layers, dtype=np.float64)

    def _prepare_side_layer(
        raw_pools: list[np.ndarray],
        raw_probes: list[np.ndarray],
    ) -> dict[str, Any]:
        sym_p = [
            0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
            for a in raw_pools
        ]
        sym_q = [
            0.5 * (np.asarray(a, dtype=np.float64) + np.asarray(a, dtype=np.float64).T)
            for a in raw_probes
        ]
        d = int(sym_p[0].shape[0])
        scales_p = [max(float(np.trace(a)) / max(1, d), 1e-18) for a in sym_p]
        s_bar = max(float(np.mean(scales_p)), 1e-18)
        eye_d = np.eye(d, dtype=np.float64)
        # Pre-damp each raw pool in proportion to its own energy s_k, then divide by shared s_bar.
        damped_p = [
            (a + reg_eps * s_k * eye_d) / s_bar for a, s_k in zip(sym_p, scales_p, strict=True)
        ]
        norm_q = [a / max(float(np.trace(a)) / max(1, d), 1e-18) for a in sym_q]

        if subspace_rank > 0 and d > int(subspace_rank):
            r = int(subspace_rank)
            mean_h = np.mean(np.stack(damped_p, axis=0), axis=0) + np.mean(
                np.stack(norm_q, axis=0), axis=0
            )
            mean_h = 0.5 * (mean_h + mean_h.T)
            evals, evecs = np.linalg.eigh(mean_h)
            vr = evecs[:, -r:]
            d_tail = d - r
            p_sub = [0.5 * (vr.T @ a @ vr + (vr.T @ a @ vr).T) for a in damped_p]
            p_tail = np.array(
                [
                    max((float(np.trace(a)) - float(np.trace(b))) / d_tail, 1e-12)
                    for a, b in zip(damped_p, p_sub, strict=True)
                ],
                dtype=np.float64,
            )
            q_sub = [0.5 * (vr.T @ a @ vr + (vr.T @ a @ vr).T) for a in norm_q]
            q_tail = np.array(
                [
                    max((float(np.trace(a)) - float(np.trace(b))) / d_tail, 1e-12)
                    for a, b in zip(norm_q, q_sub, strict=True)
                ],
                dtype=np.float64,
            )
            eye_sub = np.eye(r, dtype=np.float64)
        else:
            r = d
            d_tail = 0
            p_sub = damped_p
            p_tail = np.zeros(len(damped_p), dtype=np.float64)
            q_sub = norm_q
            q_tail = np.zeros(len(norm_q), dtype=np.float64)
            eye_sub = np.eye(d, dtype=np.float64)

        # Precompute probe logdet/d baseline so log(rho_m) = 0 at exact match H = Q_m.
        q_logdet_d = np.zeros(len(q_sub), dtype=np.float64)
        for mi, qs in enumerate(q_sub):
            q_spd = qs + max(reg_eps * 0.1, 1e-6) * eye_sub
            try:
                cf = cho_factor(q_spd, lower=True, check_finite=False)
                ld = 2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-18))))
            except np.linalg.LinAlgError:
                ev = np.maximum(np.linalg.eigvalsh(q_spd), 1e-18)
                ld = float(np.sum(np.log(ev)))
            if d_tail > 0:
                ld += d_tail * math.log(max(float(q_tail[mi]), 1e-18))
            q_logdet_d[mi] = ld / d

        return {
            "d": d,
            "r": r,
            "d_tail": d_tail,
            "p_sub": p_sub,
            "p_tail": p_tail,
            "q_sub": q_sub,
            "q_tail": q_tail,
            "eye_sub": eye_sub,
            "q_logdet_d": q_logdet_d,
        }

    sides_in = [
        _prepare_side_layer(
            [pool_covs[k][li] for k in pool_names], [probe_covs[m][li] for m in probe_names]
        )
        for li in range(n_layers)
    ]
    sides_out: list[dict[str, Any]] | None = None
    if has_hout:
        assert pool_hout_covs is not None and probe_hout_covs is not None
        sides_out = [
            _prepare_side_layer(
                [pool_hout_covs[k][li] for k in pool_names],
                [probe_hout_covs[m][li] for m in probe_names],
            )
            for li in range(n_layers)
        ]

    # MoE Empirical-Bayes shrinkage risk setup (accepts probs directly or derives from counts).
    p_moe: np.ndarray | None = None
    pi_moe: np.ndarray | None = None
    if pool_expert_probs:
        rows_p = [
            np.maximum(np.asarray(pool_expert_probs[k], dtype=np.float64).reshape(-1), 0.0)
            for k in pool_names
        ]
        max_e = max(r.size for r in rows_p)
        if max_e > 0:
            p_moe = np.zeros((n_pools, max_e), dtype=np.float64)
            for i, r in enumerate(rows_p):
                if r.size == max_e:
                    p_moe[i] = r
                elif r.size == 1:
                    p_moe[i] = float(r[0])
    elif pool_expert_counts:
        rows_c = [
            np.maximum(
                np.asarray(pool_expert_counts.get(k, 0.0), dtype=np.float64).reshape(-1), 0.0
            )
            for k in pool_names
        ]
        max_e = max(r.size for r in rows_c)
        if max_e > 0:
            c_raw = np.zeros((n_pools, max_e), dtype=np.float64)
            for i, r in enumerate(rows_c):
                if r.size == max_e:
                    c_raw[i] = r
                elif r.size == 1:
                    c_raw[i] = float(r[0])
            # Convert counts to normalized routing probability per token-budget unit.
            p_moe = c_raw / max(float(total_cal_tokens), 1.0)
            if float(c_raw.max()) > 1.0:
                total_cal_tokens = (
                    float(np.max(c_raw.sum(axis=1)))
                    if float(c_raw.sum(axis=1).max()) > 0
                    else total_cal_tokens
                )
                p_moe = c_raw / max(float(total_cal_tokens), 1.0)
    if p_moe is not None:
        if probe_expert_weights is not None:
            pi_w = np.maximum(np.asarray(probe_expert_weights, dtype=np.float64).reshape(-1), 0.0)
            if pi_w.size == p_moe.shape[1] and float(pi_w.sum()) > 1e-18:
                pi_moe = pi_w / float(pi_w.sum())
            else:
                pi_moe = np.full(p_moe.shape[1], 1.0 / p_moe.shape[1], dtype=np.float64)
        else:
            pi_moe = np.full(p_moe.shape[1], 1.0 / p_moe.shape[1], dtype=np.float64)

    lo_map = dict(min_weights or {})
    hi_map = {"wiki": 0.10}
    if max_weights is not None:
        hi_map.update(max_weights)
    bounds: list[tuple[float, float]] = []
    for k in pool_names:
        lo = min(max(float(lo_map.get(k, 0.0)), 0.0), 1.0)
        hi = min(max(float(hi_map.get(k, 1.0)), lo), 1.0)
        bounds.append((lo, hi))

    def _project_feasible(raw_w: np.ndarray) -> np.ndarray:
        wp = np.asarray(raw_w, dtype=np.float64).copy()
        for _ in range(8):
            wp = np.clip(wp, [b[0] for b in bounds], [b[1] for b in bounds])
            diff = 1.0 - float(wp.sum())
            if abs(diff) < 1e-12:
                break
            free = (
                np.array([b[1] - wp[i] for i, b in enumerate(bounds)])
                if diff > 0
                else np.array([wp[i] - b[0] for i, b in enumerate(bounds)])
            )
            s_free = float(free.sum())
            if s_free <= 1e-12:
                break
            wp = wp + diff * (free / s_free)
        wp = np.clip(wp, [b[0] for b in bounds], [b[1] for b in bounds])
        return wp / max(float(wp.sum()), 1e-18)

    if prior_weights:
        w_prior_raw = np.array(
            [max(float(prior_weights.get(k, 0.0)), 1e-6) for k in pool_names], dtype=np.float64
        )
        w_prior = _project_feasible(w_prior_raw / float(w_prior_raw.sum()))
    else:
        w_prior = _project_feasible(np.full(n_pools, 1.0 / n_pools, dtype=np.float64))

    def _eval_side(slot: dict[str, Any], w: np.ndarray) -> dict[str, Any]:
        d = slot["d"]
        d_tail = slot["d_tail"]
        p_sub = slot["p_sub"]
        p_tail = slot["p_tail"]
        q_sub = slot["q_sub"]
        q_tail = slot["q_tail"]
        eye_sub = slot["eye_sub"]

        h = np.zeros_like(eye_sub)
        for ki in range(n_pools):
            if w[ki] != 0.0:
                h += w[ki] * p_sub[ki]
        h = 0.5 * (h + h.T) + 1e-9 * eye_sub
        t_w = max(float(np.dot(w, p_tail)), 1e-12) if d_tail > 0 else 1.0

        cf = cho_factor(h, lower=True, check_finite=False)
        inv_h = cho_solve(cf, eye_sub, check_finite=False)
        logdet_d = (
            2.0 * float(np.sum(np.log(np.maximum(np.diag(cf[0]), 1e-18))))
            + (d_tail * math.log(t_w) if d_tail > 0 else 0.0)
        ) / d
        e_vec = np.zeros(n_probes, dtype=np.float64)
        for mi in range(n_probes):
            tr_val = float(np.sum(inv_h * q_sub[mi]))
            if d_tail > 0:
                tr_val += d_tail * float(q_tail[mi]) / t_w
            e_vec[mi] = max(tr_val / d, 1e-12)
        ood_val = (float(np.trace(inv_h)) + (d_tail / t_w if d_tail > 0 else 0.0)) / d
        return {
            "inv_h": inv_h,
            "t_w": t_w,
            "logdet_d": logdet_d,
            "e_vec": e_vec,
            "ood_val": ood_val,
            "h_mat": h,
        }

    def _side_grad(
        slot: dict[str, Any], side_res: dict[str, Any], q_mix: np.ndarray, t_mix: float
    ) -> np.ndarray:
        d = slot["d"]
        d_tail = slot["d_tail"]
        inv_h = side_res["inv_h"]
        t_w = side_res["t_w"]
        g_h = -(inv_h @ q_mix @ inv_h) / d
        g = np.zeros(n_pools, dtype=np.float64)
        for ki in range(n_pools):
            gv = float(np.sum(g_h * slot["p_sub"][ki]))
            if d_tail > 0:
                gv -= (d_tail * t_mix * float(slot["p_tail"][ki])) / (d * t_w * t_w)
            g[ki] = gv
        return g

    def _eval_all(w: np.ndarray) -> dict[str, Any]:
        w_c = np.maximum(w, 0.0)
        in_res = [_eval_side(sides_in[li], w_c) for li in range(n_layers)]
        out_res = (
            [_eval_side(sides_out[li], w_c) for li in range(n_layers)]
            if sides_out is not None
            else None
        )

        e_in_m = np.zeros(n_probes, dtype=np.float64)
        e_out_m = np.zeros(n_probes, dtype=np.float64)
        phi_m = np.zeros(n_probes, dtype=np.float64)
        log_rho_m = np.zeros(n_probes, dtype=np.float64)
        logdet_diff_m = np.zeros(n_probes, dtype=np.float64)
        eff_rank_acc = 0.0
        ood_total = 0.0

        for li in range(n_layers):
            al = float(alpha_l[li])
            ri = in_res[li]
            ev_i = np.maximum(np.linalg.eigvalsh(ri["h_mat"]), 1e-18)
            p_eig = ev_i / max(float(np.sum(ev_i)), 1e-18)
            eff_rank_acc += al * float(np.exp(-np.sum(p_eig * np.log(np.maximum(p_eig, 1e-18)))))
            ood_total += al * ri["ood_val"]
            e_in_m += al * ri["e_vec"]
            if out_res is not None:
                ro = out_res[li]
                ood_total += al * ro["ood_val"]
                e_out_m += al * ro["e_vec"]
                phi_m += al * (ri["e_vec"] * ro["e_vec"])
                logdet_diff_m += al * (
                    (ri["logdet_d"] - sides_in[li]["q_logdet_d"])
                    + (ro["logdet_d"] - sides_out[li]["q_logdet_d"])  # type: ignore[index]
                )
            else:
                phi_m += al * ri["e_vec"]
                logdet_diff_m += al * (ri["logdet_d"] - sides_in[li]["q_logdet_d"])

        log_rho_m = np.log(np.maximum(phi_m, 1e-18)) + logdet_diff_m
        moe_risk = 0.0
        if p_moe is not None and pi_moe is not None:
            n_e = total_cal_tokens * np.maximum(w_c @ p_moe, 0.0)
            moe_risk = float(np.sum(pi_moe * (moe_shrink_tau / (moe_shrink_tau + n_e))))
        return {
            "in_res": in_res,
            "out_res": out_res,
            "e_in_m": e_in_m,
            "e_out_m": e_out_m if out_res is not None else np.ones(n_probes, dtype=np.float64),
            "phi_m": phi_m,
            "log_rho_m": log_rho_m,
            "ood_total": ood_total,
            "eff_rank": eff_rank_acc,
            "moe_risk": moe_risk,
        }

    def _compute_logdet_lin_grad(w_ref: np.ndarray) -> np.ndarray:
        """Exact gradient of +sum_l alpha_l (logdet(H_{I,l})/d_I + logdet(H_{O,l})/d_O) at w_ref."""
        ev = _eval_all(w_ref)
        g = np.zeros(n_pools, dtype=np.float64)
        for li in range(n_layers):
            al = float(alpha_l[li])
            si = sides_in[li]
            ri = ev["in_res"][li]
            for ki in range(n_pools):
                term = float(np.sum(ri["inv_h"] * si["p_sub"][ki]))
                if si["d_tail"] > 0:
                    term += si["d_tail"] * float(si["p_tail"][ki]) / ri["t_w"]
                g[ki] += al * term / si["d"]
            if sides_out is not None and ev["out_res"] is not None:
                so = sides_out[li]
                ro = ev["out_res"][li]
                for ki in range(n_pools):
                    term = float(np.sum(ro["inv_h"] * so["p_sub"][ki]))
                    if so["d_tail"] > 0:
                        term += so["d_tail"] * float(so["p_tail"][ki]) / ro["t_w"]
                    g[ki] += al * term / so["d"]
        return g

    def _solve_inner(active_probes: list[int], w_init: np.ndarray) -> np.ndarray:
        w_cur = w_init.copy()
        n_outer = max(1, int(cccp_iters)) if use_exact_logdet_cccp else 1
        for _outer in range(n_outer):
            lin_g = _compute_logdet_lin_grad(w_cur) if use_exact_logdet_cccp else np.zeros(n_pools)

            def _obj_and_grad(
                w: np.ndarray, _lin_g: np.ndarray = lin_g
            ) -> tuple[float, np.ndarray]:
                ev = _eval_all(w)
                phi_act = ev["phi_m"][active_probes]
                log_phi = np.log(np.maximum(phi_act, 1e-18))
                z = softmax_beta * log_phi
                z_max = float(np.max(z))
                exp_z = np.exp(z - z_max)
                sum_exp = float(np.sum(exp_z))
                smax = (z_max + math.log(max(sum_exp, 1e-30))) / softmax_beta
                u_act = exp_z / max(sum_exp, 1e-30)
                u_over_phi = u_act / np.maximum(phi_act, 1e-18)

                obj = smax + float(np.dot(_lin_g, w)) + delta_ood * ev["ood_total"]
                grad = _lin_g.copy()

                for li in range(n_layers):
                    al = float(alpha_l[li])
                    si = sides_in[li]
                    ri = ev["in_res"][li]
                    q_mix_i = np.zeros_like(si["eye_sub"])
                    t_mix_i = 0.0
                    for idx_a, mi in enumerate(active_probes):
                        wt = float(al * u_over_phi[idx_a])
                        if sides_out is not None and ev["out_res"] is not None:
                            wt *= float(ev["out_res"][li]["e_vec"][mi])
                        q_mix_i += wt * si["q_sub"][mi]
                        t_mix_i += wt * float(si["q_tail"][mi])
                    if delta_ood > 0.0:
                        q_mix_i += (delta_ood * al) * si["eye_sub"]
                        t_mix_i += delta_ood * al
                    grad += _side_grad(si, ri, q_mix_i, t_mix_i)

                    if sides_out is not None and ev["out_res"] is not None:
                        so = sides_out[li]
                        ro = ev["out_res"][li]
                        q_mix_o = np.zeros_like(so["eye_sub"])
                        t_mix_o = 0.0
                        for idx_a, mi in enumerate(active_probes):
                            wt = float(al * u_over_phi[idx_a] * ri["e_vec"][mi])
                            q_mix_o += wt * so["q_sub"][mi]
                            t_mix_o += wt * float(so["q_tail"][mi])
                        if delta_ood > 0.0:
                            q_mix_o += (delta_ood * al) * so["eye_sub"]
                            t_mix_o += delta_ood * al
                        grad += _side_grad(so, ro, q_mix_o, t_mix_o)

                if p_moe is not None and pi_moe is not None and gamma_moe > 0.0:
                    n_e = total_cal_tokens * np.maximum(w @ p_moe, 0.0)
                    denom = moe_shrink_tau + n_e
                    obj += gamma_moe * float(np.sum(pi_moe * (moe_shrink_tau / denom)))
                    d_moe = (
                        -gamma_moe * pi_moe * (moe_shrink_tau * total_cal_tokens) / (denom * denom)
                    )
                    grad += p_moe @ d_moe

                if lambda_prior > 0.0:
                    ws = np.maximum(w, 1e-12)
                    wp = np.maximum(w_prior, 1e-12)
                    ratio = ws / wp
                    obj += lambda_prior * float(np.sum(ws * np.log(ratio)))
                    grad += lambda_prior * (np.log(ratio) + 1.0)

                return float(obj), grad

            res = minimize(
                _obj_and_grad,
                w_cur,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda w: float(np.sum(w) - 1.0),
                        "jac": lambda _w: np.ones(n_pools, dtype=np.float64),
                    }
                ],
                options={"ftol": 1e-9, "maxiter": 150},
            )
            w_next = _project_feasible(res.x)
            step = float(np.sum(np.abs(w_next - w_cur)))
            w_cur = w_next
            if step < 1e-5:
                break
        return w_cur

    all_probes = list(range(n_probes))
    ev_uni = _eval_all(w_prior)
    w_star = _solve_inner(all_probes, w_prior)

    # Optional M-fold Leave-One-Probe-Out auto-shrinkage toward w_prior.
    lopo_eta = 1.0
    if lopo_shrink and n_probes >= 3:
        fold_ws = [_solve_inner([j for j in all_probes if j != m], w_prior) for m in all_probes]
        best_worst = float("inf")
        for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
            worst_held = max(
                float(_eval_all((1.0 - eta) * w_prior + eta * fold_ws[m])["log_rho_m"][m])
                for m in all_probes
            )
            if worst_held < best_worst - 1e-9:
                best_worst = worst_held
                lopo_eta = eta
    w_opt = _project_feasible((1.0 - lopo_eta) * w_prior + lopo_eta * w_star)
    ev_opt = _eval_all(w_opt)

    worst_uni = float(np.max(ev_uni["e_in_m"] * ev_uni["e_out_m"]))
    worst_opt = float(np.max(ev_opt["e_in_m"] * ev_opt["e_out_m"]))
    worst_rho_uni = float(np.max(np.exp(np.clip(ev_uni["log_rho_m"], -20.0, 20.0))))
    worst_rho_opt = float(np.max(np.exp(np.clip(ev_opt["log_rho_m"], -20.0, 20.0))))
    red_pct = ((worst_rho_opt / max(worst_rho_uni, 1e-18)) - 1.0) * 100.0

    opt_dict = {pool_names[i]: round(float(w_opt[i]), 6) for i in range(n_pools)}
    diag = {
        "converged": True,
        "two_sided": bool(has_hout),
        "exact_logdet_cccp": bool(use_exact_logdet_cccp),
        "lopo_eta": float(lopo_eta),
        "per_probe_mismatch_before_uniform": {
            probe_names[i]: round(float(ev_uni["e_in_m"][i] * ev_uni["e_out_m"][i]), 6)
            for i in range(n_probes)
        },
        "per_probe_mismatch_optimal": {
            probe_names[i]: round(float(ev_opt["e_in_m"][i] * ev_opt["e_out_m"][i]), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_before": {
            probe_names[i]: round(float(math.exp(np.clip(ev_uni["log_rho_m"][i], -20.0, 20.0))), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_optimal": {
            probe_names[i]: round(float(math.exp(np.clip(ev_opt["log_rho_m"][i], -20.0, 20.0))), 6)
            for i in range(n_probes)
        },
        "per_probe_rho_in": {
            probe_names[i]: round(float(ev_opt["e_in_m"][i]), 6) for i in range(n_probes)
        },
        "per_probe_rho_out": {
            probe_names[i]: round(float(ev_opt["e_out_m"][i]), 6) for i in range(n_probes)
        },
        "worst_mismatch_before": round(worst_uni, 6),
        "worst_mismatch_optimal": round(worst_opt, 6),
        "worst_probe_reduction_pct": round(red_pct, 3),
        "effective_rank_before": round(float(ev_uni["eff_rank"]), 3),
        "effective_rank_optimal": round(float(ev_opt["eff_rank"]), 3),
        "moe_bayes_risk_before": round(float(ev_uni["moe_risk"]), 6),
        "moe_bayes_risk_optimal": round(float(ev_opt["moe_risk"]), 6),
    }
    return opt_dict, diag


def solve_polish_cal_mix(
    pool_kl_gaps: dict[str, float],
    prior_weights: dict[str, float],
    *,
    eta: float = 0.8,
    min_anchor_weight: float = 0.25,
    anchor_keys: Sequence[str] = (
        "anchor",
        "c4",
        "code",
        "multilingual",
        "technical",
        "wiki",
        "web_prose",
    ),
    wiki_cap: float = 0.08,
) -> dict[str, float]:
    """Compute fragility-tilted Group-DRO weights for Stage-5 KL polish (distinct from YAQA)."""
    keys = sorted(prior_weights.keys())
    if not keys:
        raise ValueError("prior_weights must be non-empty")
    priors = np.array([max(float(prior_weights[k]), 0.0) for k in keys], dtype=np.float64)
    if float(priors.sum()) <= 1e-18:
        priors = np.full(len(keys), 1.0 / len(keys), dtype=np.float64)
    else:
        priors /= float(priors.sum())

    gaps = np.array([max(float(pool_kl_gaps.get(k, 0.0)), 0.0) for k in keys], dtype=np.float64)
    med_gap = float(np.median(gaps[gaps > 0])) if np.any(gaps > 0) else 1.0
    tilt = np.exp(np.clip(float(eta) * (gaps / max(med_gap, 1e-12)), -4.0, 4.0))
    w = priors * tilt
    w /= max(float(w.sum()), 1e-18)

    # Enforce wiki cap strictly.
    for i, k in enumerate(keys):
        if k == "wiki" and w[i] > wiki_cap:
            excess = w[i] - wiki_cap
            w[i] = wiki_cap
            others = [j for j in range(len(keys)) if j != i and w[j] > 0]
            if others:
                s_oth = float(sum(w[j] for j in others))
                for j in others:
                    w[j] += excess * (w[j] / s_oth)

    # Enforce minimum anchor share so Stage-5 polish cannot collapse onto a narrow chat style.
    anc_set = set(anchor_keys)
    anc_idx = [i for i, k in enumerate(keys) if k in anc_set and k != "wiki"]
    non_idx = [i for i, k in enumerate(keys) if k not in anc_set and k != "wiki"]
    if anc_idx and non_idx:
        cur_anc = float(sum(w[i] for i in anc_idx))
        if cur_anc < min_anchor_weight:
            need = min_anchor_weight - cur_anc
            cur_non = float(sum(w[i] for i in non_idx))
            if cur_non > need + 1e-12:
                scale_non = (cur_non - need) / cur_non
                for i in non_idx:
                    w[i] *= scale_non
                s_anc = max(cur_anc, 1e-12)
                for i in anc_idx:
                    w[i] += need * ((w[i] / s_anc) if cur_anc > 1e-12 else (1.0 / len(anc_idx)))
    w = np.maximum(w, 0.0)
    w /= max(float(w.sum()), 1e-18)
    return {keys[i]: round(float(w[i]), 6) for i in range(len(keys))}
