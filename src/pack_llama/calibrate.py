"""Tier 0: Zero-Gen multi-domain calibration builder, SC-DOpt-Cover selector, and Stage-0 cache utilities."""

from __future__ import annotations

import heapq
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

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
) -> list[int]:
    """Minoux lazy-greedy maximization of logdet(D-opt) + COVERCAL outliers + RTAQ MoE coverage."""
    n = len(candidates)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return [c.row_id for c in candidates]

    r = candidates[0].cov_sketch.shape[0]
    n_out = candidates[0].outlier_peaks.shape[0]
    n_exp = candidates[0].expert_counts.shape[0]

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
            expert_sum + c.expert_counts,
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
                expert_sum = expert_sum + c.expert_counts
                base_score += -neg_gain
                selected.append(c.row_id)
                break
            c = candidates[idx]
            new_sc = _submodular_score(
                cov_sum + c.cov_sketch,
                np.maximum(peak_max, c.outlier_peaks),
                expert_sum + c.expert_counts,
                outlier_weights,
                outlier_thresh,
                beta,
                gamma,
            )
            gain = new_sc - base_score
            if gain >= -heap[0][0] - 1e-12:
                cov_sum = cov_sum + c.cov_sketch
                peak_max = np.maximum(peak_max, c.outlier_peaks)
                expert_sum = expert_sum + c.expert_counts
                base_score = new_sc
                selected.append(c.row_id)
                break
            heapq.heappush(heap, (-gain, step, idx))
    return selected


def write_multiscale_cal(
    out_path: Path | str,
    rows: list[list[int] | tuple[int, ...]],
    *,
    pad_token_id: int = 0,
    max_cols: int = 8192,
) -> Path:
    """Write stock exllamav3 cal.safetensors with native variable-length 'lengths' tensor."""
    if not rows:
        raise ValueError("rows must be non-empty")
    trimmed = [list(r[:max_cols]) for r in rows]
    cols = max(len(r) for r in trimmed)
    ids = torch.full((len(trimmed), cols), pad_token_id, dtype=torch.int32)
    lengths = torch.empty((len(trimmed),), dtype=torch.int32)
    for i, r in enumerate(trimmed):
        lengths[i] = len(r)
        if r:
            ids[i, : len(r)] = torch.tensor(r, dtype=torch.int32)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"input_ids": ids, "lengths": lengths}, str(path))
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
        cand = non_wiki_spare if non_wiki_spare else [
            name for name in spare if quotas[name] < wiki_max
        ]
        if not cand:
            break
        best = max(cand, key=lambda k: (weights[k] / max(1, quotas[k] + 1), len(pools[k]) - quotas[k]))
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


def build_model_adapted_cal_pack(
    out_train_path: Path | str,
    out_val_path: Path | str,
    *,
    anchor_buckets: Sequence[tuple[str, Sequence[Sequence[int]]]],
    on_policy_rows: Sequence[Sequence[int]],
    specialized_rows: Sequence[Sequence[int]] = (),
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

    rng = random.Random(int(seed))
    ev_rows_t = [tuple(int(x) for x in r[:max_cols]) for r in eval_rows if len(r) > 0]
    ev_set = set(ev_rows_t)
    ev_grams = _collect_ngram_set(ev_rows_t, ngram_n)

    def _prep_pool(raw_rows: Sequence[Sequence[int]]) -> list[list[int]]:
        trimmed = [list(int(x) for x in r[:max_cols]) for r in raw_rows if len(r) >= 2]
        dedup = _dedup_row_lists(trimmed)
        if ev_set or ev_grams:
            dedup = _filter_disjoint_rows(dedup, ev_grams, ev_set, ngram_n)
        rng.shuffle(dedup)
        return dedup

    anchor_pool: list[list[int]] = []
    for _name, bucket in anchor_buckets:
        anchor_pool.extend(_prep_pool(bucket))
    anchor_pool = _dedup_row_lists(anchor_pool)
    rng.shuffle(anchor_pool)
    on_policy_pool = _prep_pool(on_policy_rows)
    specialized_pool = _prep_pool(specialized_rows)

    r_anc = min(max(float(anchor_ratio), 0.0), 1.0)
    r_spc = min(max(float(specialized_ratio), 0.0), 1.0 - r_anc)
    r_onp = max(0.0, 1.0 - r_anc - r_spc)

    def _alloc(total: int, avail: dict[str, int]) -> dict[str, int]:
        want = {
            "anchor": int(round(total * r_anc)),
            "on_policy": int(round(total * r_onp)),
            "specialized": int(round(total * r_spc)),
        }
        for k in want:
            want[k] = min(want[k], avail[k])
        assigned = sum(want.values())
        while assigned > total:
            k_big = max(want.keys(), key=lambda k: want[k])
            want[k_big] -= 1
            assigned -= 1
        while assigned < total:
            spare = [k for k in want if want[k] < avail[k]]
            if not spare:
                break
            k_pick = max(spare, key=lambda k: avail[k] - want[k])
            want[k_pick] += 1
            assigned += 1
        return want

    # Reserve val slice first so val is strictly disjoint from train even under 16-gram checks.
    val_q = _alloc(
        int(n_val),
        {
            "anchor": len(anchor_pool) // 2 if n_train > 0 else len(anchor_pool),
            "on_policy": len(on_policy_pool) // 2 if n_train > 0 else len(on_policy_pool),
            "specialized": len(specialized_pool) // 2 if n_train > 0 else len(specialized_pool),
        },
    )
    va_anchor = anchor_pool[: val_q["anchor"]]
    va_onp = on_policy_pool[: val_q["on_policy"]]
    va_spc = specialized_pool[: val_q["specialized"]]

    val_rows, val_labels = interleave_stratified_rows(
        [("anchor", va_anchor), ("on_policy", va_onp), ("specialized", va_spc)],
        seed=seed + 1,
    )
    val_set = {tuple(r) for r in val_rows}
    val_grams = _collect_ngram_set(val_rows, ngram_n)

    tr_anchor_cand = _filter_disjoint_rows(anchor_pool[val_q["anchor"] :], val_grams, val_set, ngram_n)
    tr_onp_cand = _filter_disjoint_rows(on_policy_pool[val_q["on_policy"] :], val_grams, val_set, ngram_n)
    tr_spc_cand = _filter_disjoint_rows(specialized_pool[val_q["specialized"] :], val_grams, val_set, ngram_n)

    tr_q = _alloc(
        int(n_train),
        {
            "anchor": len(tr_anchor_cand),
            "on_policy": len(tr_onp_cand),
            "specialized": len(tr_spc_cand),
        },
    )
    train_rows, train_labels = interleave_stratified_rows(
        [
            ("anchor", tr_anchor_cand[: tr_q["anchor"]]),
            ("on_policy", tr_onp_cand[: tr_q["on_policy"]]),
            ("specialized", tr_spc_cand[: tr_q["specialized"]]),
        ],
        seed=seed,
    )

    # Filter out any rare cross-pool exact/16-gram overlap before final write.
    seen_tr_rows: set[tuple[int, ...]] = set()
    final_tr_rows: list[list[int]] = []
    final_tr_labels: list[str] = []
    for row, lbl in zip(train_rows, train_labels, strict=True):
        t = tuple(row)
        if t in seen_tr_rows:
            continue
        seen_tr_rows.add(t)
        final_tr_rows.append(row)
        final_tr_labels.append(lbl)

    audit = verify_cal_disjointness(
        final_tr_rows,
        val_rows,
        ev_rows_t,
        ngram_n=ngram_n,
        raise_on_overlap=True,
    )
    write_multiscale_cal(
        out_train_path, final_tr_rows, pad_token_id=pad_token_id, max_cols=max_cols
    )
    write_multiscale_cal(
        out_val_path, val_rows, pad_token_id=pad_token_id, max_cols=max_cols
    )
    return {
        "out_train": str(out_train_path),
        "out_val": str(out_val_path),
        "n_train": len(final_tr_rows),
        "n_val": len(val_rows),
        "full_mix": dict(Counter(final_tr_labels)),
        "prefix_128_mix": dict(Counter(final_tr_labels[:128])),
        "val_mix": dict(Counter(val_labels)),
        "disjoint_audit": audit,
    }


def solve_optimal_cal_mix(
    pool_covs: dict[str, Sequence[np.ndarray]],
    probe_covs: dict[str, Sequence[np.ndarray]],
    *,
    pool_expert_counts: dict[str, np.ndarray] | None = None,
    alpha_logdet: float = 0.05,
    gamma_moe: float = 0.10,
    min_weights: dict[str, float] | None = None,
    max_weights: dict[str, float] | None = None,
    reg_eps: float = 1e-3,
    softmax_beta: float = 8.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Solve convex minimax optimal calibration mix weights w* on the simplex.

    Minimizes:
        smooth_max_m E_m(w) - alpha_logdet * mean_l logdet(H_l(w))
                            - gamma_moe * mean_e log1p(sum_k w_k c_{k,e})
    where E_m(w) = mean_l tr(H_l(w)^{-1} H_l^{(m)}) / d_l measures whitened mismatch
    between calibration mix H_l(w) = sum_k w_k H_l^{(k)} + reg_eps * I and each held-out
    target domain probe H_l^{(m)}.
    """
    from scipy.optimize import minimize

    pool_names = sorted(pool_covs.keys())
    probe_names = sorted(probe_covs.keys())
    if not pool_names:
        raise ValueError("pool_covs must be non-empty")
    if not probe_names:
        raise ValueError("probe_covs must be non-empty")

    n_pools = len(pool_names)
    n_layers = len(pool_covs[pool_names[0]])
    if n_layers <= 0:
        raise ValueError("pool_covs must contain at least one layer matrix")
    for k in pool_names:
        if len(pool_covs[k]) != n_layers:
            raise ValueError(f"pool {k!r} has {len(pool_covs[k])} layers, expected {n_layers}")
    for m in probe_names:
        if len(probe_covs[m]) != n_layers:
            raise ValueError(f"probe {m!r} has {len(probe_covs[m])} layers, expected {n_layers}")

    def _norm_spd(mat: np.ndarray) -> np.ndarray:
        a = np.asarray(mat, dtype=np.float64)
        a = 0.5 * (a + a.T)
        d = a.shape[0]
        tr_mean = float(np.trace(a)) / max(1, d)
        scale = tr_mean if tr_mean > 1e-18 else 1.0
        return a / scale

    p_mats: list[list[np.ndarray]] = [
        [_norm_spd(pool_covs[k][li]) for k in pool_names] for li in range(n_layers)
    ]
    q_mats: list[list[np.ndarray]] = [
        [_norm_spd(probe_covs[m][li]) for m in probe_names] for li in range(n_layers)
    ]
    dims = [m.shape[0] for m in p_mats[0]]
    eye_mats = [reg_eps * np.eye(d, dtype=np.float64) for d in dims]

    c_mat: np.ndarray | None = None
    if pool_expert_counts:
        c_rows = [
            np.asarray(pool_expert_counts.get(k, 0.0), dtype=np.float64).reshape(-1)
            for k in pool_names
        ]
        max_len = max(r.size for r in c_rows)
        if max_len > 0:
            c_mat = np.zeros((n_pools, max_len), dtype=np.float64)
            for i, r in enumerate(c_rows):
                if r.size == max_len:
                    c_mat[i] = np.maximum(r, 0.0)
                elif r.size == 1:
                    c_mat[i] = max(float(r[0]), 0.0)

    lo_map = dict(min_weights or {})
    hi_map = {"wiki": 0.10}
    if max_weights is not None:
        hi_map.update(max_weights)
    bounds: list[tuple[float, float]] = []
    for k in pool_names:
        lo = min(max(float(lo_map.get(k, 0.0)), 0.0), 1.0)
        hi = min(max(float(hi_map.get(k, 1.0)), lo), 1.0)
        bounds.append((lo, hi))

    # Build feasible uniform-ish initial point inside box bounds summing to 1.
    w0 = np.full(n_pools, 1.0 / n_pools, dtype=np.float64)
    for _ in range(5):
        w0 = np.clip(w0, [b[0] for b in bounds], [b[1] for b in bounds])
        diff = 1.0 - float(w0.sum())
        if abs(diff) < 1e-12:
            break
        if diff > 0:
            free = np.array([b[1] - w0[i] for i, b in enumerate(bounds)])
        else:
            free = np.array([w0[i] - b[0] for i, b in enumerate(bounds)])
        s_free = float(free.sum())
        if s_free <= 1e-12:
            break
        w0 = w0 + diff * (free / s_free)
    w0 = np.clip(w0, [b[0] for b in bounds], [b[1] for b in bounds])
    w0 = w0 / max(float(w0.sum()), 1e-18)

    def _eval_mismatch_and_stats(w: np.ndarray) -> tuple[np.ndarray, float, float, list[np.ndarray], list[np.ndarray]]:
        w_sum = max(float(np.sum(w)), 1e-18)
        wn = w / w_sum
        e_m = np.zeros(len(probe_names), dtype=np.float64)
        logdet_acc = 0.0
        eff_rank_acc = 0.0
        h_invs: list[np.ndarray] = []
        h_list: list[np.ndarray] = []
        for li in range(n_layers):
            h = eye_mats[li].copy()
            for ki in range(n_pools):
                if wn[ki] != 0.0:
                    h += wn[ki] * p_mats[li][ki]
            h = 0.5 * (h + h.T)
            eigvals, eigvecs = np.linalg.eigh(h)
            eigvals = np.maximum(eigvals, reg_eps * 0.1)
            inv_h = (eigvecs / eigvals[None, :]) @ eigvecs.T
            h_invs.append(inv_h)
            h_list.append(h)
            logdet_acc += float(np.sum(np.log(eigvals))) / dims[li]
            p_eig = eigvals / max(float(np.sum(eigvals)), 1e-18)
            eff_rank_acc += float(np.exp(-np.sum(p_eig * np.log(np.maximum(p_eig, 1e-18)))))
            for mi in range(len(probe_names)):
                e_m[mi] += float(np.sum(inv_h * q_mats[li][mi])) / dims[li]
        e_m /= n_layers
        return e_m, logdet_acc / n_layers, eff_rank_acc / n_layers, h_invs, h_list

    def _obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        e_m, logdet_mean, _eff_r, h_invs, _h_list = _eval_mismatch_and_stats(w)
        z = softmax_beta * e_m
        z_max = float(np.max(z))
        exp_z = np.exp(z - z_max)
        sum_exp = float(np.sum(exp_z))
        smax = (z_max + math.log(max(sum_exp, 1e-30))) / softmax_beta
        sm_w = exp_z / max(sum_exp, 1e-30)

        obj = smax - alpha_logdet * logdet_mean
        grad = np.zeros(n_pools, dtype=np.float64)

        for li in range(n_layers):
            inv_h = h_invs[li]
            # Weighted sum of probe covariances: M_l = sum_m sm_w[m] * Q_l^{(m)}
            q_mix = np.zeros_like(inv_h)
            for mi in range(len(probe_names)):
                q_mix += sm_w[mi] * q_mats[li][mi]
            # d/dH tr(H^{-1} Q) = - H^{-1} Q H^{-1}
            g_h = -(inv_h @ q_mix @ inv_h) / (n_layers * dims[li])
            # d/dH (-alpha * logdet(H) / n_layers / d_l) = -alpha * H^{-1} / (n_layers * d_l)
            if alpha_logdet != 0.0:
                g_h -= (alpha_logdet / (n_layers * dims[li])) * inv_h
            for ki in range(n_pools):
                grad[ki] += float(np.sum(g_h * p_mats[li][ki]))

        if c_mat is not None and gamma_moe != 0.0:
            counts = np.maximum(w @ c_mat, 0.0)
            moe_val = float(np.mean(np.log1p(counts)))
            obj -= gamma_moe * moe_val
            d_moe = -(gamma_moe / counts.size) / (1.0 + counts)
            grad += c_mat @ d_moe
        return float(obj), grad

    e_uni, _ld_uni, r_uni, _, _ = _eval_mismatch_and_stats(w0)
    res = minimize(
        _obj_and_grad,
        w0,
        jac=True,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda _w: np.ones(n_pools)}],
        options={"ftol": 1e-8, "maxiter": 200},
    )
    w_opt = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    w_opt = w_opt / float(w_opt.sum()) if float(w_opt.sum()) > 1e-18 else w0

    e_opt, _ld_opt, r_opt, _, _ = _eval_mismatch_and_stats(w_opt)
    worst_uni = float(np.max(e_uni))
    worst_opt = float(np.max(e_opt))
    red_pct = ((worst_opt / max(worst_uni, 1e-18)) - 1.0) * 100.0

    opt_dict = {pool_names[i]: round(float(w_opt[i]), 6) for i in range(n_pools)}
    diag = {
        "converged": bool(res.success),
        "message": str(res.message),
        "n_iter": int(getattr(res, "nit", 0)),
        "per_probe_mismatch_before_uniform": {
            probe_names[i]: round(float(e_uni[i]), 6) for i in range(len(probe_names))
        },
        "per_probe_mismatch_optimal": {
            probe_names[i]: round(float(e_opt[i]), 6) for i in range(len(probe_names))
        },
        "worst_probe_reduction_pct": round(red_pct, 3),
        "effective_rank_before": round(r_uni, 3),
        "effective_rank_optimal": round(r_opt, 3),
    }
    return opt_dict, diag


