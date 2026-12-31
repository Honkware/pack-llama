// pack-llama v3 Zero-Spill FP32-SMEM Viterbi trellis quantizer (100% stock exllamav3 wire format).
//
// Features:
// - FP32 SMEM path costs eliminating FP16 ULP argmin corruption.
// - Per-K thread specialization with explicit __launch_bounds__(NT, 1):
//   * K=1:    NT=1024 (64 regs/thread cap, 32 half2 cached regs -> 0 B spills).
//   * K=2..8: NT=512  (128 regs/thread cap, 64 half2 cached regs + V=2 shared-predecessor
//             grouping -> 2x fewer SMEM loads & 0 B spills across sm_80/sm_90).
// - Optional per-element curvature weighting (tile_weights = sqrt(d_in * d_out) or d_in * d_out).
// - WAVA 1-pass closed-ring early-accept with stock warmup counts (80/56/42/28/20/16).
// - Radix-4 unrolled transitions for K >= 2 and warp-cooperative reductions for K = 7..8.
// - Per-(device, K, cb, L) QtLaunch cache (blocks_per_sm >= 1) and thread_local workspace.
//
// Guardrails:
// - NEVER compile with --use_fast_math.
// - Uses __dp4a byte-sum for mul1 (matching stock codebook.cuh).
// - Uses plain at::Tensor (defined()/numel()) for optional inputs.
// - Targets standard sm_80+ / sm_90+ CUDA PTX.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace pack_llama_v3 {

constexpr float kInfCost = 1e30f;

__device__ __forceinline__ uint32_t cb_lop3_bits(uint32_t x) {
    asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
    return x;
}

template <int CB>
__device__ __forceinline__ half decode_codebook_h(uint32_t state) {
    if constexpr (CB == 0) {
        uint32_t x = state * 89226354u + 64248484u;
        x = cb_lop3_bits(x);
        const half lo = __ushort_as_half(static_cast<uint16_t>(x & 0xffffu));
        const half hi = __ushort_as_half(static_cast<uint16_t>(x >> 16));
        return __hadd(lo, hi);
    } else if constexpr (CB == 1) {
        uint32_t x = state * 0xCBAC1FEDu;
        x = cb_lop3_bits(x);
        const half lo = __ushort_as_half(static_cast<uint16_t>(x & 0xffffu));
        const half hi = __ushort_as_half(static_cast<uint16_t>(x >> 16));
        return __hadd(lo, hi);
    } else {
        // Stock exllamav3 mul1 (cb == 2): __dp4a byte-sum.
        const uint32_t x = state * 0x83DCD12Du;
        const uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
        const half h = __ushort_as_half(static_cast<uint16_t>(sum));
        const half k_inv = __ushort_as_half(0x1eee);   // 1 / 147.7
        const half k_bias = __ushort_as_half(0xc931);  // (-1024 - 510) * k_inv
        return __hfma(h, k_inv, k_bias);
    }
}

template <int CB>
__device__ __forceinline__ float decode_codebook_f(uint32_t state) {
    return __half2float(decode_codebook_h<CB>(state));
}

// Stock exllamav3 quantize_tiles_wava.cuh warmup schedule for high 1-pass ring closure.
__host__ __device__ constexpr int v3_warmup_steps(int K) {
    return (K == 1) ? 80 : (K == 2) ? 56 : (K == 3) ? 42 : (K == 4) ? 28 : (K == 5) ? 20 : 16;
}

// Per-K specialization:
// - K=1:    NT=1024 (max 64 regs/thread, 32 half2 cached regs -> 0 B spills).
// - K=2..8: NT=512  (max 128 regs/thread, 64 half2 cached regs + V=2 shared-predecessor).
__host__ __device__ constexpr int v3_threads_for_k(int K) {
    return (K == 1) ? 1024 : 512;
}

__host__ __device__ constexpr int v3_lanes_for_k(int K) {
    return (K == 7) ? 2 : (K == 8) ? 4 : 1;
}

__host__ __device__ constexpr int v3_smem_bytes(int K) {
    const int edges = 65536 >> K;
    const int bufs = (K == 1) ? 1 : 2;
    // Cost buffers + warp reduction scratch (64 floats + 64 ints = 512 B).
    return bufs * edges * static_cast<int>(sizeof(float)) + 512;
}

__device__ __forceinline__ void warp_argmin_f32(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_v = __shfl_xor_sync(0xffffffffu, val, offset);
        const int other_i = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (other_v < val || (other_v == val && other_i < idx)) {
            val = other_v;
            idx = other_i;
        }
    }
}

template <int K, int CB, int NT>
__global__ void __launch_bounds__(NT, 1) quantize_tiles_v3_kernel(
    const float* __restrict__ input_tiles,
    const float* __restrict__ tile_weights,
    float* __restrict__ output_tiles,
    int16_t* __restrict__ output_indices,
    uint8_t* __restrict__ hist_scratch,
    int num_tiles,
    int L,
    int batch_b,
    bool use_wava,
    bool use_radix4
) {
    constexpr int EDGES = 65536 >> K;
    constexpr int KR = 16 - K;
    constexpr int BRANCHES = 1 << K;
    constexpr int LANES = v3_lanes_for_k(K);
    constexpr int CHOICES = BRANCHES / LANES;
    constexpr int NUM_GRPS = NT / LANES;
    // K==1 handles 1 edge per group (32 regs); K>=2 uses V=2 shared-predecessor pairs (64 regs).
    constexpr int VAL_ROWS = (K == 1) ? (EDGES / NT) : (EDGES / (2 * NUM_GRPS));
    constexpr int VAL_COLS = (K == 1) ? 1 : CHOICES;
    constexpr int NW = NT / 32;
    static_assert(
        (K == 1 && VAL_ROWS * VAL_COLS == 32 && NT == 1024) ||
        (K >= 2 && VAL_ROWS * VAL_COLS == 64 && NT == 512),
        "Zero-spill register-cache geometry invariant violated"
    );

    extern __shared__ unsigned char smem_raw[];
    float* costs0 = reinterpret_cast<float*>(smem_raw);
    float* costs1 = (K == 1) ? costs0 : (costs0 + EDGES);
    float* sh_red_val = reinterpret_cast<float*>(
        smem_raw + ((K == 1) ? EDGES : (2 * EDGES)) * sizeof(float)
    );
    int* sh_red_idx = reinterpret_cast<int*>(sh_red_val + 64);

    const int tid = threadIdx.x;
    const int lane_in_grp = tid & (LANES - 1);
    const int grp_id = tid / LANES;

    // Register-cache decoded codebook values ONCE per CTA (reused across all L steps & B tiles).
    half2 cached_vals[VAL_ROWS][VAL_COLS];
    if constexpr (K == 1) {
        #pragma unroll
        for (int g = 0; g < VAL_ROWS; ++g) {
            const int e = tid + g * NT;
            const uint32_t s0 = static_cast<uint32_t>(e);
            const uint32_t s1 = (1u << KR) | static_cast<uint32_t>(e);
            cached_vals[g][0] = __halves2half2(decode_codebook_h<CB>(s0), decode_codebook_h<CB>(s1));
        }
    } else {
        #pragma unroll
        for (int g = 0; g < VAL_ROWS; ++g) {
            const int e0 = 2 * (grp_id + g * NUM_GRPS);
            #pragma unroll
            for (int c = 0; c < CHOICES; ++c) {
                const int b = c * LANES + lane_in_grp;
                const uint32_t s0 = (static_cast<uint32_t>(b) << KR) | static_cast<uint32_t>(e0);
                cached_vals[g][c] = __halves2half2(
                    decode_codebook_h<CB>(s0), decode_codebook_h<CB>(s0 + 1u)
                );
            }
        }
    }

    // Each CTA owns one slice of history scratch: [L, EDGES] bytes.
    uint8_t* my_hist = hist_scratch + static_cast<int64_t>(blockIdx.x) * L * EDGES;

    const int tile_start = static_cast<int>(blockIdx.x) * batch_b;
    const int tile_end = min(num_tiles, tile_start + batch_b);

    auto block_argmin = [&](const float* cur_costs) -> int {
        float best_v = kInfCost;
        int best_i = 0;
        for (int e = tid; e < EDGES; e += NT) {
            const float c = cur_costs[e];
            if (c < best_v || (c == best_v && e < best_i)) {
                best_v = c;
                best_i = e;
            }
        }
        warp_argmin_f32(best_v, best_i);
        if ((tid & 31) == 0) {
            sh_red_val[tid >> 5] = best_v;
            sh_red_idx[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < NW) ? sh_red_val[tid] : kInfCost;
            int bi = (tid < NW) ? sh_red_idx[tid] : EDGES;
            warp_argmin_f32(bv, bi);
            if (tid == 0) {
                sh_red_idx[0] = (bi >= 0 && bi < EDGES) ? bi : 0;
            }
        }
        __syncthreads();
        return sh_red_idx[0];
    };

    for (int tile_idx = tile_start; tile_idx < tile_end; ++tile_idx) {
        const float* in_ptr = input_tiles + static_cast<int64_t>(tile_idx) * L;
        const float* w_ptr = (tile_weights != nullptr)
            ? (tile_weights + static_cast<int64_t>(tile_idx) * L)
            : nullptr;
        float* out_ptr = output_tiles + static_cast<int64_t>(tile_idx) * L;
        uint16_t* idx_ptr = reinterpret_cast<uint16_t*>(output_indices) +
                            static_cast<int64_t>(tile_idx) * L;

        auto run_step = [&](int ri, const float* old_c, float* next_c, bool write_hist) {
            const float target = __ldg(in_ptr + ri);
            const float curv_w = (w_ptr != nullptr) ? __ldg(w_ptr + ri) : 1.0f;

            if constexpr (K == 1) {
                // Single-buffer in-place update for K=1 (edges=32768, NT=1024 -> 32 edges/thread).
                float pending[VAL_ROWS];
                #pragma unroll 4
                for (int g = 0; g < VAL_ROWS; ++g) {
                    const int e = tid + g * NT;
                    const half2 h2 = cached_vals[g][0];
                    const float d0 = __low2float(h2) - target;
                    const float d1 = __high2float(h2) - target;
                    const uint32_t s0 = static_cast<uint32_t>(e);
                    const uint32_t s1 = (1u << KR) | static_cast<uint32_t>(e);
                    const float c0 = fmaf(curv_w * d0, d0, old_c[s0 >> 1]);
                    const float c1 = fmaf(curv_w * d1, d1, old_c[s1 >> 1]);
                    const uint8_t win = (c1 < c0) ? 1u : 0u;
                    pending[g] = (c1 < c0) ? c1 : c0;
                    if (write_hist) {
                        my_hist[static_cast<int64_t>(ri) * EDGES + e] = win;
                    }
                }
                __syncthreads();
                #pragma unroll 4
                for (int g = 0; g < VAL_ROWS; ++g) {
                    next_c[tid + g * NT] = pending[g];
                }
                __syncthreads();
            } else {
                // V=2 shared-predecessor grouping: e0 and e0+1 share pred = ((b<<KR)|e0)>>K.
                #pragma unroll
                for (int g = 0; g < VAL_ROWS; ++g) {
                    const int e0 = 2 * (grp_id + g * NUM_GRPS);
                    float best_c0 = kInfCost;
                    float best_c1 = kInfCost;
                    int best_b0 = 0;
                    int best_b1 = 0;

                    auto eval_choice = [&](int c) {
                        const int b = c * LANES + lane_in_grp;
                        const uint32_t pred =
                            ((static_cast<uint32_t>(b) << KR) | static_cast<uint32_t>(e0)) >> K;
                        const float base = old_c[pred];
                        const half2 h2 = cached_vals[g][c];
                        const float d0 = __low2float(h2) - target;
                        const float d1 = __high2float(h2) - target;
                        const float c0 = fmaf(curv_w * d0, d0, base);
                        const float c1 = fmaf(curv_w * d1, d1, base);
                        if (c0 < best_c0 || (c0 == best_c0 && b < best_b0)) {
                            best_c0 = c0;
                            best_b0 = b;
                        }
                        if (c1 < best_c1 || (c1 == best_c1 && b < best_b1)) {
                            best_c1 = c1;
                            best_b1 = b;
                        }
                    };

                    if (use_radix4 && CHOICES >= 4 && (CHOICES % 4 == 0)) {
                        #pragma unroll
                        for (int c = 0; c < CHOICES; c += 4) {
                            eval_choice(c);
                            eval_choice(c + 1);
                            eval_choice(c + 2);
                            eval_choice(c + 3);
                        }
                    } else {
                        #pragma unroll
                        for (int c = 0; c < CHOICES; ++c) {
                            eval_choice(c);
                        }
                    }

                    if constexpr (LANES > 1) {
                        #pragma unroll
                        for (int off = LANES / 2; off > 0; off >>= 1) {
                            const float ov0 = __shfl_xor_sync(0xffffffffu, best_c0, off);
                            const int ob0 = __shfl_xor_sync(0xffffffffu, best_b0, off);
                            if (ov0 < best_c0 || (ov0 == best_c0 && ob0 < best_b0)) {
                                best_c0 = ov0;
                                best_b0 = ob0;
                            }
                            const float ov1 = __shfl_xor_sync(0xffffffffu, best_c1, off);
                            const int ob1 = __shfl_xor_sync(0xffffffffu, best_b1, off);
                            if (ov1 < best_c1 || (ov1 == best_c1 && ob1 < best_b1)) {
                                best_c1 = ov1;
                                best_b1 = ob1;
                            }
                        }
                    }

                    if (lane_in_grp == 0) {
                        next_c[e0] = best_c0;
                        next_c[e0 + 1] = best_c1;
                        if (write_hist) {
                            const int64_t h_off = static_cast<int64_t>(ri) * EDGES + e0;
                            my_hist[h_off] = static_cast<uint8_t>(best_b0);
                            my_hist[h_off + 1] = static_cast<uint8_t>(best_b1);
                        }
                    }
                }
                __syncthreads();
            }
        };

        // Pass 1: WAVA circular warm-up + full forward pass with history.
        for (int e = tid; e < EDGES; e += NT) {
            costs0[e] = 0.0f;
        }
        __syncthreads();

        int buf_idx = 0;
        const int warmup = use_wava ? min(v3_warmup_steps(K), L) : (L / 2);
        const int warm_start = (L - warmup) % L;
        for (int step = 0; step < warmup; ++step) {
            const int ri = (warm_start + step) % L;
            const float* old_c = (buf_idx == 0) ? costs0 : costs1;
            float* next_c = (buf_idx == 0) ? costs1 : costs0;
            run_step(ri, old_c, next_c, false);
            buf_idx ^= 1;
        }

        // Re-center costs around 0 before Pass 1 (barrier between read and in-place write!).
        {
            const float* cur_c = (buf_idx == 0) ? costs0 : costs1;
            const int min_e = block_argmin(cur_c);
            const float shift = cur_c[min_e];
            __syncthreads();
            float* mut_c = (buf_idx == 0) ? costs0 : costs1;
            for (int e = tid; e < EDGES; e += NT) {
                mut_c[e] -= shift;
            }
            __syncthreads();
        }

        for (int ri = 0; ri < L; ++ri) {
            const float* old_c = (buf_idx == 0) ? costs0 : costs1;
            float* next_c = (buf_idx == 0) ? costs1 : costs0;
            run_step(ri, old_c, next_c, true);
            buf_idx ^= 1;
        }

        const float* final_c = (buf_idx == 0) ? costs0 : costs1;
        const int end_edge = block_argmin(final_c);

        // Traceback Pass 1 to find start_edge and test WAVA closed-ring condition.
        if (tid == 0) {
            int edge = end_edge;
            for (int ri = L - 1; ri >= 0; --ri) {
                const uint32_t branch =
                    static_cast<uint32_t>(my_hist[static_cast<int64_t>(ri) * EDGES + edge]);
                const uint32_t state = (branch << KR) | static_cast<uint32_t>(edge);
                edge = static_cast<int>(state >> K);
            }
            sh_red_idx[1] = edge;  // start_edge
        }
        __syncthreads();
        const int start_edge = sh_red_idx[1];

        if (use_wava && start_edge == end_edge) {
            // Closed ring! Pass 1 path is provably globally optimal -> emit outputs directly.
            if (tid == 0) {
                int edge = end_edge;
                for (int ri = L - 1; ri >= 0; --ri) {
                    const uint32_t branch =
                        static_cast<uint32_t>(my_hist[static_cast<int64_t>(ri) * EDGES + edge]);
                    const uint32_t state = (branch << KR) | static_cast<uint32_t>(edge);
                    idx_ptr[ri] = static_cast<uint16_t>(state);
                    out_ptr[ri] = decode_codebook_f<CB>(state);
                    edge = static_cast<int>(state >> K);
                }
            }
            __syncthreads();
            continue;
        }

        // Pass 2: fixed-start tail-biting ring pinned at start_edge.
        for (int e = tid; e < EDGES; e += NT) {
            costs0[e] = (e == start_edge) ? 0.0f : kInfCost;
        }
        __syncthreads();
        buf_idx = 0;
        for (int ri = 0; ri < L; ++ri) {
            const float* old_c = (buf_idx == 0) ? costs0 : costs1;
            float* next_c = (buf_idx == 0) ? costs1 : costs0;
            run_step(ri, old_c, next_c, true);
            buf_idx ^= 1;
        }

        if (tid == 0) {
            int edge = start_edge;
            for (int ri = L - 1; ri >= 0; --ri) {
                const uint32_t branch =
                    static_cast<uint32_t>(my_hist[static_cast<int64_t>(ri) * EDGES + edge]);
                const uint32_t state = (branch << KR) | static_cast<uint32_t>(edge);
                idx_ptr[ri] = static_cast<uint16_t>(state);
                out_ptr[ri] = decode_codebook_f<CB>(state);
                edge = static_cast<int>(state >> K);
            }
        }
        __syncthreads();
    }
}

using KernelFn = void (*)(
    const float*, const float*, float*, int16_t*, uint8_t*, int, int, int, bool, bool
);

struct QtLaunchEntry {
    KernelFn fn;
    int threads;
    int smem;
    int blocks_per_sm;
    int num_sms;
};

static std::mutex g_launch_mu;
static std::unordered_map<uint64_t, QtLaunchEntry> g_launch_cache;

template <int K, int CB>
static KernelFn get_kernel_inst() {
    constexpr int NT = v3_threads_for_k(K);
    return &quantize_tiles_v3_kernel<K, CB, NT>;
}

template <int CB>
static KernelFn select_kernel_k(int K) {
    switch (K) {
        case 1: return get_kernel_inst<1, CB>();
        case 2: return get_kernel_inst<2, CB>();
        case 3: return get_kernel_inst<3, CB>();
        case 4: return get_kernel_inst<4, CB>();
        case 5: return get_kernel_inst<5, CB>();
        case 6: return get_kernel_inst<6, CB>();
        case 7: return get_kernel_inst<7, CB>();
        case 8: return get_kernel_inst<8, CB>();
        default: return nullptr;
    }
}

static QtLaunchEntry get_or_cache_launch(int device, int K, int cb, int L) {
    const uint64_t key = (static_cast<uint64_t>(device) << 32) |
                         (static_cast<uint64_t>(cb & 0xff) << 24) |
                         (static_cast<uint64_t>(K & 0xff) << 16) |
                         static_cast<uint64_t>(L & 0xffff);
    std::lock_guard<std::mutex> lk(g_launch_mu);
    auto it = g_launch_cache.find(key);
    if (it != g_launch_cache.end()) {
        return it->second;
    }
    KernelFn fn = nullptr;
    if (cb == 0) fn = select_kernel_k<0>(K);
    else if (cb == 1) fn = select_kernel_k<1>(K);
    else fn = select_kernel_k<2>(K);
    TORCH_CHECK(fn != nullptr, "quantize_tiles_v3: unsupported K=", K, " cb=", cb);

    const int threads = v3_threads_for_k(K);
    const int smem = v3_smem_bytes(K);
    const auto* props = at::cuda::getDeviceProperties(device);
    TORCH_CHECK(
        smem <= static_cast<int>(props->sharedMemPerBlockOptin),
        "quantize_tiles_v3: K=", K, " requires ", smem, " B SMEM > device limit ",
        props->sharedMemPerBlockOptin
    );
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem
    ));
    int blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, reinterpret_cast<const void*>(fn), threads, smem
    ));
    TORCH_CHECK(
        blocks_per_sm >= 1,
        "quantize_tiles_v3: K=", K, " occupancy blocks_per_sm=", blocks_per_sm, " < 1 (fallback)"
    );
    QtLaunchEntry entry{fn, threads, smem, blocks_per_sm, props->multiProcessorCount};
    g_launch_cache.emplace(key, entry);
    return entry;
}

static uint8_t* get_hist_workspace(int device, int64_t need_bytes, const at::Tensor& ref) {
    thread_local std::unordered_map<int, at::Tensor> workspaces;
    auto& buf = workspaces[device];
    if (!buf.defined() || buf.numel() < need_bytes) {
        buf = at::empty({need_bytes}, ref.options().dtype(at::kByte));
    }
    c10::cuda::CUDACachingAllocator::recordStream(
        buf.storage().data_ptr(), at::cuda::getCurrentCUDAStream(device)
    );
    return buf.data_ptr<uint8_t>();
}

void quantize_tiles_v3_cuda(
    at::Tensor input_tiles,
    at::Tensor tile_weights,
    at::Tensor output_tiles,
    at::Tensor output_indices,
    int K,
    bool mcg,
    bool mul1,
    bool use_wava,
    bool use_radix4,
    int batch_b
) {
    TORCH_CHECK(input_tiles.is_cuda(), "input_tiles must be CUDA");
    TORCH_CHECK(input_tiles.dim() == 2, "input_tiles must be 2D [N, L]");
    TORCH_CHECK(input_tiles.scalar_type() == at::kFloat, "input_tiles must be float32");
    TORCH_CHECK(output_tiles.scalar_type() == at::kFloat, "output_tiles must be float32");
    TORCH_CHECK(output_indices.scalar_type() == at::kShort, "output_indices must be int16");
    TORCH_CHECK(K >= 1 && K <= 8, "K must be in 1..8");

    const int num_tiles = static_cast<int>(input_tiles.size(0));
    const int L = static_cast<int>(input_tiles.size(1));
    if (num_tiles == 0) return;
    TORCH_CHECK(L >= 16 && (L % 2) == 0, "L must be even and >= 16");

    const at::cuda::CUDAGuard device_guard(input_tiles.device());
    const int device = input_tiles.get_device();
    const int cb = mul1 ? 2 : (mcg ? 1 : 0);
    const auto launch = get_or_cache_launch(device, K, cb, L);
    const int eff_b = std::max(1, std::min(batch_b, 4));
    const int total_ctas = (num_tiles + eff_b - 1) / eff_b;
    const int edges = 65536 >> K;

    // Bound history scratch to ~256 MiB per wave, reused via thread_local workspace.
    const int64_t hist_per_cta = static_cast<int64_t>(L) * edges;
    const int64_t max_ctas_mem = std::max<int64_t>(
        1LL, (256LL << 20) / std::max<int64_t>(1LL, hist_per_cta)
    );
    const int64_t total_ctas64 = static_cast<int64_t>(total_ctas);
    const int64_t sm_wave64 = static_cast<int64_t>(launch.blocks_per_sm) * launch.num_sms;
    const int wave_ctas = static_cast<int>(std::min<int64_t>(
        total_ctas64,
        std::max<int64_t>(sm_wave64, std::min<int64_t>(max_ctas_mem, total_ctas64))
    ));
    const int chunk_ctas = static_cast<int>(std::min<int64_t>(
        static_cast<int64_t>(wave_ctas), max_ctas_mem
    ));

    uint8_t* hist_ptr = get_hist_workspace(
        device, static_cast<int64_t>(chunk_ctas) * hist_per_cta, input_tiles
    );

    const float* w_base = (tile_weights.defined() && tile_weights.numel() > 0)
        ? tile_weights.data_ptr<float>()
        : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const int tiles_per_chunk = chunk_ctas * eff_b;
    for (int t0 = 0; t0 < num_tiles; t0 += tiles_per_chunk) {
        const int cur_tiles = std::min(tiles_per_chunk, num_tiles - t0);
        const int cur_ctas = (cur_tiles + eff_b - 1) / eff_b;
        const float* in_ptr = input_tiles.data_ptr<float>() + static_cast<int64_t>(t0) * L;
        const float* w_ptr = (w_base != nullptr) ? (w_base + static_cast<int64_t>(t0) * L) : nullptr;
        float* out_ptr = output_tiles.data_ptr<float>() + static_cast<int64_t>(t0) * L;
        int16_t* idx_ptr = output_indices.data_ptr<int16_t>() + static_cast<int64_t>(t0) * L;

        launch.fn<<<cur_ctas, launch.threads, launch.smem, stream>>>(
            in_ptr,
            w_ptr,
            out_ptr,
            idx_ptr,
            hist_ptr,
            cur_tiles,
            L,
            eff_b,
            use_wava,
            use_radix4
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

int64_t qt_launch_cache_size() {
    std::lock_guard<std::mutex> lk(g_launch_mu);
    return static_cast<int64_t>(g_launch_cache.size());
}

}  // namespace pack_llama_v3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_tiles_v3", &pack_llama_v3::quantize_tiles_v3_cuda,
          "FP32-SMEM WAVA/Radix-4 curvature-weighted Viterbi quantizer (stock EXL3 wire format)");
    m.def("qt_launch_cache_size", &pack_llama_v3::qt_launch_cache_size,
          "Return number of cached QtLaunch entries");
}
