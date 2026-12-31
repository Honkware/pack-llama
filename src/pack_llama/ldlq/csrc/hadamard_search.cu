// Fused per-128-block Hadamard sign (S=64) + g_scale (G=8) search kernel.
// Exploits block-128 FWHT separability and stock mul1 support [-3.45, 3.45].
// Standard sm_80+ CUDA (plain at::Tensor optional inputs, __shfl_xor_sync FWHT).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pack_llama_v3 {

constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ float det_sign_128(uint64_t seed, int blk, int s_idx, int col) {
    if (s_idx == 0) return 1.0f;  // Identity candidate guarantees monotone >= baseline.
    uint64_t z = seed ^ (static_cast<uint64_t>(blk) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(s_idx) * 0xbf58476d1ce4e5b9ULL) ^
                 (static_cast<uint64_t>(col) * 0x94d049bb133111ebULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (z & 1ULL) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float fwht_128_norm(float v, int tid, float* smem_buf) {
    // 5 intra-warp butterfly stages (distances 1, 2, 4, 8, 16).
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, v, step);
        v = ((tid & step) == 0) ? (v + other) : (other - v);
    }
    // 2 cross-warp butterfly stages (distances 32, 64) via SMEM.
    smem_buf[tid] = v;
    __syncthreads();
    {
        const float other = smem_buf[tid ^ 32];
        v = ((tid & 32) == 0) ? (v + other) : (other - v);
    }
    __syncthreads();
    smem_buf[tid] = v;
    __syncthreads();
    {
        const float other = smem_buf[tid ^ 64];
        v = ((tid & 64) == 0) ? (v + other) : (other - v);
    }
    __syncthreads();
    return v * kInvSqrt128;
}

__device__ __forceinline__ float block_sum_128(float v, int tid, float* smem_red) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if ((tid & 31) == 0) {
        smem_red[tid >> 5] = v;
    }
    __syncthreads();
    float out = 0.0f;
    if (tid < 4) {
        out = smem_red[tid];
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        out += __shfl_xor_sync(0xffffffffu, out, off);
    }
    if (tid == 0) {
        smem_red[0] = out;
    }
    __syncthreads();
    return smem_red[0];
}

__global__ void hadamard_sign_scale_search_kernel(
    const float* __restrict__ weight_blocks,  // [n_blocks, R, 128]
    const float* __restrict__ h_diag,         // [n_blocks, 128] or nullptr
    float* __restrict__ best_signs,           // [n_blocks, 128]
    float* __restrict__ best_g_scale,         // [n_blocks]
    float* __restrict__ best_score,           // [n_blocks]
    int R,
    int n_signs,
    int n_scales,
    uint64_t seed,
    float mul1_limit,
    float q_var
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);  // 0..127

    __shared__ float smem_fwht[128];
    __shared__ float smem_red[8];
    __shared__ float g_cands[16];

    const float* blk_w = weight_blocks + static_cast<int64_t>(blk) * R * 128;
    const float col_w = (h_diag != nullptr) ? fmaxf(h_diag[static_cast<int64_t>(blk) * 128 + tid], 1e-8f) : 1.0f;

    // Compute block RMS once to anchor g_scale candidates.
    float col_sq = 0.0f;
    for (int r = 0; r < R; ++r) {
        const float x = blk_w[static_cast<int64_t>(r) * 128 + tid];
        col_sq = fmaf(x, x, col_sq);
    }
    const float total_sq = block_sum_128(col_sq, tid, smem_red);
    const float rms = fmaxf(sqrtf(total_sq / static_cast<float>(R * 128)), 1e-7f);

    const int G = max(1, min(n_scales, 16));
    if (tid < G) {
        const float frac = (G == 1) ? 0.5f : (static_cast<float>(tid) / static_cast<float>(G - 1));
        const float mult = 0.72f + 0.56f * frac;  // [0.72, 1.28] around RMS
        g_cands[tid] = rms * mult;
    }
    __syncthreads();

    float win_score = 1e30f;
    int win_s = 0;
    int win_g = 0;

    for (int s_idx = 0; s_idx < n_signs; ++s_idx) {
        const float sgn = det_sign_128(seed, blk, s_idx, tid);
        float g_err[16];
        #pragma unroll
        for (int g = 0; g < 16; ++g) g_err[g] = 0.0f;

        for (int r = 0; r < R; ++r) {
            const float x = blk_w[static_cast<int64_t>(r) * 128 + tid] * sgn;
            const float y = fwht_128_norm(x, tid, smem_fwht);
            const float ay = fabsf(y);
            for (int g = 0; g < G; ++g) {
                const float gs = g_cands[g];
                const float lim = gs * mul1_limit;
                const float excess = fmaxf(ay - lim, 0.0f);
                g_err[g] = fmaf(col_w, fmaf(excess, excess, q_var * gs * gs), g_err[g]);
            }
        }

        for (int g = 0; g < G; ++g) {
            const float tot = block_sum_128(g_err[g], tid, smem_red);
            if (tot < win_score) {
                win_score = tot;
                win_s = s_idx;
                win_g = g;
            }
        }
    }

    best_signs[static_cast<int64_t>(blk) * 128 + tid] = det_sign_128(seed, blk, win_s, tid);
    if (tid == 0) {
        best_g_scale[blk] = g_cands[win_g];
        best_score[blk] = win_score / static_cast<float>(R * 128);
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hadamard_sign_scale_search_cuda(
    at::Tensor weight_blocks,
    at::Tensor h_diag,
    int n_signs,
    int n_scales,
    int64_t seed,
    double mul1_limit,
    double q_var
) {
    TORCH_CHECK(weight_blocks.is_cuda(), "weight_blocks must be CUDA");
    TORCH_CHECK(weight_blocks.dim() == 3 && weight_blocks.size(2) == 128,
                "weight_blocks must be [n_blocks, R, 128]");
    TORCH_CHECK(weight_blocks.scalar_type() == at::kFloat, "weight_blocks must be float32");

    const at::cuda::CUDAGuard device_guard(weight_blocks.device());
    auto w_c = weight_blocks.contiguous();
    const int n_blocks = static_cast<int>(w_c.size(0));
    const int R = static_cast<int>(w_c.size(1));

    auto opts = w_c.options();
    auto best_signs = at::empty({n_blocks, 128}, opts);
    auto best_g = at::empty({n_blocks}, opts);
    auto best_sc = at::empty({n_blocks}, opts);
    if (n_blocks == 0) {
        return {best_signs, best_g, best_sc};
    }

    const float* hd_ptr = nullptr;
    at::Tensor hd_c;
    if (h_diag.defined() && h_diag.numel() > 0) {
        hd_c = h_diag.to(w_c.device(), at::kFloat).contiguous();
        TORCH_CHECK(hd_c.numel() == static_cast<int64_t>(n_blocks) * 128,
                    "h_diag must have n_blocks * 128 elements");
        hd_ptr = hd_c.data_ptr<float>();
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    hadamard_sign_scale_search_kernel<<<n_blocks, 128, 0, stream>>>(
        w_c.data_ptr<float>(),
        hd_ptr,
        best_signs.data_ptr<float>(),
        best_g.data_ptr<float>(),
        best_sc.data_ptr<float>(),
        R,
        std::max(1, n_signs),
        std::max(1, std::min(n_scales, 16)),
        static_cast<uint64_t>(seed),
        static_cast<float>(mul1_limit),
        static_cast<float>(q_var)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {best_signs, best_g, best_sc};
}

}  // namespace pack_llama_v3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hadamard_sign_scale_search", &pack_llama_v3::hadamard_sign_scale_search_cuda,
          "Fused per-128-block Hadamard sign (S=64) + g_scale (G=8) search");
}
