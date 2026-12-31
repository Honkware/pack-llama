// Zero-sync hgemm_ex, GPU-side pow2 FP16 scaling, and Direct BF16->FP32 upper-tri SYRK.
// Zero .item() host syncs, zero w_had.T.contiguous() copies, zero FP32 SYRK staging copies.
// Standard sm_80+ CUDA + cuBLAS (plain at::Tensor optional inputs).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace pack_llama_v3 {

__global__ void absmax_f32_kernel(const float* __restrict__ x, int64_t n, uint32_t* __restrict__ out_bits) {
    float local_max = 0.0f;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        const float v = fabsf(x[i]);
        if (isfinite(v) && v > local_max) local_max = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) {
            atomicMax(out_bits, __float_as_uint(v));
        }
    }
}

__global__ void compute_pow2_scale_kernel(
    const uint32_t* __restrict__ max_bits,
    float threshold,
    float* __restrict__ scale_out
) {
    const float absmax = __uint_as_float(max_bits[0]);
    if (isfinite(absmax) && absmax > threshold) {
        const float exp_val = ceilf(log2f(absmax / threshold));
        scale_out[0] = exp2f(exp_val);
    } else {
        scale_out[0] = 1.0f;
    }
}

__global__ void scale_to_fp16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale_dev,
    half* __restrict__ out,
    int64_t n
) {
    const float inv_s = 1.0f / scale_dev[0];
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = __float2half_rn(x[i] * inv_s);
    }
}

std::tuple<at::Tensor, at::Tensor> prepare_fp16_pow2_scale_async_cuda(
    at::Tensor x,
    double threshold
) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    const at::cuda::CUDAGuard device_guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    auto scale_dev = at::ones({1}, x.options().dtype(at::kFloat));
    if (x.numel() == 0) {
        return {x.to(at::kHalf), scale_dev};
    }

    auto x_f32 = (x.scalar_type() == at::kFloat) ? x.contiguous() : x.to(at::kFloat).contiguous();
    auto out_f16 = at::empty(x.sizes(), x.options().dtype(at::kHalf));
    auto max_bits = at::zeros({1}, x.options().dtype(at::kInt));

    const int64_t n = x_f32.numel();
    const int threads = 256;
    const int blocks = static_cast<int>(
        std::min<int64_t>(1024LL, (n + threads - 1) / threads)
    );

    absmax_f32_kernel<<<blocks, threads, 0, stream>>>(
        x_f32.data_ptr<float>(), n, reinterpret_cast<uint32_t*>(max_bits.data_ptr<int32_t>())
    );
    compute_pow2_scale_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(max_bits.data_ptr<int32_t>()),
        static_cast<float>(threshold),
        scale_dev.data_ptr<float>()
    );
    scale_to_fp16_kernel<<<blocks, threads, 0, stream>>>(
        x_f32.data_ptr<float>(),
        scale_dev.data_ptr<float>(),
        reinterpret_cast<half*>(out_f16.data_ptr<at::Half>()),
        n
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_f16, scale_dev};
}

static cudaDataType_t to_cuda_dtype(at::ScalarType st) {
    if (st == at::kHalf) return CUDA_R_16F;
    if (st == at::kBFloat16) return CUDA_R_16BF;
    if (st == at::kFloat) return CUDA_R_32F;
    TORCH_CHECK(false, "hgemm_ex: unsupported dtype (expected fp16, bf16, or fp32)");
}

void hgemm_ex_cuda(
    at::Tensor a,
    at::Tensor b,
    at::Tensor c,
    bool trans_a,
    bool trans_b,
    double alpha,
    at::Tensor alpha_dev,
    double beta
) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda(), "hgemm_ex: all tensors must be CUDA");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2, "hgemm_ex: tensors must be 2D");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "hgemm_ex: a and b dtypes must match");
    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && c.stride(1) == 1,
                "hgemm_ex: last dimension must be contiguous");

    const at::cuda::CUDAGuard device_guard(a.device());
    const int m = static_cast<int>(trans_a ? a.size(1) : a.size(0));
    const int k = static_cast<int>(trans_a ? a.size(0) : a.size(1));
    const int k_b = static_cast<int>(trans_b ? b.size(1) : b.size(0));
    const int n = static_cast<int>(trans_b ? b.size(0) : b.size(1));
    TORCH_CHECK(k == k_b, "hgemm_ex: inner dim mismatch ", k, " vs ", k_b);
    TORCH_CHECK(c.size(0) == m && c.size(1) == n, "hgemm_ex: output shape mismatch");
    if (m == 0 || n == 0) return;

    const int lda = static_cast<int>(a.stride(0));
    const int ldb = static_cast<int>(b.stride(0));
    const int ldc = static_cast<int>(c.stride(0));

    // Row-major C = op(A) @ op(B) <-> Col-major C^T = op(B)^T @ op(A)^T.
    const cublasOperation_t op_b_col = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a_col = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cudaDataType_t ab_type = to_cuda_dtype(a.scalar_type());
    const cudaDataType_t c_type = to_cuda_dtype(c.scalar_type());

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const bool use_dev_alpha = alpha_dev.defined() && alpha_dev.numel() > 0;

    if (use_dev_alpha) {
        TORCH_CHECK(alpha_dev.is_cuda() && alpha_dev.scalar_type() == at::kFloat,
                    "hgemm_ex: alpha_dev must be float32 CUDA tensor");
        auto beta_dev = at::full({1}, beta, a.options().dtype(at::kFloat));
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE);
        const cublasStatus_t st = cublasGemmEx(
            handle,
            op_b_col,
            op_a_col,
            n, m, k,
            alpha_dev.data_ptr<float>(),
            b.data_ptr(), ab_type, ldb,
            a.data_ptr(), ab_type, lda,
            beta_dev.data_ptr<float>(),
            c.data_ptr(), c_type, ldc,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx (device alpha) failed: ", int(st));
    } else {
        const float alpha_f = static_cast<float>(alpha);
        const float beta_f = static_cast<float>(beta);
        const cublasStatus_t st = cublasGemmEx(
            handle,
            op_b_col,
            op_a_col,
            n, m, k,
            &alpha_f,
            b.data_ptr(), ab_type, ldb,
            a.data_ptr(), ab_type, lda,
            &beta_f,
            c.data_ptr(), c_type, ldc,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx failed: ", int(st));
    }
}

void syrk_upper_bf16_f32_add_cuda(
    at::Tensor d,
    at::Tensor mat,
    int block_cols
) {
    TORCH_CHECK(d.is_cuda() && mat.is_cuda(), "syrk_upper_bf16_f32_add_: tensors must be CUDA");
    TORCH_CHECK(d.dim() == 2 && mat.dim() == 2, "syrk_upper_bf16_f32_add_: tensors must be 2D");
    TORCH_CHECK(mat.scalar_type() == at::kFloat, "mat must be float32");
    TORCH_CHECK(mat.size(0) == d.size(1) && mat.size(1) == d.size(1), "mat shape must be [N, N]");
    TORCH_CHECK(d.stride(1) == 1 && mat.stride(1) == 1, "last dimension must be contiguous");

    const int t = static_cast<int>(d.size(0));
    const int n = static_cast<int>(d.size(1));
    if (t == 0 || n == 0) return;

    const at::cuda::CUDAGuard device_guard(d.device());
    const cudaDataType_t d_type = to_cuda_dtype(d.scalar_type());
    const int ld_d = static_cast<int>(d.stride(0));
    const int ld_m = static_cast<int>(mat.stride(0));
    const int blk = std::max(64, block_cols);

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const float alpha_f = 1.0f;
    const float beta_f = 1.0f;
    const size_t d_es = d.element_size();
    const char* d_base = static_cast<const char*>(d.data_ptr());
    float* m_base = mat.data_ptr<float>();

    // Compute upper-triangular column blocks: mat[i0:i1, i0:n] += d[:, i0:i1]^T @ d[:, i0:n].
    for (int i0 = 0; i0 < n; i0 += blk) {
        const int i1 = std::min(n, i0 + blk);
        const int m_blk = i1 - i0;
        const int n_rem = n - i0;

        // Row-major: C[m_blk, n_rem] += A^T[m_blk, t] @ B[t, n_rem]
        // Col-major: C^T[n_rem, m_blk] += B^T[n_rem, t] @ (A^T)^T[t, m_blk]
        //   where B_col = d[:, i0:n] (col-major [n_rem, t], ld=ld_d, op=N)
        //   and   A_col = d[:, i0:i1] (col-major [m_blk, t], ld=ld_d, op=T).
        const void* b_ptr = d_base + static_cast<int64_t>(i0) * d_es;
        const void* a_ptr = d_base + static_cast<int64_t>(i0) * d_es;
        float* c_ptr = m_base + static_cast<int64_t>(i0) * ld_m + i0;

        const cublasStatus_t st = cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            n_rem, m_blk, t,
            &alpha_f,
            b_ptr, d_type, ld_d,
            a_ptr, d_type, ld_d,
            &beta_f,
            c_ptr, CUDA_R_32F, ld_m,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "syrk_upper_bf16_f32_add_ cublasGemmEx failed: ", int(st));
    }
}

}  // namespace pack_llama_v3

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prepare_fp16_pow2_scale_async", &pack_llama_v3::prepare_fp16_pow2_scale_async_cuda,
          "Zero-sync GPU pow2 FP16 scaling");
    m.def("hgemm_ex", &pack_llama_v3::hgemm_ex_cuda,
          "Zero-sync cuBLAS GemmEx supporting trans_a, trans_b, beta, and device alpha");
    m.def("syrk_upper_bf16_f32_add_", &pack_llama_v3::syrk_upper_bf16_f32_add_cuda,
          "Direct BF16->FP32 upper-triangular block SYRK via cublasGemmEx");
}
