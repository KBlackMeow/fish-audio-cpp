// src/kernels/rms_norm.cu
#include "kernels/kernels.h"
#include "kernels/residual_sum.cuh"
#include "utils/cuda_utils.h"
#include <cuda_fp16.h>

namespace fish::kernels {

static constexpr int KWARP = 32;

// RMSNorm of the token this block works on. load(at) is called once for every
// element of the token before x[at] is read again.
template <typename Load>
__device__ void rms_norm_token(
    const Load& load,
    const __half* x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int dim,
    float eps
) {
    int token_idx = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float s_rms[];

    float local_sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float val = __half2float(load(token_idx * dim + i));
        local_sum += val * val;
    }

    for (int offset = KWARP / 2; offset > 0; offset /= 2) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, offset);
    }

    if ((tid & (KWARP - 1)) == 0) {
        s_rms[tid / KWARP] = local_sum;
    }
    __syncthreads();

    float total_sum = 0.0f;
    int num_warps = (blockDim.x + KWARP - 1) / KWARP;
    if (tid < num_warps) {
        total_sum = s_rms[tid];
    }
    for (int offset = KWARP / 2; offset > 0; offset /= 2) {
        total_sum += __shfl_down_sync(0xffffffff, total_sum, offset);
    }

    float rms = rsqrtf(total_sum / dim + eps);
    if (tid == 0) {
        s_rms[0] = rms;
    }
    __syncthreads();
    rms = s_rms[0];

    for (int i = tid; i < dim; i += blockDim.x) {
        float val = __half2float(x[token_idx * dim + i]) * rms;
        float w = __half2float(weight[i]);
        out[token_idx * dim + i] = __float2half(val * w);
    }
}

__global__ void rms_norm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int dim,
    float eps
) {
    rms_norm_token([&](int at) { return x[at]; }, x, weight, out, dim, eps);
}

__global__ void residual_add_rms_norm_kernel(
    __half* __restrict__ x,
    const __half* __restrict__ delta,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int dim,
    float eps
) {
    rms_norm_token(
        [&](int at) {
            const __half sum = residual_sum(x[at], delta[at]);
            x[at] = sum;
            return sum;
        },
        x, weight, out, dim, eps);
}

// One block per token; shmem holds one partial sum per warp.
static int rms_norm_threads(int dim) {
    const int threads = static_cast<int>(next_pow2(static_cast<size_t>(dim)));
    return threads > 1024 ? 1024 : threads;
}

void residual_add_rms_norm(
    __half* x,
    const __half* delta,
    const __half* weight,
    __half* out,
    int n_tokens,
    int dim,
    float eps,
    cudaStream_t stream
) {
    const int threads = rms_norm_threads(dim);
    const int shmem = ((threads + KWARP - 1) / KWARP) * sizeof(float);
    residual_add_rms_norm_kernel<<<n_tokens, threads, shmem, stream>>>(
        x, delta, weight, out, dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void rms_norm(
    const __half* x,
    const __half* weight,
    __half* out,
    int n_tokens,
    int dim,
    float eps,
    cudaStream_t stream
) {
    const int threads = rms_norm_threads(dim);
    const int shmem = ((threads + KWARP - 1) / KWARP) * sizeof(float);

    rms_norm_kernel<<<n_tokens, threads, shmem, stream>>>(
        x, weight, out, dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace fish::kernels
