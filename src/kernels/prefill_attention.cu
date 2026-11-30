// src/kernels/prefill_attention.cu — GPU prefill attention via cuBLAS batched GEMM
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>

namespace fish::kernels {

// Forward decl
__global__ void sgemv_kernel(const __half* S, const __half* V, __half* O,
                             int T, int D, int rows, int first_row, int window);

__global__ void qkv_split_heads_kernel(const __half* qkv, __half* q, __half* k, __half* v,
                                       int total, int T, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = idx % D;
    int tmp = idx / D;
    int t = tmp % T;
    int h = tmp / T;
    int src_base = t * (3 * H * D) + h * D + d;
    q[idx] = qkv[src_base];
    k[idx] = qkv[src_base + H * D];
    v[idx] = qkv[src_base + 2 * H * D];
}

void qkv_split_heads(const __half* qkv, __half* q, __half* k, __half* v,
                     int T, int n_heads, int head_dim, cudaStream_t stream) {
    int total = n_heads * T * head_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qkv_split_heads_kernel<<<blocks, threads, 0, stream>>>(qkv, q, k, v, total, T, n_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

// GQA-aware QKV split + transpose: token-major fused QKV → head-major Q/K/V.
__global__ void qkv_split_gqa_kernel(
    const __half* __restrict__ qkv, __half* __restrict__ q,
    __half* __restrict__ k, __half* __restrict__ v,
    int T, int n_q, int n_kv, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_q  = n_q  * T * D;
    int total_kv = n_kv * T * D;
    int stride   = n_q * D + 2 * n_kv * D;
    if (idx < total_q) {
        int d = idx % D, tmp = idx / D, t = tmp % T, h = tmp / T;
        q[idx] = qkv[t * stride + h * D + d];
    } else if (idx < total_q + total_kv) {
        int k_idx = idx - total_q, d = k_idx % D, tmp = k_idx / D, t = tmp % T, h = tmp / T;
        k[k_idx] = qkv[t * stride + n_q * D + h * D + d];
    } else if (idx < total_q + 2 * total_kv) {
        int v_idx = idx - total_q - total_kv, d = v_idx % D, tmp = v_idx / D, t = tmp % T, h = tmp / T;
        v[v_idx] = qkv[t * stride + n_q * D + n_kv * D + h * D + d];
    }
}

void qkv_split_heads_gqa(const __half* qkv, __half* q, __half* k, __half* v,
                         int T, int n_q, int n_kv, int head_dim, cudaStream_t stream) {
    int total = n_q * T * head_dim + 2 * n_kv * T * head_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    qkv_split_gqa_kernel<<<blocks, threads, 0, stream>>>(qkv, q, k, v, T, n_q, n_kv, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void merge_heads_kernel(const __half* heads, __half* out,
                                   int total, int T, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int d = idx % D;
    int tmp = idx / D;
    int h = tmp % H;
    int t = tmp / H;
    out[t * H * D + h * D + d] = heads[h * T * D + t * D + d];
}

void merge_heads(const __half* heads, __half* out,
                 int T, int n_heads, int head_dim, cudaStream_t stream) {
    int total = T * n_heads * head_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    merge_heads_kernel<<<blocks, threads, 0, stream>>>(heads, out, total, T, n_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void rope_qk_cis_kernel(__half* q, __half* k, const __half* freqs_cis,
                                   int total, int T, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = D / 2;
    if (idx >= total) return;
    int pair = idx % pairs;
    int tmp = idx / pairs;
    int t = tmp % T;
    int h = tmp / T;
    int base = h * T * D + t * D + pair * 2;
    float c = __half2float(freqs_cis[(t * pairs + pair) * 2 + 0]);
    float s = __half2float(freqs_cis[(t * pairs + pair) * 2 + 1]);
    float q0 = __half2float(q[base]), q1 = __half2float(q[base + 1]);
    float k0 = __half2float(k[base]), k1 = __half2float(k[base + 1]);
    q[base] = __float2half(q0 * c - q1 * s);
    q[base + 1] = __float2half(q0 * s + q1 * c);
    k[base] = __float2half(k0 * c - k1 * s);
    k[base + 1] = __float2half(k0 * s + k1 * c);
}

void rope_qk_cis(__half* q, __half* k, const __half* freqs_cis,
                 int n_heads, int T, int head_dim, cudaStream_t stream) {
    int total = n_heads * T * (head_dim / 2);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    rope_qk_cis_kernel<<<blocks, threads, 0, stream>>>(q, k, freqs_cis, total, T, n_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
}

// Expand K/V from n_kv heads to n_q heads for GQA (repeat_interleave)
__global__ void gqa_expand_kernel(
    const __half* __restrict__ src,  // [n_kv, T, D]
    __half* __restrict__ dst,        // [n_q, T, D]
    int n_kv, int n_q, int T, int D, int gs)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_q * T * D;
    if (idx >= total) return;

    int h_out = idx / (T * D);
    int rem   = idx % (T * D);
    int h_in  = h_out / gs;
    int src_idx = h_in * T * D + rem;
    dst[idx] = src[src_idx];
}

// Causal mask + softmax on a block of query rows: scores [n_heads, rows, T],
// where row r belongs to sequence position first_row + r.
// sm_scale: 1/sqrt(D). Reductions read the scores from global memory twice, so
// shared memory use does not depend on T.
__global__ void causal_softmax_kernel(
    __half* __restrict__ scores,
    int T, int rows, int first_row, float sm_scale, int window)
{
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int i = first_row + r;

    __shared__ float s_reduce[256];
    __half* row = scores + (static_cast<size_t>(h) * rows + r) * T;
    const int left = (window > 0) ? max(0, i - window + 1) : 0;

    float mx = -1e30f;
    for (int j = left + tid; j <= i; j += blockDim.x)
        mx = fmaxf(mx, __half2float(row[j]) * sm_scale);
    s_reduce[tid] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] = fmaxf(s_reduce[tid], s_reduce[tid + s]);
        __syncthreads();
    }
    mx = s_reduce[0];
    __syncthreads();

    float sum = 0.0f;
    for (int j = left + tid; j <= i; j += blockDim.x)
        sum += expf(__half2float(row[j]) * sm_scale - mx);
    s_reduce[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_reduce[tid] += s_reduce[tid + s];
        __syncthreads();
    }
    const float inv_sum = (s_reduce[0] > 0.0f) ? (1.0f / s_reduce[0]) : 0.0f;

    for (int j = tid; j < T; j += blockDim.x) {
        const float p = (j >= left && j <= i)
            ? expf(__half2float(row[j]) * sm_scale - mx) * inv_sum
            : 0.0f;
        row[j] = __float2half(p);
    }
}

void prefill_attention_gpu(
    const __half* q,           // [n_q, T, D] head-major
    const __half* k,           // [n_kv, T, D] head-major
    const __half* v,           // [n_kv, T, D] head-major
    __half* out,               // [n_q, T, D] head-major
    __half* workspace,         // prefill_attention_workspace_elems() halves
    int n_q, int n_kv, int T, int D,
    float sm_scale,
    cublasHandle_t cublas,
    cudaStream_t stream,
    int window_size)
{
    if (T == 0 || n_q == 0) return;

    int gs = n_q / n_kv;
    __half* expanded_k = workspace;                                    // [n_q, T, D]
    __half* expanded_v = expanded_k + static_cast<size_t>(n_q) * T * D;
    __half* scores     = expanded_v + static_cast<size_t>(n_q) * T * D; // [n_q, rows, T]

    // Step 0: expand K/V for GQA
    if (n_kv < n_q) {
        int threads = 256;
        int blocks_kv = ((size_t)n_q * T * D + threads - 1) / threads;
        gqa_expand_kernel<<<blocks_kv, threads, 0, stream>>>(k, expanded_k, n_kv, n_q, T, D, gs);
        gqa_expand_kernel<<<blocks_kv, threads, 0, stream>>>(v, expanded_v, n_kv, n_q, T, D, gs);
    } else {
        size_t bytes = (size_t)n_q * T * D * sizeof(__half);
        CUDA_CHECK(cudaMemcpyAsync(expanded_k, k, bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(expanded_v, v, bytes, cudaMemcpyDeviceToDevice, stream));
    }

    for (int first = 0; first < T; first += kPrefillQueryBlock) {
        const int rows = (T - first < kPrefillQueryBlock) ? (T - first) : kPrefillQueryBlock;

        // Step 1: S[h] = Q[h][first:first+rows] × K[h]^T → [rows, T] per head.
        // cuBLAS is column-major: C(j, i) = Σ_d K(j, d) Q(i, d), so each query
        // row is contiguous with ldc = T.
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            T, rows, D,
            &alpha,
            expanded_k, CUDA_R_16F, D, (long long)T * D,
            q + static_cast<size_t>(first) * D, CUDA_R_16F, D, (long long)T * D,
            &beta,
            scores,     CUDA_R_16F, T, (long long)T * rows,
            n_q,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));

        dim3 grid(n_q, rows);
        // Step 2: causal mask + softmax (in-place on scores)
        causal_softmax_kernel<<<grid, 256, 0, stream>>>(
            scores, T, rows, first, sm_scale, window_size);
        CUDA_CHECK(cudaGetLastError());

        // Step 3: O = softmax(S) × V using custom kernel (avoids cuBLAS layout bugs)
        sgemv_kernel<<<grid, 128, 0, stream>>>(
            scores, expanded_v, out, T, D, rows, first, window_size);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Kernel: for one head and one output row, compute O[row,:] = Σ_j S[row,j] × V[j,:]
// Only positions inside the causal window have non-zero weight.
__global__ void sgemv_kernel(
    const __half* __restrict__ S,  // [n_q, rows, T]
    const __half* __restrict__ V,  // [n_q, T, D]
    __half* __restrict__ O,        // [n_q, T, D]
    int T, int D, int rows, int first_row, int window)
{
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int i = first_row + r;
    const int left = (window > 0) ? max(0, i - window + 1) : 0;

    const __half* S_h = S + (static_cast<size_t>(h) * rows + r) * T;
    const __half* V_h = V + static_cast<size_t>(h) * T * D;
    __half* O_h = O + (static_cast<size_t>(h) * T + i) * D;

    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = left; j <= i; j++) {
            acc += __half2float(S_h[j]) * __half2float(V_h[static_cast<size_t>(j) * D + d]);
        }
        O_h[d] = __float2half(acc);
    }
}

}  // namespace fish::kernels
