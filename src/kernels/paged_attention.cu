// src/kernels/paged_attention.cu
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <cuda_fp16.h>
#include <cmath>

namespace fish::kernels {

constexpr int BLOCK_SIZE = 16;   // tokens per physical block
constexpr int WARP_SIZE = 32;
constexpr int MAX_DIM = 128;     // max head_dim supported

// One block per query row. The sequence is split across the block's warps
// (warp w takes tokens w, w + DECODE_WARPS, ...). Each warp runs an online
// softmax over its own tokens, then the partial results are merged.
constexpr int DECODE_WARPS = 16;
constexpr int DECODE_TOKENS_PER_ROUND = 4;  // overlaps the K/V load latency
constexpr int DIMS_PER_LANE = MAX_DIM / WARP_SIZE;

// Attention of one query row over positions [0, seq_len) of the paged cache,
// computed by a whole block. `block_table` maps that sequence's logical blocks.
__device__ void paged_attend(
    const __half* __restrict__ q,        // [D]
    __half* __restrict__ output,         // [D]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int seq_len, int D, int kv_head, float sm_scale,
    int layer_idx, int n_cache_layers, int n_kv_heads)
{
    __shared__ float warp_max[DECODE_WARPS];
    __shared__ float warp_sum[DECODE_WARPS];
    __shared__ float warp_acc[DECODE_WARPS][MAX_DIM];

    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    // Lane `lane` owns dimensions lane, lane + 32, ... (at most DIMS_PER_LANE)
    float q_val[DIMS_PER_LANE];
    float acc[DIMS_PER_LANE];
    #pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
        const int d = lane + i * WARP_SIZE;
        q_val[i] = d < D ? __half2float(q[d]) : 0.0f;
        acc[i] = 0.0f;
    }
    float local_max = -1e30f;
    float local_sum = 0.0f;

    constexpr int round_stride = DECODE_WARPS * DECODE_TOKENS_PER_ROUND;
    for (int first = warp; first < seq_len; first += round_stride) {
        size_t row[DECODE_TOKENS_PER_ROUND];
        float dot[DECODE_TOKENS_PER_ROUND];
        float k_val[DECODE_TOKENS_PER_ROUND][DIMS_PER_LANE];

        #pragma unroll
        for (int r = 0; r < DECODE_TOKENS_PER_ROUND; ++r) {
            const int t = first + r * DECODE_WARPS;
            if (t >= seq_len) continue;
            const int phys = block_table[t / BLOCK_SIZE];
            row[r] = (((static_cast<size_t>(phys) * n_cache_layers + layer_idx) * n_kv_heads
                       + kv_head) * BLOCK_SIZE + t % BLOCK_SIZE) * D;
            #pragma unroll
            for (int i = 0; i < DIMS_PER_LANE; ++i) {
                const int d = lane + i * WARP_SIZE;
                k_val[r][i] = d < D ? __half2float(k_cache[row[r] + d]) : 0.0f;
            }
        }

        #pragma unroll
        for (int r = 0; r < DECODE_TOKENS_PER_ROUND; ++r) {
            float partial = 0.0f;
            if (first + r * DECODE_WARPS < seq_len) {
                #pragma unroll
                for (int i = 0; i < DIMS_PER_LANE; ++i) partial += q_val[i] * k_val[r][i];
            }
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
                partial += __shfl_xor_sync(0xffffffff, partial, offset);
            }
            dot[r] = partial;
        }

        #pragma unroll
        for (int r = 0; r < DECODE_TOKENS_PER_ROUND; ++r) {
            if (first + r * DECODE_WARPS >= seq_len) continue;
            const float score = dot[r] * sm_scale;
            const float new_max = fmaxf(local_max, score);
            const float rescale = expf(local_max - new_max);
            const float weight = expf(score - new_max);
            local_sum = local_sum * rescale + weight;
            #pragma unroll
            for (int i = 0; i < DIMS_PER_LANE; ++i) {
                const int d = lane + i * WARP_SIZE;
                if (d < D) acc[i] = acc[i] * rescale + weight * __half2float(v_cache[row[r] + d]);
            }
            local_max = new_max;
        }
    }

    // Merge: rescale every warp's partial softmax to the block-wide maximum.
    if (lane == 0) {
        warp_max[warp] = local_max;
        warp_sum[warp] = local_sum;
    }
    __syncthreads();

    float block_max = -1e30f;
    for (int w = 0; w < DECODE_WARPS; ++w) block_max = fmaxf(block_max, warp_max[w]);
    const float to_block = expf(local_max - block_max);  // 0 for warps without tokens
    #pragma unroll
    for (int i = 0; i < DIMS_PER_LANE; ++i) {
        const int d = lane + i * WARP_SIZE;
        if (d < D) warp_acc[warp][d] = acc[i] * to_block;
    }
    __syncthreads();

    if (tid < D) {
        float total = 0.0f;
        float value = 0.0f;
        for (int w = 0; w < DECODE_WARPS; ++w) {
            total += warp_sum[w] * expf(warp_max[w] - block_max);
            value += warp_acc[w][tid];
        }
        output[tid] = __float2half(value / total);
    }
}

__global__ void paged_attention_decode_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __half* __restrict__ output,
    int max_blocks_per_seq,
    int n_heads,           // number of Q heads
    int head_dim,
    float sm_scale,
    int layer_idx,
    int n_cache_layers,    // stride for layer dimension in K/V cache
    int n_kv_heads         // number of KV heads (<= n_heads for GQA)
) {
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;  // Q head index (0..n_heads-1)
    const int D = head_dim;
    const int kv_head = (head_idx * n_kv_heads) / n_heads;  // GQA mapping

    // Guard against unsupported head_dim
    if (D > MAX_DIM) return;

    const int seq_len = seq_lens[batch_idx];
    const size_t row = static_cast<size_t>(batch_idx * n_heads + head_idx) * D;

    // Guard against empty sequence (would produce NaN from 1.0/0.0)
    if (seq_len <= 0) {
        if (threadIdx.x < D) output[row + threadIdx.x] = __float2half(0.0f);
        return;
    }
    paged_attend(q + row, output + row, k_cache, v_cache,
                 block_table + batch_idx * max_blocks_per_seq, seq_len, D, kv_head,
                 sm_scale, layer_idx, n_cache_layers, n_kv_heads);
}

// Prefill of positions that follow an already cached prefix: query m sees the
// positions [0, start_pos + m].
__global__ void paged_attention_prefill_kernel(
    const __half* __restrict__ q,        // [n_heads, M, D]
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    __half* __restrict__ output,         // [n_heads, M, D]
    int n_heads, int M, int D, int start_pos, float sm_scale,
    int layer_idx, int n_cache_layers, int n_kv_heads)
{
    const int m = blockIdx.x;
    const int head_idx = blockIdx.y;
    const size_t row = (static_cast<size_t>(head_idx) * M + m) * D;
    paged_attend(q + row, output + row, k_cache, v_cache, block_table, start_pos + m + 1, D,
                 (head_idx * n_kv_heads) / n_heads, sm_scale, layer_idx, n_cache_layers,
                 n_kv_heads);
}

void paged_attention_prefill(
    const __half* q, const __half* k_cache, const __half* v_cache,
    const int32_t* block_table, __half* output, int n_heads, int n_queries, int head_dim,
    int start_pos, float sm_scale, int layer_idx, int n_cache_layers, int n_kv_heads,
    cudaStream_t stream)
{
    if (head_dim > MAX_DIM) {
        throw std::runtime_error("head_dim " + std::to_string(head_dim)
                                 + " exceeds MAX_DIM " + std::to_string(MAX_DIM));
    }
    if (n_queries <= 0) return;
    dim3 grid(n_queries, n_heads);
    paged_attention_prefill_kernel<<<grid, DECODE_WARPS * WARP_SIZE, 0, stream>>>(
        q, k_cache, v_cache, block_table, output, n_heads, n_queries, head_dim, start_pos,
        sm_scale, layer_idx, n_cache_layers, n_kv_heads);
    CUDA_CHECK(cudaGetLastError());
}

void paged_attention_decode(
    const half* q,
    const half* k_cache,
    const half* v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    half* output,
    int batch_size,
    int n_heads,
    int head_dim,
    int max_blocks_per_seq,
    float sm_scale,
    int layer_idx,
    int n_cache_layers,
    int n_kv_heads,
    cudaStream_t stream
) {
    if (head_dim > MAX_DIM) {
        throw std::runtime_error("head_dim " + std::to_string(head_dim)
                                 + " exceeds MAX_DIM " + std::to_string(MAX_DIM));
    }

    dim3 grid(batch_size, n_heads);
    paged_attention_decode_kernel<<<grid, DECODE_WARPS * WARP_SIZE, 0, stream>>>(
        q,
        k_cache,
        v_cache,
        block_table,
        seq_lens,
        output,
        max_blocks_per_seq,
        n_heads,
        head_dim,
        sm_scale,
        layer_idx,
        n_cache_layers,
        n_kv_heads
    );
    CUDA_CHECK(cudaGetLastError());
}

__global__ void paged_kv_write_kernel(
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int max_blocks, int start_pos, int T, int n_kv, int D,
    int layer_idx, int n_cache_layers)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(n_kv) * T * D) return;
    const int d = static_cast<int>(idx % D);
    const int token = static_cast<int>(idx / D);  // head * T + t
    const int t = token % T;
    const int head = token / T;
    const int pos = start_pos + t;
    const int block = pos / BLOCK_SIZE;
    if (block >= max_blocks) return;
    const int phys = block_table[block];
    if (phys < 0) return;
    const size_t dst = (((static_cast<size_t>(phys) * n_cache_layers + layer_idx) * n_kv + head)
                        * BLOCK_SIZE + pos % BLOCK_SIZE) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

void paged_kv_write(
    const __half* k, const __half* v, __half* k_cache, __half* v_cache,
    const int32_t* block_table, int max_blocks_per_seq, int start_pos, int T,
    int n_kv_heads, int head_dim, int layer_idx, int n_cache_layers,
    cudaStream_t stream)
{
    const size_t total = static_cast<size_t>(n_kv_heads) * T * head_dim;
    if (total == 0) return;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    paged_kv_write_kernel<<<blocks, threads, 0, stream>>>(
        k, v, k_cache, v_cache, block_table, max_blocks_per_seq, start_pos, T,
        n_kv_heads, head_dim, layer_idx, n_cache_layers);
    CUDA_CHECK(cudaGetLastError());
}

// Fast decoder single-query attention — contiguous cache, short sequences.
__global__ void fast_attention_decode_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ output,
    int n_q, int n_kv, int D, int T_kv, int max_len,
    float sm_scale)
{
    int b = blockIdx.x;
    int hq = blockIdx.y;
    int lane_id = threadIdx.x;
    int hkv = (hq * n_kv) / n_q;
    if (D > MAX_DIM) return;
    float q_val[MAX_DIM];
    for (int d = lane_id; d < D; d += WARP_SIZE)
        q_val[d] = __half2float(q[(b * n_q + hq) * D + d]);
    float local_max = -1e30f;
    float local_sum_exp = 0.0f;
    float local_acc[MAX_DIM] = {0.0f};
    for (int t = 0; t < T_kv; t++) {
        float dot = 0.0f;
        for (int d = lane_id; d < D; d += WARP_SIZE)
            dot += q_val[d] * __half2float(k_cache[(hkv * max_len + t) * D + d]);
        for (int off = WARP_SIZE / 2; off > 0; off /= 2)
            dot += __shfl_down_sync(0xffffffff, dot, off);
        dot = __shfl_sync(0xffffffff, dot, 0);
        float score = dot * sm_scale;
        float new_max = fmaxf(local_max, score);
        float scale = expf(local_max - new_max);
        float exp_score = expf(score - new_max);
        local_sum_exp = local_sum_exp * scale + exp_score;
        for (int d = lane_id; d < D; d += WARP_SIZE) {
            float v_val = __half2float(v_cache[(hkv * max_len + t) * D + d]);
            local_acc[d] = local_acc[d] * scale + exp_score * v_val;
        }
        local_max = new_max;
    }
    float inv_sum = 1.0f / local_sum_exp;
    for (int d = lane_id; d < D; d += WARP_SIZE)
        output[(b * n_q + hq) * D + d] = __float2half(local_acc[d] * inv_sum);
}

void fast_attention_decode(
    const __half* q, const __half* k_cache, const __half* v_cache,
    __half* output, int B, int n_q, int n_kv, int D, int T_kv, int max_len,
    float sm_scale, cudaStream_t stream)
{
    if (T_kv <= 0) {
        CUDA_CHECK(cudaMemsetAsync(output, 0, (size_t)B * n_q * D * sizeof(__half), stream));
        return;
    }
    if (D > MAX_DIM)
        throw std::runtime_error("fast_attention_decode: head_dim exceeds MAX_DIM");
    dim3 grid(B, n_q);
    fast_attention_decode_kernel<<<grid, WARP_SIZE, 0, stream>>>(
        q, k_cache, v_cache, output, n_q, n_kv, D, T_kv, max_len, sm_scale);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace fish::kernels
