// src/kernels/int8_gemm.cu
// W8A8 GEMM path for INT8-weight models.
//
// We keep the on-disk model format unchanged:
//   - W: INT8
//   - scale: row-wise or group-wise FP16 weight scales
//   - smooth_inv: optional per-input-channel SmoothQuant factor
//
// At runtime we dynamically quantize FP16 activations to INT8 per token/group,
// run INT8xINT8 -> INT32 GEMMs group by group, and fuse the dequant scales into
// a FP32 accumulator before casting back to FP16 output.

#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <spdlog/spdlog.h>
#include <cuda_fp16.h>
#include <sm_61_intrinsics.h>
#include <cublas_v2.h>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>

namespace fish::kernels {
namespace {

constexpr int kThreads = 256;

struct Workspace {
    int8_t* x_q = nullptr;
    float* x_scale = nullptr;
    int32_t* partial = nullptr;
    float* accum = nullptr;
    cudaEvent_t event_start = nullptr;
    cudaEvent_t event_stop = nullptr;
    size_t x_q_bytes = 0;
    size_t x_scale_bytes = 0;
    size_t partial_bytes = 0;
    size_t accum_bytes = 0;
};

thread_local Workspace g_ws;

struct ProfileBucket {
    uint64_t calls = 0;
    uint64_t groups_total = 0;
    double total_ms = 0.0;
    double quant_ms = 0.0;
    double memset_ms = 0.0;
    double gemm_ms = 0.0;
    double accum_ms = 0.0;
    double cast_ms = 0.0;
};

struct ProfileState {
    std::mutex mu;
    std::unordered_map<std::string, ProfileBucket> buckets;

    ~ProfileState() {
        if (buckets.empty()) return;
        std::lock_guard<std::mutex> lock(mu);
        spdlog::info("INT8 profile summary:");
        for (const auto& [key, bucket] : buckets) {
            double calls = static_cast<double>(bucket.calls);
            spdlog::info(
                "  {} calls={} avg_groups={:.1f} total={:.3f}ms avg={:.3f}ms "
                "(quant={:.3f} memset={:.3f} gemm={:.3f} accum={:.3f} cast={:.3f})",
                key,
                bucket.calls,
                calls > 0.0 ? static_cast<double>(bucket.groups_total) / calls : 0.0,
                bucket.total_ms,
                calls > 0.0 ? bucket.total_ms / calls : 0.0,
                calls > 0.0 ? bucket.quant_ms / calls : 0.0,
                calls > 0.0 ? bucket.memset_ms / calls : 0.0,
                calls > 0.0 ? bucket.gemm_ms / calls : 0.0,
                calls > 0.0 ? bucket.accum_ms / calls : 0.0,
                calls > 0.0 ? bucket.cast_ms / calls : 0.0);
        }
    }
};

ProfileState& profile_state() {
    static ProfileState state;
    return state;
}

bool int8_profile_enabled() {
    static bool enabled = [] {
        const char* value = std::getenv("FISH_INT8_PROFILE");
        return value && *value && std::string(value) != "0";
    }();
    return enabled;
}

bool int8_weight_only_enabled() {
    static bool enabled = [] {
        const char* value = std::getenv("FISH_INT8_WEIGHT_ONLY");
        return value && *value && std::string(value) != "0";
    }();
    return enabled;
}

void ensure_buffer(void** ptr, size_t* have, size_t need) {
    if (*have >= need) return;
    if (*ptr) CUDA_CHECK(cudaFree(*ptr));
    CUDA_CHECK(cudaMalloc(ptr, need));
    *have = need;
}

void ensure_profile_events(Workspace& ws) {
    if (ws.event_start) return;
    CUDA_CHECK(cudaEventCreate(&ws.event_start));
    CUDA_CHECK(cudaEventCreate(&ws.event_stop));
}

float measure_stream_op(cudaStream_t stream, const std::function<void()>& op) {
    ensure_profile_events(g_ws);
    CUDA_CHECK(cudaEventRecord(g_ws.event_start, stream));
    op();
    CUDA_CHECK(cudaEventRecord(g_ws.event_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(g_ws.event_stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, g_ws.event_start, g_ws.event_stop));
    return elapsed_ms;
}

std::string profile_key(int M, int N, int K, int group_size, bool static_act, bool smooth) {
    return "M=" + std::to_string(M) +
           " N=" + std::to_string(N) +
           " K=" + std::to_string(K) +
           " group=" + std::to_string(group_size) +
           " act=" + (static_act ? "static" : "dynamic") +
           " smooth=" + (smooth ? "yes" : "no");
}

void record_profile(int M, int N, int K, int group_size, int groups,
                    bool static_act, bool smooth,
                    double quant_ms, double memset_ms, double gemm_ms,
                    double accum_ms, double cast_ms) {
    auto& state = profile_state();
    std::lock_guard<std::mutex> lock(state.mu);
    auto& bucket = state.buckets[profile_key(M, N, K, group_size, static_act, smooth)];
    bucket.calls += 1;
    bucket.groups_total += static_cast<uint64_t>(groups);
    bucket.quant_ms += quant_ms;
    bucket.memset_ms += memset_ms;
    bucket.gemm_ms += gemm_ms;
    bucket.accum_ms += accum_ms;
    bucket.cast_ms += cast_ms;
    bucket.total_ms += quant_ms + memset_ms + gemm_ms + accum_ms + cast_ms;
}

__global__ void quantize_activation_groups_kernel(
    const __half* __restrict__ X,
    const __half* __restrict__ static_scale,
    const __half* __restrict__ smooth_inv,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scale,
    int N,
    int K,
    int group_size,
    int groups)
{
    int row = blockIdx.x;
    int group = blockIdx.y;
    if (row >= N || group >= groups) return;

    int start = group * group_size;
    int end = min(start + group_size, K);
    int width = end - start;
    if (width <= 0) return;

    const __half* x_row = X + static_cast<size_t>(row) * K;
    int8_t* q_row = X_q + static_cast<size_t>(row) * K;

    float scale = 0.0f;
    if (static_scale) {
        scale = __half2float(static_scale[group]);
        if (scale < 1e-8f) scale = 1e-8f;
        if (threadIdx.x == 0)
            X_scale[static_cast<size_t>(row) * groups + group] = scale;
        __syncthreads();
    } else {
        __shared__ float smax[kThreads];
        float local_max = 0.0f;
        for (int off = threadIdx.x; off < width; off += blockDim.x) {
            int k = start + off;
            float v = __half2float(x_row[k]);
            if (smooth_inv) v *= __half2float(smooth_inv[k]);
            local_max = fmaxf(local_max, fabsf(v));
        }
        smax[threadIdx.x] = local_max;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride)
                smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + stride]);
            __syncthreads();
        }

        scale = smax[0] / 127.0f;
        if (scale < 1e-8f) scale = 1e-8f;
        if (threadIdx.x == 0)
            X_scale[static_cast<size_t>(row) * groups + group] = scale;
        __syncthreads();
    }

    float inv_scale = 1.0f / scale;
    for (int off = threadIdx.x; off < width; off += blockDim.x) {
        int k = start + off;
        float v = __half2float(x_row[k]);
        if (smooth_inv) v *= __half2float(smooth_inv[k]);
        int q = __float2int_rn(v * inv_scale);
        q = max(-127, min(127, q));
        q_row[k] = static_cast<int8_t>(q);
    }
}

__global__ void accumulate_group_kernel(
    const int32_t* __restrict__ partial,
    const __half* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    float* __restrict__ accum,
    int M,
    int N,
    int groups,
    int group)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;

    int m = idx % M;
    int n = idx / M;
    float ws = groups == 1
        ? __half2float(w_scale[m])
        : __half2float(w_scale[static_cast<size_t>(m) * groups + group]);
    float xs = x_scale[static_cast<size_t>(n) * groups + group];
    accum[idx] += static_cast<float>(partial[idx]) * ws * xs;
}

__global__ void float_to_half_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

// Batch=1 matrix-vector product. Each warp owns one output row and reads it in
// 16-byte chunks (one per lane), so every thread works whatever the group size.
constexpr int kMatVecRowsPerBlock = kThreads / 32;
constexpr int kChunkBytes = 16;
constexpr int kChunksPerRound = 4;  // overlaps the weight load latency

__device__ __forceinline__ int dot_chunk(const int4& w, const int4& x, int dot) {
    dot = __dp4a(w.x, x.x, dot);
    dot = __dp4a(w.y, x.y, dot);
    dot = __dp4a(w.z, x.z, dot);
    return __dp4a(w.w, x.w, dot);
}

__global__ void int8_matvec_dequant_kernel(
    const int8_t* __restrict__ W,
    const __half* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ x_q,
    __half* __restrict__ Y,
    int M,
    int K,
    int groups,
    int group_size,
    bool chunked)  // W, K and group_size are all multiples of kChunkBytes
{
    const int row = blockIdx.x * kMatVecRowsPerBlock + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= M) return;

    const int8_t* w_row = W + static_cast<size_t>(row) * K;
    const __half* row_scale = w_scale + static_cast<size_t>(row) * (groups == 1 ? 1 : groups);
    float local = 0.0f;

    if (chunked) {
        const int4* w4 = reinterpret_cast<const int4*>(w_row);
        const int4* x4 = reinterpret_cast<const int4*>(x_q);
        const int chunks = K / kChunkBytes;
        const int chunks_per_group = group_size / kChunkBytes;
        for (int first = lane; first < chunks; first += 32 * kChunksPerRound) {
            int4 w[kChunksPerRound];
            int4 x[kChunksPerRound];
            #pragma unroll
            for (int r = 0; r < kChunksPerRound; ++r) {
                const int c = first + r * 32;
                if (c < chunks) {
                    w[r] = w4[c];
                    x[r] = x4[c];
                }
            }
            #pragma unroll
            for (int r = 0; r < kChunksPerRound; ++r) {
                const int c = first + r * 32;
                if (c < chunks) {  // a chunk never straddles two groups
                    const int g = groups == 1 ? 0 : c / chunks_per_group;
                    local += static_cast<float>(dot_chunk(w[r], x[r], 0))
                             * (__half2float(row_scale[g]) * x_scale[g]);
                }
            }
        }
    } else {
        for (int g = 0; g < groups; ++g) {
            const int start = g * group_size;
            const int end = min(start + group_size, K);
            int dot = 0;
            for (int k = start + lane; k < end; k += 32) {
                dot += static_cast<int>(w_row[k]) * static_cast<int>(x_q[k]);
            }
            local += static_cast<float>(dot) * (__half2float(row_scale[g]) * x_scale[g]);
        }
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        local += __shfl_down_sync(0xffffffff, local, offset);
    }
    if (lane == 0) Y[row] = __float2half(local);
}

// Weight-only batch=1 path: avoid per-layer activation quantization and keep
// FP16 activations at full precision. This trades extra FP32 FMAs for fewer
// launches and half the weight bandwidth of an FP16 GEMV.
__global__ void int8_weight_only_matvec_kernel(
    const int8_t* __restrict__ W,
    const __half* __restrict__ w_scale,
    const __half* __restrict__ smooth_inv,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int M,
    int K,
    int groups,
    int group_size)
{
    int row = blockIdx.x;
    if (row >= M) return;

    const int8_t* w_row = W + static_cast<size_t>(row) * K;
    float local = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int start = g * group_size;
        const int end = min(start + group_size, K);
        float group_sum = 0.0f;
        for (int k = start + threadIdx.x; k < end; k += blockDim.x) {
            float x = __half2float(X[k]);
            if (smooth_inv) x *= __half2float(smooth_inv[k]);
            group_sum += static_cast<float>(w_row[k]) * x;
        }
        const float ws = groups == 1
            ? __half2float(w_scale[row])
            : __half2float(w_scale[static_cast<size_t>(row) * groups + g]);
        local += group_sum * ws;
    }

    __shared__ float reduce_buf[kThreads];
    reduce_buf[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            reduce_buf[threadIdx.x] += reduce_buf[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) Y[row] = __float2half(reduce_buf[0]);
}

__global__ void int8_smallbatch_dequant_kernel(
    const int8_t* __restrict__ W,
    const __half* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    const int8_t* __restrict__ x_q,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    int groups,
    int group_size)
{
    int row = blockIdx.x;
    int col = blockIdx.y;
    if (row >= M || col >= N) return;

    const int8_t* w_row = W + static_cast<size_t>(row) * K;
    const int8_t* x_row = x_q + static_cast<size_t>(col) * K;
    const float* x_scale_row = x_scale + static_cast<size_t>(col) * groups;

    float local = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int start = g * group_size;
        int end = min(start + group_size, K);
        if (start >= end) break;

        const int8_t* w_group = w_row + start;
        const int8_t* x_group = x_row + start;
        int width = end - start;
        int dot = 0;

        int vec4 = width / 4;
        const int* w4 = reinterpret_cast<const int*>(w_group);
        const int* x4 = reinterpret_cast<const int*>(x_group);
        for (int i = threadIdx.x; i < vec4; i += blockDim.x) {
#if __CUDA_ARCH__ >= 610
            dot = __dp4a(w4[i], x4[i], dot);
#else
            int base = i * 4;
            dot += static_cast<int>(w_group[base + 0]) * static_cast<int>(x_group[base + 0]);
            dot += static_cast<int>(w_group[base + 1]) * static_cast<int>(x_group[base + 1]);
            dot += static_cast<int>(w_group[base + 2]) * static_cast<int>(x_group[base + 2]);
            dot += static_cast<int>(w_group[base + 3]) * static_cast<int>(x_group[base + 3]);
#endif
        }
        for (int k = vec4 * 4 + threadIdx.x; k < width; k += blockDim.x) {
            dot += static_cast<int>(w_group[k]) * static_cast<int>(x_group[k]);
        }

        float ws = groups == 1
            ? __half2float(w_scale[row])
            : __half2float(w_scale[static_cast<size_t>(row) * groups + g]);
        local += static_cast<float>(dot) * ws * x_scale_row[g];
    }

    __shared__ float reduce_buf[kThreads];
    reduce_buf[threadIdx.x] = local;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            reduce_buf[threadIdx.x] += reduce_buf[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        Y[static_cast<size_t>(col) * M + row] = __float2half(reduce_buf[0]);
    }
}

}  // namespace

void int8_dequant_gemm_fp16(
    const int8_t* W,
    const __half* scale,
    int group_size,
    const __half* act_scale,
    const __half* smooth_inv,
    const __half* X,
    __half* Y,
    int M, int N, int K,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (group_size <= 0 || group_size > K) group_size = K;
    int groups = (K + group_size - 1) / group_size;

    if (N == 1 && int8_weight_only_enabled()) {
        int8_weight_only_matvec_kernel<<<M, kThreads, 0, stream>>>(
            W, scale, smooth_inv, X, Y, M, K, groups, group_size);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    bool profile = int8_profile_enabled();
    double quant_ms = 0.0;
    double memset_ms = 0.0;
    double gemm_ms = 0.0;
    double accum_ms = 0.0;
    double cast_ms = 0.0;

    size_t x_q_bytes = static_cast<size_t>(N) * K * sizeof(int8_t);
    size_t x_scale_bytes = static_cast<size_t>(N) * groups * sizeof(float);
    size_t partial_bytes = static_cast<size_t>(M) * N * sizeof(int32_t);
    size_t accum_bytes = static_cast<size_t>(M) * N * sizeof(float);

    ensure_buffer(reinterpret_cast<void**>(&g_ws.x_q), &g_ws.x_q_bytes, x_q_bytes);
    ensure_buffer(reinterpret_cast<void**>(&g_ws.x_scale), &g_ws.x_scale_bytes, x_scale_bytes);
    ensure_buffer(reinterpret_cast<void**>(&g_ws.partial), &g_ws.partial_bytes, partial_bytes);
    ensure_buffer(reinterpret_cast<void**>(&g_ws.accum), &g_ws.accum_bytes, accum_bytes);

    dim3 quant_grid(N, groups);
    auto launch_quant = [&] {
        quantize_activation_groups_kernel<<<quant_grid, kThreads, 0, stream>>>(
            X, act_scale, smooth_inv, g_ws.x_q, g_ws.x_scale, N, K, group_size, groups);
    };
    if (profile) quant_ms = measure_stream_op(stream, launch_quant);
    else launch_quant();

    auto launch_memset = [&] {
        CUDA_CHECK(cudaMemsetAsync(g_ws.accum, 0, accum_bytes, stream));
    };
    if (N <= 4) {
        memset_ms = 0.0;
    } else if (profile) {
        memset_ms = measure_stream_op(stream, launch_memset);
    } else {
        launch_memset();
    }

    int total = M * N;
    int blocks = (total + kThreads - 1) / kThreads;
    int32_t alpha = 1;
    int32_t beta = 0;

    if (N == 1) {
        const bool chunked = reinterpret_cast<uintptr_t>(W) % kChunkBytes == 0 &&
                             K % kChunkBytes == 0 && group_size % kChunkBytes == 0;
        auto launch_native_matvec = [&] {
            const int blocks_m = (M + kMatVecRowsPerBlock - 1) / kMatVecRowsPerBlock;
            int8_matvec_dequant_kernel<<<blocks_m, kThreads, 0, stream>>>(
                W, scale, g_ws.x_scale, g_ws.x_q, Y, M, K, groups, group_size, chunked);
            CUDA_CHECK(cudaGetLastError());
        };
        if (profile) gemm_ms = measure_stream_op(stream, launch_native_matvec);
        else launch_native_matvec();

        if (profile) {
            record_profile(M, N, K, group_size, groups, act_scale != nullptr, smooth_inv != nullptr,
                           quant_ms, memset_ms, gemm_ms, accum_ms, cast_ms);
        }
        return;
    }

    if (N <= 4) {
        auto launch_smallbatch = [&] {
            dim3 grid(M, N);
            int8_smallbatch_dequant_kernel<<<grid, kThreads, 0, stream>>>(
                W, scale, g_ws.x_scale, g_ws.x_q, Y, M, N, K, groups, group_size);
        };
        if (profile) gemm_ms = measure_stream_op(stream, launch_smallbatch);
        else launch_smallbatch();

        if (profile) {
            record_profile(M, N, K, group_size, groups, act_scale != nullptr, smooth_inv != nullptr,
                           quant_ms, memset_ms, gemm_ms, accum_ms, cast_ms);
        }
        return;
    }

    for (int g = 0; g < groups; ++g) {
        int start = g * group_size;
        int width = min(group_size, K - start);
        const int8_t* W_g = W + start;
        const int8_t* X_g = g_ws.x_q + start;

        auto launch_gemm = [&] {
            CUBLAS_CHECK(cublasGemmEx(
                cublas,
                CUBLAS_OP_T, CUBLAS_OP_N,
                M, N, width,
                &alpha,
                W_g, CUDA_R_8I, K,
                X_g, CUDA_R_8I, K,
                &beta,
                g_ws.partial, CUDA_R_32I, M,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        if (profile) gemm_ms += measure_stream_op(stream, launch_gemm);
        else launch_gemm();

        auto launch_accum = [&] {
            accumulate_group_kernel<<<blocks, kThreads, 0, stream>>>(
                g_ws.partial, scale, g_ws.x_scale, g_ws.accum, M, N, groups, g);
        };
        if (profile) accum_ms += measure_stream_op(stream, launch_accum);
        else launch_accum();
    }

    auto launch_cast = [&] {
        float_to_half_kernel<<<blocks, kThreads, 0, stream>>>(
            g_ws.accum, Y, total);
    };
    if (profile) cast_ms = measure_stream_op(stream, launch_cast);
    else launch_cast();

    if (profile) {
        record_profile(M, N, K, group_size, groups, act_scale != nullptr, smooth_inv != nullptr,
                       quant_ms, memset_ms, gemm_ms, accum_ms, cast_ms);
    }
}

}  // namespace fish::kernels
