// src/kernels/sampling.cu
// GPU-side top-k/top-p sampling with curand for DualAREngine codebook decode
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <cuda_fp16.h>
#include <curand_kernel.h>
#include <cmath>

namespace fish::kernels {

namespace {

// Ranking the winners costs O(k^2), so an unbounded k would hold the GPU.
constexpr int kMaxTopK = 1000;

constexpr int kTopKThreads = 256;
constexpr int kTopKMaxCount = 65536;  // limit of the 16-bit tie-break field

void check_top_k_count(int count) {
    if (count > kTopKMaxCount) {
        throw std::runtime_error("top-k sampling supports at most 65536 candidates");
    }
}

// Input must already be sorted by logit, best first.
__device__ int top_k_top_p_sample_sorted(
    float* sorted_logits,
    int* sorted_indices,
    int sz,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed
) {
    const int actual_k = min(max(top_k, 1), sz);

    float max_l = -1e30f;
    for (int i = 0; i < actual_k; ++i)
        if (sorted_logits[i] > max_l) max_l = sorted_logits[i];

    float sum_e = 0.f;
    for (int i = 0; i < actual_k; ++i) {
        sorted_logits[i] = expf(sorted_logits[i] - max_l);
        sum_e += sorted_logits[i];
    }
    const float inv_sum = 1.0f / fmaxf(sum_e, 1e-20f);
    for (int i = 0; i < actual_k; ++i) sorted_logits[i] *= inv_sum;

    float cumsum = 0.f;
    int keep = 0;
    for (int i = 0; i < actual_k; ++i) {
        cumsum += sorted_logits[i];
        if (i > 0 && cumsum > top_p) break;
        keep = i + 1;
    }
    keep = max(keep, 1);

    float inv_temp = 1.0f / fmaxf(temperature, 1e-5f);
    max_l = -1e30f;
    for (int i = 0; i < keep; ++i) {
        sorted_logits[i] = logf(fmaxf(sorted_logits[i], 1e-20f)) * inv_temp;
        if (sorted_logits[i] > max_l) max_l = sorted_logits[i];
    }

    sum_e = 0.f;
    for (int i = 0; i < keep; ++i) {
        sorted_logits[i] = expf(sorted_logits[i] - max_l);
        sum_e += sorted_logits[i];
    }
    const float inv_sum_temp = 1.0f / fmaxf(sum_e, 1e-20f);
    for (int i = 0; i < keep; ++i) sorted_logits[i] *= inv_sum_temp;

    curandState_t state;
    curand_init(seed, 0, 0, &state);
    float r = curand_uniform(&state);
    float acc = 0.f;
    for (int i = 0; i < keep; ++i) {
        acc += sorted_logits[i];
        if (r < acc) return sorted_indices[i];
    }
    return sorted_indices[0];
}

// A candidate's 32-bit key orders by logit first. Equal logits (common in FP16,
// and -0 == +0) are ordered by (bit-reversed position % 256, position / 256),
// lowest first. Tie order decides which token a seed picks, so changing it
// changes generated output. Keys are unique, and 0 marks values that are never
// sampled (-inf, NaN).
__device__ __forceinline__ uint32_t reverse_low_byte(uint32_t value) {
    return __brev(value & 255u) >> 24;
}

__device__ __forceinline__ uint32_t top_k_key(__half value, int pos) {
    const uint32_t bits = __half_as_ushort(value);
    const uint32_t magnitude = bits & 0x7fffu;
    if (magnitude > 0x7c00u || bits == 0xfc00u) return 0u;
    const uint32_t ordinal = (bits & 0x8000u) ? 0x8000u - magnitude : 0x8000u + magnitude;
    const uint32_t tie = (reverse_low_byte(pos) << 8) | (static_cast<uint32_t>(pos) >> 8);
    return (ordinal << 16) | (0xffffu - tie);
}

__device__ __forceinline__ int top_k_key_position(uint32_t key) {
    const uint32_t tie = 0xffffu - (key & 0xffffu);
    return static_cast<int>(((tie & 255u) << 8) | reverse_low_byte(tie >> 8));
}

// Block-collective: writes the k best candidates, sorted best first, to
// top_vals/top_ids. Unfilled slots are (-1e30, -1). Needs kTopKThreads threads.
// `source` describes candidate pos in [0, count): a unique sort key (0 = never
// sampled) of kKeyBits bits, the position encoded in a key, its value and id.
template <typename Source>
__device__ void select_top_k(const Source& source, int count, int k,
                             typename Source::Key* keys, float* top_vals, int* top_ids) {
    using Key = typename Source::Key;
    constexpr int kWarps = kTopKThreads / 32;
    __shared__ int warp_sums[2][kWarps];
    __shared__ int selected;
    const int tid = threadIdx.x;
    const int warp = tid / 32;

    // Binary search, bit by bit, for the largest threshold that still keeps at
    // least k keys. Keys are unique, so it then keeps exactly k (or all keys).
    Key threshold = 0;
    for (int bit = Source::kKeyBits - 1; bit >= 0; --bit) {
        const Key candidate = threshold | (static_cast<Key>(1) << bit);
        int found = 0;
        for (int pos = tid; pos < count; pos += kTopKThreads) {
            found += source.key(pos) >= candidate;
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            found += __shfl_down_sync(0xffffffff, found, offset);
        }
        const int phase = bit & 1;  // alternate buffers: one barrier per round
        if ((tid & 31) == 0) warp_sums[phase][warp] = found;
        __syncthreads();
        int total = 0;
        for (int w = 0; w < kWarps; ++w) total += warp_sums[phase][w];
        if (total >= k) threshold = candidate;
    }
    if (threshold == 0) threshold = 1;

    if (tid == 0) selected = 0;
    for (int slot = tid; slot < k; slot += kTopKThreads) {
        top_vals[slot] = -1e30f;
        top_ids[slot] = -1;
    }
    __syncthreads();
    for (int pos = tid; pos < count; pos += kTopKThreads) {
        const Key key = source.key(pos);
        if (key >= threshold) keys[atomicAdd(&selected, 1)] = key;
    }
    __syncthreads();

    // Each winner's output slot is the number of winners that beat it.
    const int n = selected;
    for (int j = tid; j < n; j += kTopKThreads) {
        const Key key = keys[j];
        int rank = 0;
        for (int other = 0; other < n; ++other) rank += keys[other] > key;
        const int pos = source.position(key);
        top_vals[rank] = source.value(pos);
        top_ids[rank] = source.id(pos);
    }
    __syncthreads();
}

// Key interface shared by the sources that sample raw FP16 logits.
template <typename Derived>
struct HalfLogitSource {
    using Key = uint32_t;
    static constexpr int kKeyBits = 32;
    __device__ const Derived& self() const { return *static_cast<const Derived*>(this); }
    __device__ Key key(int pos) const { return top_k_key(self().logit(pos), pos); }
    __device__ int position(Key key) const { return top_k_key_position(key); }
    __device__ float value(int pos) const { return __half2float(self().logit(pos)); }
};

struct RangeSource : HalfLogitSource<RangeSource> {
    const __half* logits;  // first element of this batch row
    int id_start;
    __device__ RangeSource(const __half* logits_, int id_start_)
        : logits(logits_), id_start(id_start_) {}
    __device__ __half logit(int pos) const { return logits[id_start + pos]; }
    __device__ int id(int pos) const { return id_start + pos; }
};

// Candidates are the semantic range followed by EOS. Compact logits are stored
// in candidate order; otherwise they are indexed by token id.
struct SemanticEosSource : HalfLogitSource<SemanticEosSource> {
    const __half* logits;  // first element of this batch row
    int semantic_start;
    int semantic_size;
    int eos_id;
    bool compact;
    __device__ SemanticEosSource(const __half* logits_, int start, int size, int eos, bool compact_)
        : logits(logits_), semantic_start(start), semantic_size(size), eos_id(eos),
          compact(compact_) {}
    __device__ int id(int pos) const {
        return pos == semantic_size ? eos_id : semantic_start + pos;
    }
    __device__ __half logit(int pos) const { return logits[compact ? pos : id(pos)]; }
};

// Semantic candidates after the repetition penalty (FP32), cached in shared
// memory. Ties go to the lowest position. id() is the candidate position itself.
struct PenalizedSource {
    using Key = uint64_t;
    static constexpr int kKeyBits = 48;
    const float* penalized;  // [count]
    __device__ float value(int pos) const { return penalized[pos]; }
    __device__ Key key(int pos) const {
        const float v = value(pos);
        if (!(v > -INFINITY)) return 0;  // -inf and NaN
        const uint32_t bits = v == 0.0f ? 0u : __float_as_uint(v);
        const uint32_t magnitude = bits & 0x7fffffffu;
        const uint32_t ordinal =
            (bits >> 31) ? 0x80000000u - magnitude : 0x80000000u + magnitude;
        return (static_cast<Key>(ordinal) << 16) | (0xffffu - static_cast<uint32_t>(pos));
    }
    __device__ int position(Key key) const {
        return static_cast<int>(0xffffu - static_cast<uint32_t>(key & 0xffffu));
    }
    __device__ int id(int pos) const { return pos; }
};

// Single-thread draw from the top-p filtered candidates. `vals`/`positions` are
// sorted best first; `max_all`/`sum_all` describe the softmax over all
// candidates. The inverse CDF runs in candidate position order.
__device__ int pick_filtered(const float* vals, const int* positions, int k,
                             float max_all, float sum_all,
                             float temperature, float top_p, float uniform) {
    const float inv_sum = 1.0f / fmaxf(sum_all, 1e-20f);
    int keep = 0;
    float cumsum = 0.0f;
    for (int i = 0; i < k && positions[i] >= 0; ++i) {
        cumsum += expf(vals[i] - max_all) * inv_sum;
        if (i > 0 && cumsum > top_p) break;
        keep = i + 1;
    }
    if (keep == 0) return 0;

    const float inv_temp = 1.0f / fmaxf(temperature, 1e-5f);
    const float kept_max = vals[0] * inv_temp;
    float kept_sum = 0.0f;
    for (int i = 0; i < keep; ++i) kept_sum += expf(vals[i] * inv_temp - kept_max);
    const float inv_kept = 1.0f / fmaxf(kept_sum, 1e-20f);

    float acc = 0.0f;
    int previous = -1;
    for (int n = 0; n < keep; ++n) {
        int next = -1;
        for (int i = 0; i < keep; ++i) {
            if (positions[i] > previous && (next < 0 || positions[i] < positions[next])) next = i;
        }
        acc += expf(vals[next] * inv_temp - kept_max) * inv_kept;
        previous = positions[next];
        if (uniform < acc) return previous;
    }
    return 0;
}

__global__ void penalized_semantic_kernel(
    const __half* logits,
    int32_t* out_token,
    uint8_t* seen,
    bool compact_logits,
    int semantic_start,
    int semantic_size,
    int eos_id,
    PenalizedSampling params
) {
    __shared__ float warp_sums[kTopKThreads / 32];
    __shared__ bool warp_non_finite[kTopKThreads / 32];
    const int tid = threadIdx.x;
    const int sz = semantic_size + 1;
    const int k = min(min(max(params.top_k, 1), sz), kMaxTopK);
    extern __shared__ unsigned char smem[];
    float* top_vals = reinterpret_cast<float*>(smem);
    int* top_pos = reinterpret_cast<int*>(top_vals + k);
    uint64_t* keys = reinterpret_cast<uint64_t*>(top_pos + k);  // 8-byte aligned
    float* penalized = reinterpret_cast<float*>(keys + k);

    const SemanticEosSource raw(logits, semantic_start, semantic_size, eos_id, compact_logits);
    bool non_finite = false;
    for (int pos = tid; pos < sz; pos += kTopKThreads) {
        float v = raw.value(pos);
        non_finite |= !isfinite(v);
        if (seen[pos]) {
            v = v < 0.0f ? v * params.repetition_penalty : v / params.repetition_penalty;
        }
        penalized[pos] = v;
    }
    non_finite = __any_sync(0xffffffff, non_finite);
    if ((tid & 31) == 0) warp_non_finite[tid / 32] = non_finite;
    __syncthreads();

    const PenalizedSource source{penalized};
    select_top_k(source, sz, k, keys, top_vals, top_pos);

    // Softmax denominator over every candidate.
    const float max_all = top_vals[0];
    float sum = 0.0f;
    for (int pos = tid; pos < sz; pos += kTopKThreads) {
        const float v = source.value(pos);
        if (v > -INFINITY) sum += expf(v - max_all);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if ((tid & 31) == 0) warp_sums[tid / 32] = sum;
    __syncthreads();
    if (tid != 0) return;

    float sum_all = 0.0f;
    for (int w = 0; w < kTopKThreads / 32; ++w) sum_all += warp_sums[w];

    int pos = pick_filtered(top_vals, top_pos, k, max_all, sum_all,
                            params.temperature, params.top_p, params.uniform);
    int token = raw.id(pos);
    bool repeated = false;
    for (int w = 0; w < kRasWindow; ++w) repeated |= params.window[w] == token;
    if (repeated && pos < semantic_size) {
        pos = pick_filtered(top_vals, top_pos, k, max_all, sum_all,
                            params.repeat_temperature, params.repeat_top_p,
                            params.repeat_uniform);
        token = raw.id(pos);
    }
    // A numeric overflow in the model: the host turns -1 into an error.
    for (int w = 0; w < kTopKThreads / 32; ++w) {
        if (warp_non_finite[w]) token = -1;
    }
    out_token[0] = token;

    const int mark = params.mark_seen;
    if (mark >= semantic_start && mark < semantic_start + semantic_size) {
        seen[mark - semantic_start] = 1;
    } else if (mark == eos_id) {
        seen[semantic_size] = 1;
    }
}

__global__ void sampling_range_kernel(
    const __half* logits,
    int32_t* out_tokens,
    int total_vocab_size,
    int id_start,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed
) {
    const int b = blockIdx.x;
    const int actual_k = min(max(top_k, 1), vocab_size);
    extern __shared__ unsigned char smem[];
    float* top_vals = reinterpret_cast<float*>(smem);
    int* top_ids = reinterpret_cast<int*>(top_vals + actual_k);
    uint32_t* keys = reinterpret_cast<uint32_t*>(top_ids + actual_k);

    const RangeSource source(logits + static_cast<size_t>(b) * total_vocab_size, id_start);
    select_top_k(source, vocab_size, actual_k, keys, top_vals, top_ids);

    if (threadIdx.x == 0) {
        out_tokens[b] = top_k_top_p_sample_sorted(
            top_vals, top_ids, actual_k, temperature, top_p, actual_k, seed + b);
    }
}

__global__ void sampling_semantic_eos_kernel(
    const __half* logits,
    int32_t* out_tokens,
    int total_vocab_size,
    int semantic_start,
    int semantic_size,
    int eos_id,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    bool compact_logits,
    const int32_t* repeat_candidate,
    const int32_t* previous_tokens,
    int semantic_end,
    int win_size
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;

    // Optional RAS guard. All threads in this block take the same branch.
    // When the normal sample is not repeated, skip the expensive top-k scan.
    __shared__ int should_resample;
    if (repeat_candidate) {
        if (tid == 0) {
            const int32_t token = repeat_candidate[b];
            should_resample = 0;
            if (token >= semantic_start && token <= semantic_end) {
                for (int w = 0; w < win_size && !should_resample; ++w) {
                    for (int c = 0; c < 5; ++c) {
                        if (previous_tokens[(b * 5 + c) * win_size + w] == token) {
                            should_resample = 1;
                            break;
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (!should_resample) return;
    }

    const int sz = semantic_size + 1;
    const int actual_k = min(max(top_k, 1), sz);
    extern __shared__ unsigned char smem[];
    float* top_vals = reinterpret_cast<float*>(smem);
    int* top_ids = reinterpret_cast<int*>(top_vals + actual_k);
    uint32_t* keys = reinterpret_cast<uint32_t*>(top_ids + actual_k);

    const int row_stride = compact_logits ? sz : total_vocab_size;
    const SemanticEosSource source(
        logits + static_cast<size_t>(b) * row_stride,
        semantic_start, semantic_size, eos_id, compact_logits);
    select_top_k(source, sz, actual_k, keys, top_vals, top_ids);

    if (tid == 0) {
        out_tokens[b] = top_k_top_p_sample_sorted(
            top_vals, top_ids, actual_k, temperature, top_p, actual_k, seed + b);
    }
}

}  // namespace

__global__ void sampling_kernel(
    __half* logits,
    int32_t* out_tokens,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;

    // Shared memory for this batch element's logits in FP32
    extern __shared__ float s_data[];
    float* s_logits = s_data;
    int* s_indices = (int*)(s_data + vocab_size);

    // Load logit for this thread's index
    if (tid < vocab_size) {
        s_logits[tid] = __half2float(logits[b * vocab_size + tid]);
        s_indices[tid] = tid;
    }
    __syncthreads();

    // Temperature scaling
    float inv_temp = 1.0f / fmaxf(temperature, 1e-5f);
    if (tid < vocab_size) {
        s_logits[tid] *= inv_temp;
    }
    __syncthreads();

    // Softmax: find max (for numerical stability), then exp, then normalize
    // Thread 0 does sequential reduction for simplicity (vocab_size <= 32000)
    if (tid == 0) {
        float max_val = -1e30f;
        for (int i = 0; i < vocab_size; i++) {
            if (s_logits[i] > max_val) max_val = s_logits[i];
        }
        float sum_exp = 0.0f;
        for (int i = 0; i < vocab_size; i++) {
            float v = expf(s_logits[i] - max_val);
            s_logits[i] = v;
            sum_exp += v;
        }
        float inv_sum = 1.0f / sum_exp;
        for (int i = 0; i < vocab_size; i++) {
            s_logits[i] *= inv_sum;
        }
    }
    __syncthreads();

    // Top-k filter: sort in shared memory by swapping
    // Use selection sort to find top-k elements
    if (tid == 0) {
        for (int i = 0; i < vocab_size && i < top_k; i++) {
            int best_j = i;
            for (int j = i + 1; j < vocab_size; j++) {
                if (s_logits[j] > s_logits[best_j]) best_j = j;
            }
            // Swap
            float tmp_v = s_logits[i];
            s_logits[i] = s_logits[best_j];
            s_logits[best_j] = tmp_v;
            int tmp_i = s_indices[i];
            s_indices[i] = s_indices[best_j];
            s_indices[best_j] = tmp_i;
        }
        // Zero out below top-k
        for (int i = top_k; i < vocab_size; i++) {
            s_logits[i] = 0.0f;
        }
    }
    __syncthreads();

    // Top-p: cumulative sum, truncate at top_p
    if (tid == 0) {
        float cumsum = 0.0f;
        int cutoff = vocab_size;
        for (int i = 0; i < vocab_size; i++) {
            cumsum += s_logits[i];
            if (cumsum >= top_p && cutoff == vocab_size) {
                cutoff = i + 1;
            }
        }
        // Ensure at least 1 token survives
        if (cutoff < 1) cutoff = 1;
        // Zero out beyond cutoff
        for (int i = cutoff; i < vocab_size; i++) {
            s_logits[i] = 0.0f;
        }

        // Renormalize
        float sum_exp = 0.0f;
        for (int i = 0; i < cutoff; i++) sum_exp += s_logits[i];
        float inv_sum = 1.0f / fmaxf(sum_exp, 1e-10f);
        for (int i = 0; i < cutoff; i++) s_logits[i] *= inv_sum;
    }
    __syncthreads();

    // Multinomial sample (single sample per batch element)
    if (tid == 0) {
        curandState_t state;
        curand_init(seed + b, 0, 0, &state);
        float r = curand_uniform(&state);

        float cumsum = 0.0f;
        int chosen = 0;
        for (int i = 0; i < vocab_size; i++) {
            cumsum += s_logits[i];
            if (r < cumsum) {
                chosen = s_indices[i];
                break;
            }
        }
        out_tokens[b] = chosen;
    }
}

void sample_top_k_top_p(
    half* logits,
    int32_t* out_tokens,
    int batch_size,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    cudaStream_t stream
) {
    int shmem = vocab_size * (sizeof(float) + sizeof(int));
    sampling_kernel<<<batch_size, 256, shmem, stream>>>(
        (__half*)logits, out_tokens, vocab_size,
        temperature, top_p, top_k, seed);
    CUDA_CHECK(cudaGetLastError());
}

void sample_top_k_top_p_range(
    const __half* logits,
    int32_t* out_tokens,
    int batch_size,
    int total_vocab_size,
    int id_start,
    int vocab_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    cudaStream_t stream
) {
    if (vocab_size <= 0) return;
    check_top_k_count(vocab_size);
    const int threads = kTopKThreads;
    const int actual_k = min(min(max(top_k, 1), vocab_size), kMaxTopK);
    const int shmem = actual_k * (sizeof(float) + sizeof(int) + sizeof(uint32_t));
    sampling_range_kernel<<<batch_size, threads, shmem, stream>>>(
        logits, out_tokens, total_vocab_size, id_start, vocab_size,
        temperature, top_p, actual_k, seed);
    CUDA_CHECK(cudaGetLastError());
}

void sample_top_k_top_p_semantic_eos(
    const __half* logits,
    int32_t* out_tokens,
    int batch_size,
    int total_vocab_size,
    int semantic_start,
    int semantic_size,
    int eos_id,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    cudaStream_t stream
) {
    const int sz = semantic_size + 1;
    if (sz <= 0) return;
    check_top_k_count(sz);
    const int threads = kTopKThreads;
    const int actual_k = min(min(max(top_k, 1), sz), kMaxTopK);
    const int shmem = actual_k * (sizeof(float) + sizeof(int) + sizeof(uint32_t));
    sampling_semantic_eos_kernel<<<batch_size, threads, shmem, stream>>>(
        logits, out_tokens, total_vocab_size, semantic_start, semantic_size, eos_id,
        temperature, top_p, actual_k, seed, false, nullptr, nullptr, 0, 0);
    CUDA_CHECK(cudaGetLastError());
}

void sample_top_k_top_p_semantic_eos_if_repeated(
    const __half* logits,
    int32_t* out_tokens,
    const int32_t* previous_tokens,
    int batch_size,
    int total_vocab_size,
    int semantic_start,
    int semantic_size,
    int eos_id,
    int semantic_end,
    int win_size,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    cudaStream_t stream
) {
    const int sz = semantic_size + 1;
    if (sz <= 0 || win_size <= 0) return;
    check_top_k_count(sz);
    const int threads = kTopKThreads;
    const int actual_k = min(min(max(top_k, 1), sz), kMaxTopK);
    const int shmem = actual_k * (sizeof(float) + sizeof(int) + sizeof(uint32_t));
    sampling_semantic_eos_kernel<<<batch_size, threads, shmem, stream>>>(
        logits, out_tokens, total_vocab_size, semantic_start, semantic_size, eos_id,
        temperature, top_p, actual_k, seed, false,
        out_tokens, previous_tokens, semantic_end, win_size);
    CUDA_CHECK(cudaGetLastError());
}

void sample_top_k_top_p_semantic_eos_compact(
    const __half* logits,
    int32_t* out_tokens,
    int batch_size,
    int semantic_start,
    int semantic_size,
    int eos_id,
    float temperature,
    float top_p,
    int top_k,
    uint64_t seed,
    cudaStream_t stream
) {
    const int sz = semantic_size + 1;
    if (sz <= 0) return;
    check_top_k_count(sz);
    const int threads = kTopKThreads;
    const int actual_k = min(min(max(top_k, 1), sz), kMaxTopK);
    const int shmem = actual_k * (sizeof(float) + sizeof(int) + sizeof(uint32_t));
    sampling_semantic_eos_kernel<<<batch_size, threads, shmem, stream>>>(
        logits, out_tokens, sz, semantic_start, semantic_size, eos_id,
        temperature, top_p, actual_k, seed, true, nullptr, nullptr, 0, 0);
    CUDA_CHECK(cudaGetLastError());
}

void sample_semantic_penalized(
    const __half* logits,
    int32_t* out_token,
    uint8_t* seen,
    bool compact_logits,
    int semantic_start,
    int semantic_size,
    int eos_id,
    const PenalizedSampling& params,
    cudaStream_t stream
) {
    const int sz = semantic_size + 1;
    if (sz <= 0) return;
    check_top_k_count(sz);
    const int actual_k = min(min(max(params.top_k, 1), sz), kMaxTopK);
    const size_t shmem = actual_k * (sizeof(float) + sizeof(int) + sizeof(uint64_t))
        + sz * sizeof(float);
    if (shmem > 48 * 1024) {
        throw std::runtime_error("penalized sampling: too many candidates for shared memory");
    }
    penalized_semantic_kernel<<<1, kTopKThreads, shmem, stream>>>(
        logits, out_token, seen, compact_logits, semantic_start, semantic_size,
        eos_id, params);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace fish::kernels
