// tests/test_kernels.cu — unit tests for all GPU kernels
#include "kernels/kernels.h"
#include "kernels/int8_workspace.h"
#include "utils/device_buffer.h"
#include "utils/cuda_utils.h"
#include <gtest/gtest.h>
#include <limits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <vector>
#include <numeric>
#include <random>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>

namespace fish::kernels {
namespace {

// ── Helpers ──────────────────────────────────────────────────────────────────
static float to_float(__half h) { return __half2float(h); }
static __half to_half(float v)  { return __float2half(v); }

class KernelTest : public ::testing::Test {
protected:
    void SetUp() override    { CUDA_CHECK(cudaStreamCreate(&stream_)); }
    void TearDown() override { CUDA_CHECK(cudaStreamDestroy(stream_)); }
    cudaStream_t stream_{};
};

static std::vector<float> prefill_attention_ref(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    int H, int T, int D, float scale, int window)
{
    std::vector<float> out(static_cast<size_t>(H) * T * D, 0.0f);
    std::vector<float> scores(T);
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < T; ++i) {
            float mx = -1e30f;
            int left = window > 0 ? std::max(0, i - window + 1) : 0;
            for (int j = 0; j < T; ++j) {
                float s = -1e30f;
                if (j <= i && j >= left) {
                    s = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        size_t qi = (static_cast<size_t>(h) * T + i) * D + d;
                        size_t kj = (static_cast<size_t>(h) * T + j) * D + d;
                        s += q[qi] * k[kj];
                    }
                    s *= scale;
                }
                scores[j] = s;
                mx = std::max(mx, s);
            }
            float denom = 0.0f;
            for (int j = 0; j < T; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                denom += scores[j];
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < T; ++j) {
                    size_t vj = (static_cast<size_t>(h) * T + j) * D + d;
                    acc += (scores[j] / denom) * v[vj];
                }
                out[(static_cast<size_t>(h) * T + i) * D + d] = acc;
            }
        }
    }
    return out;
}

TEST_F(KernelTest, PrefillAttentionMatchesCausalWindowReference) {
    constexpr int H = 2, T = 4, D = 8;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int window = 3;
    const size_t n = static_cast<size_t>(H) * T * D;

    std::vector<float> qf(n), kf(n), vf(n);
    for (size_t i = 0; i < n; ++i) {
        qf[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.7f;
        kf[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.6f;
        vf[i] = std::sin(static_cast<float>(i) * 0.17f) * 0.5f;
    }
    std::vector<__half> qh(n), kh(n), vh(n);
    for (size_t i = 0; i < n; ++i) {
        qh[i] = to_half(qf[i]);
        kh[i] = to_half(kf[i]);
        vh[i] = to_half(vf[i]);
    }

    __half *dq, *dk, *dv, *dout, *dws;
    CUDA_CHECK(cudaMalloc(&dq, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dk, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dv, n * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dout, n * sizeof(__half)));
    size_t ws_elems = static_cast<size_t>(H) * T * T + 2ULL * H * T * D;
    CUDA_CHECK(cudaMalloc(&dws, ws_elems * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dq, qh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, kh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, vh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));

    cublasHandle_t cublas;
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream_));
    prefill_attention_gpu(dq, dk, dv, dout, dws, H, H, T, D, scale, cublas, stream_, window);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> hout(n);
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, n * sizeof(__half), cudaMemcpyDeviceToHost));
    auto ref = prefill_attention_ref(qf, kf, vf, H, T, D, scale, window);
    for (size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(to_float(hout[i]), ref[i], 2e-3f) << "idx=" << i;
    }

    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv));
    CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dws));
}

// Query rows are processed in blocks of kPrefillQueryBlock; cover more than one
// block, with the workspace sized by the helper.
TEST_F(KernelTest, PrefillAttentionSpansMultipleQueryBlocks) {
    constexpr int H = 2, T = kPrefillQueryBlock * 2 + 37, D = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t n = static_cast<size_t>(H) * T * D;

    for (int window : {0, 128}) {
        std::vector<float> qf(n), kf(n), vf(n);
        std::vector<__half> qh(n), kh(n), vh(n);
        for (size_t i = 0; i < n; ++i) {
            qh[i] = to_half(std::sin(static_cast<float>(i) * 0.13f) * 0.7f);
            kh[i] = to_half(std::cos(static_cast<float>(i) * 0.11f) * 0.6f);
            vh[i] = to_half(std::sin(static_cast<float>(i) * 0.17f) * 0.5f);
            qf[i] = to_float(qh[i]);
            kf[i] = to_float(kh[i]);
            vf[i] = to_float(vh[i]);
        }
        DeviceBuffer<__half> dq(n), dk(n), dv(n), dout(n);
        DeviceBuffer<__half> dws(prefill_attention_workspace_elems(H, T, D));
        CUDA_CHECK(cudaMemcpy(dq.get(), qh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk.get(), kh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.get(), vh.data(), n * sizeof(__half), cudaMemcpyHostToDevice));

        cublasHandle_t cublas;
        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream_));
        prefill_attention_gpu(dq.get(), dk.get(), dv.get(), dout.get(), dws.get(),
                              H, H, T, D, scale, cublas, stream_, window);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        std::vector<__half> hout(n);
        CUDA_CHECK(cudaMemcpy(hout.data(), dout.get(), n * sizeof(__half), cudaMemcpyDeviceToHost));
        auto ref = prefill_attention_ref(qf, kf, vf, H, T, D, scale, window);
        for (size_t i = 0; i < n; ++i) {
            ASSERT_NEAR(to_float(hout[i]), ref[i], 3e-3f) << "window=" << window << " idx=" << i;
        }
        CUBLAS_CHECK(cublasDestroy(cublas));
    }
}

// Decode attention splits the cached tokens over several warps; write the cache
// through the scatter kernel with a shuffled block table and compare.
TEST_F(KernelTest, PagedAttentionOverScatteredLongCache) {
    constexpr int H = 4, KV = 2, D = 64, L = 2, LAYER = 1, BLOCKS = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<int32_t> table(BLOCKS);
    for (int i = 0; i < BLOCKS; ++i) table[i] = (i * 5) % BLOCKS;
    const size_t cache_n = static_cast<size_t>(BLOCKS) * L * KV * 16 * D;

    for (int seq : {1, 7, 9, 200}) {
        std::vector<__half> q(H * D), k(KV * seq * D), v(KV * seq * D);
        for (size_t i = 0; i < q.size(); ++i) q[i] = to_half(std::sin(i * 0.31f));
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = to_half(std::cos(i * 0.07f) * 0.8f);
            v[i] = to_half(std::sin(i * 0.05f) * 0.5f);
        }
        DeviceBuffer<__half> dq(q.size()), dk(k.size()), dv(v.size()), dout(H * D);
        DeviceBuffer<__half> kc(cache_n), vc(cache_n);
        DeviceBuffer<int32_t> dbt(BLOCKS), dlen(1);
        CUDA_CHECK(cudaMemcpy(dq.get(), q.data(), q.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dk.get(), k.data(), k.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv.get(), v.data(), v.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dbt.get(), table.data(), BLOCKS * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dlen.get(), &seq, sizeof(int32_t), cudaMemcpyHostToDevice));

        paged_kv_write(dk.get(), dv.get(), kc.get(), vc.get(), dbt.get(), BLOCKS,
                       0, seq, KV, D, LAYER, L, stream_);
        paged_attention_decode(dq.get(), kc.get(), vc.get(), dbt.get(), dlen.get(), dout.get(),
                               1, H, D, BLOCKS, scale, LAYER, L, KV, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<__half> out(H * D);
        CUDA_CHECK(cudaMemcpy(out.data(), dout.get(), out.size() * sizeof(__half), cudaMemcpyDeviceToHost));

        for (int h = 0; h < H; ++h) {
            const int kh = h * KV / H;
            std::vector<double> score(seq);
            double mx = -1e300;
            for (int t = 0; t < seq; ++t) {
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += to_float(q[h * D + d]) * to_float(k[(kh * seq + t) * D + d]);
                score[t] = dot * scale;
                mx = std::max(mx, score[t]);
            }
            double sum = 0;
            for (double& x : score) { x = std::exp(x - mx); sum += x; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int t = 0; t < seq; ++t) acc += score[t] * to_float(v[(kh * seq + t) * D + d]);
                ASSERT_NEAR(to_float(out[h * D + d]), acc / sum, 3e-3) << "seq=" << seq;
            }
        }
    }
}

// ── RMSNorm ─────────────────────────────────────────────────────────────────
TEST_F(KernelTest, RmsNormBasic) {
    constexpr int N = 4, D = 8;
    float eps = 1e-6f;

    std::vector<__half> h_x(N * D);
    std::vector<__half> h_w(D);
    for (int i = 0; i < D; i++) h_w[i] = to_half(1.0f);
    for (int i = 0; i < N * D; i++) h_x[i] = to_half(1.0f);

    __half *d_x, *d_w, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   N * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w,   D     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * D * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D     * sizeof(__half), cudaMemcpyHostToDevice));

    rms_norm(d_x, d_w, d_out, N, D, eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N * D);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * D * sizeof(__half), cudaMemcpyDeviceToHost));

    // x=1, w=1, rms=1 → output ≈ 1
    for (int i = 0; i < N * D; i++)
        EXPECT_NEAR(to_float(h_out[i]), 1.0f, 1e-3f);

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, RmsNormZeroInput) {
    constexpr int N = 2, D = 4;
    float eps = 1e-5f;

    std::vector<__half> h_x(N * D, to_half(0.0f));
    std::vector<__half> h_w(D, to_half(1.0f));

    __half *d_x, *d_w, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   N * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w,   D     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * D * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D     * sizeof(__half), cudaMemcpyHostToDevice));

    rms_norm(d_x, d_w, d_out, N, D, eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N * D);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * D * sizeof(__half), cudaMemcpyDeviceToHost));

    // Zero input → output should be finite (divided by sqrt(eps))
    for (int i = 0; i < N * D; i++) {
        EXPECT_FALSE(std::isnan(to_float(h_out[i])));
        EXPECT_FALSE(std::isinf(to_float(h_out[i])));
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, RmsNormScale) {
    // If weights are 2.0, output = rms_norm(x) * 2
    constexpr int N = 1, D = 4;
    float eps = 1e-6f;

    std::vector<__half> h_x = {to_half(1.f), to_half(3.f), to_half(1.f), to_half(3.f)};
    std::vector<__half> h_w(D, to_half(2.0f));

    __half *d_x, *d_w, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   N * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w,   D     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * D * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D     * sizeof(__half), cudaMemcpyHostToDevice));

    rms_norm(d_x, d_w, d_out, N, D, eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N * D);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * D * sizeof(__half), cudaMemcpyDeviceToHost));

    // Manual RMSNorm: rms = sqrt(mean(x^2) + eps)
    float rms = std::sqrt((1.f + 9.f + 1.f + 9.f) / 4.f + eps);  // sqrt(5 + eps)
    for (int i = 0; i < D; i++) {
        float expected = (to_float(h_x[i]) / rms) * 2.0f;
        EXPECT_NEAR(to_float(h_out[i]), expected, 1e-2f);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, RmsNormMultiToken) {
    constexpr int N = 3, D = 16;
    float eps = 1e-6f;

    std::vector<__half> h_x(N * D);
    std::vector<__half> h_w(D);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < D; i++) h_w[i] = to_half(1.0f);
    for (int i = 0; i < N * D; i++) h_x[i] = to_half(dist(gen));

    __half *d_x, *d_w, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   N * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w,   D     * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * D * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), D     * sizeof(__half), cudaMemcpyHostToDevice));

    rms_norm(d_x, d_w, d_out, N, D, eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N * D);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * D * sizeof(__half), cudaMemcpyDeviceToHost));

    // Verify per-token normalization
    for (int n = 0; n < N; n++) {
        float sum_sq = 0.f;
        for (int d = 0; d < D; d++)
            sum_sq += to_float(h_out[n * D + d]) * to_float(h_out[n * D + d]);
        float rms_out = std::sqrt(sum_sq / D);
        // RMS of output ≈ RMS of weight = sqrt(mean(1^2)) = 1.0
        EXPECT_NEAR(rms_out, 1.0f, 1e-3f);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_out));
}

// ── RoPE ────────────────────────────────────────────────────────────────────
TEST_F(KernelTest, RopeBasic) {
    constexpr int B = 1, Hq = 2, Hk = 1, T = 2, D = 8;
    float inv_freq_base = 10000.0f;

    std::vector<float> h_freqs(D / 2);
    for (int i = 0; i < D / 2; i++)
        h_freqs[i] = 1.0f / std::pow(inv_freq_base, (2.0f * i) / D);

    size_t q_elems = B * Hq * T * D;
    size_t k_elems = B * Hk * T * D;

    std::vector<__half> h_q(q_elems, to_half(0.0f));
    std::vector<__half> h_k(k_elems, to_half(0.0f));

    // Set q = k = all 1s (so we can verify rotation)
    for (auto& v : h_q) v = to_half(1.0f);
    for (auto& v : h_k) v = to_half(1.0f);

    float *d_freqs;
    __half *d_q, *d_k;
    CUDA_CHECK(cudaMalloc(&d_freqs, (D / 2) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_k, k_elems * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), (D / 2) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), k_elems * sizeof(__half), cudaMemcpyHostToDevice));

    rope_qk(d_q, d_k, d_freqs, B, Hq, Hk, T, D, 0, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_q_out(q_elems), h_k_out(k_elems);
    CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k, k_elems * sizeof(__half), cudaMemcpyDeviceToHost));

    // RoPE rotates pairs: (x0, x1) → (x0*cos - x1*sin, x0*sin + x1*cos)
    // For [1,1] pair at position 0: cos(1)=0.54, sin(0)=0
    // Result should be cos(0)*1 - sin(0)*1 = 1, sin(0)*1 + cos(0)*1 = 1
    // So all values should remain non-zero and finite
    for (size_t i = 0; i < q_elems; i++) {
        EXPECT_FALSE(std::isnan(to_float(h_q_out[i])));
        EXPECT_FALSE(std::isinf(to_float(h_q_out[i])));
    }
    for (size_t i = 0; i < k_elems; i++) {
        EXPECT_FALSE(std::isnan(to_float(h_k_out[i])));
        EXPECT_FALSE(std::isinf(to_float(h_k_out[i])));
    }

    CUDA_CHECK(cudaFree(d_freqs)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_k));
}

TEST_F(KernelTest, RopePositionOffset) {
    constexpr int B = 1, Hq = 1, Hk = 1, T = 1, D = 8;
    float inv_freq_base = 10000.0f;

    std::vector<float> h_freqs(D / 2);
    for (int i = 0; i < D / 2; i++)
        h_freqs[i] = 1.0f / std::pow(inv_freq_base, (2.0f * i) / D);

    size_t elems = B * Hq * T * D;

    // Create two copies: one for pos=0, one for pos=3
    std::vector<__half> h_q0(elems, to_half(1.0f));
    std::vector<__half> h_q3(elems, to_half(1.0f));
    std::vector<__half> h_k0(elems, to_half(0.0f));
    std::vector<__half> h_k3(elems, to_half(0.0f));

    float *d_freqs;
    __half *d_q0, *d_k0, *d_q3, *d_k3;
    CUDA_CHECK(cudaMalloc(&d_freqs, (D / 2) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q0, elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_k0, elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_q3, elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_k3, elems * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_freqs, h_freqs.data(), (D / 2) * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q0, h_q0.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k0, h_k0.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q3, h_q3.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k3, h_k3.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));

    rope_qk(d_q0, d_k0, d_freqs, B, Hq, Hk, T, D, 0, stream_);
    rope_qk(d_q3, d_k3, d_freqs, B, Hq, Hk, T, D, 3, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_q0_out(elems), h_q3_out(elems);
    CUDA_CHECK(cudaMemcpy(h_q0_out.data(), d_q0, elems * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_q3_out.data(), d_q3, elems * sizeof(__half), cudaMemcpyDeviceToHost));

    // Different positions should produce different rotations
    bool any_diff = false;
    for (size_t i = 0; i < elems; i++) {
        if (std::abs(to_float(h_q0_out[i]) - to_float(h_q3_out[i])) > 1e-4f) {
            any_diff = true;
            break;
        }
    }
    EXPECT_TRUE(any_diff);

    CUDA_CHECK(cudaFree(d_freqs));
    CUDA_CHECK(cudaFree(d_q0)); CUDA_CHECK(cudaFree(d_k0));
    CUDA_CHECK(cudaFree(d_q3)); CUDA_CHECK(cudaFree(d_k3));
}

// ── SiLU ────────────────────────────────────────────────────────────────────
TEST_F(KernelTest, SiluBasic) {
    constexpr int N = 16;
    std::vector<__half> h_x(N);
    for (int i = 0; i < N; i++) h_x[i] = to_half(static_cast<float>(i - 8));  // -8..7

    __half* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    silu_forward(d_x, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, N * sizeof(__half), cudaMemcpyDeviceToHost));

    // SiLU(x) = x * sigmoid(x)
    for (int i = 0; i < N; i++) {
        float x = static_cast<float>(i - 8);
        float expected = x * (1.0f / (1.0f + std::exp(-x)));
        EXPECT_NEAR(to_float(h_out[i]), expected, 1e-2f);
    }

    CUDA_CHECK(cudaFree(d_x));
}

TEST_F(KernelTest, SiluLarge) {
    constexpr int N = 1024;
    std::vector<__half> h_x(N);
    std::mt19937 gen(123);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    for (int i = 0; i < N; i++) h_x[i] = to_half(dist(gen));

    __half* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    silu_forward(d_x, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, N * sizeof(__half), cudaMemcpyDeviceToHost));

    // All values should be finite
    for (int i = 0; i < N; i++) {
        EXPECT_FALSE(std::isnan(to_float(h_out[i])));
        EXPECT_FALSE(std::isinf(to_float(h_out[i])));
    }

    CUDA_CHECK(cudaFree(d_x));
}

// ── GELU ────────────────────────────────────────────────────────────────────
TEST_F(KernelTest, GeluMatchesPytorchDefaultExact) {
    std::vector<float> h_vals = {-4.0f, -1.5f, -0.5f, 0.0f, 0.5f, 1.5f, 4.0f};
    const int N = static_cast<int>(h_vals.size());
    std::vector<__half> h_x(N);
    for (int i = 0; i < N; ++i) h_x[i] = to_half(h_vals[i]);

    __half* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    gelu_forward(d_x, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, N * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; ++i) {
        float x = h_vals[i];
        float expected = 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
        EXPECT_NEAR(to_float(h_out[i]), expected, 2e-3f);
    }

    CUDA_CHECK(cudaFree(d_x));
}

// ── Element-wise multiply ───────────────────────────────────────────────────
TEST_F(KernelTest, MulForward) {
    constexpr int N = 8;
    std::vector<__half> h_a = {to_half(1.f),to_half(2.f),to_half(3.f),to_half(4.f),
                               to_half(5.f),to_half(6.f),to_half(7.f),to_half(8.f)};
    std::vector<__half> h_b = {to_half(2.f),to_half(3.f),to_half(4.f),to_half(5.f),
                               to_half(1.f),to_half(1.f),to_half(1.f),to_half(1.f)};

    __half *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    mul_forward(d_a, d_b, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; i++)
        EXPECT_NEAR(to_float(h_out[i]), to_float(h_a[i]) * to_float(h_b[i]), 1e-2f);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
}

// ── Residual add ────────────────────────────────────────────────────────────
TEST_F(KernelTest, ResidualAdd) {
    constexpr int N = 8;
    std::vector<__half> h_a = {to_half(1.f),to_half(2.f),to_half(3.f),to_half(4.f),
                               to_half(5.f),to_half(6.f),to_half(7.f),to_half(8.f)};
    std::vector<__half> h_b = {to_half(10.f),to_half(20.f),to_half(30.f),to_half(40.f),
                               to_half(0.f),to_half(-1.f),to_half(-2.f),to_half(-3.f)};

    __half *d_a, *d_b;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), N * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    residual_add(d_a, d_b, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; i++)
        EXPECT_NEAR(to_float(h_out[i]), to_float(h_a[i]) + to_float(h_b[i]), 1e-1f);

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b));
}

// The transformer residual stream runs close to the FP16 limit, so it must not
// turn into infinity there. NaN stays visible.
TEST_F(KernelTest, ResidualAddSaturatesAtTheFp16Limit) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<__half> h_a = {to_half(60000.f), to_half(-60000.f), to_half(nan),
                                     to_half(58528.f)};
    const std::vector<__half> h_b = {to_half(20000.f), to_half(-20000.f), to_half(1.f),
                                     to_half(-28.f)};
    DeviceBuffer<__half> d_a(h_a.size()), d_b(h_b.size());
    CUDA_CHECK(cudaMemcpy(d_a.get(), h_a.data(), h_a.size() * sizeof(__half),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b.get(), h_b.data(), h_b.size() * sizeof(__half),
                          cudaMemcpyHostToDevice));
    residual_add(d_a.get(), d_b.get(), static_cast<int>(h_a.size()), stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::vector<__half> out(h_a.size());
    CUDA_CHECK(cudaMemcpy(out.data(), d_a.get(), out.size() * sizeof(__half),
                          cudaMemcpyDeviceToHost));
    EXPECT_EQ(to_float(out[0]), 65504.f);
    EXPECT_EQ(to_float(out[1]), -65504.f);
    EXPECT_TRUE(std::isnan(to_float(out[2])));
    EXPECT_EQ(to_float(out[3]), 58496.f);  // representable: unchanged behaviour
}

// ── Fused AR-loop kernels ───────────────────────────────────────────────────
// Fusing saves kernel launches only: the bits must stay what the separate
// kernels produce, so that a seed keeps giving the same audio.
static std::vector<__half> random_halves(size_t n, float spread, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-spread, spread);
    std::vector<__half> out(n);
    for (auto& v : out) v = __float2half(dist(gen));
    return out;
}

static std::vector<__half> download(const DeviceBuffer<__half>& buffer, size_t n) {
    std::vector<__half> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), buffer.get(), n * sizeof(__half), cudaMemcpyDeviceToHost));
    return out;
}

static void upload(DeviceBuffer<__half>& buffer, const std::vector<__half>& data) {
    CUDA_CHECK(cudaMemcpy(buffer.reserve(data.size()), data.data(),
                          data.size() * sizeof(__half), cudaMemcpyHostToDevice));
}

static bool same_bits(const std::vector<__half>& a, const std::vector<__half>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(__half)) == 0;
}

TEST_F(KernelTest, SiluMulMatchesSeparateKernels) {
    for (const int n : {1, 255, 15360, 100003}) {
        const auto gate = random_halves(n, 40.0f, 1), up = random_halves(n, 40.0f, 2);
        DeviceBuffer<__half> a, b, c;
        upload(a, gate);
        upload(b, up);
        upload(c, gate);
        silu_forward(a.get(), n, stream_);
        mul_forward(a.get(), b.get(), n, stream_);
        silu_mul_forward(c.get(), b.get(), n, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        EXPECT_TRUE(same_bits(download(a, n), download(c, n))) << n;
    }
}

TEST_F(KernelTest, ResidualRmsNormMatchesSeparateKernels) {
    for (const auto& [tokens, dim] : std::vector<std::pair<int, int>>{
             {1, 2560}, {1, 1024}, {37, 2560}, {3, 100}}) {
        const int n = tokens * dim;
        // Large enough for some sums to saturate.
        const auto x = random_halves(n, 60000.0f, 3), delta = random_halves(n, 20000.0f, 4);
        DeviceBuffer<__half> weight, x_a, x_b, d, out_a(n), out_b(n);
        upload(weight, random_halves(dim, 2.0f, 5));
        upload(x_a, x);
        upload(x_b, x);
        upload(d, delta);
        residual_add(x_a.get(), d.get(), n, stream_);
        rms_norm(x_a.get(), weight.get(), out_a.get(), tokens, dim, 1e-6f, stream_);
        residual_add_rms_norm(x_b.get(), d.get(), weight.get(), out_b.get(), tokens, dim, 1e-6f,
                              stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        EXPECT_TRUE(same_bits(download(x_a, n), download(x_b, n))) << tokens << " x " << dim;
        EXPECT_TRUE(same_bits(download(out_a, n), download(out_b, n))) << tokens << " x " << dim;
    }
}

// ── Scale inplace ───────────────────────────────────────────────────────────
TEST_F(KernelTest, ScaleInplace) {
    constexpr int N = 8;
    float scale = 0.5f;
    std::vector<__half> h_x(N, to_half(2.0f));

    __half* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    scale_inplace(d_x, N, scale, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, N * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; i++)
        EXPECT_NEAR(to_float(h_out[i]), 1.0f, 1e-3f);

    CUDA_CHECK(cudaFree(d_x));
}

TEST_F(KernelTest, ClampFiniteInplaceSaturatesInfAndClearsNan) {
    constexpr int N = 5;
    constexpr float limit = 100.0f;
    std::vector<__half> h_x = {
        to_half(-150.0f),
        to_half(-INFINITY),
        to_half(NAN),
        to_half(INFINITY),
        to_half(150.0f),
    };

    __half* d_x;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    clamp_finite_inplace(d_x, N, limit, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_x, N * sizeof(__half), cudaMemcpyDeviceToHost));

    EXPECT_NEAR(to_float(h_out[0]), -limit, 1e-3f);
    EXPECT_NEAR(to_float(h_out[1]), -limit, 1e-3f);
    EXPECT_NEAR(to_float(h_out[2]), 0.0f, 1e-3f);
    EXPECT_NEAR(to_float(h_out[3]), limit, 1e-3f);
    EXPECT_NEAR(to_float(h_out[4]), limit, 1e-3f);

    CUDA_CHECK(cudaFree(d_x));
}

TEST_F(KernelTest, LayerNormChannelsMatchesTorchLayout) {
    constexpr int B = 2, C = 3, T = 2;
    constexpr float eps = 1e-6f;
    std::vector<float> vals = {
        1.0f, 2.0f,
        3.0f, 4.0f,
        5.0f, 6.0f,
        -1.0f, 0.5f,
        2.0f, -3.0f,
        4.0f, 1.0f,
    };
    std::vector<__half> h_x(B * C * T);
    for (int i = 0; i < B * C * T; ++i) h_x[i] = to_half(vals[i]);
    std::vector<__half> h_w = {to_half(1.0f), to_half(1.5f), to_half(-0.5f)};
    std::vector<__half> h_b = {to_half(0.0f), to_half(0.25f), to_half(-1.0f)};

    __half *d_x, *d_w, *d_b, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, B * C * T * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, B * C * T * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * C * T * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), C * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), C * sizeof(__half), cudaMemcpyHostToDevice));

    layer_norm_channels_fp16(d_x, d_w, d_b, d_out, B, C, T, eps, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(B * C * T);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, B * C * T * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            float mean = 0.0f;
            for (int c = 0; c < C; ++c) mean += vals[(b * C + c) * T + t];
            mean /= C;
            float var = 0.0f;
            for (int c = 0; c < C; ++c) {
                float d = vals[(b * C + c) * T + t] - mean;
                var += d * d;
            }
            float inv = 1.0f / std::sqrt(var / C + eps);
            for (int c = 0; c < C; ++c) {
                int idx = (b * C + c) * T + t;
                float expected = (vals[idx] - mean) * inv * to_float(h_w[c]) + to_float(h_b[c]);
                EXPECT_NEAR(to_float(h_out[idx]), expected, 2e-3f);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_out));
}

// ── Embedding lookup ────────────────────────────────────────────────────────
TEST_F(KernelTest, EmbeddingLookup) {
    constexpr int n_tokens = 3, dim = 4, vocab = 5;
    // Build a small embedding table [vocab, dim]
    std::vector<__half> h_table(vocab * dim);
    for (int v = 0; v < vocab; v++)
        for (int d = 0; d < dim; d++)
            h_table[v * dim + d] = to_half(static_cast<float>(v * 100 + d));

    std::vector<int32_t> h_indices = {2, 0, 4};

    int32_t *d_indices;
    __half *d_table, *d_out;
    CUDA_CHECK(cudaMalloc(&d_indices, n_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_table,  vocab * dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out,    n_tokens * dim * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_indices, h_indices.data(), n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), vocab * dim * sizeof(__half), cudaMemcpyHostToDevice));

    embedding_lookup(d_indices, d_table, d_out, n_tokens, dim, vocab, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(n_tokens * dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n_tokens * dim * sizeof(__half), cudaMemcpyDeviceToHost));

    // Token 2 → row 2 of table
    for (int t = 0; t < n_tokens; t++) {
        int token = h_indices[t];
        for (int d = 0; d < dim; d++) {
            float expected = static_cast<float>(token * 100 + d);
            EXPECT_NEAR(to_float(h_out[t * dim + d]), expected, 1e-2f);
        }
    }

    CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_table)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, EmbeddingLookupOutOfRange) {
    // Out-of-range indices should be clamped to 0
    constexpr int n_tokens = 2, dim = 4, vocab = 5;
    std::vector<__half> h_table(vocab * dim);
    for (int v = 0; v < vocab; v++)
        for (int d = 0; d < dim; d++)
            h_table[v * dim + d] = to_half(static_cast<float>(v * 10 + d));

    std::vector<int32_t> h_indices = {999, -5};  // both out of range

    int32_t *d_indices;
    __half *d_table, *d_out;
    CUDA_CHECK(cudaMalloc(&d_indices, n_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_table,  vocab * dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out,    n_tokens * dim * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_indices, h_indices.data(), n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_table, h_table.data(), vocab * dim * sizeof(__half), cudaMemcpyHostToDevice));

    embedding_lookup(d_indices, d_table, d_out, n_tokens, dim, vocab, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(n_tokens * dim);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n_tokens * dim * sizeof(__half), cudaMemcpyDeviceToHost));

    // Should get row 0 (token 0 clamped)
    for (int d = 0; d < dim; d++) {
        EXPECT_NEAR(to_float(h_out[0 * dim + d]), static_cast<float>(d), 1e-2f);
        EXPECT_NEAR(to_float(h_out[1 * dim + d]), static_cast<float>(d), 1e-2f);
    }

    CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_table)); CUDA_CHECK(cudaFree(d_out));
}

// ── Snake activation ────────────────────────────────────────────────────────
TEST_F(KernelTest, SnakeBasic) {
    constexpr int N = 16;
    float alpha = 1.0f;
    std::vector<__half> h_x(N);
    for (int i = 0; i < N; i++) h_x[i] = to_half(0.1f * (i + 1));

    __half *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x,   N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(__half), cudaMemcpyHostToDevice));

    snake_forward(d_x, d_out, N, alpha, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(__half), cudaMemcpyDeviceToHost));

    // snake(x, a) = x + (1/a) * sin^2(a * x)
    for (int i = 0; i < N; i++) {
        float x = 0.1f * (i + 1);
        float expected = x + (1.0f / alpha) * std::sin(alpha * x) * std::sin(alpha * x);
        EXPECT_NEAR(to_float(h_out[i]), expected, 1e-2f);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, SnakeChannelsUsesPerChannelAlpha) {
    constexpr int B = 1, C = 3, L = 4;
    std::vector<float> vals = {
        -0.5f, 0.0f, 0.5f, 1.0f,
        -1.0f, 0.25f, 0.75f, 1.25f,
        -0.25f, 0.5f, 1.0f, 1.5f,
    };
    std::vector<__half> h_x(B * C * L);
    for (int i = 0; i < B * C * L; ++i) h_x[i] = to_half(vals[i]);
    std::vector<__half> h_alpha = {to_half(0.5f), to_half(1.0f), to_half(2.0f)};

    __half *d_x, *d_alpha, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, B * C * L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_alpha, C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, B * C * L * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * C * L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alpha, h_alpha.data(), C * sizeof(__half), cudaMemcpyHostToDevice));

    snake_forward_channels(d_x, d_out, d_alpha, B, C, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(B * C * L);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, B * C * L * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < B * C * L; ++i) {
        int c = (i / L) % C;
        float a = to_float(h_alpha[c]);
        float expected = vals[i] + std::sin(a * vals[i]) * std::sin(a * vals[i]) / a;
        EXPECT_NEAR(to_float(h_out[i]), expected, 2e-3f);
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_alpha)); CUDA_CHECK(cudaFree(d_out));
}

// ── Float32 to Float16 cast ─────────────────────────────────────────────────
TEST_F(KernelTest, F32ToF16Cast) {
    constexpr int N = 8;
    std::vector<float> h_src = {0.f, 1.f, -1.f, 0.5f, 2.f, -3.5f, 100.f, -0.125f};

    float *d_src;
    __half *d_dst;
    CUDA_CHECK(cudaMalloc(&d_src, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst, N * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), N * sizeof(float), cudaMemcpyHostToDevice));

    f32_to_f16_cast(d_src, d_dst, N, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, N * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int i = 0; i < N; i++)
        EXPECT_NEAR(to_float(h_out[i]), h_src[i], 1e-2f);

    CUDA_CHECK(cudaFree(d_src)); CUDA_CHECK(cudaFree(d_dst));
}

// ── Transpose FP16 ──────────────────────────────────────────────────────────
TEST_F(KernelTest, TransposeFp16) {
    constexpr int rows = 4, cols = 3;
    std::vector<__half> h_in(rows * cols);
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            h_in[r * cols + c] = to_half(static_cast<float>(r * 10 + c));

    __half *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  rows * cols * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, rows * cols * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), rows * cols * sizeof(__half), cudaMemcpyHostToDevice));

    transpose_fp16(d_in, d_out, rows, cols, cols, rows, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(rows * cols);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, rows * cols * sizeof(__half), cudaMemcpyDeviceToHost));

    // Output is [cols, rows], so h_out[c * ld_out + r] = h_in[r * ld_in + c]
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            EXPECT_NEAR(to_float(h_out[c * rows + r]), to_float(h_in[r * cols + c]), 1e-2f);

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, LeftPadTimeFp16PreservesRowsAndZerosPadding) {
    constexpr int B = 2, C = 2, L = 3, left = 2, right = 1;
    constexpr int outL = L + left + right;
    std::vector<__half> h_x(B * C * L);
    for (int i = 0; i < B * C * L; ++i) h_x[i] = to_half(static_cast<float>(i + 1));

    __half *d_x, *d_out;
    CUDA_CHECK(cudaMalloc(&d_x, B * C * L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out, B * C * outL * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * C * L * sizeof(__half), cudaMemcpyHostToDevice));

    left_pad_time_fp16(d_x, d_out, B, C, L, left, right, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(B * C * outL);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, B * C * outL * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int row = 0; row < B * C; ++row) {
        for (int t = 0; t < outL; ++t) {
            float expected = 0.0f;
            if (t >= left && t < left + L) expected = to_float(h_x[row * L + (t - left)]);
            EXPECT_NEAR(to_float(h_out[row * outL + t]), expected, 1e-3f);
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_out));
}

TEST_F(KernelTest, Conv1dCin1MatchesReference) {
    constexpr int B = 1, Cout = 2, L = 4, k = 3, paddedL = 6;
    std::vector<__half> h_x = {
        to_half(0.0f), to_half(0.0f), to_half(1.0f),
        to_half(2.0f), to_half(3.0f), to_half(4.0f),
    };
    std::vector<__half> h_w = {
        to_half(1.0f), to_half(0.0f), to_half(-1.0f),
        to_half(0.5f), to_half(1.0f), to_half(0.5f),
    };
    std::vector<__half> h_b = {to_half(0.25f), to_half(-0.5f)};

    __half *d_x, *d_w, *d_b, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, B * paddedL * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, Cout * k * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, Cout * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y, B * Cout * L * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * paddedL * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), Cout * k * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), Cout * sizeof(__half), cudaMemcpyHostToDevice));

    conv1d_cin1_fp16(d_x, d_w, d_b, d_y, B, Cout, L, k, paddedL, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_y(B * Cout * L);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, B * Cout * L * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int c = 0; c < Cout; ++c) {
        for (int t = 0; t < L; ++t) {
            float expected = to_float(h_b[c]);
            for (int i = 0; i < k; ++i)
                expected += to_float(h_w[c * k + i]) * to_float(h_x[t + i]);
            EXPECT_NEAR(to_float(h_y[c * L + t]), expected, 2e-3f);
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_y));
}

TEST_F(KernelTest, StridedConv1dMatchesReferenceWithDilation) {
    constexpr int B = 1, Cin = 2, Cout = 2, L = 3, outL = 3, k = 2, stride = 2, dilation = 2, paddedL = 7;
    std::vector<__half> h_x(B * Cin * paddedL);
    for (int i = 0; i < static_cast<int>(h_x.size()); ++i)
        h_x[i] = to_half(static_cast<float>(i - 3) * 0.25f);
    std::vector<__half> h_w = {
        to_half(1.0f), to_half(-0.5f),
        to_half(0.25f), to_half(0.75f),
        to_half(-1.0f), to_half(0.5f),
        to_half(0.5f), to_half(1.0f),
    };
    std::vector<__half> h_b = {to_half(0.1f), to_half(-0.2f)};

    __half *d_x, *d_w, *d_b, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, B * Cin * paddedL * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, Cout * Cin * k * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, Cout * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_y, B * Cout * outL * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * Cin * paddedL * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), Cout * Cin * k * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), Cout * sizeof(__half), cudaMemcpyHostToDevice));

    strided_conv1d_fp16(d_x, d_w, d_b, d_y, B, Cin, Cout, L, outL, k, stride, dilation, paddedL, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_y(B * Cout * outL);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, B * Cout * outL * sizeof(__half), cudaMemcpyDeviceToHost));

    for (int c = 0; c < Cout; ++c) {
        for (int t = 0; t < outL; ++t) {
            float expected = to_float(h_b[c]);
            for (int ci = 0; ci < Cin; ++ci) {
                for (int i = 0; i < k; ++i) {
                    int x_idx = ci * paddedL + t * stride + i * dilation;
                    int w_idx = (c * Cin + ci) * k + i;
                    expected += to_float(h_w[w_idx]) * to_float(h_x[x_idx]);
                }
            }
            EXPECT_NEAR(to_float(h_y[c * outL + t]), expected, 2e-3f);
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_y));
}

// ── RVQ lookup decode ───────────────────────────────────────────────────────
TEST_F(KernelTest, RvqLookupDecode) {
    constexpr int B = 1, N = 2, T = 2, cb_size = 4, dim = 3;
    // codes [B, N, T] = [1, 2, 2]
    std::vector<int32_t> h_codes = {0, 1, 2, 3};  // cb0: [0,1]; cb1: [2,3]
    // embeddings [N, cb_size, dim] = [2, 4, 3]
    std::vector<__half> h_emb(N * cb_size * dim);
    for (int n = 0; n < N; n++)
        for (int c = 0; c < cb_size; c++)
            for (int d = 0; d < dim; d++)
                h_emb[(n * cb_size + c) * dim + d] =
                    to_half(static_cast<float>(n * 100 + c * 10 + d));

    int32_t *d_codes;
    __half *d_emb, *d_latents;
    CUDA_CHECK(cudaMalloc(&d_codes,   B * N * T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_emb,     N * cb_size * dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_latents, B * dim * T * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), B * N * T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_emb, h_emb.data(), N * cb_size * dim * sizeof(__half), cudaMemcpyHostToDevice));

    rvq_lookup_decode(d_codes, d_emb, d_latents, B, N, cb_size, T, dim, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(B * dim * T);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_latents, B * dim * T * sizeof(__half), cudaMemcpyDeviceToHost));

    // Manual check for (b=0, t=0, d=0):
    //   sum = emb[0*4+0 + 0*dim] + emb[1*4+2 + 0*dim]
    //       = emb[0,D=0] + emb[6,D=0] ... layout = [N, cb_size, dim]
    // Actually emb[n*cb_size*dim + c*dim + d]
    // n=0, c=0: 0*100+0*10+0 = 0
    // n=1, c=2: 1*100+2*10+0 = 120
    // sum = 0 + 120 = 120
    for (int t = 0; t < T; t++) {
        for (int d = 0; d < dim; d++) {
            float expected = 0;
            for (int n = 0; n < N; n++) {
                int code = h_codes[(0 * N + n) * T + t];  // [b*N*T + n*T + t]
                expected += static_cast<float>(n * 100 + code * 10 + d);
            }
            float got = to_float(h_out[(0 * dim + d) * T + t]);
            EXPECT_NEAR(got, expected, 1e-2f);
        }
    }

    CUDA_CHECK(cudaFree(d_codes)); CUDA_CHECK(cudaFree(d_emb)); CUDA_CHECK(cudaFree(d_latents));
}

// ── RVQ step per codebook ───────────────────────────────────────────────────
TEST_F(KernelTest, RvqStepPerCodebook) {
    constexpr int B = 1, T = 2, cb_size = 4, D = 3, L = 5;
    // codes_bt [B, T] = [1, 2]
    std::vector<int32_t> h_codes = {0, 3};
    // codebook [cb_size, D] = [4, 3]
    std::vector<__half> h_cb(cb_size * D);
    for (int c = 0; c < cb_size; c++)
        for (int d = 0; d < D; d++)
            h_cb[c * D + d] = to_half(static_cast<float>(c * 10 + d));
    // out_proj_w [L, D] = [5, 3]
    std::vector<__half> h_w(L * D);
    for (int l = 0; l < L; l++)
        for (int d = 0; d < D; d++)
            h_w[l * D + d] = to_half(static_cast<float>(l + d));
    // out_proj_b [L] = [5]
    std::vector<__half> h_b(L);
    for (int l = 0; l < L; l++) h_b[l] = to_half(static_cast<float>(l));

    int32_t *d_codes;
    __half *d_cb, *d_w, *d_b;
    float *d_latent;
    CUDA_CHECK(cudaMalloc(&d_codes,  B * T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cb,     cb_size * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w,      L * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b,      L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_latent, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), B * T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), cb_size * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), L * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_latent, 0, B * L * T * sizeof(float)));

    rvq_step_per_codebook(d_codes, d_cb, d_w, d_b, d_latent, B, T, cb_size, D, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> h_out(B * L * T);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_latent, B * L * T * sizeof(float), cudaMemcpyDeviceToHost));

    // For each (b,t,l): out = bias[l] + sum_d(w[l,d] * emb[code[t], d])
    for (int t = 0; t < T; t++) {
        int code = h_codes[t];
        for (int l = 0; l < L; l++) {
            float expected = static_cast<float>(l);  // bias
            for (int d = 0; d < D; d++) {
                expected += static_cast<float>(l + d) * static_cast<float>(code * 10 + d);
            }
            float got = h_out[(0 * L + l) * T + t];
            EXPECT_NEAR(got, expected, 1e-1f);
        }
    }

    CUDA_CHECK(cudaFree(d_codes)); CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_latent));
}

TEST_F(KernelTest, RvqStepClampsHighCodeToLastEntry) {
    constexpr int B = 1, T = 1, cb_size = 4, D = 2, L = 2;
    std::vector<int32_t> h_codes = {99};
    std::vector<__half> h_cb = {
        to_half(0.0f), to_half(0.0f),
        to_half(1.0f), to_half(1.0f),
        to_half(2.0f), to_half(2.0f),
        to_half(3.0f), to_half(4.0f),
    };
    std::vector<__half> h_w = {
        to_half(1.0f), to_half(0.0f),
        to_half(0.0f), to_half(1.0f),
    };
    std::vector<__half> h_b(L, to_half(0.0f));

    int32_t* d_codes;
    __half *d_cb, *d_w, *d_b;
    float* d_latent;
    CUDA_CHECK(cudaMalloc(&d_codes, B * T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cb, cb_size * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, L * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_latent, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_codes, h_codes.data(), B * T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), cb_size * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), L * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_latent, 0, B * L * T * sizeof(float)));

    rvq_step_per_codebook(d_codes, d_cb, d_w, d_b, d_latent, B, T, cb_size, D, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> h_out(B * L * T);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_latent, B * L * T * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_NEAR(h_out[0], 3.0f, 1e-3f);
    EXPECT_NEAR(h_out[1], 4.0f, 1e-3f);

    CUDA_CHECK(cudaFree(d_codes)); CUDA_CHECK(cudaFree(d_cb));
    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_latent));
}

TEST_F(KernelTest, RvqStepAccumulates) {
    // Verify that multiple calls to rvq_step_per_codebook accumulate correctly
    constexpr int B = 1, T = 1, cb_size = 3, D = 2, L = 2;
    std::vector<int32_t> h_codes0 = {0};
    std::vector<int32_t> h_codes1 = {2};
    std::vector<__half> h_cb(cb_size * D);
    for (int c = 0; c < cb_size; c++)
        for (int d = 0; d < D; d++)
            h_cb[c * D + d] = to_half(static_cast<float>(c + d));
    std::vector<__half> h_w(L * D, to_half(1.0f));
    std::vector<__half> h_b(L, to_half(0.0f));

    int32_t *d_c0, *d_c1;
    __half *d_cb, *d_w, *d_b;
    float *d_latent;
    CUDA_CHECK(cudaMalloc(&d_c0, B * T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_c1, B * T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cb, cb_size * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, L * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b, L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_latent, B * L * T * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_c0, h_codes0.data(), B * T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_c1, h_codes1.data(), B * T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), cb_size * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), L * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_latent, 0, B * L * T * sizeof(float)));

    // Two steps, different codebooks
    rvq_step_per_codebook(d_c0, d_cb, d_w, d_b, d_latent, B, T, cb_size, D, L, stream_);
    rvq_step_per_codebook(d_c1, d_cb, d_w, d_b, d_latent, B, T, cb_size, D, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<float> h_out(B * L * T);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_latent, B * L * T * sizeof(float), cudaMemcpyDeviceToHost));

    // step 0: code=0, emb=[0,1]; step 1: code=2, emb=[2,3]; sum=[2,4]
    // w=[1,1], so dot = 2+4 = 6 per output channel
    for (int l = 0; l < L; l++)
        EXPECT_NEAR(h_out[l], 6.0f, 1e-1f);

    CUDA_CHECK(cudaFree(d_c0)); CUDA_CHECK(cudaFree(d_c1));
    CUDA_CHECK(cudaFree(d_cb)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_latent));
}

TEST_F(KernelTest, RvqEncodeStepUsesProjectionBiases) {
    constexpr int B = 1, T = 1, cb_size = 3, D = 2, L = 2;

    std::vector<float> h_residual = {3.0f, 4.0f};  // [B,L,T]
    std::vector<__half> h_in_w(D * L, to_half(0.0f));
    std::vector<__half> h_in_b = {to_half(1.0f), to_half(0.0f)};
    std::vector<__half> h_cb = {
        to_half(0.0f),  to_half(1.0f),
        to_half(1.0f),  to_half(0.0f),
        to_half(-1.0f), to_half(0.0f),
    };
    std::vector<__half> h_out_w = {
        to_half(1.0f), to_half(0.0f),
        to_half(0.0f), to_half(1.0f),
    };
    std::vector<__half> h_out_b = {to_half(0.25f), to_half(-0.5f)};

    float *d_residual, *d_residual_out;
    __half *d_in_w, *d_in_b, *d_cb, *d_out_w, *d_out_b;
    int32_t* d_codes;
    CUDA_CHECK(cudaMalloc(&d_residual, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_residual_out, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_in_w, D * L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_in_b, D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_cb, cb_size * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_w, L * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_b, L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_codes, B * T * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_residual, h_residual.data(), B * L * T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_w, h_in_w.data(), D * L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_b, h_in_b.data(), D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), cb_size * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_w, h_out_w.data(), L * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_b, h_out_b.data(), L * sizeof(__half), cudaMemcpyHostToDevice));

    rvq_encode_step(d_residual, d_in_w, d_in_b, d_cb, d_out_w, d_out_b,
                    d_codes, d_residual_out, B, T, cb_size, D, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    int32_t h_code = -1;
    std::vector<float> h_out(B * L * T);
    CUDA_CHECK(cudaMemcpy(&h_code, d_codes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_residual_out, B * L * T * sizeof(float), cudaMemcpyDeviceToHost));

    EXPECT_EQ(h_code, 1);
    EXPECT_NEAR(h_out[0], 1.75f, 1e-3f);  // 3 - (1 + 0.25)
    EXPECT_NEAR(h_out[1], 4.5f, 1e-3f);   // 4 - (0 - 0.5)

    CUDA_CHECK(cudaFree(d_residual)); CUDA_CHECK(cudaFree(d_residual_out));
    CUDA_CHECK(cudaFree(d_in_w)); CUDA_CHECK(cudaFree(d_in_b));
    CUDA_CHECK(cudaFree(d_cb)); CUDA_CHECK(cudaFree(d_out_w));
    CUDA_CHECK(cudaFree(d_out_b)); CUDA_CHECK(cudaFree(d_codes));
}

TEST_F(KernelTest, RvqEncodeStepUsesNormalizedNearestNeighbor) {
    constexpr int B = 1, T = 1, cb_size = 3, D = 2, L = 2;

    std::vector<float> h_residual = {1.0f, 0.0f};  // [B,L,T]
    std::vector<__half> h_in_w = {
        to_half(1.0f), to_half(0.0f),
        to_half(0.0f), to_half(1.0f),
    };
    std::vector<__half> h_in_b(D, to_half(0.0f));
    std::vector<__half> h_cb = {
        to_half(10.0f), to_half(0.0f),
        to_half(0.9f),  to_half(0.4f),
        to_half(0.0f),  to_half(1.0f),
    };
    std::vector<__half> h_out_w = {
        to_half(1.0f), to_half(0.0f),
        to_half(0.0f), to_half(1.0f),
    };
    std::vector<__half> h_out_b(L, to_half(0.0f));

    float *d_residual, *d_residual_out;
    __half *d_in_w, *d_in_b, *d_cb, *d_out_w, *d_out_b;
    int32_t* d_codes;
    CUDA_CHECK(cudaMalloc(&d_residual, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_residual_out, B * L * T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_in_w, D * L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_in_b, D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_cb, cb_size * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_w, L * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out_b, L * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_codes, B * T * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_residual, h_residual.data(), B * L * T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_w, h_in_w.data(), D * L * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_b, h_in_b.data(), D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cb, h_cb.data(), cb_size * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_w, h_out_w.data(), L * D * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_b, h_out_b.data(), L * sizeof(__half), cudaMemcpyHostToDevice));

    rvq_encode_step(d_residual, d_in_w, d_in_b, d_cb, d_out_w, d_out_b,
                    d_codes, d_residual_out, B, T, cb_size, D, L, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    int32_t h_code = -1;
    std::vector<float> h_out(B * L * T);
    CUDA_CHECK(cudaMemcpy(&h_code, d_codes, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_residual_out, B * L * T * sizeof(float), cudaMemcpyDeviceToHost));

    EXPECT_EQ(h_code, 0);
    EXPECT_NEAR(h_out[0], -9.0f, 1e-3f);
    EXPECT_NEAR(h_out[1], 0.0f, 1e-3f);

    CUDA_CHECK(cudaFree(d_residual)); CUDA_CHECK(cudaFree(d_residual_out));
    CUDA_CHECK(cudaFree(d_in_w)); CUDA_CHECK(cudaFree(d_in_b));
    CUDA_CHECK(cudaFree(d_cb)); CUDA_CHECK(cudaFree(d_out_w));
    CUDA_CHECK(cudaFree(d_out_b)); CUDA_CHECK(cudaFree(d_codes));
}

// ── Sampling ────────────────────────────────────────────────────────────────
TEST_F(KernelTest, SamplingTopK) {
    // With temperature=1, top_p=1, top_k=1, seed=fixed: should pick argmax
    constexpr int B = 2, V = 8;
    std::vector<__half> h_logits(B * V);
    for (int i = 0; i < V; i++) {
        h_logits[0 * V + i] = to_half(static_cast<float>(i));      // max = 7
        h_logits[1 * V + i] = to_half(static_cast<float>(V - i));  // max = 8 (index 0)
    }

    __half *d_logits;
    int32_t *d_tokens;
    CUDA_CHECK(cudaMalloc(&d_logits, B * V * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tokens, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), B * V * sizeof(__half), cudaMemcpyHostToDevice));

    sample_top_k_top_p(d_logits, d_tokens, B, V, 1.0f, 1.0f, 1, 42, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<int32_t> h_tokens(B);
    CUDA_CHECK(cudaMemcpy(h_tokens.data(), d_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Batch 0: max is index 7; Batch 1: max is index 0
    EXPECT_EQ(h_tokens[0], 7);
    EXPECT_EQ(h_tokens[1], 0);

    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_tokens));
}

TEST_F(KernelTest, SamplingWithTemperature) {
    // Very high temperature → uniform-ish distribution
    // Very low temperature → deterministic argmax
    constexpr int B = 1, V = 4;
    std::vector<__half> h_logits = {to_half(0.f), to_half(100.f), to_half(0.f), to_half(0.f)};

    __half *d_logits;
    int32_t *d_tokens;
    CUDA_CHECK(cudaMalloc(&d_logits, B * V * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tokens, B * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), B * V * sizeof(__half), cudaMemcpyHostToDevice));

    // Temperature near zero → pick max (index 1)
    sample_top_k_top_p(d_logits, d_tokens, B, V, 0.01f, 1.0f, 4, 42, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    int32_t token;
    CUDA_CHECK(cudaMemcpy(&token, d_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
    EXPECT_EQ(token, 1);

    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_tokens));
}

// ── Top-k sampling: exact-output and speed ──────────────────────────────────
// Token ids produced for fixed inputs and seeds. Equal logits are common in
// FP16, so the cases below also pin down which of the tied tokens wins.
static std::vector<int32_t> run_sampling_cases() {
    constexpr int kVocab = 4096, kTotal = 4300, kStart = 100, kEos = 5, kSeeds = 6;
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    __half* d_logits;
    int32_t* d_tok;
    CUDA_CHECK(cudaMalloc(&d_logits, 2 * kTotal * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tok, 2 * sizeof(int32_t)));

    std::vector<int32_t> result;
    for (int pattern = 0; pattern < 4; ++pattern) {
        std::vector<__half> h(2 * kTotal);
        std::mt19937 gen(1234 + pattern);
        for (int i = 0; i < 2 * kTotal; ++i) {
            const uint32_t r = gen();
            float v = 0.0f;
            if (pattern == 0) v = (static_cast<int>(r % 20000) - 10000) / 1000.0f;
            if (pattern == 1) v = static_cast<float>(static_cast<int>(r % 3) - 1);  // heavy ties
            if (pattern == 2) v = (r % 1500 == 0) ? (r % 7) * 0.5f : -INFINITY;     // few finite
            if (pattern == 3) v = (r % 2) ? 0.0f : -0.0f;                           // signed zeros
            h[i] = to_half(v);
        }
        CUDA_CHECK(cudaMemcpy(d_logits, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice));
        auto collect = [&](int n) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t t[2];
            CUDA_CHECK(cudaMemcpy(t, d_tok, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
            result.insert(result.end(), t, t + n);
        };
        for (int seed = 0; seed < kSeeds; ++seed) {
            sample_top_k_top_p_range(d_logits, d_tok, 2, kTotal, kStart, kVocab,
                                     0.8f, 0.9f, 50, 1000 + seed, stream);
            collect(2);
            sample_top_k_top_p_range(d_logits, d_tok, 1, kTotal, 0, kVocab,
                                     1.0f, 1.0f, 7, 2000 + seed, stream);
            collect(1);
            sample_top_k_top_p_semantic_eos(d_logits, d_tok, 2, kTotal, kStart, kVocab, kEos,
                                            1.0f, 1.0f, 50, 3000 + seed, stream);
            collect(2);
            sample_top_k_top_p_semantic_eos_compact(d_logits, d_tok, 1, kStart, kVocab, kEos,
                                                    0.7f, 0.95f, 30, 4000 + seed, stream);
            collect(1);
        }
    }
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return result;
}

TEST_F(KernelTest, TopKSamplingOutputIsUnchanged) {
    const std::vector<int32_t> expected = {
        3405, 1090, 3251, 1755, 3035, 528, 3637, 2013, 4064, 3405, 1623, 528,
        2759, 1022, 3312, 2861, 1623, 144, 3251, 4173, 437, 659, 4172, 2248,
        3937, 406, 3312, 400, 3973, 1250, 437, 967, 437, 532, 3035, 2650,
        196, 4036, 3584, 884, 3364, 3364, 3444, 1796, 2304, 2564, 3108, 2852,
        2884, 3684, 1408, 2308, 3108, 4068, 932, 1860, 2048, 2308, 3060, 1572,
        1268, 612, 1408, 2740, 2884, 1796, 612, 676, 1536, 1268, 3364, 1796,
        2516, 3597, 2516, 2516, 3597, 2616, 1055, 3597, 2516, 2516, 3597, 2616,
        2516, 629, 1055, 2516, 3597, 2616, 2516, 3597, 2516, 2516, 3067, 2616,
        1055, 629, 1055, 1932, 3067, 1155, 2516, 629, 2516, 1055, 3597, 1155,
        1508, 1444, 768, 3812, 996, 3684, 1444, 3556, 512, 996, 740, 3428,
        3556, 1124, 1280, 740, 740, 2148, 1124, 2212, 256, 740, 292, 3172,
        2212, 100, 1280, 292, 2212, 2276, 100, 2404, 0, 2212, 996, 2276,
    };
    const auto actual = run_sampling_cases();
    if (std::getenv("FISH_PRINT_GOLDEN")) {
        for (size_t i = 0; i < actual.size(); ++i)
            printf("%d,%s", actual[i], (i % 12 == 11) ? "\n" : " ");
        printf("\n");
    }
    EXPECT_EQ(actual, expected);
}

// Average GPU time of one launch, in microseconds.
template <typename Launch>
static float average_gpu_us(cudaStream_t stream, int iterations, Launch launch) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < 5; ++i) launch(i);  // warm-up
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) launch(i);
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms * 1000.0f / iterations;
}

TEST_F(KernelTest, TopKSamplingCodebookIsFast) {
    constexpr int kVocab = 4096;
    std::vector<__half> h(kVocab);
    for (int i = 0; i < kVocab; ++i) h[i] = to_half(std::sin(i * 0.37f) * 8.0f);
    __half* d_logits;
    int32_t* d_tok;
    CUDA_CHECK(cudaMalloc(&d_logits, kVocab * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tok, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_logits, h.data(), kVocab * sizeof(__half), cudaMemcpyHostToDevice));
    const float us = average_gpu_us(stream_, 200, [&](int i) {
        sample_top_k_top_p_range(d_logits, d_tok, 1, kVocab, 0, kVocab,
                                 0.8f, 0.9f, 50, 42 + i, stream_);
    });
    printf("  top-50 of 4096: %.1f us\n", us);
    EXPECT_LT(us, 120.0f);
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_tok));
}

// ── Paged attention (decode) ────────────────────────────────────────────────
struct PagedCase {
    int B, n_q, n_kv, D, layers, layer, max_blocks;
    std::vector<int> seq_lens;
    std::vector<__half> q, k, v;
    std::vector<int32_t> block_table;

    PagedCase(int batch, int q_heads, int kv_heads, int dim, std::vector<int> lens)
        : B(batch), n_q(q_heads), n_kv(kv_heads), D(dim), layers(3), layer(1),
          max_blocks(0), seq_lens(std::move(lens)) {
        for (int len : seq_lens) max_blocks = std::max(max_blocks, (len + 15) / 16);
        max_blocks = std::max(max_blocks, 1);
        const int n_blocks = B * max_blocks;
        std::mt19937 gen(7);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        q.resize(static_cast<size_t>(B) * n_q * D);
        k.resize(static_cast<size_t>(n_blocks) * layers * n_kv * 16 * D);
        v.resize(k.size());
        for (auto& x : q) x = to_half(dist(gen) * 1.5f);
        for (auto& x : k) x = to_half(dist(gen) * 1.5f);
        for (auto& x : v) x = to_half(dist(gen));
        block_table.resize(n_blocks);
        std::iota(block_table.begin(), block_table.end(), 0);
        std::shuffle(block_table.begin(), block_table.end(), gen);  // paged, not contiguous
    }

    std::vector<float> reference() const {
        std::vector<float> out(q.size(), 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < n_q; ++h) {
                const int len = seq_lens[b];
                if (len <= 0) continue;
                const int kv = h * n_kv / n_q;
                std::vector<double> score(len);
                std::vector<size_t> base(len);
                double mx = -1e30;
                for (int t = 0; t < len; ++t) {
                    const int phys = block_table[b * max_blocks + t / 16];
                    base[t] = (((static_cast<size_t>(phys) * layers + layer) * n_kv + kv) * 16 + t % 16) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(to_float(q[(b * n_q + h) * D + d])) * to_float(k[base[t] + d]);
                    score[t] = dot / std::sqrt(static_cast<double>(D));
                    mx = std::max(mx, score[t]);
                }
                double sum = 0.0;
                for (auto& x : score) { x = std::exp(x - mx); sum += x; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int t = 0; t < len; ++t) acc += score[t] * to_float(v[base[t] + d]);
                    out[(b * n_q + h) * D + d] = static_cast<float>(acc / sum);
                }
            }
        }
        return out;
    }
};

struct PagedDevice {
    __half *q, *k, *v, *out;
    int32_t *table, *lens;
    explicit PagedDevice(const PagedCase& c) {
        auto upload = [](auto*& d, const auto& h) {
            CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(h[0])));
            CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(h[0]), cudaMemcpyHostToDevice));
        };
        upload(q, c.q); upload(k, c.k); upload(v, c.v);
        upload(table, c.block_table); upload(lens, c.seq_lens);
        CUDA_CHECK(cudaMalloc(&out, c.q.size() * sizeof(__half)));
        CUDA_CHECK(cudaMemset(out, 0xff, c.q.size() * sizeof(__half)));
    }
    ~PagedDevice() {
        cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(out); cudaFree(table); cudaFree(lens);
    }
    void run(const PagedCase& c, cudaStream_t stream) const {
        paged_attention_decode(q, k, v, table, lens, out, c.B, c.n_q, c.D, c.max_blocks,
                               1.0f / std::sqrt(static_cast<float>(c.D)), c.layer, c.layers,
                               c.n_kv, stream);
    }
};

TEST_F(KernelTest, PagedAttentionMatchesReference) {
    const std::vector<PagedCase> cases = {
        {1, 8, 2, 128, {1}},      {1, 8, 2, 128, {5}},    {1, 8, 2, 128, {16}},
        {1, 8, 2, 128, {17}},     {1, 32, 8, 128, {100}}, {1, 32, 8, 128, {513}},
        {2, 4, 4, 64, {300, 37}}, {2, 4, 1, 32, {0, 45}},
    };
    for (const auto& c : cases) {
        PagedDevice d(c);
        d.run(c, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<__half> out(c.q.size());
        CUDA_CHECK(cudaMemcpy(out.data(), d.out, out.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        const auto ref = c.reference();
        float worst = 0.0f;
        for (size_t i = 0; i < out.size(); ++i) {
            const float err = std::abs(to_float(out[i]) - ref[i]);
            worst = std::isnan(err) ? INFINITY : std::max(worst, err);
        }
        EXPECT_LT(worst, 2e-3f) << "B=" << c.B << " heads=" << c.n_q << " len=" << c.seq_lens[0];
    }
}

TEST_F(KernelTest, PagedAttentionLongSequenceIsFast) {
    const PagedCase c(1, 32, 8, 128, {512});
    PagedDevice d(c);
    const float us = average_gpu_us(stream_, 100, [&](int) { d.run(c, stream_); });
    printf("  paged attention, 32 heads x 512 tokens: %.1f us\n", us);
    EXPECT_LT(us, 80.0f);
}

TEST_F(KernelTest, PagedPrefillAttentionSeesCacheAndEarlierQueries) {
    constexpr int H = 6, KV = 2, D = 64, LAYERS = 3, LAYER = 2, BLOCKS = 6, M = 23;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::vector<int32_t> table = {4, 1, 5, 0, 3, 2};
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<__half> q(static_cast<size_t>(H) * M * D);
    std::vector<__half> k(static_cast<size_t>(BLOCKS) * LAYERS * KV * 16 * D), v(k.size());
    for (auto& x : q) x = to_half(dist(gen) * 1.5f);
    for (auto& x : k) x = to_half(dist(gen) * 1.5f);
    for (auto& x : v) x = to_half(dist(gen));
    DeviceBuffer<__half> dq(q.size()), dk(k.size()), dv(v.size()), dout(q.size());
    DeviceBuffer<int32_t> dt(BLOCKS);
    CUDA_CHECK(cudaMemcpy(dq.get(), q.data(), q.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.get(), k.data(), k.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.get(), v.data(), v.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dt.get(), table.data(), BLOCKS * sizeof(int32_t), cudaMemcpyHostToDevice));

    for (const int start : {0, 16, 64}) {
        paged_attention_prefill(dq.get(), dk.get(), dv.get(), dt.get(), dout.get(), H, M, D,
                                start, scale, LAYER, LAYERS, KV, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        std::vector<__half> out(q.size());
        CUDA_CHECK(cudaMemcpy(out.data(), dout.get(), out.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int h = 0; h < H; ++h) {
            const int kh = h * KV / H;
            for (int m = 0; m < M; ++m) {
                const int len = start + m + 1;  // causal: cache plus queries up to this one
                auto base = [&](int t) {
                    return (((static_cast<size_t>(table[t / 16]) * LAYERS + LAYER) * KV + kh) * 16
                            + t % 16) * D;
                };
                std::vector<double> score(len);
                double mx = -1e300;
                for (int t = 0; t < len; ++t) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += static_cast<double>(to_float(q[(static_cast<size_t>(h) * M + m) * D + d]))
                             * to_float(k[base(t) + d]);
                    score[t] = dot * scale;
                    mx = std::max(mx, score[t]);
                }
                double sum = 0;
                for (double& x : score) { x = std::exp(x - mx); sum += x; }
                for (int d = 0; d < D; ++d) {
                    double acc = 0;
                    for (int t = 0; t < len; ++t) acc += score[t] * to_float(v[base(t) + d]);
                    ASSERT_NEAR(to_float(out[(static_cast<size_t>(h) * M + m) * D + d]), acc / sum, 3e-3)
                        << "start=" << start << " head=" << h << " query=" << m;
                }
            }
        }
    }
}

// ── Paged KV cache write ────────────────────────────────────────────────────
TEST_F(KernelTest, PagedKvWritePlacesTokensInTheirBlocks) {
    constexpr int KV = 3, D = 8, LAYERS = 2, LAYER = 1, MAX_BLOCKS = 4, BS = 16;
    constexpr int PHYS = 6;
    // Logical block 2 is unmapped (-1): its tokens must not be written.
    const std::vector<int32_t> table = {4, 1, -1, 5};
    const size_t cache_n = static_cast<size_t>(PHYS) * LAYERS * KV * BS * D;

    struct Range { int start, T; };
    for (const Range r : {Range{0, 1}, Range{17, 1}, Range{0, 40}, Range{10, 45}, Range{60, 8}}) {
        const size_t n = static_cast<size_t>(KV) * r.T * D;
        std::vector<__half> k(n), v(n), cache(cache_n, to_half(-7.0f));
        for (size_t i = 0; i < n; ++i) {
            k[i] = to_half(static_cast<float>(i % 1000));
            v[i] = to_half(static_cast<float>(i % 1000) + 1000.0f);
        }
        __half *dk, *dv, *dkc, *dvc;
        int32_t* dt;
        CUDA_CHECK(cudaMalloc(&dk, n * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dv, n * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dkc, cache_n * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dvc, cache_n * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dt, table.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dk, k.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, v.data(), n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dkc, cache.data(), cache_n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvc, cache.data(), cache_n * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dt, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        paged_kv_write(dk, dv, dkc, dvc, dt, MAX_BLOCKS, r.start, r.T, KV, D, LAYER, LAYERS, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        std::vector<__half> expect_k = cache, expect_v = cache;
        for (int h = 0; h < KV; ++h) {
            for (int t = 0; t < r.T; ++t) {
                const int pos = r.start + t;
                if (pos / BS >= MAX_BLOCKS || table[pos / BS] < 0) continue;
                const size_t dst = (((static_cast<size_t>(table[pos / BS]) * LAYERS + LAYER) * KV + h) * BS
                                    + pos % BS) * D;
                const size_t src = (static_cast<size_t>(h) * r.T + t) * D;
                for (int d = 0; d < D; ++d) {
                    expect_k[dst + d] = k[src + d];
                    expect_v[dst + d] = v[src + d];
                }
            }
        }
        std::vector<__half> got_k(cache_n), got_v(cache_n);
        CUDA_CHECK(cudaMemcpy(got_k.data(), dkc, cache_n * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_v.data(), dvc, cache_n * sizeof(__half), cudaMemcpyDeviceToHost));
        EXPECT_EQ(std::memcmp(got_k.data(), expect_k.data(), cache_n * sizeof(__half)), 0)
            << "K start=" << r.start << " T=" << r.T;
        EXPECT_EQ(std::memcmp(got_v.data(), expect_v.data(), cache_n * sizeof(__half)), 0)
            << "V start=" << r.start << " T=" << r.T;
        cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc); cudaFree(dt);
    }
}

// ── Penalized semantic sampling ─────────────────────────────────────────────
// Host reference: repetition penalty, softmax over all candidates, top-k/top-p
// filter, temperature, then inverse-CDF sampling in candidate order.
static int reference_penalized_pick(std::vector<float> logits, const std::vector<uint8_t>& seen,
                                    float penalty, float temperature, float top_p, int top_k,
                                    float r) {
    const int sz = static_cast<int>(logits.size());
    for (int i = 0; i < sz; ++i) {
        if (!seen[i]) continue;
        if (logits[i] < 0.0f) logits[i] *= penalty;
        else logits[i] /= penalty;
    }
    std::vector<int> order(sz);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    const float mx = logits[order[0]];
    float sum = 0.0f;
    for (int i = 0; i < sz; ++i) sum += std::exp(logits[order[i]] - mx);
    std::vector<char> removed(sz, 1);
    float cumsum = 0.0f;
    for (int i = 0; i < sz; ++i) {
        cumsum += std::exp(logits[order[i]] - mx) / sum;
        if (i >= std::max(top_k, 1) || (i > 0 && cumsum > top_p)) break;
        removed[order[i]] = 0;
    }
    const float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    float kept_max = -1e30f;
    for (int i = 0; i < sz; ++i) {
        logits[i] = removed[i] ? -1e30f : logits[i] * inv_temp;
        kept_max = std::max(kept_max, logits[i]);
    }
    float kept_sum = 0.0f;
    for (int i = 0; i < sz; ++i) {
        logits[i] = std::exp(logits[i] - kept_max);
        kept_sum += logits[i];
    }
    float acc = 0.0f;
    for (int i = 0; i < sz; ++i) {
        acc += logits[i] / kept_sum;
        if (r < acc) return i;
    }
    return 0;
}

// Distinct FP16 values, so that sort order among ties never matters.
static std::vector<__half> distinct_logits(int count, std::mt19937& gen) {
    std::vector<uint16_t> bits;
    for (uint16_t b = 0x3800; b < 0x4880; ++b) bits.push_back(b);  // 0.5 .. 9
    for (uint16_t b = 0xb800; b < 0xc880; ++b) bits.push_back(b);  // -0.5 .. -9
    std::shuffle(bits.begin(), bits.end(), gen);
    std::vector<__half> out(count);
    for (int i = 0; i < count; ++i) out[i] = __ushort_as_half(bits[i]);
    return out;
}

TEST_F(KernelTest, PenalizedSemanticSamplingMatchesReference) {
    constexpr int kSize = 4096, kStart = 100, kEos = 5, kVocab = 4300;
    __half* d_logits;
    int32_t* d_token;
    uint8_t* d_seen;
    CUDA_CHECK(cudaMalloc(&d_logits, kVocab * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_token, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seen, kSize + 1));

    std::mt19937 gen(99);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    int mismatches = 0, resampled = 0, trials = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const bool compact = trial % 2 == 0;
        const std::vector<__half> candidates = distinct_logits(kSize + 1, gen);
        std::vector<__half> upload(compact ? kSize + 1 : kVocab, to_half(30.0f));
        std::vector<float> ref_logits(kSize + 1);
        for (int i = 0; i <= kSize; ++i) {
            upload[compact ? i : (i == kSize ? kEos : kStart + i)] = candidates[i];
            ref_logits[i] = to_float(candidates[i]);
        }
        // Penalize many of the strongest candidates so the penalty changes picks.
        std::vector<uint8_t> seen(kSize + 1, 0);
        for (int i = 0; i <= kSize; ++i)
            seen[i] = (ref_logits[i] > 8.0f) ? (gen() % 2) : (gen() % 16 == 0);

        PenalizedSampling params{};
        params.repetition_penalty = trial % 3 == 0 ? 1.5f : 1.1f;
        params.temperature = 0.3f + unit(gen);
        params.top_p = trial % 5 == 0 ? 1.0f : 0.6f + 0.4f * unit(gen);
        params.top_k = trial % 7 == 0 ? 1 : 50;
        params.uniform = unit(gen);
        params.repeat_temperature = 1.0f;
        params.repeat_top_p = 0.9f;
        params.repeat_uniform = unit(gen);
        for (int& w : params.window) w = -1;

        auto ref_id = [&](int pos) { return pos == kSize ? kEos : kStart + pos; };
        const int normal = reference_penalized_pick(
            ref_logits, seen, params.repetition_penalty, params.temperature, params.top_p,
            params.top_k, params.uniform);
        int expected = ref_id(normal);
        // Every third trial puts the normal pick into the repetition window.
        if (trial % 3 == 1) {
            params.window[trial % kRasWindow] = expected;
            if (normal < kSize) {  // EOS is never resampled
                expected = ref_id(reference_penalized_pick(
                    ref_logits, seen, params.repetition_penalty, params.repeat_temperature,
                    params.repeat_top_p, params.top_k, params.repeat_uniform));
                ++resampled;
            }
        }
        const int mark = trial % 4 == 0 ? -1 : (trial % 4 == 1 ? kEos : kStart + trial);
        params.mark_seen = mark;

        CUDA_CHECK(cudaMemcpy(d_logits, upload.data(), upload.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_seen, seen.data(), seen.size(), cudaMemcpyHostToDevice));
        sample_semantic_penalized(d_logits, d_token, d_seen, compact, kStart, kSize, kEos,
                                  params, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        int32_t token = -1;
        std::vector<uint8_t> seen_after(kSize + 1);
        CUDA_CHECK(cudaMemcpy(&token, d_token, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(seen_after.data(), d_seen, seen_after.size(), cudaMemcpyDeviceToHost));
        if (mark == kEos) seen[kSize] = 1;
        else if (mark >= 0) seen[mark - kStart] = 1;
        EXPECT_EQ(seen_after, seen) << "trial " << trial;
        mismatches += token != expected;
        ++trials;
    }
    EXPECT_GT(resampled, 50);
    EXPECT_EQ(mismatches, 0) << "out of " << trials;
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_token));
    CUDA_CHECK(cudaFree(d_seen));
}

TEST_F(KernelTest, PenalizedSemanticSamplingIsFast) {
    constexpr int kSize = 4096;
    std::mt19937 gen(3);
    const auto h = distinct_logits(kSize + 1, gen);
    __half* d_logits;
    int32_t* d_token;
    uint8_t* d_seen;
    CUDA_CHECK(cudaMalloc(&d_logits, h.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_token, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seen, kSize + 1));
    CUDA_CHECK(cudaMemset(d_seen, 0, kSize + 1));
    CUDA_CHECK(cudaMemcpy(d_logits, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    PenalizedSampling params{};
    params.repetition_penalty = 1.1f;
    params.temperature = 0.8f;
    params.top_p = 0.9f;
    params.top_k = 50;
    params.uniform = 0.4f;
    for (int& w : params.window) w = -1;
    params.mark_seen = -1;
    const float us = average_gpu_us(stream_, 200, [&](int) {
        sample_semantic_penalized(d_logits, d_token, d_seen, true, 100, kSize, 5, params, stream_);
    });
    printf("  penalized semantic sample: %.1f us\n", us);
    EXPECT_LT(us, 250.0f);
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_token));
    CUDA_CHECK(cudaFree(d_seen));
}

TEST_F(KernelTest, PenalizedSemanticSamplingReportsNonFiniteLogits) {
    constexpr int kSize = 600;
    DeviceBuffer<__half> logits(kSize + 1);
    DeviceBuffer<int32_t> token(1);
    DeviceBuffer<uint8_t> seen(kSize + 1);
    CUDA_CHECK(cudaMemset(seen.get(), 0, kSize + 1));
    PenalizedSampling params{};
    params.repetition_penalty = 1.1f;
    params.temperature = 0.8f;
    params.top_p = 0.9f;
    params.top_k = 5000;  // also exercises the top_k limit
    params.uniform = 0.4f;
    for (int& w : params.window) w = -1;
    params.mark_seen = -1;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    // -1 marks no bad value; positions cover several warps and the EOS slot.
    for (const float bad : {0.0f, nan, inf, -inf}) {
        for (const int pos : {0, 37, 255, 256, kSize}) {
            std::vector<__half> h(kSize + 1, to_half(1.0f));
            if (bad != 0.0f) h[pos] = to_half(bad);
            CUDA_CHECK(cudaMemcpy(logits.get(), h.data(), h.size() * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            sample_semantic_penalized(logits.get(), token.get(), seen.get(), true, 100, kSize,
                                      5, params, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            int32_t result = 0;
            CUDA_CHECK(cudaMemcpy(&result, token.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (bad != 0.0f) EXPECT_EQ(result, -1) << "bad=" << bad << " pos=" << pos;
            else EXPECT_GE(result, 0);
        }
    }
}

// The path without a repetition penalty must report an overflow as well. There
// -inf is allowed: it masks a token.
TEST_F(KernelTest, SemanticSamplingReportsNonFiniteLogits) {
    constexpr int kSize = 600;
    DeviceBuffer<__half> logits(kSize + 1);
    DeviceBuffer<int32_t> token(1);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float bad : {0.0f, nan, inf, -inf}) {
        for (const int pos : {0, 37, 255, 256, kSize}) {
            std::vector<__half> h(kSize + 1, to_half(1.0f));
            if (bad != 0.0f) h[pos] = to_half(bad);
            CUDA_CHECK(cudaMemcpy(logits.get(), h.data(), h.size() * sizeof(__half),
                                  cudaMemcpyHostToDevice));
            sample_top_k_top_p_semantic_eos_compact(logits.get(), token.get(), 1, 100, kSize,
                                                    5, 0.8f, 0.9f, 50, 3, stream_);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            int32_t result = 0;
            CUDA_CHECK(cudaMemcpy(&result, token.get(), sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (bad != 0.0f && bad != -inf)
                EXPECT_EQ(result, -1) << "bad=" << bad << " pos=" << pos;
            else EXPECT_GE(result, 0) << "bad=" << bad << " pos=" << pos;
        }
    }
}

// ── INT8 matrix-vector product ──────────────────────────────────────────────
struct Int8MatVec {
    int M, K, group_size, groups;
    std::vector<int8_t> w;
    std::vector<__half> w_scale, smooth, x;
    int8_t* d_w;
    __half *d_scale, *d_smooth, *d_x, *d_y;
    cublasHandle_t cublas;
    Int8Workspace workspace;

    Int8MatVec(int m, int k, int group, bool use_smooth)
        : M(m), K(k), group_size(group), groups((k + group - 1) / group) {
        std::mt19937 gen(m + 31 * k + group);
        std::uniform_int_distribution<int> weight(-127, 127);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        w.resize(static_cast<size_t>(M) * K);
        for (auto& v : w) v = static_cast<int8_t>(weight(gen));
        w_scale.resize(static_cast<size_t>(M) * groups);
        for (auto& v : w_scale) v = to_half((0.5f + unit(gen)) * 1e-3f);
        x.resize(K);
        // Different magnitude per group, so that mixing up group scales shows.
        for (int i = 0; i < K; ++i)
            x[i] = to_half((unit(gen) * 2.0f - 1.0f) * (1 + (i / group_size) % 5));
        if (use_smooth) {
            smooth.resize(K);
            for (auto& v : smooth) v = to_half(0.5f + unit(gen));
        }
        auto upload = [](auto*& d, const auto& h) {
            CUDA_CHECK(cudaMalloc(&d, h.size() * sizeof(h[0])));
            CUDA_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(h[0]), cudaMemcpyHostToDevice));
        };
        upload(d_w, w);
        upload(d_scale, w_scale);
        upload(d_x, x);
        d_smooth = nullptr;
        if (use_smooth) upload(d_smooth, smooth);
        CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(__half)));
        CUBLAS_CHECK(cublasCreate(&cublas));
    }
    ~Int8MatVec() {
        cudaFree(d_w); cudaFree(d_scale); cudaFree(d_x); cudaFree(d_y);
        if (d_smooth) cudaFree(d_smooth);
        cublasDestroy(cublas);
    }
    void run(cudaStream_t stream) {
        int8_dequant_gemm_fp16(d_w, d_scale, group_size, nullptr, d_smooth, d_x, d_y,
                               M, 1, K, workspace, cublas, stream);
    }
    // Activations are quantized per group (max |x| -> 127), integer dot products
    // are exact, and each group result is rescaled by both scales.
    std::vector<float> reference() const {
        std::vector<int> xq(K);
        std::vector<float> xs(groups);
        for (int g = 0; g < groups; ++g) {
            const int start = g * group_size, end = std::min(start + group_size, K);
            auto value = [&](int i) {
                return to_float(x[i]) * (smooth.empty() ? 1.0f : to_float(smooth[i]));
            };
            float mx = 0.0f;
            for (int i = start; i < end; ++i) mx = std::max(mx, std::fabs(value(i)));
            xs[g] = std::max(mx / 127.0f, 1e-8f);
            for (int i = start; i < end; ++i) {
                const int q = static_cast<int>(std::nearbyint(value(i) * (1.0f / xs[g])));
                xq[i] = std::max(-127, std::min(127, q));
            }
        }
        std::vector<float> y(M);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int g = 0; g < groups; ++g) {
                const int start = g * group_size, end = std::min(start + group_size, K);
                long long dot = 0;
                for (int i = start; i < end; ++i)
                    dot += static_cast<int>(w[static_cast<size_t>(m) * K + i]) * xq[i];
                acc += static_cast<double>(dot) * to_float(w_scale[static_cast<size_t>(m) * groups + g]) * xs[g];
            }
            y[m] = static_cast<float>(acc);
        }
        return y;
    }
};

struct Int8Shape { int M, K, group; bool smooth; };

static void expect_int8_matches_reference(const std::vector<Int8Shape>& shapes, cudaStream_t stream) {
    for (const Int8Shape& sh : shapes) {
        Int8MatVec t(sh.M, sh.K, sh.group, sh.smooth);
        t.run(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__half> out(sh.M);
        CUDA_CHECK(cudaMemcpy(out.data(), t.d_y, sh.M * sizeof(__half), cudaMemcpyDeviceToHost));
        const auto ref = t.reference();
        float worst = 0.0f;
        for (int m = 0; m < sh.M; ++m) {
            const float err = std::fabs(to_float(out[m]) - ref[m]) / (std::fabs(ref[m]) + 1.0f);
            worst = std::isnan(err) ? INFINITY : std::max(worst, err);
        }
        EXPECT_LT(worst, 1.5e-3f) << "M=" << sh.M << " K=" << sh.K << " group=" << sh.group;
    }
}

TEST_F(KernelTest, Int8MatVecMatchesReference) {
    expect_int8_matches_reference({
        {37, 2560, 256, false}, {300, 2560, 64, true},   {9, 9728, 256, false},
        {64, 9728, 9728, false}, {5, 80, 16, true},      {13, 592, 256, false},
        {1, 4096, 64, false},
    }, stream_);
}

// Rows or groups that do not start on a 4-byte boundary.
TEST_F(KernelTest, Int8MatVecHandlesUnalignedShapes) {
    expect_int8_matches_reference({{7, 100, 10, false}, {11, 2570, 256, true}, {3, 37, 37, false}},
                                  stream_);
}

// The largest matrix of the model (9728 x 2560, ~25 MB of INT8 weights).
TEST_F(KernelTest, Int8MatVecIsFast) {
    for (int group : {256, 64}) {
        Int8MatVec t(9728, 2560, group, true);
        const float us = average_gpu_us(stream_, 200, [&](int) { t.run(stream_); });
        printf("  int8 matvec 9728x2560 group %d (incl. activation quantization): %.1f us\n",
               group, us);
        EXPECT_LT(us, 45.0f);
    }
}

// ── Thread count stress test ────────────────────────────────────────────────
TEST_F(KernelTest, LargeEmbeddingLookup) {
    // Test embedding lookup with sizes that span multiple thread blocks
    constexpr int n_tokens = 256, dim = 1024, vocab = 32000;
    size_t total = static_cast<size_t>(n_tokens) * dim;

    int32_t *d_indices;
    __half *d_table, *d_out;
    CUDA_CHECK(cudaMalloc(&d_indices, n_tokens * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_table,  static_cast<size_t>(vocab) * dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out,    total * sizeof(__half)));

    // Fill with simple patterns
    std::vector<int32_t> h_indices(n_tokens);
    for (int i = 0; i < n_tokens; i++) h_indices[i] = i % vocab;
    CUDA_CHECK(cudaMemcpy(d_indices, h_indices.data(), n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_table, 0, static_cast<size_t>(vocab) * dim * sizeof(__half)));

    embedding_lookup(d_indices, d_table, d_out, n_tokens, dim, vocab, stream_);
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    std::vector<__half> h_out(total);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(__half), cudaMemcpyDeviceToHost));

    // All outputs should be finite
    for (size_t i = 0; i < total; i++)
        EXPECT_FALSE(std::isnan(to_float(h_out[i])));

    CUDA_CHECK(cudaFree(d_indices)); CUDA_CHECK(cudaFree(d_table)); CUDA_CHECK(cudaFree(d_out));
}

}  // namespace
}  // namespace fish::kernels
