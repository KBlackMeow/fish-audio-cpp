// Behaviour across the text segments of one request. Needs the real model;
// skipped without it. Run from the repository root.
#include "engine/block_manager.h"
#include "engine/inference_pipeline.h"
#include "model/dac_config.h"
#include "model/dual_ar_config.h"
#include "model/loader.h"
#include "utils/cuda_utils.h"
#include "utils/device_buffer.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace fish {
namespace {

const char* const kModelDir = "models/s2-pro-int8-w8a8-g256";
// Each sentence fits one segment of 60 characters, two do not.
const char* const kFirst = "The morning train leaves the old station at seven. ";
const char* const kSecond = "Please bring your ticket and a warm winter coat.";
constexpr int kMaxNewTokens = 400;  // allows segments of up to 64 characters
constexpr int kChunkLength = 60;

class PipelineChunkTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        const std::string dir = kModelDir;
        if (!std::filesystem::exists(dir + "/dual_ar.bin")) return;
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUBLAS_CHECK(cublasCreate(&cublas_));
        CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
        CUDNN_CHECK(cudnnCreate(&cudnn_));
        CUDNN_CHECK(cudnnSetStream(cudnn_, stream_));

        const auto ar_cfg = DualARConfig::from_json(dir + "/dual_ar_config.json");
        ModelLoader ar_loader;
        ASSERT_TRUE(ar_loader.load(dir + "/dual_ar.bin"));
        auto ar = std::make_unique<DualAREngine>(ar_cfg, std::move(ar_loader), cublas_, stream_);
        ar->init();
        auto tokenizer = std::make_unique<Tokenizer>();
        ASSERT_TRUE(tokenizer->load(dir));
        BlockManager::Config bm;
        bm.block_size = 16;
        bm.n_layers = ar_cfg.n_layer;
        bm.n_heads = ar_cfg.n_local_heads;
        bm.head_dim = ar_cfg.head_dim;
        bm.max_blocks_per_seq = (ar_cfg.max_seq_len + 15) / 16;
        bm.max_blocks = 64;
        auto blocks = std::make_unique<BlockManager>(bm, stream_);
        blocks->init_gpu_memory();
        pipeline_ = new InferencePipeline(std::move(ar), load_dac(), std::move(blocks),
                                          std::move(tokenizer));
        reference_dac_ = load_dac().release();
    }

    static void TearDownTestSuite() {
        if (!pipeline_) return;
        delete reference_dac_;
        delete pipeline_;
        pipeline_ = nullptr;
        CUDNN_CHECK(cudnnDestroy(cudnn_));
        CUBLAS_CHECK(cublasDestroy(cublas_));
        CUDA_CHECK(cudaStreamDestroy(stream_));
    }

    void SetUp() override {
        if (!pipeline_) GTEST_SKIP() << kModelDir << "/dual_ar.bin not found";
    }

    static std::unique_ptr<DACEngine> load_dac() {
        const std::string dir = kModelDir;
        const auto cfg = DACConfig::from_json(dir + "/dac_config.json");
        ModelLoader loader;
        EXPECT_TRUE(loader.load(dir + "/dac.bin"));
        auto dac = std::make_unique<DACEngine>(cfg, std::move(loader), cublas_, cudnn_, stream_);
        dac->init();
        return dac;
    }

    static TTSOutput run(const std::string& text, int history_frames,
                         StreamCallback callback = {}) {
        return pipeline_->run_streaming(text, kMaxNewTokens, 0.7f, 0.9f, 50, 7, 1.1f,
                                        std::move(callback), kChunkLength, history_frames);
    }

    // All codes of a result decoded in one pass: audio without any seam.
    static std::vector<float> one_pass(const TTSOutput& result) {
        const int frames = static_cast<int>(result.generated_codes.size()) / DAC_TOTAL_CODEBOOKS;
        const int capacity = frames * reference_dac_->config().hop_length() * 4;
        DeviceBuffer<int32_t> codes(result.generated_codes.size());
        DeviceBuffer<float> audio(capacity);
        CUDA_CHECK(cudaMemcpy(codes.get(), result.generated_codes.data(),
                              result.generated_codes.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        int length = 0;
        reference_dac_->decode(codes.get(), 1, frames, audio.get(), &length, capacity);
        std::vector<float> out(length);
        CUDA_CHECK(cudaMemcpy(out.data(), audio.get(), length * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return out;
    }

    // Lowest SNR over the voiced 0.1 s windows.
    static double worst_window_db(const std::vector<float>& a, const std::vector<float>& b) {
        double worst = 200.0;
        for (size_t at = 0; at < a.size(); at += 4410) {
            double signal = 0.0, error = 0.0;
            const size_t end = std::min(a.size(), at + 4410);
            for (size_t i = at; i < end; ++i) {
                signal += double(a[i]) * a[i];
                error += double(a[i] - b[i]) * (a[i] - b[i]);
            }
            if (signal / (end - at) > 1e-4)
                worst = std::min(worst, 10 * std::log10(signal / std::max(error, 1e-20)));
        }
        return worst;
    }

    static void expect_seamless(const TTSOutput& result) {
        const auto reference = one_pass(result);
        ASSERT_EQ(result.audio_samples.size(), reference.size());
        const double worst = worst_window_db(reference, result.audio_samples);
        std::printf("  %d frames, worst window %.1f dB\n",
                    result.profiling.generated_frames, worst);
        // Decoding in pieces differs from one pass only by FP16 rounding.
        EXPECT_GT(worst, 30.0);
    }

    static InferencePipeline* pipeline_;
    static DACEngine* reference_dac_;
    static cudaStream_t stream_;
    static cublasHandle_t cublas_;
    static cudnnHandle_t cudnn_;
};

InferencePipeline* PipelineChunkTest::pipeline_ = nullptr;
DACEngine* PipelineChunkTest::reference_dac_ = nullptr;
cudaStream_t PipelineChunkTest::stream_ = nullptr;
cublasHandle_t PipelineChunkTest::cublas_ = nullptr;
cudnnHandle_t PipelineChunkTest::cudnn_ = nullptr;

TEST_F(PipelineChunkTest, ZeroHistoryFramesLeavesThePreviousSegmentOut) {
    const int alone = run(kSecond, 0).profiling.prompt_tokens;
    const std::string both = std::string(kFirst) + kSecond;
    EXPECT_EQ(run(both, 0).profiling.prompt_tokens, alone);
    // The default does carry the previous text and its audio.
    EXPECT_GT(run(both, 96).profiling.prompt_tokens, alone + 50);
}

TEST_F(PipelineChunkTest, SegmentsDecodeWithoutSeams) {
    expect_seamless(run(std::string(kFirst) + kSecond, 96));
}

TEST_F(PipelineChunkTest, SegmentsDecodeWithoutSeamsWithoutHistory) {
    expect_seamless(run(std::string(kFirst) + kSecond, 0));
}

TEST_F(PipelineChunkTest, StreamedSegmentsDecodeWithoutSeams) {
    for (const int history_frames : {96, 0}) {
        std::vector<float> received;
        StreamCallback callback;
        callback.on_audio_chunk = [&](const float* samples, int count) {
            received.insert(received.end(), samples, samples + count);
        };
        const auto result = run(std::string(kFirst) + kSecond, history_frames, callback);
        EXPECT_EQ(received, result.audio_samples);
        expect_seamless(result);
    }
}

// The decoder keeps its activation buffers, about 2 MB per frame decoded at
// once, so a long segment must be decoded in pieces.
TEST_F(PipelineChunkTest, LongSegmentDecodesInBoundedMemory) {
    auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    std::string text;
    for (int i = 0; i < 12; ++i)
        text += "the story goes on and on without any pause at all and ";
    run(kSecond, 0);  // one-time allocations
    const std::size_t before = free_bytes();
    const auto result = pipeline_->run(text, 700, 0.7f, 0.9f, 50, 5);
    const double grown_mb = (double(before) - double(free_bytes())) / (1 << 20);
    std::printf("  %d frames, memory grown by %.0f MB\n",
                result.profiling.generated_frames, grown_mb);
    ASSERT_GT(result.profiling.generated_frames, 500);
    EXPECT_LT(grown_mb, 900.0);
    expect_seamless(result);
}

}  // namespace
}  // namespace fish
