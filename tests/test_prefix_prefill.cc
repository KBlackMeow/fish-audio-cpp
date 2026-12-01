// Prefilling a prompt in two parts (a cacheable prefix, then the rest) must
// give the same result as one pass. Needs the real model; skipped without it.
// Run from the repository root.
#include "audio/wav.h"
#include "engine/block_manager.h"
#include "engine/dual_ar_engine.h"
#include "engine/inference_pipeline.h"
#include "model/dual_ar_config.h"
#include "model/loader.h"
#include "utils/cuda_utils.h"
#include "utils/device_buffer.h"
#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <vector>

namespace fish {
namespace {

TEST(PrefixPrefillTest, SplitPrefillMatchesOnePass) {
    const std::string dir = "models/s2-pro-fp16";
    if (!std::filesystem::exists(dir + "/dual_ar.bin"))
        GTEST_SKIP() << dir << "/dual_ar.bin not found";

    cudaStream_t stream;
    cublasHandle_t cublas;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    {
        const auto cfg = DualARConfig::from_json(dir + "/dual_ar_config.json");
        ModelLoader loader;
        ASSERT_TRUE(loader.load(dir + "/dual_ar.bin"));
        DualAREngine engine(cfg, std::move(loader), cublas, stream);
        engine.init();

        // Text tokens with two voice sections, one of them past the split point,
        // so that wrong codebook row offsets in the second part show up.
        constexpr int T = 190, P = 128;
        const int rows = cfg.num_codebooks + 1;
        std::vector<int32_t> prompt(static_cast<size_t>(rows) * T, 0);
        std::mt19937 gen(5);
        for (int t = 0; t < T; ++t) {
            const bool voice = (t >= 20 && t < 100) || (t >= 150 && t < 175);
            prompt[t] = voice ? cfg.semantic_begin_id + static_cast<int>(gen() % 1000)
                              : static_cast<int>(1000 + gen() % 20000);
            for (int cb = 1; voice && cb < rows; ++cb)
                prompt[static_cast<size_t>(cb) * T + t] = static_cast<int>(gen() % 900);
        }

        BlockManager::Config bm;
        bm.block_size = 16;
        bm.n_layers = cfg.n_layer;
        bm.n_heads = cfg.n_local_heads;
        bm.head_dim = cfg.head_dim;
        bm.max_blocks_per_seq = 64;
        bm.max_blocks = 32;
        BlockManager blocks(bm, stream);
        blocks.init_gpu_memory();
        const int n_blocks = (T + 15) / 16;
        Sequence seq{};
        ASSERT_TRUE(blocks.allocate_blocks(seq, n_blocks));
        std::vector<int32_t> table(seq.block_table.begin(), seq.block_table.end());
        table.resize(n_blocks, -1);

        DeviceBuffer<int32_t> d_prompt(prompt.size()), d_table(n_blocks), d_len(1);
        DeviceBuffer<__half> hidden(cfg.dim), fast(cfg.dim);
        CUDA_CHECK(cudaMemcpy(d_prompt.get(), prompt.data(), prompt.size() * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_table.get(), table.data(), n_blocks * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        auto read_hidden = [&] {
            std::vector<__half> h(cfg.dim);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(h.data(), hidden.get(), cfg.dim * sizeof(__half),
                                  cudaMemcpyDeviceToHost));
            return h;
        };
        auto snr = [&](const std::vector<__half>& a, const std::vector<__half>& b) {
            double s = 0.0, e = 0.0;
            for (int i = 0; i < cfg.dim; ++i) {
                const double x = __half2float(a[i]), y = __half2float(b[i]);
                s += x * x;
                e += (x - y) * (x - y);
            }
            return 10.0 * std::log10(s / std::max(e, 1e-30));
        };

        engine.prefill(d_prompt.get(), 1, T, rows, blocks.k_cache(), blocks.v_cache(),
                       d_table.get(), d_len.get(), hidden.get(), fast.get(), n_blocks);
        const auto one_pass = read_hidden();

        auto split = [&] {
            engine.prefill(d_prompt.get(), 1, P, rows, blocks.k_cache(), blocks.v_cache(),
                           d_table.get(), d_len.get(), hidden.get(), fast.get(), n_blocks,
                           0, T);
            engine.prefill(d_prompt.get() + P, 1, T - P, rows, blocks.k_cache(),
                           blocks.v_cache(), d_table.get(), d_len.get(), hidden.get(),
                           fast.get(), n_blocks, P, T);
            return read_hidden();
        };
        const auto first = split();
        EXPECT_GT(snr(one_pass, first), 40.0);
        // A request that finds the prefix cached repeats only the second part and
        // must reproduce the same bits.
        const auto second = split();
        EXPECT_EQ(std::memcmp(first.data(), second.data(), first.size() * sizeof(__half)), 0);
    }
    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

// A request whose reference was seen before reuses its KV prefix and must give
// exactly the audio it would give without the cache entry.
TEST(PrefixCacheTest, SecondRequestReusesTheReferencePrefix) {
    const std::string dir = "models/s2-pro-int8-w8a8-g256";
    if (!std::filesystem::exists(dir + "/dual_ar.bin"))
        GTEST_SKIP() << dir << "/dual_ar.bin not found";

    cudaStream_t stream;
    cublasHandle_t cublas;
    cudnnHandle_t cudnn;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUDNN_CHECK(cudnnCreate(&cudnn));
    CUDNN_CHECK(cudnnSetStream(cudnn, stream));
    {
        const auto ar_cfg = DualARConfig::from_json(dir + "/dual_ar_config.json");
        ModelLoader ar_loader;
        ASSERT_TRUE(ar_loader.load(dir + "/dual_ar.bin"));
        auto ar = std::make_unique<DualAREngine>(ar_cfg, std::move(ar_loader), cublas, stream);
        ar->init();
        const auto dac_cfg = DACConfig::from_json(dir + "/dac_config.json");
        ModelLoader dac_loader;
        ASSERT_TRUE(dac_loader.load(dir + "/dac.bin"));
        auto dac = std::make_unique<DACEngine>(dac_cfg, std::move(dac_loader), cublas, cudnn, stream);
        dac->init();
        auto tokenizer = std::make_unique<Tokenizer>();
        ASSERT_TRUE(tokenizer->load(dir));
        BlockManager::Config bm;
        bm.block_size = 16;
        bm.n_layers = ar_cfg.n_layer;
        bm.n_heads = ar_cfg.n_local_heads;
        bm.head_dim = ar_cfg.head_dim;
        bm.max_blocks_per_seq = (ar_cfg.max_seq_len + 15) / 16;
        bm.max_blocks = 64;
        auto blocks = std::make_unique<BlockManager>(bm, stream);
        blocks->init_gpu_memory();
        InferencePipeline pipeline(std::move(ar), std::move(dac), std::move(blocks),
                                   std::move(tokenizer));

        std::ifstream file("example/000047.wav", std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(file)), {});
        const auto wav = audio::parse_wav_mono(bytes);
        const auto voice = audio::resample_sinc(wav.samples, wav.sample_rate, dac_cfg.sample_rate);
        const std::vector<float> other_voice(voice.begin(), voice.begin() + voice.size() * 3 / 4);
        std::ifstream lab("example/000047.lab", std::ios::binary);
        const std::string ref_text((std::istreambuf_iterator<char>(lab)), {});

        auto run = [&](const std::vector<float>& ref, const std::string& text) {
            return pipeline.run_with_ref_audio(ref.data(), static_cast<int>(ref.size()), ref_text,
                                               text, 48, 0.7f, 0.9f, 50, 7);
        };
        const auto cold = run(voice, "Hello there, nice to meet you.");
        EXPECT_EQ(cold.profiling.prefix_cached_tokens, 0);
        const auto warm = run(voice, "Hello there, nice to meet you.");
        const int cached = warm.profiling.prefix_cached_tokens;
        EXPECT_GT(cached, 100);
        EXPECT_EQ(cached % 16, 0);
        EXPECT_LT(cached, warm.profiling.prompt_tokens);
        EXPECT_EQ(warm.generated_codes, cold.generated_codes);
        EXPECT_EQ(warm.audio_samples, cold.audio_samples);
        EXPECT_EQ(run(voice, "A different sentence.").profiling.prefix_cached_tokens, cached);
        EXPECT_EQ(run(other_voice, "Hello there.").profiling.prefix_cached_tokens, 0);
        EXPECT_EQ(run(voice, "Hello again.").profiling.prefix_cached_tokens, cached);
        // An allocation that fails for lack of memory empties the cache.
        EXPECT_THROW(DeviceBuffer<char>(std::size_t(1) << 42), std::runtime_error);
        cudaGetLastError();
        const auto rebuilt = run(voice, "Hello there, nice to meet you.");
        EXPECT_EQ(rebuilt.profiling.prefix_cached_tokens, 0);
        EXPECT_EQ(rebuilt.generated_codes, cold.generated_codes);
    }
    CUDNN_CHECK(cudnnDestroy(cudnn));
    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace
}  // namespace fish
