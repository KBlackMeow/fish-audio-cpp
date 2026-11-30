// Decoding frames in pieces with a kept decoder state must reproduce the
// one-pass decode. Needs the real DAC model; skipped without it.
// Run from the repository root.
#include "audio/wav.h"
#include "engine/dac_engine.h"
#include "model/dac_config.h"
#include "model/loader.h"
#include "utils/cuda_utils.h"
#include "utils/device_buffer.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace fish {
namespace {

struct Codes {
    int frames = 0;
    std::vector<int32_t> data;  // codebook-major [DAC_TOTAL_CODEBOOKS, frames]

    Codes slice(int begin, int count) const {
        Codes out;
        out.frames = count;
        out.data.reserve(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * count);
        for (int cb = 0; cb < DAC_TOTAL_CODEBOOKS; ++cb) {
            const auto row = data.begin() + static_cast<size_t>(cb) * frames + begin;
            out.data.insert(out.data.end(), row, row + count);
        }
        return out;
    }
};

// Worst 0.1 s window of b against reference a, and the overall ratio.
std::pair<double, double> snr_db(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0, e = 0, worst = 200;
    for (size_t at = 0; at < a.size(); at += 4410) {
        double ws = 0, we = 0;
        const size_t end = std::min(a.size(), at + 4410);
        for (size_t i = at; i < end; ++i) {
            ws += double(a[i]) * a[i];
            we += double(a[i] - b[i]) * (a[i] - b[i]);
        }
        s += ws;
        e += we;
        if (ws / (end - at) > 1e-4)  // voiced windows only
            worst = std::min(worst, 10 * std::log10(ws / std::max(we, 1e-20)));
    }
    return {10 * std::log10(s / std::max(e, 1e-20)), worst};
}

TEST(DacStreamTest, ChunkedDecodeMatchesOnePass) {
    const std::string dir = "models/s2-pro-fp16";
    if (!std::filesystem::exists(dir + "/dac.bin"))
        GTEST_SKIP() << dir << "/dac.bin not found";

    cudaStream_t stream;
    cublasHandle_t cublas;
    cudnnHandle_t cudnn;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUDNN_CHECK(cudnnCreate(&cudnn));
    CUDNN_CHECK(cudnnSetStream(cudnn, stream));
    {
        const auto cfg = DACConfig::from_json(dir + "/dac_config.json");
        ModelLoader loader;
        ASSERT_TRUE(loader.load(dir + "/dac.bin"));
        DACEngine dac(cfg, std::move(loader), cublas, cudnn, stream);
        dac.init();
        const int per_frame = cfg.hop_length() * 4;

        // Real codes, long enough to pass the 128-frame attention window twice.
        auto encode = [&](const std::string& path) {
            std::ifstream file(path, std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(file)), {});
            const auto wav = audio::parse_wav_mono(bytes);
            const auto samples = audio::resample_sinc(wav.samples, wav.sample_rate, cfg.sample_rate);
            const int n = static_cast<int>(samples.size());
            Codes codes;
            codes.data.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * (n / per_frame + 16));
            DeviceBuffer<float> d(n);
            CUDA_CHECK(cudaMemcpy(d.get(), samples.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            dac.encode(d.get(), 1, n, codes.data.data(), &codes.frames);
            codes.data.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * codes.frames);
            return codes;
        };
        const Codes first = encode("example/000047.wav");
        const Codes second = encode("example/vo_LLZAQ001_4_nahida_03.wav");
        Codes codes;
        codes.frames = first.frames + second.frames;
        for (int cb = 0; cb < DAC_TOTAL_CODEBOOKS; ++cb) {
            for (const Codes* part : {&first, &second}) {
                const auto row = part->data.begin() + static_cast<size_t>(cb) * part->frames;
                codes.data.insert(codes.data.end(), row, row + part->frames);
            }
        }
        ASSERT_GT(codes.frames, 300);

        auto decode = [&](const Codes& c, DacStreamState* state) {
            DeviceBuffer<int32_t> d_codes(c.data.size());
            DeviceBuffer<float> d_audio(static_cast<size_t>(c.frames) * per_frame);
            CUDA_CHECK(cudaMemcpy(d_codes.get(), c.data.data(), c.data.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice));
            const int cap = c.frames * per_frame;
            int len = 0;
            if (state) dac.decode_stream(*state, d_codes.get(), c.frames, d_audio.get(), &len, cap);
            else dac.decode(d_codes.get(), 1, c.frames, d_audio.get(), &len, cap);
            std::vector<float> audio(len);
            CUDA_CHECK(cudaMemcpy(audio.data(), d_audio.get(), len * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            return audio;
        };
        const auto reference = decode(codes, nullptr);

        // Chunk sizes of the stream schedule, plus tiny and large ones.
        auto streamed = [&](const std::vector<int>& sizes) {
            DacStreamState state;
            DacStreamState other;  // a second stream in between must not interfere
            std::vector<float> audio;
            for (int at = 0, i = 0; at < codes.frames; ++i) {
                const int n = std::min(sizes[std::min<size_t>(i, sizes.size() - 1)],
                                       codes.frames - at);
                const auto piece = decode(codes.slice(at, n), &state);
                audio.insert(audio.end(), piece.begin(), piece.end());
                if (i % 3 == 1) decode(second.slice(i, 5), &other);
                at += n;
            }
            return audio;
        };
        for (const auto& sizes : {std::vector<int>{8, 10, 16, 24}, std::vector<int>{1, 2, 3, 1, 7},
                                  std::vector<int>{96, 24}, std::vector<int>{200, 150, 24}}) {
            const auto audio = streamed(sizes);
            ASSERT_EQ(audio.size(), reference.size());
            const auto [overall, worst] = snr_db(reference, audio);
            printf("  chunks starting %d: SNR %.1f dB, worst window %.1f dB\n", sizes[0], overall, worst);
            EXPECT_GT(overall, 45.0) << "first chunk " << sizes[0];
            // One-pass decodes of different lengths already differ this much in
            // the first 0.2 s (FP16 rounding, measured 33.8 dB worst).
            EXPECT_GT(worst, 30.0) << "first chunk " << sizes[0];
        }
    }
    CUDNN_CHECK(cudnnDestroy(cudnn));
    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace
}  // namespace fish
