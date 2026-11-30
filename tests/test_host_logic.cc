// Tests for the CPU-side logic: input validation, audio parsing, sampling,
// text splitting, request admission, stream relaying and model file checks.
// None of these touch the GPU:
//   ./test_fish --gtest_filter='Wav*:Resample*:Validation*:Sampler*:TextSplit*:InferenceGate*:StreamRelay*:ModelFile*:HttpServerCompat*'
#include "audio/wav.h"
#include "engine/semantic_sampler.h"
#include "engine/text_split.h"
#include "model/loader.h"
#include "server/http_server.h"
#include "server/inference_gate.h"
#include "server/routes.h"
#include "server/stream_relay.h"
#include "utils/errors.h"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>

namespace fish {
namespace {

std::string valid_wav(int sample_rate = 44100, int frames = 64) {
    std::vector<float> samples(frames, 0.25f);
    return routes::encode_wav_bytes(samples.data(), frames, sample_rate);
}

void put_le(std::string& s, size_t off, uint32_t value, int bytes) {
    for (int i = 0; i < bytes; ++i)
        s[off + i] = static_cast<char>((value >> (8 * i)) & 0xff);
}

// Offsets in the canonical 44-byte header written by encode_wav_bytes.
constexpr size_t kChannelsOff = 22, kRateOff = 24, kAlignOff = 32, kDataSizeOff = 40;

TEST(WavTest, ParsesValidFile) {
    const auto wav = audio::parse_wav_mono(valid_wav(22050, 100));
    EXPECT_EQ(wav.sample_rate, 22050);
    ASSERT_EQ(wav.samples.size(), 100u);
    EXPECT_NEAR(wav.samples[0], 0.25f, 1e-3f);
}

TEST(WavTest, RejectsBlockAlignSmallerThanFrame) {
    std::string wav = valid_wav();
    put_le(wav, kChannelsOff, 8, 2);  // frame needs 16 bytes, block_align says 2
    EXPECT_THROW(audio::parse_wav_mono(wav), std::runtime_error);
}

TEST(WavTest, RejectsZeroBlockAlign) {
    std::string wav = valid_wav();
    put_le(wav, kAlignOff, 0, 2);
    EXPECT_THROW(audio::parse_wav_mono(wav), std::runtime_error);
}

TEST(WavTest, RejectsOversizedChunkAndTinySampleRate) {
    std::string wav = valid_wav();
    put_le(wav, kDataSizeOff, 0xffffffffu, 4);
    EXPECT_THROW(audio::parse_wav_mono(wav), std::runtime_error);

    wav = valid_wav();
    put_le(wav, kRateOff, 1, 4);
    EXPECT_THROW(audio::parse_wav_mono(wav), std::runtime_error);
}

TEST(WavTest, EveryTruncationIsHandled) {
    const std::string wav = valid_wav(44100, 8);
    for (size_t n = 0; n < wav.size(); ++n) {
        EXPECT_THROW(audio::parse_wav_mono(wav.substr(0, n)), std::runtime_error) << n;
    }
}

TEST(ResampleTest, KeepsSameRateAndPreservesTone) {
    const std::vector<float> in = {0.1f, 0.2f, 0.3f};
    EXPECT_EQ(audio::resample_sinc(in, 44100, 44100), in);

    std::vector<float> tone(16000);
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = std::sin(2.0 * 3.14159265358979 * 440.0 * i / 16000.0);
    const auto out = audio::resample_sinc(tone, 16000, 44100);
    ASSERT_EQ(out.size(), 44100u);
    for (size_t i = 1000; i < 43000; i += 37) {
        EXPECT_NEAR(out[i], std::sin(2.0 * 3.14159265358979 * 440.0 * i / 44100.0), 0.01);
    }
}

TEST(ResampleTest, HandlesCoprimeRatesWithoutHugeTables) {
    const std::vector<float> in(44101, 0.5f);
    const auto out = audio::resample_sinc(in, 44101, 44100);
    ASSERT_EQ(out.size(), 44100u);
    EXPECT_NEAR(out[22050], 0.5f, 0.01f);
}

TEST(ValidationTest, PcmReferenceIsResampled) {
    const std::vector<float> samples(8000, 0.1f);
    const std::string bytes(reinterpret_cast<const char*>(samples.data()),
                            samples.size() * sizeof(float));
    const auto decoded = routes::decode_audio_bytes(bytes, 44100, 16000, "pcm_f32");
    EXPECT_EQ(decoded.sample_rate, 44100);
    EXPECT_EQ(decoded.samples.size(), 22050u);
}

TEST(ValidationTest, LongReferenceIsRejectedBeforeResampling) {
    const std::string wav = valid_wav(1000, 31000);
    EXPECT_THROW(routes::decode_audio_bytes(wav, 44100, 44100, "wav", 30.0), InvalidRequest);
}

TEST(ValidationTest, GenerationParameterLimits) {
    detail::GenerationParams p;
    p.max_new_tokens = 0;
    detail::validate_generation_params(&p);
    EXPECT_EQ(p.max_new_tokens, detail::kMaxNewTokens);

    auto rejects = [](auto mutate) {
        detail::GenerationParams bad;
        mutate(bad);
        EXPECT_THROW(detail::validate_generation_params(&bad), InvalidRequest);
    };
    rejects([](auto& p) { p.top_k = 1000000; });
    rejects([](auto& p) { p.top_k = -1; });
    rejects([](auto& p) { p.max_new_tokens = 1000000; });
    rejects([](auto& p) { p.temperature = std::numeric_limits<float>::quiet_NaN(); });
    rejects([](auto& p) { p.top_p = 0.0f; });
    rejects([](auto& p) { p.chunk_length = -1; });
    rejects([](auto& p) { p.history_frames = -1; });
}

TEST(ValidationTest, ReferenceIdCannotTraverseDirectories) {
    for (const char* bad : {"", ".", "..", "../x", "a/../../b", "/etc", "a\\b", "C:x"}) {
        EXPECT_THROW(detail::validate_reference_id(bad), InvalidRequest) << bad;
        if (*bad) {
            EXPECT_THROW(detail::parse_compatible_tts(
                nlohmann::json{{"text", "hi"}, {"reference_id", bad}}, false, 44100),
                InvalidRequest) << bad;
        }
    }
    EXPECT_THROW(detail::validate_reference_id(std::string("a\0b", 3)), InvalidRequest);
    EXPECT_NO_THROW(detail::validate_reference_id("my voice_1-a"));
    EXPECT_NO_THROW(detail::validate_reference_id("\xE7\xBA\xB3\xE8\xA5\xBF\xE5\xA6\xB2"));
}

TEST(ValidationTest, TooManyReferencesAreRejected) {
    nlohmann::json refs = nlohmann::json::array();
    for (std::size_t i = 0; i <= detail::kMaxReferences; ++i)
        refs.push_back({{"audio", nlohmann::json::binary(
            std::vector<std::uint8_t>(16, 0))}, {"text", "t"}});
    EXPECT_THROW(detail::parse_compatible_tts(
        nlohmann::json{{"text", "hi"}, {"references", refs}}, true, 44100), InvalidRequest);
}

TEST(SamplerTest, TopOneIsArgmaxAndEosMapsToEosId) {
    std::vector<float> logits = {0.0f, 5.0f, 1.0f, -1.0f};  // 3 semantic + EOS
    EXPECT_EQ(sample_semantic_with_penalty(logits, {}, 100, 3, 7, 0.7f, 0.9f, 1, 1, 1.0f, true), 101);
    logits[3] = 9.0f;
    EXPECT_EQ(sample_semantic_with_penalty(logits, {}, 100, 3, 7, 0.7f, 0.9f, 1, 1, 1.0f, true), 7);
}

TEST(SamplerTest, RepetitionPenaltyChangesWinner) {
    const std::vector<float> logits = {2.0f, 1.9f, -5.0f};
    EXPECT_EQ(sample_semantic_with_penalty(logits, {100}, 100, 2, 7, 0.7f, 0.9f, 1, 1, 1.5f, true), 101);
}

TEST(SamplerTest, NonFiniteLogitsAreReported) {
    const std::vector<float> logits = {std::numeric_limits<float>::quiet_NaN(), 0.0f};
    EXPECT_THROW(sample_semantic_with_penalty(logits, {}, 100, 1, 7, 0.7f, 0.9f, 5, 1, 1.1f, true),
                 std::runtime_error);
}

TEST(TextSplitTest, ShortTextIsUnchanged) {
    const std::string text = "Hello there. How are you?";
    EXPECT_EQ(split_text_chunks(text, 200), std::vector<std::string>{text});
    EXPECT_EQ(split_text_chunks(text, 0), std::vector<std::string>{text});
}

TEST(TextSplitTest, KeepsSpacesBetweenSentences) {
    const auto chunks = split_text_chunks("One two. Three four. Five six.", 22);
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0], "One two. Three four.");
    EXPECT_EQ(chunks[1], "Five six.");
}

TEST(TextSplitTest, HardSplitsOnCodePointBoundaries) {
    std::string text;
    for (int i = 0; i < 25; ++i) text += "\xE5\xA5\xBD";
    const auto chunks = split_text_chunks(text, 10);
    ASSERT_EQ(chunks.size(), 3u);
    EXPECT_EQ(chunks[0].size(), 30u);
    EXPECT_EQ(chunks[2].size(), 15u);
}

TEST(InferenceGateTest, QueueLimitAndTimeoutReject) {
    InferenceGate gate(2, std::chrono::milliseconds(20));
    auto first = gate.acquire();
    ASSERT_TRUE(first);
    EXPECT_FALSE(gate.acquire());  // times out while the engine is busy
    EXPECT_EQ(gate.pending(), 1);

    first->release_engine();       // still sending, engine free
    auto second = gate.acquire();
    ASSERT_TRUE(second);
    EXPECT_FALSE(gate.acquire());  // queue full
    first.reset();
    second.reset();
    EXPECT_EQ(gate.pending(), 0);
    EXPECT_TRUE(gate.acquire());
}

TEST(InferenceGateTest, WaiterGetsEngineAfterRelease) {
    InferenceGate gate(4, std::chrono::seconds(5));
    auto first = gate.acquire();
    std::shared_ptr<InferenceGate::Ticket> second;
    std::thread waiter([&] { second = gate.acquire(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    first.reset();
    waiter.join();
    EXPECT_TRUE(second);
}

TEST(StreamRelayTest, DeliversInOrder) {
    std::string received;
    EXPECT_TRUE(relay_stream(
        [](const auto& emit, const auto&) { emit("a"); emit("b"); emit("c"); },
        [&](const std::string& s) { received += s; return true; }));
    EXPECT_EQ(received, "abc");
}

TEST(StreamRelayTest, FailedWriteCancelsProducer) {
    int writes = 0;
    EXPECT_FALSE(relay_stream(
        [](const auto& emit, const auto& cancelled) {
            while (!cancelled()) {
                emit("x");
                std::this_thread::yield();
            }
        },
        [&](const std::string&) { ++writes; return false; }));
    EXPECT_EQ(writes, 1);
}

TEST(StreamRelayTest, SlowWriterDoesNotBlockProducer) {
    std::atomic<bool> produced{false};
    bool producer_done_before_last_write = false;
    int writes = 0;
    relay_stream(
        [&](const auto& emit, const auto&) {
            for (int i = 0; i < 5; ++i) emit("x");
            produced = true;
        },
        [&](const std::string&) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (++writes == 5) producer_done_before_last_write = produced;
            return true;
        });
    EXPECT_TRUE(producer_done_before_last_write);
}

TEST(StreamRelayTest, ProducerErrorIsRethrownAfterEarlierData) {
    std::string received;
    EXPECT_THROW(relay_stream(
        [](const auto& emit, const auto&) {
            emit("partial");
            throw std::runtime_error("boom");
        },
        [&](const std::string& s) { received += s; return true; }), std::runtime_error);
    EXPECT_EQ(received, "partial");
}

// One FP32 tensor of 4 elements; `mutate` damages the header before writing.
template <typename Mutate>
bool load_model_with(Mutate mutate, uint32_t declared_tensors = 1) {
    const auto path = std::filesystem::temp_directory_path() / "fish_corrupt_model_test.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const uint32_t preamble[3] = {MAGIC, FORMAT_VERSION, declared_tensors};
        out.write(reinterpret_cast<const char*>(preamble), sizeof(preamble));
        TensorHeader hdr{};
        std::strcpy(hdr.name, "t");
        hdr.dtype_val = static_cast<uint32_t>(DType::FP32);
        hdr.ndim = 1;
        hdr.shape[0] = 4;
        hdr.data_offset = 512;
        hdr.data_size = 16;
        mutate(hdr);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        const std::vector<char> rest(512 + 16 - sizeof(preamble) - sizeof(hdr), 0);
        out.write(rest.data(), rest.size());
    }
    ModelLoader loader;
    const bool ok = loader.load(path.string());
    loader.unload();
    std::filesystem::remove(path);
    return ok;
}

TEST(ModelFileTest, AcceptsValidAndRejectsDamagedHeaders) {
    EXPECT_TRUE(load_model_with([](TensorHeader&) {}));
    EXPECT_FALSE(load_model_with([](TensorHeader&) {}, 1000000));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.data_offset = 520; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.data_offset = ~0ull; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.ndim = 9; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.shape[0] = -4; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.shape[0] = 1ll << 62; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.data_size = 8; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { h.dtype_val = 99; }));
    EXPECT_FALSE(load_model_with([](TensorHeader& h) { std::memset(h.name, 'a', sizeof(h.name)); }));
}

}  // namespace
}  // namespace fish
