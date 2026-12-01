// Tests for the CPU-side logic: input validation, audio parsing, sampling,
// text splitting, request admission, stream relaying and model file checks.
// None of these touch the GPU:
//   ./test_fish --gtest_filter='Wav*:Resample*:Validation*:TextSplit*:InferenceGate*:StreamRelay*:ModelFile*:HttpServerCompat*:ConnectionAware*:LruCache*:DeviceMemory*'
#include "audio/wav.h"
#include "engine/text_split.h"
#include "model/loader.h"
#include "server/connection_aware_server.h"
#include "server/http_server.h"
#include "server/inference_gate.h"
#include "server/routes.h"
#include "server/stream_relay.h"
#include "utils/device_memory.h"
#include "utils/errors.h"
#include "utils/lru_cache.h"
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
    EXPECT_NO_THROW(routes::decode_audio_bytes(valid_wav(1000, 30000), 44100, 44100, "wav",
                                               detail::kMaxReferenceSeconds));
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

TEST(TextSplitTest, OversizedSentencesAreCutBetweenWords) {
    const auto words = split_text_chunks("alpha bravo charlie delta echo foxtrot", 16);
    EXPECT_EQ(words, (std::vector<std::string>{"alpha bravo", "charlie delta", "echo foxtrot"}));
    // Clause punctuation counts as well; U+FF0C is the full-width comma.
    const std::string left = "\xE4\xB8\x80\xE4\xBA\x8C\xE4\xB8\x89\xE5\x9B\x9B\xEF\xBC\x8C";
    const std::string right = "\xE4\xBA\x94\xE5\x85\xAD\xE4\xB8\x83\xE5\x85\xAB";
    EXPECT_EQ(split_text_chunks(left + right, 7), (std::vector<std::string>{left, right}));
    // A break that would leave less than half a segment is not worth taking.
    EXPECT_EQ(split_text_chunks("a bcdefghijklmnop", 10),
              (std::vector<std::string>{"a bcdefghi", "jklmnop"}));
}

TEST(TextSplitTest, LongUnpunctuatedTextSplitsInLinearTime) {
    const std::string text(1000000, 'a');
    const auto start = std::chrono::steady_clock::now();
    const auto chunks = split_text_chunks(text, 100);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(chunks.size(), 10000u);
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));  // quadratic: > 1 s
}

TEST(ValidationTest, TextLengthIsLimitedInCharacters) {
    std::string cjk;
    for (int i = 0; i < 10; ++i) cjk += "\xE5\xA5\xBD";  // 30 bytes
    EXPECT_NO_THROW(detail::validate_text_length(cjk, 10));
    EXPECT_THROW(detail::validate_text_length(cjk + "a", 10), InvalidRequest);
}

TEST(ValidationTest, CompatibleRequestRejectsOverlongText) {
    const std::string long_text(detail::kDefaultMaxTextChars + 1, 'a');
    EXPECT_THROW(detail::parse_compatible_tts(
        nlohmann::json{{"text", long_text}}, false, 44100), InvalidRequest);
    EXPECT_NO_THROW(detail::parse_compatible_tts(
        nlohmann::json{{"text", long_text}}, false, 44100, long_text.size()));
    const nlohmann::json refs = {{{"audio", nlohmann::json::binary(
        std::vector<std::uint8_t>(16, 0))}, {"text", long_text}}};
    EXPECT_THROW(detail::parse_compatible_tts(
        nlohmann::json{{"text", "hi"}, {"references", refs}}, true, 44100), InvalidRequest);
}

// Serves one request whose handler waits up to `wait` for the client to leave,
// while the client gives up after `patience`.
bool handler_sees_disconnect(std::chrono::milliseconds patience,
                             std::chrono::milliseconds wait) {
    ConnectionAwareServer server;
    std::atomic<bool> connected_at_start{false};
    std::atomic<bool> disconnected{false};
    std::atomic<bool> handled{false};
    server.Post("/wait", [&](const httplib::Request&, httplib::Response& res) {
        connected_at_start = ConnectionAwareServer::client_connected();
        const auto deadline = std::chrono::steady_clock::now() + wait;
        while (std::chrono::steady_clock::now() < deadline) {
            if (!ConnectionAwareServer::client_connected()) {
                disconnected = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        res.set_content("ok", "text/plain");
        handled = true;
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread serving([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(patience);
        client.Post("/wait", "body", "text/plain");
    }
    while (!handled) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    server.stop();
    serving.join();
    EXPECT_TRUE(connected_at_start);
    return disconnected;
}

TEST(ConnectionAwareServerTest, HandlerSeesTheClientLeaving) {
    using std::chrono::milliseconds;
    EXPECT_TRUE(handler_sees_disconnect(milliseconds(100), milliseconds(3000)));
}

TEST(ConnectionAwareServerTest, WaitingClientCountsAsConnected) {
    using std::chrono::milliseconds;
    EXPECT_FALSE(handler_sees_disconnect(milliseconds(3000), milliseconds(200)));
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

TEST(LruCacheTest, EvictsTheLeastRecentlyUsedEntry) {
    LruCache<int, std::string> cache(2);
    cache.put(1, "one");
    cache.put(2, "two");
    ASSERT_NE(cache.get(1), nullptr);  // 2 is now the oldest
    cache.put(3, "three");
    EXPECT_EQ(cache.get(2), nullptr);
    ASSERT_NE(cache.get(1), nullptr);
    EXPECT_EQ(*cache.get(1), "one");
    ASSERT_NE(cache.get(3), nullptr);
    EXPECT_EQ(cache.size(), 2u);
}

TEST(LruCacheTest, KeepsTheTotalCostWithinTheBudget) {
    LruCache<int, int> cache(100);
    cache.put(1, 10, 40);
    cache.put(2, 20, 40);
    cache.put(3, 30, 50);  // 1 and then nothing else must go: 40 + 50 fits
    EXPECT_EQ(cache.get(1), nullptr);
    EXPECT_NE(cache.get(2), nullptr);
    EXPECT_EQ(cache.total_cost(), 90u);
    cache.put(2, 21, 70);  // replacing updates the cost and evicts 3
    EXPECT_EQ(cache.get(3), nullptr);
    ASSERT_NE(cache.get(2), nullptr);
    EXPECT_EQ(*cache.get(2), 21);
    EXPECT_EQ(cache.total_cost(), 70u);
}

TEST(LruCacheTest, DoesNotStoreEntriesLargerThanTheBudget) {
    LruCache<int, std::unique_ptr<int>> cache(10);  // move-only values
    cache.put(1, std::make_unique<int>(1), 5);
    cache.put(2, std::make_unique<int>(2), 11);
    EXPECT_EQ(cache.get(2), nullptr);
    EXPECT_NE(cache.get(1), nullptr);
    LruCache<int, int> disabled(0);
    disabled.put(1, 1);
    EXPECT_EQ(disabled.get(1), nullptr);
}

TEST(LruCacheTest, ClearReportsWhetherAnythingWasReleased) {
    LruCache<int, int> cache(10);
    EXPECT_FALSE(cache.clear());
    cache.put(1, 10, 4);
    EXPECT_TRUE(cache.clear());
    EXPECT_EQ(cache.get(1), nullptr);
    EXPECT_EQ(cache.total_cost(), 0u);
    cache.put(2, 20, 10);  // the whole budget is available again
    EXPECT_NE(cache.get(2), nullptr);
}

// An allocator that reports out of memory until something has been released.
struct FakeDevice {
    bool full = true;
    int attempts = 0;
    cudaError_t allocate() {
        ++attempts;
        return full ? cudaErrorMemoryAllocation : cudaSuccess;
    }
};

TEST(DeviceMemoryTest, ReclaimsCachedMemoryAndRetriesOnce) {
    FakeDevice device;
    int owner = 0;
    add_memory_reclaimer(&owner, [&] {
        const bool freed = device.full;
        device.full = false;
        return freed;
    });
    EXPECT_EQ(allocate_reclaiming([&] { return device.allocate(); }), cudaSuccess);
    EXPECT_EQ(device.attempts, 2);

    // Nothing left to release: the error is passed on without another attempt.
    device = {};
    add_memory_reclaimer(&owner, [] { return false; });
    EXPECT_EQ(allocate_reclaiming([&] { return device.allocate(); }), cudaErrorMemoryAllocation);
    EXPECT_EQ(device.attempts, 1);

    remove_memory_reclaimer(&owner);
    EXPECT_FALSE(reclaim_device_memory());
}

TEST(DeviceMemoryTest, OtherResultsDoNotReclaim) {
    int owner = 0, calls = 0;
    add_memory_reclaimer(&owner, [&] { ++calls; return true; });
    EXPECT_EQ(allocate_reclaiming([] { return cudaSuccess; }), cudaSuccess);
    EXPECT_EQ(allocate_reclaiming([] { return cudaErrorInvalidValue; }), cudaErrorInvalidValue);
    EXPECT_EQ(calls, 0);
    remove_memory_reclaimer(&owner);
}

}  // namespace
}  // namespace fish
