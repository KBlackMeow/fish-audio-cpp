#include "server/http_server.h"
#include "server/routes.h"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>

namespace fish {
namespace {

std::vector<std::uint8_t> wav_bytes_for_test() {
    const float samples[] = {0.0f, 0.2f, -0.2f, 0.1f, -0.1f};
    std::string wav = routes::encode_wav_bytes(samples, 5, 44100);
    return std::vector<std::uint8_t>(wav.begin(), wav.end());
}

TEST(HttpServerCompatTest, Utf8PrefixCountsCharactersNotBytes) {
    // Three 3-byte UTF-8 characters, built from byte values so the source stays ASCII.
    std::string text;
    for (int c : {0xE4, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD, 0xE5, 0x91, 0x80})
        text.push_back(static_cast<char>(c));
    EXPECT_EQ(routes::utf8_prefix(text, 3), text);
    EXPECT_EQ(routes::utf8_prefix(text, 10), text);
    EXPECT_EQ(routes::utf8_prefix(text, 2), text.substr(0, 6));
    EXPECT_EQ(routes::utf8_prefix(text, 1), text.substr(0, 3));
    EXPECT_EQ(routes::utf8_prefix(text, 0), "");
    EXPECT_EQ(routes::utf8_prefix("abcdef", 3), "abc");
    EXPECT_EQ(routes::utf8_prefix("a" + text, 2), "a" + text.substr(0, 3));
    EXPECT_EQ(routes::utf8_prefix("", 3), "");
}

TEST(HttpServerCompatTest, ParsesDefaultJsonRequest) {
    nlohmann::json body = {{"text", "hello"}};
    detail::CompatibleTTSRequest parsed = detail::parse_compatible_tts(body, false, 44100);

    EXPECT_EQ(parsed.text, "hello");
    EXPECT_EQ(parsed.format, "wav");
    EXPECT_EQ(parsed.max_new_tokens, 1024);
    EXPECT_EQ(parsed.chunk_length, 200);
    EXPECT_EQ(parsed.history_frames, 96);
    EXPECT_FLOAT_EQ(parsed.top_p, 0.8f);
    EXPECT_FLOAT_EQ(parsed.temperature, 0.8f);
    EXPECT_FLOAT_EQ(parsed.repetition_penalty, 1.1f);
    EXPECT_EQ(parsed.top_k, 50);
    EXPECT_FALSE(parsed.streaming);
    EXPECT_TRUE(parsed.normalize);
    EXPECT_EQ(parsed.use_memory_cache, "off");
    EXPECT_EQ(parsed.latency, "normal");
    EXPECT_FALSE(parsed.upstream_response);
    EXPECT_TRUE(parsed.references.empty());
}

TEST(HttpServerCompatTest, ParsesLegacyReferenceAudioBase64) {
    const float samples[] = {0.0f, 0.2f, -0.2f, 0.1f, -0.1f};
    nlohmann::json body = {
        {"text", "hello"},
        {"ref_text", "reference transcript"},
        {"ref_audio", routes::encode_wav_base64(samples, 5, 44100)},
        {"ref_audio_format", "wav"}
    };

    detail::CompatibleTTSRequest parsed = detail::parse_compatible_tts(body, false, 44100);
    ASSERT_EQ(parsed.references.size(), 1u);
    EXPECT_EQ(parsed.reference_texts.size(), 1u);
    EXPECT_EQ(parsed.reference_texts[0], "reference transcript");
    EXPECT_FALSE(parsed.references[0].samples.empty());
}

TEST(HttpServerCompatTest, ParsesMsgpackBinaryReferenceAndCompatibilityFields) {
    const std::vector<std::uint8_t> wav = wav_bytes_for_test();
    nlohmann::json body = {
        {"text", "hello"},
        {"response_format", "pcm"},
        {"streaming", true},
        {"normalize", false},
        {"use_memory_cache", "on"},
        {"latency", "balanced"},
        {"repetition_penalty", 1.25f},
        {"seed", nullptr},
        {"references", nlohmann::json::array({
            {
                {"audio", nlohmann::json::binary(wav)},
                {"text", "ref one"}
            }
        })}
    };

    detail::CompatibleTTSRequest parsed = detail::parse_compatible_tts(body, true, 44100);
    EXPECT_EQ(parsed.format, "pcm");
    EXPECT_TRUE(parsed.streaming);
    EXPECT_FALSE(parsed.normalize);
    EXPECT_EQ(parsed.use_memory_cache, "on");
    EXPECT_EQ(parsed.latency, "balanced");
    EXPECT_FLOAT_EQ(parsed.repetition_penalty, 1.25f);
    EXPECT_TRUE(parsed.upstream_response);
    ASSERT_EQ(parsed.references.size(), 1u);
    EXPECT_EQ(parsed.reference_texts[0], "ref one");
    EXPECT_FALSE(parsed.references[0].samples.empty());
}

TEST(HttpServerCompatTest, RejectsInvalidCompatibilityValues) {
    EXPECT_THROW(
        detail::parse_compatible_tts(
            nlohmann::json{{"text", "hello"}, {"streaming", true}, {"chunk_length", 50}},
            false, 44100),
        std::runtime_error);

    EXPECT_THROW(
        detail::parse_compatible_tts(
            nlohmann::json{{"text", "hello"}, {"use_memory_cache", "maybe"}},
            false, 44100),
        std::runtime_error);

    EXPECT_THROW(
        detail::parse_compatible_tts(
            nlohmann::json{{"text", "hello"}, {"latency", "fast"}},
            false, 44100),
        std::runtime_error);
}

TEST(HttpServerCompatTest, TimeStretchChangesDurationAndKeepsDefaultUnchanged) {
    constexpr int sample_rate = 1000;
    std::vector<float> audio(sample_rate * 4);
    for (std::size_t i = 0; i < audio.size(); ++i) {
        audio[i] = std::sin(static_cast<float>(i) * 0.1f);
    }

    EXPECT_EQ(routes::time_stretch(audio, sample_rate, 1.0f), audio);
    const auto faster = routes::time_stretch(audio, sample_rate, 2.0f);
    const auto slower = routes::time_stretch(audio, sample_rate, 0.5f);
    EXPECT_NEAR(static_cast<double>(faster.size()), audio.size() / 2.0, 200.0);
    EXPECT_NEAR(static_cast<double>(slower.size()), audio.size() * 2.0, 400.0);
    EXPECT_THROW(routes::time_stretch(audio, sample_rate, 2.1f), std::runtime_error);
}

}  // namespace
}  // namespace fish
