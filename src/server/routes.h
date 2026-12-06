// src/server/routes.h
#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace fish::routes {

struct DecodedAudio {
    std::vector<float> samples;
    int sample_rate = 0;
    std::string format;
};

std::string error_json(const std::string& msg);
// The first max_chars characters of UTF-8 text (for log previews); never cuts a character in half.
std::string utf8_prefix(const std::string& text, size_t max_chars);
std::string sse_event(const std::string& type, const nlohmann::json& data);
std::string base64_decode(const std::string& encoded);
std::string encode_pcm_f32_base64(const float* samples, int n_samples);
std::string encode_wav_base64(const float* samples, int n_samples, int sample_rate);
std::string encode_pcm_s16_bytes(const float* samples, int n_samples);
std::string encode_wav_bytes(const float* samples, int n_samples, int sample_rate);
std::vector<float> time_stretch(const std::vector<float>& samples,
                                int sample_rate,
                                float speed);
DecodedAudio decode_audio_bytes(const std::string& bytes,
                                int target_rate,
                                int default_pcm_rate = 44100,
                                const std::string& format_hint = "auto",
                                double max_seconds = 0.0);  // 0: unlimited
DecodedAudio decode_audio_base64(const std::string& encoded,
                                  int target_rate,
                                  int default_pcm_rate = 44100,
                                  const std::string& format_hint = "auto",
                                  double max_seconds = 0.0);

}  // namespace fish::routes
