// src/server/routes.cc — shared route utilities for the HTTP TTS server
#include "server/routes.h"
#include "audio/wav.h"
#include "utils/errors.h"
#include <httplib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fish::routes {

namespace {

void append_le16(std::string& out, uint16_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
}

void append_le32(std::string& out, uint32_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
    out.push_back(static_cast<char>((v >> 16) & 0xff));
    out.push_back(static_cast<char>((v >> 24) & 0xff));
}

bool is_wav_bytes(const std::string& bytes) {
    return bytes.size() >= 12 &&
           bytes.compare(0, 4, "RIFF") == 0 &&
           bytes.compare(8, 4, "WAVE") == 0;
}

float sanitize_sample(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return std::max(-1.0f, std::min(1.0f, v));
}

std::vector<float> resample_linear(const std::vector<float>& in, int in_rate, int out_rate) {
    if (in.empty() || in_rate <= 0 || out_rate <= 0 || in_rate == out_rate)
        return in;

    size_t out_len = std::max<size_t>(
        1, static_cast<size_t>(std::llround(
               static_cast<double>(in.size()) * out_rate / in_rate)));
    std::vector<float> out(out_len);
    const double scale = static_cast<double>(in_rate) / out_rate;
    for (size_t i = 0; i < out_len; ++i) {
        double pos = static_cast<double>(i) * scale;
        size_t i0 = static_cast<size_t>(pos);
        if (i0 >= in.size() - 1) {
            out[i] = in.back();
            continue;
        }
        double frac = pos - static_cast<double>(i0);
        out[i] = static_cast<float>(
            static_cast<double>(in[i0]) * (1.0 - frac) +
            static_cast<double>(in[i0 + 1]) * frac);
    }
    return out;
}

std::vector<float> time_stretch_impl(const std::vector<float>& samples,
                                     int sample_rate,
                                     float speed) {
    if (speed < 0.5f || speed > 2.0f)
        throw std::runtime_error("speed must be in [0.5, 2.0]");
    if (samples.empty() || sample_rate <= 0 || std::abs(speed - 1.0f) < 1e-4f)
        return samples;

    // Waveform-similarity overlap-add. Correlation aligns neighbouring grains,
    // changing duration without changing the playback sample rate (and pitch).
    const int frame = std::max(64, sample_rate * 40 / 1000);       // 40 ms
    const int overlap = std::max(16, sample_rate * 10 / 1000);     // 10 ms
    const int synthesis_hop = frame - overlap;
    const double analysis_hop = synthesis_hop * static_cast<double>(speed);
    const int search = std::max(8, sample_rate * 8 / 1000);        // +/- 8 ms
    if (samples.size() <= static_cast<size_t>(frame))
        return resample_linear(samples, sample_rate,
                               std::max(1, static_cast<int>(sample_rate / speed)));

    const size_t estimated = static_cast<size_t>(samples.size() / speed) + frame * 2;
    std::vector<float> output(estimated, 0.0f);
    std::copy(samples.begin(), samples.begin() + frame, output.begin());
    size_t written_end = frame;
    double analysis_pos = analysis_hop;
    size_t output_pos = synthesis_hop;

    while (analysis_pos + frame < samples.size() && output_pos + frame < output.size()) {
        const int expected = static_cast<int>(std::llround(analysis_pos));
        const int min_pos = std::max(0, expected - search);
        const int max_pos = std::min(
            static_cast<int>(samples.size()) - frame, expected + search);
        int best_pos = expected;
        double best_score = -2.0;
        for (int candidate = min_pos; candidate <= max_pos; candidate += 4) {
            double dot = 0.0, old_energy = 1e-12, new_energy = 1e-12;
            for (int i = 0; i < overlap; i += 4) {
                const double old_sample = output[output_pos + i];
                const double new_sample = samples[candidate + i];
                dot += old_sample * new_sample;
                old_energy += old_sample * old_sample;
                new_energy += new_sample * new_sample;
            }
            const double score = dot / std::sqrt(old_energy * new_energy);
            if (score > best_score) {
                best_score = score;
                best_pos = candidate;
            }
        }

        for (int i = 0; i < overlap; ++i) {
            const float blend = static_cast<float>(i) / overlap;
            output[output_pos + i] = output[output_pos + i] * (1.0f - blend) +
                                     samples[best_pos + i] * blend;
        }
        std::copy(samples.begin() + best_pos + overlap,
                  samples.begin() + best_pos + frame,
                  output.begin() + output_pos + overlap);
        written_end = output_pos + frame;
        output_pos += synthesis_hop;
        analysis_pos += analysis_hop;
    }
    output.resize(written_end);
    return output;
}

// Checked before resampling, so an over-long clip is never expanded in memory.
void check_duration(size_t samples, int sample_rate, double max_seconds) {
    if (max_seconds <= 0.0) return;
    const double seconds = static_cast<double>(samples) / sample_rate;
    if (seconds <= max_seconds) return;
    std::ostringstream message;
    message << std::fixed << std::setprecision(1)
            << "参考音频过长：当前 " << seconds
            << " 秒，最大允许 " << max_seconds << " 秒。请截取后重试。";
    throw InvalidRequest(message.str());
}

DecodedAudio finish_decoding(std::vector<float> samples, int source_rate, int target_rate,
                             double max_seconds, const char* format) {
    audio::validate_sample_rate(source_rate);
    check_duration(samples.size(), source_rate, max_seconds);
    DecodedAudio decoded;
    decoded.sample_rate = target_rate > 0 ? target_rate : source_rate;
    decoded.samples = audio::resample_sinc(samples, source_rate, decoded.sample_rate);
    for (float& sample : decoded.samples)
        sample = sanitize_sample(sample);  // sinc filtering can overshoot
    decoded.format = format;
    return decoded;
}

DecodedAudio decode_pcm_f32_bytes(const std::string& bytes, int source_rate,
                                  int target_rate, double max_seconds) {
    if (bytes.size() % sizeof(float) != 0)
        throw InvalidRequest("float32 PCM reference audio byte length is not divisible by 4");
    std::vector<float> samples(bytes.size() / sizeof(float));
    std::memcpy(samples.data(), bytes.data(), bytes.size());
    for (float& sample : samples)
        sample = sanitize_sample(sample);
    return finish_decoding(std::move(samples), source_rate, target_rate,
                           max_seconds, "pcm_f32");
}

}  // namespace

std::vector<float> time_stretch(const std::vector<float>& samples,
                                int sample_rate,
                                float speed) {
    return time_stretch_impl(samples, sample_rate, speed);
}

std::string utf8_prefix(const std::string& text, size_t max_chars) {
    size_t chars = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        // Continuation bytes (10xxxxxx) belong to the character before them.
        if ((static_cast<unsigned char>(text[i]) & 0xC0) == 0x80) continue;
        if (chars == max_chars) return text.substr(0, i);
        ++chars;
    }
    return text;
}

// Build a JSON error response body
std::string error_json(const std::string& msg) {
    nlohmann::json j;
    j["error"] = msg;
    // Messages may quote client bytes that are not valid UTF-8.
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string sse_event(const std::string& type, const nlohmann::json& data) {
    nlohmann::json j = data;
    j["type"] = type;
    return "data: " + j.dump() + "\n\n";
}

std::string base64_decode(const std::string& encoded) {
    static const unsigned char kDecode[256] = {
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255, 62,255,255,255, 63,
         52, 53, 54, 55, 56, 57, 58, 59, 60, 61,255,255,255,  0,255,255,
        255,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
         15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,255,255,255,255,255,
        255, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
         41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
        255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,255,
    };
    std::string out;
    out.reserve((encoded.size() / 4) * 3);
    int val = 0, valb = -8;
    for (unsigned char c : encoded) {
        if (c == '=' || kDecode[c] == 255) continue;
        val = (val << 6) | kDecode[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

std::string encode_pcm_f32_base64(const float* samples, int n_samples) {
    std::vector<float> clean(static_cast<size_t>(std::max(0, n_samples)));
    for (int i = 0; i < n_samples; ++i)
        clean[static_cast<size_t>(i)] = sanitize_sample(samples[i]);
    std::string raw(reinterpret_cast<const char*>(clean.data()),
                    clean.size() * sizeof(float));
    return httplib::detail::base64_encode(raw);
}

std::string encode_wav_base64(const float* samples, int n_samples, int sample_rate) {
    return httplib::detail::base64_encode(encode_wav_bytes(samples, n_samples, sample_rate));
}

std::string encode_pcm_s16_bytes(const float* samples, int n_samples) {
    std::string pcm;
    pcm.reserve(static_cast<std::size_t>(std::max(0, n_samples)) * 2);
    for (int i = 0; i < n_samples; ++i) {
        const int16_t value = static_cast<int16_t>(
            std::lrint(sanitize_sample(samples[i]) * 32767.0f));
        append_le16(pcm, static_cast<uint16_t>(value));
    }
    return pcm;
}

std::string encode_wav_bytes(const float* samples, int n_samples, int sample_rate) {
    const int safe_samples = std::max(0, n_samples);
    const uint32_t data_bytes = static_cast<uint32_t>(safe_samples) * 2;

    std::string wav;
    wav.reserve(44 + data_bytes);
    wav.append("RIFF", 4);
    append_le32(wav, 36 + data_bytes);
    wav.append("WAVEfmt ", 8);
    append_le32(wav, 16);
    append_le16(wav, 1);
    append_le16(wav, 1);
    append_le32(wav, static_cast<uint32_t>(sample_rate));
    append_le32(wav, static_cast<uint32_t>(sample_rate) * 2);
    append_le16(wav, 2);
    append_le16(wav, 16);
    wav.append("data", 4);
    append_le32(wav, data_bytes);

    for (int i = 0; i < safe_samples; ++i) {
        float v = sanitize_sample(samples[i]);
        int16_t pcm = static_cast<int16_t>(std::lrint(v * 32767.0f));
        append_le16(wav, static_cast<uint16_t>(pcm));
    }
    return wav;
}

DecodedAudio decode_audio_bytes(const std::string& bytes,
                                int target_rate,
                                int default_pcm_rate,
                                const std::string& format_hint,
                                double max_seconds) {
    if (bytes.empty())
        throw InvalidRequest("Reference audio decoded to empty bytes");
    try {
        if (format_hint == "wav" || (format_hint == "auto" && is_wav_bytes(bytes))) {
            audio::Waveform wav = audio::parse_wav_mono(bytes);
            return finish_decoding(std::move(wav.samples), wav.sample_rate, target_rate,
                                   max_seconds, "wav");
        }
        if (format_hint == "pcm_f32" || format_hint == "float32" || format_hint == "auto") {
            return decode_pcm_f32_bytes(
                bytes, default_pcm_rate > 0 ? default_pcm_rate : target_rate,
                target_rate, max_seconds);
        }
    } catch (const InvalidRequest&) {
        throw;
    } catch (const std::runtime_error& e) {
        throw InvalidRequest(e.what());
    }
    throw InvalidRequest("Unsupported reference audio format: " + format_hint);
}

DecodedAudio decode_audio_base64(const std::string& encoded,
                                  int target_rate,
                                  int default_pcm_rate,
                                  const std::string& format_hint,
                                  double max_seconds) {
    return decode_audio_bytes(base64_decode(encoded), target_rate, default_pcm_rate,
                              format_hint, max_seconds);
}

}  // namespace fish::routes
