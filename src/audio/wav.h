// src/audio/wav.h — WAV parsing and resampling shared by the CLI and HTTP server
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace fish::audio {

// Accepted source sample rates. The bound keeps a forged header from turning a
// small upload into an enormous resampled buffer.
constexpr int kMinSampleRate = 1000;
constexpr int kMaxSampleRate = 768000;
constexpr int kMaxChannels = 32;

struct Waveform {
    std::vector<float> samples;  // mono, at sample_rate
    int sample_rate = 0;
};

// Parse a RIFF/WAVE file (PCM 8/16/32-bit or IEEE float32) and downmix to mono.
// Non-finite samples become 0 and values are clamped to [-1, 1].
// Throws std::runtime_error on malformed or unsupported input.
Waveform parse_wav_mono(const std::string& bytes);

// Throws std::runtime_error when rate is outside the accepted range.
void validate_sample_rate(int rate);

// Windowed-sinc (Hann) low-pass resampling.
std::vector<float> resample_sinc(const std::vector<float>& in, int in_rate, int out_rate);

}  // namespace fish::audio
