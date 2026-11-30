// src/audio/wav.cc
#include "audio/wav.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace fish::audio {
namespace {

uint16_t read_le16(const std::string& s, size_t off) {
    return static_cast<uint16_t>(static_cast<unsigned char>(s[off]) |
           (static_cast<unsigned char>(s[off + 1]) << 8));
}

uint32_t read_le32(const std::string& s, size_t off) {
    return static_cast<uint32_t>(static_cast<unsigned char>(s[off])) |
           (static_cast<uint32_t>(static_cast<unsigned char>(s[off + 1])) << 8) |
           (static_cast<uint32_t>(static_cast<unsigned char>(s[off + 2])) << 16) |
           (static_cast<uint32_t>(static_cast<unsigned char>(s[off + 3])) << 24);
}

float sanitize_sample(float v) {
    if (!std::isfinite(v)) return 0.0f;
    return std::max(-1.0f, std::min(1.0f, v));
}

}  // namespace

void validate_sample_rate(int rate) {
    if (rate < kMinSampleRate || rate > kMaxSampleRate)
        throw std::runtime_error("Unsupported audio sample rate: " + std::to_string(rate));
}

Waveform parse_wav_mono(const std::string& bytes) {
    if (bytes.size() < 12 || bytes.compare(0, 4, "RIFF") != 0 ||
        bytes.compare(8, 4, "WAVE") != 0)
        throw std::runtime_error("Reference audio is not a WAV file");

    uint16_t audio_fmt = 0, channels = 0, bits = 0, block_align = 0;
    uint32_t sample_rate = 0;
    size_t data_off = 0, data_size = 0;
    bool have_fmt = false;

    for (size_t off = 12; bytes.size() - off >= 8;) {
        const std::string name = bytes.substr(off, 4);
        const size_t chunk_size = read_le32(bytes, off + 4);
        const size_t payload = off + 8;
        if (chunk_size > bytes.size() - payload)
            throw std::runtime_error("Truncated WAV chunk");

        if (name == "fmt ") {
            if (chunk_size < 16)
                throw std::runtime_error("Invalid WAV fmt chunk");
            audio_fmt = read_le16(bytes, payload);
            channels = read_le16(bytes, payload + 2);
            sample_rate = read_le32(bytes, payload + 4);
            block_align = read_le16(bytes, payload + 12);
            bits = read_le16(bytes, payload + 14);
            have_fmt = true;
        } else if (name == "data") {
            data_off = payload;
            data_size = chunk_size;
        }

        if (have_fmt && data_size) break;  // ignore anything after the audio

        // Chunks are word aligned; a final odd chunk may omit the pad byte.
        const size_t advance = chunk_size + (chunk_size & 1u);
        if (advance >= bytes.size() - payload) break;
        off = payload + advance;
    }

    if (!have_fmt || !data_size)
        throw std::runtime_error("WAV missing fmt or data chunk");

    const bool is_pcm = audio_fmt == 1 && (bits == 8 || bits == 16 || bits == 32);
    const bool is_float = audio_fmt == 3 && bits == 32;
    if (!is_pcm && !is_float)
        throw std::runtime_error(
            "Unsupported WAV format (need PCM 8/16/32-bit or IEEE float32, got fmt=" +
            std::to_string(audio_fmt) + " bits=" + std::to_string(bits) + ")");
    if (channels == 0 || channels > kMaxChannels)
        throw std::runtime_error("Unsupported WAV channel count: " + std::to_string(channels));
    // Every sample read below must stay inside its frame.
    const size_t bytes_per_sample = bits / 8;
    if (block_align != channels * bytes_per_sample)
        throw std::runtime_error("Invalid WAV block_align");
    if (sample_rate > static_cast<uint32_t>(kMaxSampleRate))
        throw std::runtime_error("Unsupported audio sample rate: " + std::to_string(sample_rate));
    validate_sample_rate(static_cast<int>(sample_rate));

    const size_t frames = data_size / block_align;
    if (frames == 0)
        throw std::runtime_error("WAV data chunk holds no complete frame");

    Waveform out;
    out.sample_rate = static_cast<int>(sample_rate);
    out.samples.resize(frames);
    const char* data = bytes.data() + data_off;

    for (size_t i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (size_t ch = 0; ch < channels; ++ch) {
            const char* p = data + i * block_align + ch * bytes_per_sample;
            if (is_float) {
                float v;
                std::memcpy(&v, p, sizeof(v));
                sum += v;
            } else if (bits == 32) {
                int32_t v;
                std::memcpy(&v, p, sizeof(v));
                sum += static_cast<float>(v) / 2147483648.0f;
            } else if (bits == 16) {
                int16_t v;
                std::memcpy(&v, p, sizeof(v));
                sum += static_cast<float>(v) / 32768.0f;
            } else {
                sum += (static_cast<float>(static_cast<uint8_t>(*p)) - 128.0f) / 128.0f;
            }
        }
        out.samples[i] = sanitize_sample(sum / channels);
    }
    return out;
}

std::vector<float> resample_sinc(const std::vector<float>& in, int in_rate, int out_rate) {
    if (in.empty() || in_rate == out_rate) return in;
    validate_sample_rate(in_rate);
    validate_sample_rate(out_rate);

    const int gcd = std::gcd(in_rate, out_rate);
    const int64_t orig_freq = in_rate / gcd;
    const int64_t new_freq = out_rate / gcd;
    const size_t out_len = std::max<size_t>(1, static_cast<size_t>(
        std::ceil(static_cast<double>(in.size()) * new_freq / orig_freq)));
    std::vector<float> out(out_len);

    constexpr double kPi = 3.14159265358979323846264338327950288;
    constexpr double kLowpassFilterWidth = 6.0;
    constexpr double kRolloff = 0.99;
    const double base_freq = std::min(orig_freq, new_freq) * kRolloff;
    const double scale = base_freq / orig_freq;
    // The window is zero beyond this many input samples from the output instant,
    // so only these taps need to be evaluated.
    const double radius = kLowpassFilterWidth * orig_freq / base_freq;
    const int64_t half_taps = static_cast<int64_t>(std::ceil(radius)) + 1;
    const int64_t taps = 2 * half_taps + 1;

    auto weight = [&](int64_t offset, int64_t phase) {
        double t = (static_cast<double>(offset) / orig_freq -
                    static_cast<double>(phase) / new_freq) * base_freq;
        if (t <= -kLowpassFilterWidth || t >= kLowpassFilterWidth) return 0.0;
        const double window = std::pow(std::cos(t * kPi / kLowpassFilterWidth / 2.0), 2.0);
        const double pix = t * kPi;
        const double s = std::abs(pix) < 1e-8 ? 1.0 : std::sin(pix) / pix;
        return s * window * scale;
    };

    // Common rate pairs reduce to a few hundred phases, worth tabulating.
    // Awkward pairs (e.g. 44101 -> 44100) are evaluated on the fly instead of
    // building a table with billions of entries.
    constexpr int64_t kMaxTableEntries = 1 << 20;
    const bool tabulate = new_freq <= kMaxTableEntries / taps;
    std::vector<double> table;
    if (tabulate) {
        table.resize(static_cast<size_t>(new_freq * taps));
        for (int64_t phase = 0; phase < new_freq; ++phase) {
            const int64_t center = phase * orig_freq / new_freq;
            for (int64_t k = 0; k < taps; ++k)
                table[static_cast<size_t>(phase * taps + k)] =
                    weight(center - half_taps + k, phase);
        }
    }

    const int64_t in_len = static_cast<int64_t>(in.size());
    for (size_t i = 0; i < out_len; ++i) {
        const int64_t frame = static_cast<int64_t>(i) / new_freq;
        const int64_t phase = static_cast<int64_t>(i) % new_freq;
        const int64_t center = phase * orig_freq / new_freq;
        const int64_t first = frame * orig_freq + center - half_taps;
        double sum = 0.0;
        for (int64_t k = 0; k < taps; ++k) {
            const int64_t src = first + k;
            if (src < 0 || src >= in_len) continue;
            const double w = tabulate
                ? table[static_cast<size_t>(phase * taps + k)]
                : weight(center - half_taps + k, phase);
            sum += static_cast<double>(in[static_cast<size_t>(src)]) * w;
        }
        out[i] = static_cast<float>(sum);
    }
    return out;
}

}  // namespace fish::audio
