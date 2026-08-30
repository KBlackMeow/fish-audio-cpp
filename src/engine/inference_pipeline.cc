// src/engine/inference_pipeline.cc
#include "engine/inference_pipeline.h"
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include <spdlog/spdlog.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string_view>
#include <numeric>
#include <random>
#include <unordered_map>

namespace fish {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kMaxRefCodeCacheEntries = 4;

void maybe_dump_codes(const std::vector<int32_t>& codes_flat, int B, int N, int T) {
    const char* path = std::getenv("FISH_DUMP_CODES");
    if (!path || !*path) return;
    std::ofstream f(path, std::ios::binary);
    if (!f.good()) {
        spdlog::warn("Cannot open FISH_DUMP_CODES path: {}", path);
        return;
    }
    int32_t hdr[3] = {B, N, T};
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(codes_flat.data()),
            codes_flat.size() * sizeof(int32_t));
    spdlog::info("  Dumped DAC codes to {} ([{}, {}, {}])", path, B, N, T);
}

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void log_profiling_summary(const TTSProfiling& p) {
    spdlog::info(
        "  Profiling: total={:.2f}ms tok={:.2f} prefill={:.2f} ar={:.2f} "
        "(embed={:.2f} decode={:.2f} logits={:.2f} sem_sample={:.2f} "
        "cb_decode={:.2f} cb_sample={:.2f} seq={:.2f}) dac={:.2f} copy={:.2f}",
        p.total_ms, p.tokenize_ms, p.prefill_ms, p.ar_decode_ms,
        p.decode_embed_ms, p.decode_step_ms, p.decode_logits_ms, p.semantic_sample_ms,
        p.codebook_decode_ms, p.codebook_sample_ms, p.seq_update_ms,
        p.dac_decode_ms, p.audio_copy_ms);
}

bool inference_debug_enabled() {
    const char* value = std::getenv("FISH_DEBUG_INFERENCE");
    return value && *value && std::string(value) != "0";
}

std::size_t hash_ref_audio(const float* samples, int count) {
    constexpr std::size_t kOffset = 1469598103934665603ull;
    constexpr std::size_t kPrime = 1099511628211ull;
    std::size_t hash = kOffset;
    const unsigned char* bytes = reinterpret_cast<const unsigned char*>(samples);
    const std::size_t nbytes = static_cast<std::size_t>(count) * sizeof(float);
    for (std::size_t i = 0; i < nbytes; ++i) {
        hash ^= static_cast<std::size_t>(bytes[i]);
        hash *= kPrime;
    }
    hash ^= static_cast<std::size_t>(count);
    hash *= kPrime;
    return hash;
}

void apply_repetition_penalty(std::vector<float>* logits,
                              const std::vector<int32_t>& generated_semantics,
                              int semantic_start,
                              int semantic_end,
                              int eos_id,
                              float repetition_penalty) {
    if (!logits || logits->empty()) return;
    if (std::abs(repetition_penalty - 1.0f) < 1e-6f) return;

    std::vector<char> seen(logits->size(), 0);
    for (int32_t token : generated_semantics) {
        int local_idx = -1;
        if (token >= semantic_start && token <= semantic_end) {
            local_idx = token - semantic_start;
        } else if (token == eos_id) {
            local_idx = static_cast<int>(logits->size()) - 1;
        }
        if (local_idx < 0 || local_idx >= static_cast<int>(logits->size()) || seen[local_idx]) {
            continue;
        }
        seen[local_idx] = 1;
        float& logit = (*logits)[local_idx];
        if (logit < 0.0f) logit *= repetition_penalty;
        else logit /= repetition_penalty;
    }
}

int32_t sample_semantic_with_penalty(const std::vector<float>& raw_logits,
                                     const std::vector<int32_t>& generated_semantics,
                                     int semantic_start,
                                     int semantic_size,
                                     int eos_id,
                                     float temperature,
                                     float top_p,
                                     int top_k,
                                     uint64_t seed,
                                     float repetition_penalty,
                                     bool compact_logits) {
    std::vector<float> logits;
    logits.reserve(static_cast<std::size_t>(semantic_size) + 1);
    if (compact_logits) {
        logits = raw_logits;
    } else {
        for (int i = 0; i < semantic_size; ++i) {
            logits.push_back(raw_logits[semantic_start + i]);
        }
        logits.push_back(raw_logits[eos_id]);
    }

    apply_repetition_penalty(&logits, generated_semantics, semantic_start,
                             semantic_start + semantic_size - 1,
                             eos_id, repetition_penalty);

    const int sz = static_cast<int>(logits.size());
    std::vector<int> sorted_idx(sz);
    std::iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::sort(sorted_idx.begin(), sorted_idx.end(),
              [&](int a, int b) { return logits[a] > logits[b]; });

    std::vector<float> sorted_probs(sz);
    float max_l = -1e30f;
    for (int i = 0; i < sz; ++i) {
        sorted_probs[i] = logits[sorted_idx[i]];
        max_l = std::max(max_l, sorted_probs[i]);
    }
    float sum_e = 0.0f;
    for (int i = 0; i < sz; ++i) {
        sorted_probs[i] = std::exp(sorted_probs[i] - max_l);
        sum_e += sorted_probs[i];
    }
    const float inv_sum = 1.0f / std::max(sum_e, 1e-20f);
    for (float& value : sorted_probs) value *= inv_sum;

    std::vector<char> to_remove(sz, 1);
    const int actual_k = std::min(std::max(top_k, 1), sz);
    float cumsum = 0.0f;
    for (int i = 0; i < sz; ++i) {
        cumsum += sorted_probs[i];
        if (i >= actual_k || (i > 0 && cumsum > top_p)) break;
        to_remove[sorted_idx[i]] = 0;
    }

    const float inv_temp = 1.0f / std::max(temperature, 1e-5f);
    max_l = -1e30f;
    for (int i = 0; i < sz; ++i) {
        if (to_remove[i]) logits[i] = -1e30f;
        else logits[i] *= inv_temp;
        max_l = std::max(max_l, logits[i]);
    }

    sum_e = 0.0f;
    for (int i = 0; i < sz; ++i) {
        logits[i] = std::exp(logits[i] - max_l);
        sum_e += logits[i];
    }
    const float inv_final_sum = 1.0f / std::max(sum_e, 1e-20f);
    for (float& value : logits) value *= inv_final_sum;

    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    const float r = dist(gen);
    float acc = 0.0f;
    for (int i = 0; i < sz; ++i) {
        acc += logits[i];
        if (r < acc) return i == sz - 1 ? eos_id : (semantic_start + i);
    }
    return semantic_start;
}

std::size_t utf8_prefix_len(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) return text.size();
    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    if (cut == 0) return max_bytes;
    return cut;
}

std::string trim_ascii(std::string_view text) {
    std::size_t start = 0;
    std::size_t end = text.size();
    while (start < end && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
    return std::string(text.substr(start, end - start));
}

bool starts_with_speaker_tag(std::string_view text, std::size_t pos) {
    return pos + 10 <= text.size() && text.substr(pos, 10) == "<|speaker:";
}

bool is_utf8_punctuation_at(std::string_view text, std::size_t pos, std::size_t* punct_len) {
    // Byte escapes avoid source-codepage damage on Windows builds.
    static const char* kPuncts[] = {
        "\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F"
    };
    for (const char* punct : kPuncts) {
        const std::size_t len = std::char_traits<char>::length(punct);
        if (pos + len <= text.size() && text.substr(pos, len) == punct) {
            *punct_len = len;
            return true;
        }
    }
    return false;
}

std::vector<std::string> split_text_units(const std::string& text) {
    std::vector<std::string> units;
    const std::string_view view(text);
    bool has_speaker = text.find("<|speaker:") != std::string::npos;

    if (has_speaker) {
        std::size_t pos = 0;
        while (pos < view.size()) {
            std::size_t next = view.size();
            for (std::size_t i = pos + 1; i < view.size(); ++i) {
                if (starts_with_speaker_tag(view, i)) {
                    next = i;
                    break;
                }
            }
            std::string piece = trim_ascii(view.substr(pos, next - pos));
            if (!piece.empty()) units.push_back(std::move(piece));
            pos = next;
        }
        return units;
    }

    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        std::size_t punct_len = 0;
        const bool sentence_break =
            c == '\n' || c == '.' || c == '!' || c == '?' ||
            is_utf8_punctuation_at(view, i, &punct_len);
        if (!sentence_break) {
            ++i;
            continue;
        }

        const std::size_t end = i + (punct_len > 0 ? punct_len : 1);
        std::string piece = trim_ascii(view.substr(start, end - start));
        if (!piece.empty()) units.push_back(std::move(piece));
        start = end;
        i = end;
    }
    if (start < text.size()) {
        std::string tail = trim_ascii(view.substr(start));
        if (!tail.empty()) units.push_back(std::move(tail));
    }
    if (units.empty()) {
        units.push_back(text);
    }
    return units;
}

std::vector<std::string> split_text_chunks(const std::string& text, int chunk_length) {
    // chunk_length is measured in Unicode code points. Prefer sentence
    // boundaries and hard-split only sentences longer than the target.
    if (chunk_length <= 0) {
        return {text};
    }

    std::vector<std::string> units = split_text_units(text);
    if (text.find("<|speaker:") != std::string::npos) {
        return units;
    }

    auto codepoint_count = [](std::string_view value) {
        std::size_t count = 0;
        for (unsigned char c : value) {
            if ((c & 0xC0) != 0x80) ++count;
        }
        return count;
    };
    auto prefix_bytes_for_codepoints = [](std::string_view value, std::size_t wanted) {
        std::size_t pos = 0;
        std::size_t count = 0;
        while (pos < value.size() && count < wanted) {
            ++pos;
            while (pos < value.size() &&
                   (static_cast<unsigned char>(value[pos]) & 0xC0) == 0x80) {
                ++pos;
            }
            ++count;
        }
        return pos;
    };

    std::vector<std::string> chunks;
    std::string current;
    std::size_t current_chars = 0;
    const std::size_t target = static_cast<std::size_t>(chunk_length);
    for (const std::string& unit : units) {
        std::string_view remaining(unit);
        while (!remaining.empty()) {
            const std::size_t remaining_chars = codepoint_count(remaining);
            const std::size_t capacity = target - current_chars;
            if (remaining_chars <= capacity) {
                current.append(remaining.data(), remaining.size());
                current_chars += remaining_chars;
                remaining = {};
                continue;
            }
            if (!current.empty()) {
                chunks.push_back(std::move(current));
                current.clear();
                current_chars = 0;
                continue;
            }
            const std::size_t bytes = prefix_bytes_for_codepoints(remaining, target);
            chunks.emplace_back(remaining.substr(0, bytes));
            remaining.remove_prefix(bytes);
        }
    }
    if (!current.empty()) chunks.push_back(std::move(current));
    return chunks.empty() ? std::vector<std::string>{text} : chunks;
}

void append_ids(std::vector<int32_t>& out, const std::vector<int>& ids) {
    for (int id : ids) out.push_back(static_cast<int32_t>(id));
}

void append_text_segment(
    std::vector<std::vector<int32_t>>& rows,
    const std::vector<int>& ids
) {
    if (rows.empty()) return;
    append_ids(rows[0], ids);
    for (std::size_t cb = 1; cb < rows.size(); ++cb) {
        rows[cb].insert(rows[cb].end(), ids.size(), 0);
    }
}

void append_code_segment(
    std::vector<std::vector<int32_t>>& rows,
    const std::vector<int32_t>& codes_flat,
    int num_codebooks,
    int code_len,
    int semantic_begin_id
) {
    if (rows.size() != static_cast<std::size_t>(num_codebooks + 1)) return;
    for (int t = 0; t < code_len; ++t) {
        rows[0].push_back(codes_flat[t] + semantic_begin_id);
    }
    for (int cb = 0; cb < num_codebooks; ++cb) {
        const int32_t* src = codes_flat.data() + static_cast<std::size_t>(cb) * code_len;
        rows[cb + 1].insert(rows[cb + 1].end(), src, src + code_len);
    }
}

std::vector<int32_t> flatten_rows(const std::vector<std::vector<int32_t>>& rows) {
    if (rows.empty()) return {};
    const int prompt_len = static_cast<int>(rows[0].size());
    std::vector<int32_t> prompt(rows.size() * static_cast<std::size_t>(prompt_len), 0);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        std::copy(rows[row].begin(), rows[row].end(),
                  prompt.begin() + row * static_cast<std::size_t>(prompt_len));
    }
    return prompt;
}

std::vector<int32_t> tail_code_frames(
    const std::vector<int32_t>& codes_flat,
    int num_codebooks,
    int code_len,
    int keep_frames
) {
    if (keep_frames <= 0 || code_len <= keep_frames) {
        return codes_flat;
    }
    const int start = code_len - keep_frames;
    std::vector<int32_t> trimmed(static_cast<std::size_t>(num_codebooks) * keep_frames);
    for (int cb = 0; cb < num_codebooks; ++cb) {
        const int32_t* src = codes_flat.data() + static_cast<std::size_t>(cb) * code_len + start;
        std::copy(src, src + keep_frames, trimmed.begin() + static_cast<std::size_t>(cb) * keep_frames);
    }
    return trimmed;
}

void append_code_frames(
    std::vector<int32_t>& dst,
    int dst_frames,
    const std::vector<int32_t>& src,
    int src_frames,
    int num_codebooks
) {
    if (src_frames <= 0 || src.empty()) return;
    std::vector<int32_t> joined(
        static_cast<std::size_t>(num_codebooks) * (dst_frames + src_frames));
    for (int cb = 0; cb < num_codebooks; ++cb) {
        auto out = joined.begin() + static_cast<std::size_t>(cb) *
            (dst_frames + src_frames);
        if (dst_frames > 0) {
            const auto old = dst.begin() + static_cast<std::size_t>(cb) * dst_frames;
            std::copy(old, old + dst_frames, out);
        }
        const auto added = src.begin() + static_cast<std::size_t>(cb) * src_frames;
        std::copy(added, added + src_frames, out + dst_frames);
    }
    dst = std::move(joined);
}

// Simple audio decoder: one-shot DAC decode with pre-allocated GPU buffers.
// Audio chunking for streaming is handled by the caller.
class IncrementalAudioStreamer {
public:
    IncrementalAudioStreamer(DACEngine* dac, int num_codebooks, TTSProfiling* profiling)
        : dac_(dac), num_codebooks_(num_codebooks), profiling_(profiling) {
        samples_per_frame_ = dac_->config().hop_length() * 4;
        crossfade_samples_ = std::max(1, dac_->config().sample_rate / 100);  // 10 ms
    }

    ~IncrementalAudioStreamer() {
        if (d_codes_) cudaFree(d_codes_);
        if (d_audio_) cudaFree(d_audio_);
    }

    IncrementalAudioStreamer(const IncrementalAudioStreamer&) = delete;
    IncrementalAudioStreamer& operator=(const IncrementalAudioStreamer&) = delete;

    // Decode all code frames in one shot — full DAC context, correct audio.
    std::vector<float> decode_full(const std::vector<int32_t>& codes_flat) {
        std::vector<float> audio;
        const int code_len = num_codebooks_ > 0
            ? static_cast<int>(codes_flat.size() / static_cast<std::size_t>(num_codebooks_))
            : 0;
        if (code_len > 0) decode_window(codes_flat.data(), code_len, audio);
        return audio;
    }

    // Append one generated DAC frame. Frames are decoded with left context and
    // a small right look-ahead; only the stable centre of each window is sent.
    void push_frame(
        const std::vector<int32_t>& frame,
        const std::function<void(const float*, int)>& callback,
        const Clock::time_point& request_start
    ) {
        if (static_cast<int>(frame.size()) != num_codebooks_) return;
        frame_major_codes_.insert(frame_major_codes_.end(), frame.begin(), frame.end());
        emit_ready(false, callback, request_start);
    }

    void finish(
        const std::function<void(const float*, int)>& callback,
        const Clock::time_point& request_start
    ) {
        emit_ready(true, callback, request_start);
        if (!pending_tail_.empty()) {
            emit_chunk(pending_tail_.data(), static_cast<int>(pending_tail_.size()),
                       callback, request_start);
            pending_tail_.clear();
        }
    }

    std::vector<float> take_audio() { return std::move(streamed_audio_); }

    // Seed with tail VQ codes (codebook-major) from the previous chunk so the
    // first decode window has real left context instead of starting cold.
    // These frames are treated as already emitted and are never sent to the
    // callback or appended to streamed_audio_.
    void seed_history(const std::vector<int32_t>& history_codes_cb_major, int history_frames) {
        if (history_frames <= 0) return;
        frame_major_codes_.resize(static_cast<std::size_t>(history_frames) * num_codebooks_);
        for (int cb = 0; cb < num_codebooks_; ++cb) {
            for (int t = 0; t < history_frames; ++t) {
                frame_major_codes_[static_cast<std::size_t>(t) * num_codebooks_ + cb] =
                    history_codes_cb_major[static_cast<std::size_t>(cb) * history_frames + t];
            }
        }
        emitted_frames_ = history_frames;
    }

private:
    static constexpr int kEmitFrames = 24;
    static constexpr int kLeftContextFrames = 8;
    static constexpr int kRightContextFrames = 8;

    void emit_chunk(
        const float* samples,
        int count,
        const std::function<void(const float*, int)>& callback,
        const Clock::time_point& request_start
    ) {
        if (count <= 0) return;
        streamed_audio_.insert(streamed_audio_.end(), samples, samples + count);
        if (callback) callback(samples, count);
        if (profiling_) {
            if (profiling_->first_audio_ms == 0.0)
                profiling_->first_audio_ms = elapsed_ms(request_start);
            profiling_->streamed_audio_chunks += 1;
        }
    }

    void emit_ready(
        bool flush,
        const std::function<void(const float*, int)>& callback,
        const Clock::time_point& request_start
    ) {
        const int total_frames = static_cast<int>(frame_major_codes_.size()) / num_codebooks_;
        while (emitted_frames_ < total_frames) {
            const int remaining = total_frames - emitted_frames_;
            const int emit_frames = std::min(kEmitFrames, remaining);
            if (!flush && remaining < kEmitFrames + kRightContextFrames) return;

            const int window_start = std::max(0, emitted_frames_ - kLeftContextFrames);
            const int window_end = flush
                ? total_frames
                : emitted_frames_ + emit_frames + kRightContextFrames;
            const int window_frames = window_end - window_start;
            std::vector<int32_t> window_codes(
                static_cast<std::size_t>(num_codebooks_) * window_frames);
            for (int cb = 0; cb < num_codebooks_; ++cb) {
                for (int t = 0; t < window_frames; ++t) {
                    window_codes[static_cast<std::size_t>(cb) * window_frames + t] =
                        frame_major_codes_[static_cast<std::size_t>(window_start + t) * num_codebooks_ + cb];
                }
            }

            std::vector<float> window_audio;
            decode_window(window_codes.data(), window_frames, window_audio);
            if (profiling_) profiling_->streamed_dac_calls += 1;

            const int sample_offset = (emitted_frames_ - window_start) * samples_per_frame_;
            const int wanted_samples = emit_frames * samples_per_frame_;
            const int available_samples = std::max(
                0, static_cast<int>(window_audio.size()) - sample_offset);
            const int emit_samples = std::min(wanted_samples, available_samples);
            if (emit_samples <= 0) return;

            const float* samples = window_audio.data() + sample_offset;
            std::vector<float> output;
            if (!pending_tail_.empty()) {
                const int overlap = std::min(
                    static_cast<int>(pending_tail_.size()), sample_offset);
                output.reserve(static_cast<std::size_t>(overlap + emit_samples));
                const float* redecoded_tail = window_audio.data() + sample_offset - overlap;
                for (int i = 0; i < overlap; ++i) {
                    const float alpha = static_cast<float>(i + 1) / (overlap + 1);
                    output.push_back(pending_tail_[pending_tail_.size() - overlap + i] * (1.0f - alpha)
                                     + redecoded_tail[i] * alpha);
                }
            }

            const int hold = std::min(crossfade_samples_, emit_samples);
            const int immediate = emit_samples - hold;
            output.insert(output.end(), samples, samples + immediate);
            pending_tail_.assign(samples + immediate, samples + emit_samples);
            emit_chunk(output.data(), static_cast<int>(output.size()), callback, request_start);
            emitted_frames_ += emit_frames;
        }
    }

    void decode_window(const int32_t* codes, int frames, std::vector<float>& audio) {
        const int max_out = frames * samples_per_frame_ * 2;
        int audio_len = 0;

        // Reuse pre-allocated GPU buffers — avoid cudaMalloc/cudaFree stalls.
        const size_t codes_bytes = static_cast<size_t>(num_codebooks_) * frames * sizeof(int32_t);
        if (codes_bytes > d_codes_cap_) {
            if (d_codes_) cudaFree(d_codes_);
            CUDA_CHECK(cudaMalloc(&d_codes_, codes_bytes));
            d_codes_cap_ = codes_bytes;
        }
        const size_t audio_bytes = static_cast<size_t>(max_out) * sizeof(float);
        if (audio_bytes > d_audio_cap_) {
            if (d_audio_) cudaFree(d_audio_);
            CUDA_CHECK(cudaMalloc(&d_audio_, audio_bytes));
            d_audio_cap_ = audio_bytes;
        }

        CUDA_CHECK(cudaMemcpy(d_codes_, codes, codes_bytes, cudaMemcpyHostToDevice));

        const auto dac_start = Clock::now();
        dac_->decode(d_codes_, 1, frames, d_audio_, &audio_len, max_out);
        if (profiling_) profiling_->dac_decode_ms += elapsed_ms(dac_start);

        const auto copy_start = Clock::now();
        audio.resize(static_cast<std::size_t>(audio_len));
        CUDA_CHECK(cudaMemcpy(audio.data(), d_audio_, audio.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (profiling_) profiling_->audio_copy_ms += elapsed_ms(copy_start);
    }

    DACEngine* dac_;
    int num_codebooks_;
    TTSProfiling* profiling_;
    int samples_per_frame_ = 0;
    int32_t* d_codes_ = nullptr;
    float* d_audio_ = nullptr;
    size_t d_codes_cap_ = 0;
    size_t d_audio_cap_ = 0;
    std::vector<int32_t> frame_major_codes_;
    std::vector<float> streamed_audio_;
    std::vector<float> pending_tail_;
    int emitted_frames_ = 0;
    int crossfade_samples_ = 0;
};

}  // namespace

InferencePipeline::InferencePipeline(
    std::unique_ptr<DualAREngine> dual_ar,
    std::unique_ptr<DACEngine> dac,
    std::unique_ptr<BlockManager> block_mgr,
    std::unique_ptr<Tokenizer> tokenizer
) : dual_ar_(std::move(dual_ar)),
    dac_(std::move(dac)),
    block_mgr_(std::move(block_mgr)),
    tokenizer_(std::move(tokenizer))
{
    // All GPU operations use dual_ar_->stream() — no separate pipeline stream.
    spdlog::info("InferencePipeline: using unified CUDA stream");
}

InferencePipeline::~InferencePipeline() {
    // No separate stream to destroy — DualAR owns the stream.
}

int InferencePipeline::sample_rate() const {
    return dac_->config().sample_rate;
}

TTSOutput InferencePipeline::run(
    const std::string& text,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed,
    float repetition_penalty
) {
    ChunkedStreamingRequest req;
    req.target_text = text;
    req.max_new_tokens = max_new_tokens;
    req.temperature = temperature;
    req.top_p = top_p;
    req.repetition_penalty = repetition_penalty;
    req.top_k = top_k;
    req.seed = seed;
    req.chunk_length = 0;
    req.history_frames = 0;
    req.has_reference = false;
    return run_chunked_streaming(req, {});
}

TTSOutput InferencePipeline::run_streaming(
    const std::string& text,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed,
    float repetition_penalty,
    StreamCallback callback
) {
    ChunkedStreamingRequest req;
    req.target_text = text;
    req.max_new_tokens = max_new_tokens;
    req.temperature = temperature;
    req.top_p = top_p;
    req.repetition_penalty = repetition_penalty;
    req.top_k = top_k;
    req.seed = seed;
    req.chunk_length = 120;
    req.history_frames = 0;
    req.has_reference = false;
    return run_chunked_streaming(req, callback);

#if 0
    spdlog::info("InferencePipeline::run: text='{}' max_new={}", text, max_new_tokens);
    const auto total_start = Clock::now();
    TTSProfiling profiling;
    const bool debug_inference = inference_debug_enabled();

    // ── Use DualAR's stream for ALL GPU operations (no separate pipeline stream) ──
    cudaStream_t stream = dual_ar_->stream();

    int dim = dual_ar_->config().dim;
    int num_codebooks = dual_ar_->config().num_codebooks;
    int codebook_dim = 1 + num_codebooks;
    int vocab_size = dual_ar_->config().vocab_size;

    // Step 1: Tokenize
    const auto tokenize_start = Clock::now();
    auto token_ids = tokenizer_->encode(text);
    profiling.tokenize_ms = elapsed_ms(tokenize_start);
    int prompt_len = static_cast<int>(token_ids.size());
    profiling.prompt_tokens = prompt_len;
    spdlog::info("  Tokenized: {} tokens", prompt_len);

    // Step 2: Build prompt tensor [1, codebook_dim, prompt_len]
    std::vector<int32_t> h_prompt(codebook_dim * prompt_len, 0);
    for (int t = 0; t < prompt_len; t++) {
        h_prompt[t] = token_ids[t];  // semantic channel
    }

    int32_t* d_prompt;
    CUDA_CHECK(cudaMalloc(&d_prompt, h_prompt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_prompt, h_prompt.data(),
                          h_prompt.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));

    // Step 3: Allocate blocks
    Sequence seq;
    seq.seq_id = 0;
    if (max_new_tokens < 0 || prompt_len + max_new_tokens > dual_ar_->config().max_seq_len) {
        spdlog::error("Requested context exceeds model limit: prompt={} max_new={} limit={}",
                      prompt_len, max_new_tokens, dual_ar_->config().max_seq_len);
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    int n_blocks = (prompt_len + max_new_tokens + 15) / 16;
    if (!block_mgr_->ensure_capacity(n_blocks)) {
        spdlog::error("Cannot expand KV cache to {} blocks", n_blocks);
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    if (!block_mgr_->allocate_blocks(seq, n_blocks)) {
        spdlog::error("Not enough blocks");
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    seq.seq_len = prompt_len;
    seq.status = Sequence::RUNNING;

    // Step 4: Sync block table to GPU
    int32_t* d_block_table;
    int32_t* d_seq_len;
    CUDA_CHECK(cudaMalloc(&d_block_table, n_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_len, sizeof(int32_t)));

    std::vector<int32_t> h_bt(n_blocks, -1);
    for (size_t i = 0; i < seq.block_table.size(); i++)
        h_bt[i] = static_cast<int32_t>(seq.block_table[i]);
    CUDA_CHECK(cudaMemcpy(d_block_table, h_bt.data(), n_blocks * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq_len, &seq.seq_len, sizeof(int32_t),
                          cudaMemcpyHostToDevice));

    // Step 5: Prefill
    __half *d_hidden, *d_fast;
    CUDA_CHECK(cudaMalloc(&d_hidden, dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_fast, dim * sizeof(__half)));

    const auto prefill_start = Clock::now();
    dual_ar_->prefill(d_prompt, 1, prompt_len, 1,
                      block_mgr_->k_cache(), block_mgr_->v_cache(),
                      d_block_table, d_seq_len,
                      d_hidden, d_fast, n_blocks);
    profiling.prefill_ms = elapsed_ms(prefill_start);

    // Diagnostic: verify prefill hidden state varies with input
    if (debug_inference) {
        std::vector<__half> h_hidden(dim);
        CUDA_CHECK(cudaMemcpy(h_hidden.data(), d_hidden, dim * sizeof(__half), cudaMemcpyDeviceToHost));
        float l2 = 0.f, first10 = 0.f;
        for (int i = 0; i < dim; i++) {
            float v = __half2float(h_hidden[i]);
            l2 += v * v;
            if (i < 10) first10 += std::abs(v);
        }
        spdlog::info("  [DEBUG] Prefill hidden L2-norm={:.3f} first10-abs={:.3f}", std::sqrt(l2), first10);
    }

    // Step 6: Decode loop
    int im_end_id = tokenizer_->im_end_id();
    std::vector<int32_t> generated;
    bool cancelled = false;
    IncrementalAudioStreamer audio_streamer(dac_.get(), num_codebooks, &profiling);
    int sem_start = dual_ar_->config().semantic_begin_id;  // 151678
    int sem_end   = dual_ar_->config().semantic_end_id;    // 155773
    int eos_id    = dual_ar_->config().im_end_token_id;    // 151645
    int sem_range = sem_end - sem_start + 1;
    static constexpr int RAS_WIN_SIZE = 10;
    static constexpr float RAS_HIGH_TEMP = 1.0f;
    static constexpr float RAS_HIGH_TOP_P = 0.9f;

    // Pre-allocate logits and token buffers on GPU
    __half* d_logits;
    int32_t* d_tokens;
    __half* d_codebook_logits;
    __half* d_embed;  // combined embedding for each decode step
    int32_t* d_codebook_tokens;
    int32_t* d_codebook_tokens_next;
    int32_t* d_sem_current;
    int32_t* d_sem_next;
    int32_t* d_sem_high;
    int32_t* d_sem_history;
    int32_t* d_generated_tokens;
    CUDA_CHECK(cudaMalloc(&d_logits,          vocab_size * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tokens,           2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_codebook_logits,
                          dual_ar_->config().codebook_size * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_embed,            dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_codebook_tokens,  num_codebooks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_codebook_tokens_next, num_codebooks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sem_current,      sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sem_next,         sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sem_high,         sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sem_history,      5 * RAS_WIN_SIZE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_generated_tokens,
                          static_cast<size_t>(max_new_tokens) * (1 + num_codebooks) * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_sem_history, 0xff, 5 * RAS_WIN_SIZE * sizeof(int32_t), stream));
    int32_t h_sample_token = 0;

    auto sample_range = [&](int sz, int id_start, float temp, float tp, int tk, uint64_t rng) -> int32_t {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_range(
            d_codebook_logits, d_tokens, 1, dual_ar_->config().codebook_size,
            id_start, sz, temp, tp, tk, rng, stream);
        CUDA_CHECK(cudaMemcpy(&h_sample_token, d_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
        profiling.codebook_sample_ms += elapsed_ms(sample_start);
        return h_sample_token;
    };

    auto sample_range_device = [&](int32_t* out_token, int sz, int id_start,
                                   float temp, float tp, int tk, uint64_t rng) {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_range(
            d_codebook_logits, out_token, 1, dual_ar_->config().codebook_size,
            id_start, sz, temp, tp, tk, rng, stream);
        profiling.codebook_sample_ms += elapsed_ms(sample_start);
    };

    auto sample_semantic_device = [&](int32_t* out_token, float temp, float tp, int tk, uint64_t rng) {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_semantic_eos(
            d_logits, out_token, 1, vocab_size, sem_start, sem_range, eos_id,
            temp, tp, tk, rng, stream);
        profiling.semantic_sample_ms += elapsed_ms(sample_start);
    };

    std::vector<__half> h_logits_fp16;

    auto sample_semantic = [&](float temp, float tp, int tk, uint64_t rng) -> int32_t {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_semantic_eos(
            d_logits, d_tokens, 1, vocab_size, sem_start, sem_range, eos_id,
            temp, tp, tk, rng, stream);
        CUDA_CHECK(cudaMemcpy(&h_sample_token, d_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
        profiling.semantic_sample_ms += elapsed_ms(sample_start);
        return h_sample_token;
    };

    // ---- Prefill logits → first semantic token ----
    {
        const auto logits_start = Clock::now();
        dual_ar_->get_logits(d_hidden, d_logits, 1);
        profiling.decode_logits_ms += elapsed_ms(logits_start);
    }

    // Debug: dump top-10 semantic logits after prefill
    if (debug_inference) {
        int total_dbg = sem_start + sem_range;
        h_logits_fp16.resize(total_dbg);
        CUDA_CHECK(cudaMemcpy(h_logits_fp16.data(), d_logits,
                              total_dbg * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<int> dbg_idx(sem_range);
        std::iota(dbg_idx.begin(), dbg_idx.end(), 0);
        std::partial_sort(dbg_idx.begin(), dbg_idx.begin() + 10, dbg_idx.end(),
            [&](int a, int b){ return __half2float(h_logits_fp16[sem_start+a]) > __half2float(h_logits_fp16[sem_start+b]); });
        spdlog::info("  [DEBUG] Prefill top-10 sem logits (id=begin+offset):");
        for (int i = 0; i < 10; i++) {
            int id = sem_start + dbg_idx[i];
            spdlog::info("    id={} logit={:.3f}", id, __half2float(h_logits_fp16[id]));
        }
        // Also show eos logit (copy from GPU first)
        {
            __half h_eos;
            CUDA_CHECK(cudaMemcpy(&h_eos, d_logits + eos_id, sizeof(__half),
                                  cudaMemcpyDeviceToHost));
            spdlog::info("    id={} (eos) logit={:.3f}", eos_id,
                         __half2float(h_eos));
        }
    }

    int32_t sem = sample_semantic(temperature, top_p, top_k,
                                  static_cast<uint64_t>(seed));
    spdlog::info("  Prefill → first sem token: {}", sem);
    if (sem == eos_id) {
        spdlog::info("  EOS after prefill — no tokens generated");
        goto decode_done;
    }

    {
    int cb_size  = dual_ar_->config().codebook_size;
    int sem_begin = dual_ar_->config().semantic_begin_id;
    CUDA_CHECK(cudaMemcpyAsync(d_sem_current, &sem, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sem_history, &sem, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    auto gen_codebooks_device_sem = [&](const int32_t* d_sem_token, int32_t* d_cb_out,
                                        uint64_t base_rng,
                                        float cb_temp, float cb_top_p, int cb_top_k) {
        const auto cb_start = Clock::now();
        kernels::semantic_to_codebook0(
            d_sem_token, d_cb_out, sem_begin, cb_size, 1, stream);
        dual_ar_->fast_codebook_decode(d_hidden, nullptr, d_codebook_logits,
                                       1, 0, 0, false);
        for (int cb = 1; cb < num_codebooks; cb++) {
            dual_ar_->fast_codebook_decode_device(d_hidden, nullptr, d_codebook_logits,
                                                  1, cb, d_cb_out + (cb - 1));
            sample_range_device(d_cb_out + cb, cb_size, 0,
                                cb_temp, cb_top_p, cb_top_k, base_rng + cb);
        }
        profiling.codebook_decode_ms += elapsed_ms(cb_start);
    };

    gen_codebooks_device_sem(d_sem_current, d_codebook_tokens,
                             static_cast<uint64_t>(seed), temperature, top_p, top_k);

    // ---- Autoregressive loop ----
    // Python flow at each step k:
    //   1. slow_decode( embed[sem_k, cbs_k] ) → hidden
    //   2. get_logits(hidden) → sample sem_{k+1}
    //   3. fast_decoder(hidden) → cbs_{k+1}
    //   4. record frame k = [sem_k, cbs_k]
    const auto ar_decode_start = Clock::now();
    int generated_steps = 0;
    for (int step = 0; step < max_new_tokens; step++) {
        // 1. Embed [sem, cbs] for THIS frame (same step)
        const auto embed_start = Clock::now();
        dual_ar_->embed_for_decode_device(d_sem_current, d_codebook_tokens, d_embed, stream);
        profiling.decode_embed_ms += elapsed_ms(embed_start);

        // seq_len must include the current position being written (prompt_len + step),
        // so the attention covers positions 0..prompt_len+step (inclusive).
        int32_t cur_seq_len = prompt_len + step + 1;
        const auto seq_start = Clock::now();
        CUDA_CHECK(cudaMemcpy(d_seq_len, &cur_seq_len, sizeof(int32_t),
                              cudaMemcpyHostToDevice));
        profiling.seq_update_ms += elapsed_ms(seq_start);

        // 2. Slow decode at position prompt_len+step
        const auto decode_start = Clock::now();
        dual_ar_->decode_step(d_embed, 1, prompt_len + step,
                              block_mgr_->k_cache(), block_mgr_->v_cache(),
                              d_block_table, d_seq_len,
                              d_hidden, d_hidden, h_bt.data(), n_blocks);
        profiling.decode_step_ms += elapsed_ms(decode_start);

        // 3. Sample next semantic token (normal + RAS high-temp fallback)
        {
            const auto logits_start = Clock::now();
            dual_ar_->get_logits(d_hidden, d_logits, 1);
            profiling.decode_logits_ms += elapsed_ms(logits_start);
        }
        sample_semantic_device(d_sem_next, temperature, top_p, top_k,
                               static_cast<uint64_t>(seed) + step + 1);
        sample_semantic_device(d_sem_high, RAS_HIGH_TEMP, RAS_HIGH_TOP_P, top_k,
                               static_cast<uint64_t>(seed) + step + 1 + 1000000);
        kernels::ras_sample(d_sem_next, d_sem_high, d_sem_history,
                            sem_start, sem_end, 1, RAS_WIN_SIZE, stream);

        // 4. Generate NEXT frame's codebooks from this hidden state
        gen_codebooks_device_sem(d_sem_next, d_codebook_tokens_next,
                                 static_cast<uint64_t>(seed) + (step + 1) * num_codebooks,
                                 temperature, top_p, top_k);
        kernels::pack_semantic_codebooks(
            d_sem_current, d_codebook_tokens,
            d_generated_tokens + static_cast<size_t>(step) * (1 + num_codebooks),
            num_codebooks, 1, stream);
        kernels::semantic_history_update(d_sem_history, d_sem_next, 1, RAS_WIN_SIZE, stream);
        CUDA_CHECK(cudaMemcpy(&h_sample_token, d_sem_next, sizeof(int32_t), cudaMemcpyDeviceToHost));
        int32_t next_sem = h_sample_token;
        generated_steps += 1;

        // Streaming: report progress (audio chunks are sent after full DAC decode)
        if (callback.on_progress) {
            callback.on_progress(step, max_new_tokens);
        }

        // Diagnostic: log first 5 semantic tokens + codebook ranges
        if (debug_inference && step < 5) {
            spdlog::info("  step={} sem={} next_sem={}", step, sem, next_sem);
        }

        // Advance
        sem = next_sem;
        std::swap(d_sem_current, d_sem_next);
        std::swap(d_codebook_tokens, d_codebook_tokens_next);
        if (sem == eos_id) break;
    }
    profiling.ar_decode_ms = elapsed_ms(ar_decode_start);
    generated.resize(static_cast<size_t>(generated_steps) * (1 + num_codebooks));
    if (!generated.empty()) {
        CUDA_CHECK(cudaMemcpy(generated.data(), d_generated_tokens,
                              generated.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    }
    }
    decode_done:

    int code_len = static_cast<int>(generated.size()) / (1 + num_codebooks);
    profiling.generated_frames = code_len;
    spdlog::info("  Generated {} frames ({}+{} tokens each)",
                 code_len, 1, num_codebooks);

    // Safety: if nothing generated, return silence instead of crashing
    if (code_len == 0) {
        spdlog::info("  No frames generated — returning silence");
        block_mgr_->free_blocks(seq);
        CUDA_CHECK(cudaFree(d_prompt));
        CUDA_CHECK(cudaFree(d_block_table));
        CUDA_CHECK(cudaFree(d_seq_len));
        CUDA_CHECK(cudaFree(d_hidden));
        CUDA_CHECK(cudaFree(d_fast));
        CUDA_CHECK(cudaFree(d_logits));
        CUDA_CHECK(cudaFree(d_tokens));
        CUDA_CHECK(cudaFree(d_codebook_logits));
        CUDA_CHECK(cudaFree(d_embed));
        CUDA_CHECK(cudaFree(d_codebook_tokens));
        CUDA_CHECK(cudaFree(d_codebook_tokens_next));
        CUDA_CHECK(cudaFree(d_sem_current));
        CUDA_CHECK(cudaFree(d_sem_next));
        CUDA_CHECK(cudaFree(d_sem_high));
        CUDA_CHECK(cudaFree(d_sem_history));
        CUDA_CHECK(cudaFree(d_generated_tokens));
        profiling.total_ms = elapsed_ms(total_start);
        log_profiling_summary(profiling);
        return {std::vector<float>(), std::vector<int32_t>(), dac_->config().sample_rate, profiling};
    }

    // Step 7: DAC decode — decode all codes at once, then stream audio in chunks
    // generated layout: [sem_0, cb0_0, cb1_0, ..., sem_1, cb0_1, ...] × code_len
    int stride  = 1 + num_codebooks;
    spdlog::info("  DAC input: {} code frames x {} codebooks", code_len, num_codebooks);
    std::vector<int32_t> codes_flat(num_codebooks * code_len, 0);
    for (int i = 0; i < code_len; i++) {
        for (int cb = 0; cb < num_codebooks; cb++) {
            codes_flat[cb * code_len + i] = generated[i * stride + 1 + cb];
        }
    }
    // Diagnostic: log code value ranges per codebook
    for (int cb = 0; cb < num_codebooks; cb++) {
        int cb_min = INT32_MAX, cb_max = INT32_MIN;
        for (int i = 0; i < code_len; i++) {
            int v = codes_flat[cb * code_len + i];
            if (v < cb_min) cb_min = v;
            if (v > cb_max) cb_max = v;
        }
        spdlog::info("  cb[{}] range: [{}, {}]", cb, cb_min, cb_max);
    }
    maybe_dump_codes(codes_flat, 1, num_codebooks, code_len);

    // One-shot DAC decode of all codes (full context, no incremental windows)
    std::vector<float> full_audio = audio_streamer.decode_full(codes_flat);

    // Stream audio in ~100ms chunks when a callback is registered
    if (callback.on_audio_chunk) {
        const int chunk_samples = dac_->config().sample_rate / 10;  // 100 ms
        for (int off = 0; off < static_cast<int>(full_audio.size()); off += chunk_samples) {
            int n = std::min(chunk_samples, static_cast<int>(full_audio.size()) - off);
            callback.on_audio_chunk(full_audio.data() + off, n);
            if (profiling.streamed_audio_chunks == 0 && profiling.first_audio_ms == 0.0)
                profiling.first_audio_ms = elapsed_ms(total_start);
            profiling.streamed_audio_chunks += 1;
        }
    }

    TTSOutput audio_result;
    audio_result.generated_codes = codes_flat;
    audio_result.sample_rate = dac_->config().sample_rate;
    audio_result.audio_samples = std::move(full_audio);
    const int audio_len = static_cast<int>(audio_result.audio_samples.size());

    spdlog::info("  Audio: {} samples ({:.2f}s @ {}Hz)",
                 audio_len, static_cast<double>(audio_len) / dac_->config().sample_rate,
                 dac_->config().sample_rate);

    // Step 8: Cleanup — all synchronous, unified stream
    block_mgr_->free_blocks(seq);
    CUDA_CHECK(cudaFree(d_prompt));
    CUDA_CHECK(cudaFree(d_block_table));
    CUDA_CHECK(cudaFree(d_seq_len));
    CUDA_CHECK(cudaFree(d_hidden));
    CUDA_CHECK(cudaFree(d_fast));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_codebook_logits));
    CUDA_CHECK(cudaFree(d_embed));
    CUDA_CHECK(cudaFree(d_codebook_tokens));
    CUDA_CHECK(cudaFree(d_codebook_tokens_next));
    CUDA_CHECK(cudaFree(d_sem_current));
    CUDA_CHECK(cudaFree(d_sem_next));
    CUDA_CHECK(cudaFree(d_sem_high));
    CUDA_CHECK(cudaFree(d_sem_history));
    CUDA_CHECK(cudaFree(d_generated_tokens));
    profiling.total_ms = elapsed_ms(total_start);
    audio_result.profiling = profiling;
    log_profiling_summary(audio_result.profiling);
    return audio_result;
#endif
}

TTSOutput InferencePipeline::run_with_prompt_file(
    const std::string& prompt_path,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed
) {
    spdlog::info("InferencePipeline::run_with_prompt_file: path='{}'", prompt_path);

    std::ifstream pf(prompt_path, std::ios::binary);
    if (!pf.good()) {
        spdlog::error("Cannot open prompt file: {}", prompt_path);
        return {};
    }
    int32_t hdr[2];
    if (!pf.read(reinterpret_cast<char*>(hdr), 2 * sizeof(int32_t))) {
        spdlog::error("Prompt file is too small: {}", prompt_path);
        return {};
    }
    int file_num_cb = hdr[0];
    int prompt_len   = hdr[1];
    if (file_num_cb <= 0 || prompt_len <= 0) {
        spdlog::error("Invalid prompt header: num_codebooks={} prompt_len={}",
                      file_num_cb, prompt_len);
        return {};
    }
    int cb_dim = file_num_cb + 1;
    int model_num_cb = dual_ar_->config().num_codebooks;
    if (file_num_cb != model_num_cb) {
        spdlog::error("Prompt num_codebooks={} ≠ model num_codebooks={}", file_num_cb, model_num_cb);
        return {};
    }
    size_t data_sz = static_cast<size_t>(cb_dim) * prompt_len;
    std::vector<int32_t> h_prompt(data_sz);
    if (!pf.read(reinterpret_cast<char*>(h_prompt.data()), data_sz * sizeof(int32_t))) {
        spdlog::error("Prompt file is truncated: expected {} int32 payload values", data_sz);
        return {};
    }
    spdlog::info("  Prompt file: num_codebooks={} prompt_len={}", file_num_cb, prompt_len);
    return run_with_prompt_tensor(
        h_prompt, file_num_cb, prompt_len, max_new_tokens, temperature, top_p, top_k, seed, 1.1f);
}

TTSOutput InferencePipeline::run_with_prompt_tensor(
    const std::vector<int32_t>& h_prompt,
    int num_codebooks,
    int prompt_len,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed,
    float repetition_penalty,
    StreamCallback callback,
    const std::vector<int32_t>* dac_seed_codes,
    int dac_seed_frames
) {
    const auto total_start = Clock::now();
    TTSProfiling profiling;
    profiling.prompt_tokens = prompt_len;

    cudaStream_t stream = dual_ar_->stream();
    int dim = dual_ar_->config().dim;
    int cb_dim = num_codebooks + 1;
    int vocab_size = dual_ar_->config().vocab_size;
    const bool debug_inference = inference_debug_enabled();

    int32_t* d_prompt;
    const size_t data_sz = h_prompt.size();
    CUDA_CHECK(cudaMalloc(&d_prompt, data_sz * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_prompt, h_prompt.data(),
                          data_sz * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Block manager
    Sequence seq;
    seq.seq_id = 0;
    if (max_new_tokens < 0 || prompt_len + max_new_tokens > dual_ar_->config().max_seq_len) {
        spdlog::error("Requested context exceeds model limit: prompt={} max_new={} limit={}",
                      prompt_len, max_new_tokens, dual_ar_->config().max_seq_len);
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    int n_blocks = (prompt_len + max_new_tokens + 15) / 16;
    if (!block_mgr_->ensure_capacity(n_blocks)) {
        spdlog::error("Cannot expand KV cache to {} blocks", n_blocks);
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    if (!block_mgr_->allocate_blocks(seq, n_blocks)) {
        spdlog::error("Not enough blocks");
        CUDA_CHECK(cudaFree(d_prompt));
        return {};
    }
    seq.seq_len = prompt_len;
    seq.status = Sequence::RUNNING;

    int32_t* d_block_table;
    int32_t* d_seq_len;
    CUDA_CHECK(cudaMalloc(&d_block_table, n_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_seq_len, sizeof(int32_t)));
    std::vector<int32_t> h_bt(n_blocks, -1);
    for (size_t i = 0; i < seq.block_table.size(); i++)
        h_bt[i] = static_cast<int32_t>(seq.block_table[i]);
    CUDA_CHECK(cudaMemcpy(d_block_table, h_bt.data(), n_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq_len, &seq.seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));

    // GPU buffers
    __half *d_hidden, *d_fast;
    CUDA_CHECK(cudaMalloc(&d_hidden, dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_fast, dim * sizeof(__half)));

    const auto prefill_start = Clock::now();
    dual_ar_->prefill(d_prompt, 1, prompt_len, cb_dim,
                      block_mgr_->k_cache(), block_mgr_->v_cache(),
                      d_block_table, d_seq_len,
                      d_hidden, d_fast, n_blocks);
    profiling.prefill_ms = elapsed_ms(prefill_start);

    if (debug_inference) {
        std::vector<__half> h_hidden(dim);
        CUDA_CHECK(cudaMemcpy(h_hidden.data(), d_hidden, dim * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        double sum = 0.0, weighted = 0.0, l2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            const float value = __half2float(h_hidden[i]);
            sum += value;
            weighted += value * static_cast<double>(i + 1);
            l2 += static_cast<double>(value) * value;
        }
        spdlog::info("  Prefill hidden checksum: sum={:.6f} weighted={:.6f} l2={:.6f}",
                     sum, weighted, l2);
    }

    int eos_id    = dual_ar_->config().im_end_token_id;
    int sem_start = dual_ar_->config().semantic_begin_id;
    int sem_end   = dual_ar_->config().semantic_end_id;
    int sem_range = sem_end - sem_start + 1;
    const bool compact_semantic_logits = dual_ar_->supports_compact_semantic_logits();
    const int semantic_logits_size = compact_semantic_logits ? sem_range + 1 : vocab_size;

    std::vector<int32_t> generated;
    bool cancelled = false;
    IncrementalAudioStreamer audio_streamer(dac_.get(), num_codebooks, &profiling);
    if (dac_seed_codes && dac_seed_frames > 0) {
        audio_streamer.seed_history(*dac_seed_codes, dac_seed_frames);
    }
    __half* d_logits;
    int32_t* d_tokens;
    __half* d_codebook_logits;
    __half* d_embed;
    int32_t* d_codebook_tokens;
    CUDA_CHECK(cudaMalloc(&d_logits,          semantic_logits_size * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tokens,          2 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_codebook_logits, dual_ar_->config().codebook_size * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_embed,           dim * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_codebook_tokens, num_codebooks * sizeof(int32_t)));

    int32_t h_sample_token = 0;
    int32_t h_high_sample_token = 0;
    std::vector<int32_t> generated_semantics;
    std::vector<__half> h_semantic_logits_fp16;
    std::vector<float> h_semantic_logits;

    auto sample_range = [&](int sz, int id_start, float temp, float tp, int tk, uint64_t rng) -> int32_t {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_range(
            d_codebook_logits, d_tokens, 1, dual_ar_->config().codebook_size,
            id_start, sz, temp, tp, tk, rng, stream);
        CUDA_CHECK(cudaMemcpy(&h_sample_token, d_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
        profiling.codebook_sample_ms += elapsed_ms(sample_start);
        return h_sample_token;
    };

    auto sample_range_device = [&](int32_t* out_token, int sz, int id_start,
                                   float temp, float tp, int tk, uint64_t rng) {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_range(
            d_codebook_logits, out_token, 1, dual_ar_->config().codebook_size,
            id_start, sz, temp, tp, tk, rng, stream);
        profiling.codebook_sample_ms += elapsed_ms(sample_start);
    };

    auto sample_semantic = [&](float temp, float tp, int tk, uint64_t rng) -> int32_t {
        const auto sample_start = Clock::now();
        if (std::abs(repetition_penalty - 1.0f) < 1e-6f) {
            if (compact_semantic_logits) {
                kernels::sample_top_k_top_p_semantic_eos_compact(
                    d_logits, d_tokens, 1, sem_start, sem_range, eos_id,
                    temp, tp, tk, rng, stream);
            } else {
                kernels::sample_top_k_top_p_semantic_eos(
                    d_logits, d_tokens, 1, vocab_size, sem_start, sem_range, eos_id,
                    temp, tp, tk, rng, stream);
            }
            CUDA_CHECK(cudaMemcpy(&h_sample_token, d_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost));
        } else {
            h_semantic_logits_fp16.resize(semantic_logits_size);
            h_semantic_logits.resize(semantic_logits_size);
            CUDA_CHECK(cudaMemcpy(h_semantic_logits_fp16.data(), d_logits,
                                  semantic_logits_size * sizeof(__half), cudaMemcpyDeviceToHost));
            for (int i = 0; i < semantic_logits_size; ++i) {
                h_semantic_logits[i] = __half2float(h_semantic_logits_fp16[i]);
            }
            h_sample_token = sample_semantic_with_penalty(
                h_semantic_logits, generated_semantics, sem_start, sem_range, eos_id,
                temp, tp, tk, rng, repetition_penalty, compact_semantic_logits);
        }
        profiling.semantic_sample_ms += elapsed_ms(sample_start);
        return h_sample_token;
    };

    {
        const auto logits_start = Clock::now();
        if (compact_semantic_logits)
            dual_ar_->get_compact_semantic_logits(d_hidden, d_logits, 1);
        else
            dual_ar_->get_logits(d_hidden, d_logits, 1);
        profiling.decode_logits_ms += elapsed_ms(logits_start);
    }
    int32_t sem = sample_semantic(temperature, top_p, top_k, static_cast<uint64_t>(seed));
    spdlog::info("  Prefill → first sem token: {}", sem);
    if (sem == eos_id) { spdlog::info("  EOS after prefill"); goto prompt_decode_done; }

    {
    int cb_size = dual_ar_->config().codebook_size;
    int sem_begin = dual_ar_->config().semantic_begin_id;
    auto gen_codebooks = [&](int32_t cur_sem, uint64_t base_rng, std::vector<int32_t>& out_cbs, float cbt, float cbp, int cbk) {
        const auto cb_start = Clock::now();
        out_cbs.resize(num_codebooks);
        dual_ar_->fast_codebook_decode(d_hidden, nullptr, d_codebook_logits, 1, 0, 0, false);
        out_cbs[0] = std::max(0, std::min(cb_size - 1, cur_sem - sem_begin));
        CUDA_CHECK(cudaMemcpyAsync(d_codebook_tokens, out_cbs.data(),
                                   sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        for (int cb = 1; cb < num_codebooks; cb++) {
            dual_ar_->fast_codebook_decode_device(d_hidden, nullptr, d_codebook_logits,
                                                  1, cb, d_codebook_tokens + (cb - 1));
            sample_range_device(d_codebook_tokens + cb, cb_size, 0,
                                cbt, cbp, cbk, base_rng + cb);
        }
        CUDA_CHECK(cudaMemcpy(out_cbs.data(), d_codebook_tokens,
                              num_codebooks * sizeof(int32_t), cudaMemcpyDeviceToHost));
        profiling.codebook_decode_ms += elapsed_ms(cb_start);
    };

    std::vector<int32_t> curr_cbs;
    gen_codebooks(sem, static_cast<uint64_t>(seed), curr_cbs, temperature, top_p, top_k);

    static constexpr int RAS_WIN_SIZE = 10;
    static constexpr float RAS_HIGH_TEMP = 1.0f, RAS_HIGH_TOP_P = 0.9f;
    std::vector<int32_t> sem_history(RAS_WIN_SIZE, -1);
    sem_history[0] = sem;

    const auto ar_decode_start = Clock::now();
    for (int step = 0; step < max_new_tokens; step++) {
        if (callback.should_cancel && callback.should_cancel()) {
            cancelled = true;
            break;
        }
        const auto embed_start = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, &sem, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        dual_ar_->embed_for_decode_device(d_tokens, d_codebook_tokens, d_embed, stream);
        profiling.decode_embed_ms += elapsed_ms(embed_start);
        int32_t cur_seq_len = prompt_len + step + 1;
        const auto seq_start = Clock::now();
        CUDA_CHECK(cudaMemcpy(d_seq_len, &cur_seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        profiling.seq_update_ms += elapsed_ms(seq_start);
        const auto decode_start = Clock::now();
        dual_ar_->decode_step(d_embed, 1, prompt_len + step,
                              block_mgr_->k_cache(), block_mgr_->v_cache(),
                              d_block_table, d_seq_len, d_hidden, d_hidden,
                              h_bt.data(), n_blocks);
        profiling.decode_step_ms += elapsed_ms(decode_start);
        {
            const auto logits_start = Clock::now();
            if (compact_semantic_logits)
                dual_ar_->get_compact_semantic_logits(d_hidden, d_logits, 1);
            else
                dual_ar_->get_logits(d_hidden, d_logits, 1);
            profiling.decode_logits_ms += elapsed_ms(logits_start);
        }
        int32_t sem_normal = sample_semantic(temperature, top_p, top_k, static_cast<uint64_t>(seed) + step + 1);
        bool is_sem = (sem_normal >= sem_start && sem_normal <= sem_end);
        bool in_win = false;
        if (is_sem) { for (int w = 0; w < RAS_WIN_SIZE; w++) if (sem_history[w] == sem_normal) { in_win = true; break; } }
        int32_t sem_high = sem_normal;
        if (is_sem && in_win) {
            sem_high = sample_semantic(
                RAS_HIGH_TEMP, RAS_HIGH_TOP_P, top_k,
                static_cast<uint64_t>(seed) + step + 1 + 1000000);
            h_high_sample_token = sem_high;
        }
        int32_t next_sem = (is_sem && in_win) ? sem_high : sem_normal;
        std::vector<int32_t> next_cbs;
        gen_codebooks(next_sem, static_cast<uint64_t>(seed) + (step + 1) * num_codebooks, next_cbs, temperature, top_p, top_k);
        generated.push_back(sem);
        generated_semantics.push_back(sem);
        for (auto c : curr_cbs) generated.push_back(c);
        if (callback.on_audio_chunk) {
            audio_streamer.push_frame(curr_cbs, callback.on_audio_chunk, total_start);
        }
        if (callback.on_progress) callback.on_progress(step, max_new_tokens);
        if (debug_inference && step < 5) {
            spdlog::info("  step={} sem={} (normal={} high={}) cb0={} cb1={} cb_last={}",
                         step, sem, sem_normal, sem_high, curr_cbs[0], curr_cbs[1],
                         curr_cbs[num_codebooks - 1]);
        }
        for (int w = 0; w < RAS_WIN_SIZE - 1; w++) sem_history[w] = sem_history[w + 1];
        sem_history[RAS_WIN_SIZE - 1] = next_sem;
        sem = next_sem; curr_cbs = std::move(next_cbs);
        if (sem == eos_id) break;
    }
    profiling.ar_decode_ms = elapsed_ms(ar_decode_start);
    profiling.cancelled = cancelled;
    }
    prompt_decode_done:

    int code_len = static_cast<int>(generated.size()) / (1 + num_codebooks);
    profiling.generated_frames = code_len;
    spdlog::info("  Generated {} frames", code_len);
    if (code_len == 0) {
        block_mgr_->free_blocks(seq);
        CUDA_CHECK(cudaFree(d_prompt)); CUDA_CHECK(cudaFree(d_block_table)); CUDA_CHECK(cudaFree(d_seq_len));
        CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_fast));
        CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_tokens)); CUDA_CHECK(cudaFree(d_codebook_logits)); CUDA_CHECK(cudaFree(d_embed)); CUDA_CHECK(cudaFree(d_codebook_tokens));
        profiling.total_ms = elapsed_ms(total_start);
        log_profiling_summary(profiling);
        return {std::vector<float>(), std::vector<int32_t>(), dac_->config().sample_rate, profiling};
    }

    int stride = 1 + num_codebooks;
    std::vector<int32_t> codes_flat(num_codebooks * code_len, 0);
    for (int i = 0; i < code_len; i++)
        for (int cb = 0; cb < num_codebooks; cb++)
            codes_flat[cb * code_len + i] = generated[i * stride + 1 + cb];
    maybe_dump_codes(codes_flat, 1, num_codebooks, code_len);

    std::vector<float> full_audio;
    if (callback.on_audio_chunk && !cancelled) {
        audio_streamer.finish(callback.on_audio_chunk, total_start);
        full_audio = audio_streamer.take_audio();
    } else if (callback.on_audio_chunk) {
        full_audio = audio_streamer.take_audio();
    } else {
        // Preserve maximum-context decoding quality for non-streaming requests.
        full_audio = audio_streamer.decode_full(codes_flat);
    }

    TTSOutput audio_result;
    audio_result.generated_codes = codes_flat;
    audio_result.sample_rate = dac_->config().sample_rate;
    audio_result.audio_samples = std::move(full_audio);
    const int audio_len = static_cast<int>(audio_result.audio_samples.size());

    spdlog::info("  Audio: {} samples ({:.2f}s)", audio_len, static_cast<double>(audio_len) / dac_->config().sample_rate);

    block_mgr_->free_blocks(seq);
    CUDA_CHECK(cudaFree(d_prompt)); CUDA_CHECK(cudaFree(d_block_table)); CUDA_CHECK(cudaFree(d_seq_len));
    CUDA_CHECK(cudaFree(d_hidden)); CUDA_CHECK(cudaFree(d_fast));
    CUDA_CHECK(cudaFree(d_logits)); CUDA_CHECK(cudaFree(d_tokens)); CUDA_CHECK(cudaFree(d_codebook_logits)); CUDA_CHECK(cudaFree(d_embed)); CUDA_CHECK(cudaFree(d_codebook_tokens));
    profiling.total_ms = elapsed_ms(total_start);
    audio_result.profiling = profiling;
    log_profiling_summary(audio_result.profiling);
    return audio_result;
}

TTSOutput InferencePipeline::run_chunked_streaming(
    const ChunkedStreamingRequest& req,
    StreamCallback callback
) {
    const auto total_start = Clock::now();
    TTSOutput aggregate;
    aggregate.sample_rate = dac_->config().sample_rate;
    const int num_codebooks = dual_ar_->config().num_codebooks;

    std::vector<int32_t> ref_codes;
    int ref_code_len = 0;
    if (req.has_reference) {
        RefCodeCacheEntry ref_entry = get_or_encode_ref_codes(
            req.ref_audio, req.ref_num_samples, &aggregate.profiling);
        ref_code_len = ref_entry.code_len;
        ref_codes = std::move(ref_entry.codes);
    }

    // A text chunk must also fit in its generation budget. S2 speech commonly
    // needs about 4-6 VQ frames per CJK character; use the conservative end so
    // a low max_new_tokens value cannot silently truncate a packed chunk.
    int effective_chunk_length = req.chunk_length;
    if (effective_chunk_length > 0) {
        const int token_limited_chars = std::max(12, (req.max_new_tokens - 16) / 6);
        effective_chunk_length = std::min(effective_chunk_length, token_limited_chars);
    }
    const std::vector<std::string> text_chunks =
        split_text_chunks(req.target_text, effective_chunk_length);
    spdlog::info("Chunked streaming: {} UTF-8 bytes -> {} chunks (target={} characters)",
                 req.target_text.size(), text_chunks.size(), effective_chunk_length);
    if (text_chunks.empty()) {
        aggregate.profiling.total_ms = elapsed_ms(total_start);
        return aggregate;
    }

    std::vector<int32_t> prev_chunk_codes;
    int prev_chunk_frames = 0;
    std::string prev_chunk_text;
    int aggregate_code_frames = 0;

    for (std::size_t chunk_idx = 0; chunk_idx < text_chunks.size(); ++chunk_idx) {
        PromptChunkInput input;
        input.text_chunk = text_chunks[chunk_idx];
        input.prev_chunk_text = prev_chunk_text;
        input.has_reference = req.has_reference;
        input.ref_text = req.ref_text;
        input.ref_codes = req.has_reference ? &ref_codes : nullptr;
        input.ref_code_len = req.has_reference ? ref_code_len : 0;
        input.prev_chunk_codes = prev_chunk_codes.empty() ? nullptr : &prev_chunk_codes;
        input.prev_chunk_frames = prev_chunk_frames;
        input.history_frames = req.history_frames;

        int prompt_len = 0;
        const auto prompt_build_start = Clock::now();
        std::vector<int32_t> prompt = build_chunk_prompt_tensor(
            input, num_codebooks, &prompt_len);
        aggregate.profiling.prompt_build_ms += elapsed_ms(prompt_build_start);

        // Give the DAC decoder the same tail codes used to condition the AR
        // prompt as real left context, so the first new frames of this chunk
        // don't decode "cold" and create a click/buzz at the chunk boundary.
        std::vector<int32_t> dac_seed_codes;
        int dac_seed_frames = 0;
        if (!prev_chunk_codes.empty() && req.history_frames > 0) {
            dac_seed_frames = std::min(prev_chunk_frames, req.history_frames);
            dac_seed_codes = tail_code_frames(
                prev_chunk_codes, num_codebooks, prev_chunk_frames, req.history_frames);
        }

        TTSOutput chunk_result = run_with_prompt_tensor(
            prompt,
            num_codebooks,
            prompt_len,
            req.max_new_tokens,
            req.temperature,
            req.top_p,
            req.top_k,
            req.seed + static_cast<int>(chunk_idx) * 9973,
            req.repetition_penalty,
            callback,
            dac_seed_frames > 0 ? &dac_seed_codes : nullptr,
            dac_seed_frames);

        aggregate.audio_samples.insert(
            aggregate.audio_samples.end(),
            chunk_result.audio_samples.begin(),
            chunk_result.audio_samples.end());
        append_code_frames(
            aggregate.generated_codes, aggregate_code_frames,
            chunk_result.generated_codes, chunk_result.profiling.generated_frames,
            num_codebooks);
        aggregate_code_frames += chunk_result.profiling.generated_frames;

        prev_chunk_codes = chunk_result.generated_codes;
        prev_chunk_frames = chunk_result.profiling.generated_frames;
        prev_chunk_text = text_chunks[chunk_idx];

        aggregate.profiling.tokenize_ms += chunk_result.profiling.tokenize_ms;
        aggregate.profiling.prefill_ms += chunk_result.profiling.prefill_ms;
        aggregate.profiling.ar_decode_ms += chunk_result.profiling.ar_decode_ms;
        aggregate.profiling.decode_embed_ms += chunk_result.profiling.decode_embed_ms;
        aggregate.profiling.decode_step_ms += chunk_result.profiling.decode_step_ms;
        aggregate.profiling.decode_logits_ms += chunk_result.profiling.decode_logits_ms;
        aggregate.profiling.semantic_sample_ms += chunk_result.profiling.semantic_sample_ms;
        aggregate.profiling.codebook_decode_ms += chunk_result.profiling.codebook_decode_ms;
        aggregate.profiling.codebook_sample_ms += chunk_result.profiling.codebook_sample_ms;
        aggregate.profiling.seq_update_ms += chunk_result.profiling.seq_update_ms;
        aggregate.profiling.dac_decode_ms += chunk_result.profiling.dac_decode_ms;
        aggregate.profiling.audio_copy_ms += chunk_result.profiling.audio_copy_ms;
        aggregate.profiling.response_encode_ms += chunk_result.profiling.response_encode_ms;
        aggregate.profiling.prompt_tokens = prompt_len;
        aggregate.profiling.generated_frames += chunk_result.profiling.generated_frames;
        aggregate.profiling.streamed_dac_calls += chunk_result.profiling.streamed_dac_calls;
        aggregate.profiling.streamed_audio_chunks += chunk_result.profiling.streamed_audio_chunks;
        aggregate.profiling.cancelled = chunk_result.profiling.cancelled;
        if (aggregate.profiling.first_audio_ms == 0.0 &&
            chunk_result.profiling.first_audio_ms > 0.0) {
            aggregate.profiling.first_audio_ms = chunk_result.profiling.first_audio_ms;
        }
        if (chunk_result.profiling.cancelled) break;
    }

    aggregate.profiling.total_ms = elapsed_ms(total_start);
    return aggregate;
}

InferencePipeline::RefCodeCacheEntry InferencePipeline::get_or_encode_ref_codes(
    const float* ref_audio,
    int ref_num_samples,
    TTSProfiling* profiling
) {
    RefCodeCacheEntry entry;
    const std::size_t cache_key = hash_ref_audio(ref_audio, ref_num_samples);

    {
        std::lock_guard<std::mutex> lock(ref_code_cache_mutex_);
        auto it = ref_code_cache_.find(cache_key);
        if (it != ref_code_cache_.end()) {
            if (profiling) {
                profiling->ref_cache_hit = true;
                profiling->ref_code_frames = it->second.code_len;
            }
            return it->second;
        }
    }

    const auto ref_encode_start = Clock::now();
    int max_cb = (ref_num_samples / (dac_->config().hop_length() * 4)) + 16;
    entry.codes.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * max_cb);

    float* d_audio;
    CUDA_CHECK(cudaMalloc(&d_audio, ref_num_samples * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_audio, ref_audio, ref_num_samples * sizeof(float),
                          cudaMemcpyHostToDevice));
    dac_->encode(d_audio, 1, ref_num_samples, entry.codes.data(), &entry.code_len);
    CUDA_CHECK(cudaFree(d_audio));
    entry.codes.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * entry.code_len);

    if (profiling) {
        profiling->ref_encode_ms = elapsed_ms(ref_encode_start);
        profiling->ref_code_frames = entry.code_len;
        profiling->ref_cache_hit = false;
    }

    {
        std::lock_guard<std::mutex> lock(ref_code_cache_mutex_);
        if (ref_code_cache_.size() >= kMaxRefCodeCacheEntries) {
            ref_code_cache_.clear();
        }
        ref_code_cache_[cache_key] = entry;
    }
    spdlog::info("Encoded ref audio: {} samples -> {} code frames", ref_num_samples, entry.code_len);
    return entry;
}

std::vector<int32_t> InferencePipeline::build_chunk_prompt_tensor(
    const PromptChunkInput& input,
    int num_codebooks,
    int* prompt_len_out
) {
    const int cb_dim = num_codebooks + 1;
    const int sem_begin = dual_ar_->config().semantic_begin_id;
    std::vector<std::vector<int32_t>> rows(cb_dim);

    if (input.has_reference) {
        append_text_segment(rows, tokenizer_->encode_raw(
            "<|im_start|>system\n"
            "convert the provided text to speech reference to the following:\n\n"
            "Text:\n"));
        append_text_segment(rows, tokenizer_->encode_raw(
            "<|speaker:0|>" + input.ref_text + "\n\nSpeech:\n"));
        if (input.ref_codes && input.ref_code_len > 0) {
            append_code_segment(rows, *input.ref_codes, num_codebooks, input.ref_code_len, sem_begin);
        }
        append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n"));
        if (input.prev_chunk_codes && input.prev_chunk_frames > 0) {
            // Preserve the upstream Conversation ordering: the previous text is
            // a user turn and its audio is an assistant voice turn. VQ history
            // must never be inserted into the next user message.
            append_text_segment(rows, tokenizer_->encode_raw(
                "<|im_start|>user\n" + input.prev_chunk_text +
                "<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
            std::vector<int32_t> history_codes = tail_code_frames(
                *input.prev_chunk_codes, num_codebooks, input.prev_chunk_frames, input.history_frames);
            const int history_len = input.history_frames > 0
                ? std::min(input.prev_chunk_frames, input.history_frames)
                : input.prev_chunk_frames;
            append_code_segment(rows, history_codes, num_codebooks, history_len, sem_begin);
            append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n"));
        }
        append_text_segment(rows, tokenizer_->encode_raw("<|im_start|>user\n"));
        append_text_segment(rows, tokenizer_->encode_raw(input.text_chunk));
        append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
    } else {
        append_text_segment(rows, tokenizer_->encode_raw(
            "<|im_start|>system\n"
            "convert the provided text to speech<|im_end|>\n"
            "<|im_start|>user\n"));
        append_text_segment(rows, tokenizer_->encode_raw(input.text_chunk));
        append_text_segment(rows, tokenizer_->encode_raw(
            "<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
    }

    const int prompt_len = static_cast<int>(rows[0].size());
    if (prompt_len_out) *prompt_len_out = prompt_len;
    return flatten_rows(rows);
}

std::vector<int32_t> InferencePipeline::build_ref_prompt(
    const int32_t* codes, int num_codebooks, int code_len,
    const std::string& ref_text, const std::string& target_text,
    int* prompt_len_out
) {
    int sem_begin = dual_ar_->config().semantic_begin_id;

    std::vector<int32_t> row0;
    append_ids(row0, tokenizer_->encode_raw(
        "<|im_start|>system\n"
        "convert the provided text to speech reference to the following:\n\n"
        "Text:\n"));
    append_ids(row0, tokenizer_->encode_raw(
        "<|speaker:0|>" + ref_text + "\n\nSpeech:\n"));

    const int vq_start = static_cast<int>(row0.size());
    for (int t = 0; t < code_len; ++t)
        row0.push_back(codes[t] + sem_begin);

    append_ids(row0, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>user\n"));
    append_ids(row0, tokenizer_->encode_raw(target_text));
    append_ids(row0, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));

    const int cb_dim = num_codebooks + 1;
    const int prompt_len = static_cast<int>(row0.size());
    std::vector<int32_t> prompt(static_cast<size_t>(cb_dim) * prompt_len, 0);
    std::copy(row0.begin(), row0.end(), prompt.begin());
    for (int cb = 0; cb < num_codebooks; ++cb) {
        for (int t = 0; t < code_len; ++t) {
            prompt[static_cast<size_t>(cb + 1) * prompt_len + vq_start + t] =
                codes[static_cast<size_t>(cb) * code_len + t];
        }
    }
    if (prompt_len_out) *prompt_len_out = prompt_len;

    // Diagnostic: dump first/last few codes per codebook
    for (int cb = 0; cb < num_codebooks && cb < 3; cb++) {
        int cb_min = INT32_MAX, cb_max = INT32_MIN;
        for (int t = 0; t < code_len; t++) {
            int v = codes[static_cast<size_t>(cb) * code_len + t];
            if (v < cb_min) cb_min = v;
            if (v > cb_max) cb_max = v;
        }
        spdlog::info("  Ref codes cb[{}]: range [{}, {}] over {} frames", cb, cb_min, cb_max, code_len);
    }
    spdlog::info("  Prompt: cb_dim={} prompt_len={} vq_start={} row0[0..3]={} {} {} {}",
                 cb_dim, prompt_len, vq_start,
                 prompt[0], prompt[1], prompt[2], prompt[3]);
    spdlog::info("Built ref prompt in memory ({} cb, {} tokens, ref frames={})",
                 num_codebooks, prompt_len, code_len);
    return prompt;
}

TTSOutput InferencePipeline::run_with_ref_audio(
    const float* ref_audio, int ref_num_samples,
    const std::string& ref_text,
    const std::string& target_text,
    int max_new_tokens, float temperature, float top_p, int top_k, int seed,
    float repetition_penalty,
    int chunk_length,
    int history_frames
) {
    return run_with_ref_audio_streaming(
        ref_audio, ref_num_samples, ref_text, target_text,
        max_new_tokens, temperature, top_p, top_k, seed, repetition_penalty,
        chunk_length, history_frames, {});
}

TTSOutput InferencePipeline::run_with_ref_audio_streaming(
    const float* ref_audio, int ref_num_samples,
    const std::string& ref_text,
    const std::string& target_text,
    int max_new_tokens, float temperature, float top_p, int top_k, int seed,
    float repetition_penalty,
    int chunk_length,
    int history_frames,
    StreamCallback callback
) {
    ChunkedStreamingRequest req;
    req.target_text = target_text;
    req.max_new_tokens = max_new_tokens;
    req.temperature = temperature;
    req.top_p = top_p;
    req.repetition_penalty = repetition_penalty;
    req.top_k = top_k;
    req.seed = seed;
    req.chunk_length = chunk_length;
    req.history_frames = history_frames;
    req.has_reference = true;
    req.ref_text = ref_text;
    req.ref_audio = ref_audio;
    req.ref_num_samples = ref_num_samples;
    return run_chunked_streaming(req, callback);

#if 0
    const auto total_start = Clock::now();
    TTSProfiling ref_profiling;
    int num_codebooks = dual_ar_->config().num_codebooks;
    int code_len = 0;
    std::vector<int32_t> ref_codes;
    const std::size_t cache_key = hash_ref_audio(ref_audio, ref_num_samples);

    {
        std::lock_guard<std::mutex> lock(ref_code_cache_mutex_);
        auto it = ref_code_cache_.find(cache_key);
        if (it != ref_code_cache_.end()) {
            ref_codes = it->second.codes;
            code_len = it->second.code_len;
            ref_profiling.ref_cache_hit = true;
        }
    }

    if (!ref_profiling.ref_cache_hit) {
        const auto ref_encode_start = Clock::now();
        int max_cb = (ref_num_samples / (dac_->config().hop_length() * 4)) + 16;
        ref_codes.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * max_cb);

        float* d_audio;
        CUDA_CHECK(cudaMalloc(&d_audio, ref_num_samples * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_audio, ref_audio, ref_num_samples * sizeof(float),
                              cudaMemcpyHostToDevice));
        dac_->encode(d_audio, 1, ref_num_samples, ref_codes.data(), &code_len);
        CUDA_CHECK(cudaFree(d_audio));
        ref_codes.resize(static_cast<size_t>(DAC_TOTAL_CODEBOOKS) * code_len);
        ref_profiling.ref_encode_ms = elapsed_ms(ref_encode_start);

        {
            std::lock_guard<std::mutex> lock(ref_code_cache_mutex_);
            if (ref_code_cache_.size() >= kMaxRefCodeCacheEntries) {
                ref_code_cache_.clear();
            }
            ref_code_cache_[cache_key] = RefCodeCacheEntry{ref_codes, code_len};
        }
        spdlog::info("Encoded ref audio: {} samples -> {} code frames", ref_num_samples, code_len);
    } else {
        spdlog::info("Reused cached ref audio encoding: {} samples -> {} code frames",
                     ref_num_samples, code_len);
    }

    ref_profiling.ref_code_frames = code_len;

    const auto prompt_build_start = Clock::now();
    const int cb_dim = num_codebooks + 1;
    const int sem_begin = dual_ar_->config().semantic_begin_id;
    std::vector<std::string> text_chunks = split_text_chunks(target_text, chunk_length);
    std::vector<std::vector<int32_t>> rows(cb_dim);

    append_text_segment(rows, tokenizer_->encode_raw(
        "<|im_start|>system\n"
        "convert the provided text to speech reference to the following:\n\n"
        "Text:\n"));
    append_text_segment(rows, tokenizer_->encode_raw(
        "<|speaker:0|>" + ref_text + "\n\nSpeech:\n"));
    append_code_segment(rows, ref_codes, num_codebooks, code_len, sem_begin);
    append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>user\n"));
    append_text_segment(rows, tokenizer_->encode_raw(text_chunks.front()));
    append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
    ref_profiling.prompt_build_ms = elapsed_ms(prompt_build_start);

    TTSOutput aggregate;
    aggregate.sample_rate = dac_->config().sample_rate;
    aggregate.profiling.ref_encode_ms = ref_profiling.ref_encode_ms;
    aggregate.profiling.prompt_build_ms = ref_profiling.prompt_build_ms;
    aggregate.profiling.ref_code_frames = ref_profiling.ref_code_frames;
    aggregate.profiling.ref_cache_hit = ref_profiling.ref_cache_hit;
    std::vector<int32_t> prev_chunk_codes;
    int prev_chunk_frames = 0;

    for (std::size_t chunk_idx = 0; chunk_idx < text_chunks.size(); ++chunk_idx) {
        // Rebuild prompt from scratch each chunk to bound KV cache growth.
        // Chunk 0: system + ref text/codes + text[0] + assistant
        // Chunk k>0: same base + history codes from prev chunk + text[k] + assistant
        if (chunk_idx > 0) {
            rows.assign(cb_dim, std::vector<int32_t>());
            append_text_segment(rows, tokenizer_->encode_raw(
                "<|im_start|>system\n"
                "convert the provided text to speech reference to the following:\n\n"
                "Text:\n"));
            append_text_segment(rows, tokenizer_->encode_raw(
                "<|speaker:0|>" + ref_text + "\n\nSpeech:\n"));
            append_code_segment(rows, ref_codes, num_codebooks, code_len, sem_begin);
            append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>user\n"));
            append_text_segment(rows, tokenizer_->encode_raw(text_chunks.front()));
            append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));

            // Stitch: append tail of previous chunk's generated codes as continuation
            std::vector<int32_t> history_codes = tail_code_frames(
                prev_chunk_codes, num_codebooks, prev_chunk_frames, history_frames);
            const int history_len = history_frames > 0
                ? std::min(prev_chunk_frames, history_frames)
                : prev_chunk_frames;
            append_code_segment(rows, history_codes, num_codebooks, history_len, sem_begin);
            append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>user\n"));
            append_text_segment(rows, tokenizer_->encode_raw(text_chunks[chunk_idx]));
            append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
        }

        const int prompt_len = static_cast<int>(rows[0].size());
        std::vector<int32_t> prompt = flatten_rows(rows);
        TTSOutput chunk_result = run_with_prompt_tensor(
            prompt,
            num_codebooks,
            prompt_len,
            max_new_tokens,
            temperature,
            top_p,
            top_k,
            seed + static_cast<int>(chunk_idx) * 9973,
            1.1f,
            callback);

        aggregate.audio_samples.insert(
            aggregate.audio_samples.end(),
            chunk_result.audio_samples.begin(),
            chunk_result.audio_samples.end());
        prev_chunk_frames = chunk_result.profiling.generated_frames;
        prev_chunk_codes = chunk_result.generated_codes;
        aggregate.generated_codes = std::move(chunk_result.generated_codes);
        aggregate.profiling.tokenize_ms += chunk_result.profiling.tokenize_ms;
        aggregate.profiling.prefill_ms += chunk_result.profiling.prefill_ms;
        aggregate.profiling.ar_decode_ms += chunk_result.profiling.ar_decode_ms;
        aggregate.profiling.dac_decode_ms += chunk_result.profiling.dac_decode_ms;
        aggregate.profiling.audio_copy_ms += chunk_result.profiling.audio_copy_ms;
        aggregate.profiling.response_encode_ms += chunk_result.profiling.response_encode_ms;
        aggregate.profiling.prompt_tokens = prompt_len;
        aggregate.profiling.generated_frames += chunk_result.profiling.generated_frames;
    }

    aggregate.profiling.total_ms = elapsed_ms(total_start);
    return aggregate;
#endif
}

}  // namespace fish
