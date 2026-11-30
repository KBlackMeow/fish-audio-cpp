// src/engine/inference_pipeline.cc
#include "engine/inference_pipeline.h"
#include "engine/stream_schedule.h"
#include "engine/text_split.h"
#include "kernels/kernels.h"
#include "utils/cuda_utils.h"
#include "utils/device_buffer.h"
#include "utils/errors.h"
#include <spdlog/spdlog.h>
#include <random>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <unordered_map>

namespace fish {

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t kMaxRefCodeCacheEntries = 4;

// History decoded in front of each streamed chunk (see stream_schedule.h).
// Override with FISH_STREAM_LEFT_CONTEXT.
int stream_left_context_frames() {
    static const int frames = [] {
        const char* value = std::getenv("FISH_STREAM_LEFT_CONTEXT");
        if (!value || !*value) return kStreamLeftContextFrames;
        return std::max(0, std::min(std::atoi(value), 512));
    }();
    return frames;
}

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

// The same draw std::mt19937_64(seed) has always produced for semantic sampling.
float uniform_draw(uint64_t seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return dist(gen);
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

// Decodes VQ frames to audio, either in one shot or incrementally while the AR
// loop is still running.
class IncrementalAudioStreamer {
public:
    // fast_start: send smaller first chunks so that playback can begin sooner.
    IncrementalAudioStreamer(DACEngine* dac, int num_codebooks, TTSProfiling* profiling,
                             bool fast_start = false)
        : dac_(dac), num_codebooks_(num_codebooks), profiling_(profiling),
          fast_start_(fast_start), left_context_frames_(stream_left_context_frames()) {
        samples_per_frame_ = dac_->config().hop_length() * 4;
        crossfade_samples_ = std::max(1, dac_->config().sample_rate / 100);  // 10 ms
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

    // Append one generated DAC frame. The decoder is causal, so a frame can be
    // decoded as soon as it exists; frames are batched (with left context) to
    // amortize the cost of each DAC call.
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
            const auto window = next_stream_window(
                emitted_frames_, total_frames, windows_decoded_, fast_start_, flush,
                left_context_frames_);
            if (!window) return;
            const int emit_frames = window->emit_frames;
            const int window_start = window->window_start;
            const int window_frames = window->window_end - window_start;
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
            ++windows_decoded_;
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

        // Reuse GPU buffers — avoid cudaMalloc/cudaFree stalls.
        const size_t codes_count = static_cast<size_t>(num_codebooks_) * frames;
        d_codes_.reserve(codes_count);
        d_audio_.reserve(static_cast<size_t>(max_out));

        CUDA_CHECK(cudaMemcpy(d_codes_.get(), codes, codes_count * sizeof(int32_t),
                              cudaMemcpyHostToDevice));

        const auto dac_start = Clock::now();
        dac_->decode(d_codes_.get(), 1, frames, d_audio_.get(), &audio_len, max_out);
        if (profiling_) profiling_->dac_decode_ms += elapsed_ms(dac_start);

        const auto copy_start = Clock::now();
        audio.resize(static_cast<std::size_t>(audio_len));
        CUDA_CHECK(cudaMemcpy(audio.data(), d_audio_.get(), audio.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        if (profiling_) profiling_->audio_copy_ms += elapsed_ms(copy_start);
    }

    DACEngine* dac_;
    int num_codebooks_;
    TTSProfiling* profiling_;
    bool fast_start_;
    int left_context_frames_;
    int windows_decoded_ = 0;
    int samples_per_frame_ = 0;
    DeviceBuffer<int32_t> d_codes_;
    DeviceBuffer<float> d_audio_;
    std::vector<int32_t> frame_major_codes_;
    std::vector<float> streamed_audio_;
    std::vector<float> pending_tail_;
    int emitted_frames_ = 0;
    int crossfade_samples_ = 0;
};

// Returns a request's KV blocks to the pool on every exit path.
class BlockLease {
public:
    explicit BlockLease(BlockManager* manager) : manager_(manager) {}
    ~BlockLease() { manager_->free_blocks(sequence_); }
    BlockLease(const BlockLease&) = delete;
    BlockLease& operator=(const BlockLease&) = delete;
    Sequence& sequence() { return sequence_; }

private:
    BlockManager* manager_;
    Sequence sequence_{};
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

void InferencePipeline::recover_after_failure() noexcept {
    // The first synchronize drains queued work and reports pending errors, and
    // cudaGetLastError clears recoverable ones (such as out-of-memory) so they
    // are not blamed on the next request. An error that survives is sticky: the
    // CUDA context is unusable until the process restarts.
    cudaDeviceSynchronize();
    cudaGetLastError();
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        healthy_ = false;
        spdlog::critical("CUDA context is unusable ({}); restart the process",
                         cudaGetErrorString(err));
    }
}

TTSOutput InferencePipeline::run(
    const std::string& text,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed,
    float repetition_penalty,
    int chunk_length,
    int history_frames
) {
    return run_streaming(text, max_new_tokens, temperature, top_p, top_k, seed,
                         repetition_penalty, {}, chunk_length, history_frames);
}

TTSOutput InferencePipeline::run_streaming(
    const std::string& text,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed,
    float repetition_penalty,
    StreamCallback callback,
    int chunk_length,
    int history_frames
) {
    ChunkedStreamingRequest req;
    req.target_text = text;
    req.max_new_tokens = max_new_tokens;
    req.temperature = temperature;
    req.top_p = top_p;
    req.repetition_penalty = repetition_penalty;
    req.top_k = top_k;
    req.seed = seed;
    req.chunk_length = chunk_length;
    req.history_frames = history_frames;
    req.has_reference = false;
    return run_chunked_streaming(req, callback);
}

TTSOutput InferencePipeline::run_with_prompt(
    const std::vector<int32_t>& prompt,
    int num_codebooks,
    int prompt_len,
    int max_new_tokens,
    float temperature,
    float top_p,
    int top_k,
    int seed
) {
    const int model_num_cb = dual_ar_->config().num_codebooks;
    if (num_codebooks != model_num_cb)
        throw InvalidRequest("Prompt num_codebooks=" + std::to_string(num_codebooks) +
                             " does not match model num_codebooks=" +
                             std::to_string(model_num_cb));
    if (prompt_len <= 0 ||
        prompt.size() != static_cast<size_t>(num_codebooks + 1) * prompt_len)
        throw InvalidRequest("Prompt tensor size does not match its header");
    try {
        return run_with_prompt_tensor(prompt, num_codebooks, prompt_len, max_new_tokens,
                                      temperature, top_p, top_k, seed, 1.1f);
    } catch (...) {
        recover_after_failure();
        throw;
    }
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
    if (prompt_len > dual_ar_->config().max_seq_len) {
        spdlog::error("Prompt length {} exceeds model limit {}",
                      prompt_len, dual_ar_->config().max_seq_len);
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
    return run_with_prompt(
        h_prompt, file_num_cb, prompt_len, max_new_tokens, temperature, top_p, top_k, seed);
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
    int dac_seed_frames,
    bool fast_audio_start
) {
    const auto total_start = Clock::now();
    TTSProfiling profiling;
    profiling.prompt_tokens = prompt_len;

    cudaStream_t stream = dual_ar_->stream();
    int dim = dual_ar_->config().dim;
    int cb_dim = num_codebooks + 1;
    const bool debug_inference = inference_debug_enabled();

    // The lease is declared first so blocks are returned only after the device
    // buffers below are freed, which synchronizes any work still using them.
    BlockLease lease(block_mgr_.get());
    Sequence& seq = lease.sequence();
    seq.seq_id = 0;

    const int max_seq_len = dual_ar_->config().max_seq_len;
    if (max_new_tokens < 0 || prompt_len > max_seq_len - max_new_tokens) {
        throw InvalidRequest(
            "Requested context exceeds model limit: prompt=" + std::to_string(prompt_len) +
            " max_new_tokens=" + std::to_string(max_new_tokens) +
            " limit=" + std::to_string(max_seq_len));
    }
    const int n_blocks = (prompt_len + max_new_tokens + 15) / 16;
    if (!block_mgr_->ensure_capacity(n_blocks))
        throw std::runtime_error(
            "Cannot expand KV cache to " + std::to_string(n_blocks) + " blocks");
    if (!block_mgr_->allocate_blocks(seq, n_blocks))
        throw std::runtime_error("Not enough free KV cache blocks");
    seq.seq_len = prompt_len;
    seq.status = Sequence::RUNNING;

    const size_t data_sz = h_prompt.size();
    DeviceBuffer<int32_t> prompt_buf(data_sz);
    int32_t* d_prompt = prompt_buf.get();
    CUDA_CHECK(cudaMemcpy(d_prompt, h_prompt.data(),
                          data_sz * sizeof(int32_t), cudaMemcpyHostToDevice));

    DeviceBuffer<int32_t> block_table_buf(n_blocks);
    DeviceBuffer<int32_t> seq_len_buf(1);
    int32_t* d_block_table = block_table_buf.get();
    int32_t* d_seq_len = seq_len_buf.get();
    std::vector<int32_t> h_bt(n_blocks, -1);
    for (size_t i = 0; i < seq.block_table.size(); i++)
        h_bt[i] = static_cast<int32_t>(seq.block_table[i]);
    CUDA_CHECK(cudaMemcpy(d_block_table, h_bt.data(), n_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seq_len, &seq.seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));

    // GPU buffers
    DeviceBuffer<__half> hidden_buf(dim);
    DeviceBuffer<__half> fast_buf(dim);
    __half* d_hidden = hidden_buf.get();
    __half* d_fast = fast_buf.get();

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
    const int semantic_logits_size = sem_range + 1;  // semantic range, then EOS

    std::vector<int32_t> generated;
    bool cancelled = false;
    IncrementalAudioStreamer audio_streamer(dac_.get(), num_codebooks, &profiling,
                                            fast_audio_start);
    if (dac_seed_codes && dac_seed_frames > 0) {
        audio_streamer.seed_history(*dac_seed_codes, dac_seed_frames);
    }
    // A frame is [semantic token, codebook 0 .. num_codebooks-1]. Two buffers
    // alternate between "being decoded" and "being sampled".
    const int frame_size = num_codebooks + 1;
    DeviceBuffer<__half> logits_buf(semantic_logits_size);
    DeviceBuffer<__half> codebook_logits_buf(dual_ar_->config().codebook_size);
    DeviceBuffer<__half> embed_buf(dim);
    DeviceBuffer<int32_t> frame_buf(frame_size);
    DeviceBuffer<int32_t> next_frame_buf(frame_size);
    DeviceBuffer<uint8_t> seen_buf(sem_range + 1);  // for the repetition penalty
    __half* d_logits = logits_buf.get();
    __half* d_codebook_logits = codebook_logits_buf.get();
    __half* d_embed = embed_buf.get();
    int32_t* d_frame = frame_buf.get();
    int32_t* d_next_frame = next_frame_buf.get();
    uint8_t* d_seen = seen_buf.get();
    CUDA_CHECK(cudaMemsetAsync(d_seen, 0, sem_range + 1, stream));

    std::vector<int32_t> h_frame(frame_size);
    const bool use_penalty = std::abs(repetition_penalty - 1.0f) >= 1e-6f;
    static constexpr float RAS_HIGH_TEMP = 1.0f, RAS_HIGH_TOP_P = 0.9f;
    std::vector<int32_t> sem_history(kernels::kRasWindow, -1);

    auto sample_range_device = [&](int32_t* out_token, int sz, int id_start,
                                   float temp, float tp, int tk, uint64_t rng) {
        const auto sample_start = Clock::now();
        kernels::sample_top_k_top_p_range(
            d_codebook_logits, out_token, 1, dual_ar_->config().codebook_size,
            id_start, sz, temp, tp, tk, rng, stream);
        profiling.codebook_sample_ms += elapsed_ms(sample_start);
    };

    // Samples the next semantic token into d_out. A token found in sem_history
    // is resampled at high temperature (RAS).
    auto sample_semantic = [&](int32_t* d_out, uint64_t rng, int32_t mark_seen) {
        const auto sample_start = Clock::now();
        const uint64_t repeat_rng = rng + 1000000;
        if (use_penalty) {
            kernels::PenalizedSampling params{};
            params.repetition_penalty = repetition_penalty;
            params.temperature = temperature;
            params.top_p = top_p;
            params.top_k = top_k;
            params.uniform = uniform_draw(rng);
            params.repeat_temperature = RAS_HIGH_TEMP;
            params.repeat_top_p = RAS_HIGH_TOP_P;
            params.repeat_uniform = uniform_draw(repeat_rng);
            std::copy(sem_history.begin(), sem_history.end(), params.window);
            params.mark_seen = mark_seen;
            kernels::sample_semantic_penalized(
                d_logits, d_out, d_seen, true, sem_start, sem_range, eos_id,
                params, stream);
        } else {
            auto sample = [&](float temp, float tp, uint64_t seed_value) {
                kernels::sample_top_k_top_p_semantic_eos_compact(
                    d_logits, d_out, 1, sem_start, sem_range, eos_id,
                    temp, tp, top_k, seed_value, stream);
            };
            sample(temperature, top_p, rng);
            int32_t token = 0;
            CUDA_CHECK(cudaMemcpyAsync(&token, d_out, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (token >= sem_start && token <= sem_end &&
                std::find(sem_history.begin(), sem_history.end(), token) != sem_history.end()) {
                sample(RAS_HIGH_TEMP, RAS_HIGH_TOP_P, repeat_rng);
            }
        }
        profiling.semantic_sample_ms += elapsed_ms(sample_start);
    };

    {
        const auto logits_start = Clock::now();
        dual_ar_->get_compact_semantic_logits(d_hidden, d_logits, 1);
        profiling.decode_logits_ms += elapsed_ms(logits_start);
    }

    {
    const int cb_size = dual_ar_->config().codebook_size;
    const int sem_begin = dual_ar_->config().semantic_begin_id;

    // Fills the codebooks of d_target from its semantic token and d_hidden,
    // then reads the whole frame back: the only host sync per decoded frame.
    auto finish_frame = [&](int32_t* d_target, uint64_t base_rng) {
        const auto cb_start = Clock::now();
        kernels::semantic_to_codebook0(d_target, d_target + 1, sem_begin, cb_size, 1, stream);
        dual_ar_->fast_codebook_decode(d_hidden, nullptr, d_codebook_logits, 1, 0, 0, false);
        for (int cb = 1; cb < num_codebooks; cb++) {
            // d_target + cb holds codebook cb-1, the previous token.
            dual_ar_->fast_codebook_decode_device(d_hidden, nullptr, d_codebook_logits,
                                                  1, cb, d_target + cb);
            sample_range_device(d_target + 1 + cb, cb_size, 0,
                                temperature, top_p, top_k, base_rng + cb);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_frame.data(), d_target, frame_size * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        profiling.codebook_decode_ms += elapsed_ms(cb_start);
        if (h_frame[0] < 0)
            throw std::runtime_error(
                "Non-finite semantic logit (numeric overflow in the model)");
    };

    sample_semantic(d_frame, static_cast<uint64_t>(seed), -1);
    finish_frame(d_frame, static_cast<uint64_t>(seed));
    int32_t sem = h_frame[0];
    std::vector<int32_t> curr_cbs(h_frame.begin() + 1, h_frame.end());
    spdlog::info("  Prefill → first sem token: {}", sem);
    const bool eos_after_prefill = sem == eos_id;
    if (eos_after_prefill) spdlog::info("  EOS after prefill");
    sem_history[0] = sem;

    const auto ar_decode_start = Clock::now();
    for (int step = 0; !eos_after_prefill && step < max_new_tokens; step++) {
        if (callback.should_cancel && callback.should_cancel()) {
            cancelled = true;
            break;
        }
        const auto embed_start = Clock::now();
        dual_ar_->embed_for_decode_device(d_frame, d_frame + 1, d_embed, stream);
        profiling.decode_embed_ms += elapsed_ms(embed_start);
        int32_t cur_seq_len = prompt_len + step + 1;
        const auto seq_start = Clock::now();
        CUDA_CHECK(cudaMemcpyAsync(d_seq_len, &cur_seq_len, sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
        profiling.seq_update_ms += elapsed_ms(seq_start);
        const auto decode_start = Clock::now();
        dual_ar_->decode_step(d_embed, 1, prompt_len + step,
                              block_mgr_->k_cache(), block_mgr_->v_cache(),
                              d_block_table, d_seq_len, d_hidden, d_hidden,
                              n_blocks);
        profiling.decode_step_ms += elapsed_ms(decode_start);
        {
            const auto logits_start = Clock::now();
            dual_ar_->get_compact_semantic_logits(d_hidden, d_logits, 1);
            profiling.decode_logits_ms += elapsed_ms(logits_start);
        }
        // The penalty set covers frames before the current one; `sem` joins it
        // after this sample.
        sample_semantic(d_next_frame, static_cast<uint64_t>(seed) + step + 1, sem);
        finish_frame(d_next_frame, static_cast<uint64_t>(seed) + (step + 1) * num_codebooks);
        const int32_t next_sem = h_frame[0];
        generated.push_back(sem);
        for (auto c : curr_cbs) generated.push_back(c);
        if (callback.on_audio_chunk) {
            audio_streamer.push_frame(curr_cbs, callback.on_audio_chunk, total_start);
        }
        if (callback.on_progress) callback.on_progress(step, max_new_tokens);
        if (debug_inference && step < 5) {
            spdlog::info("  step={} sem={} next_sem={} cb0={} cb1={} cb_last={}",
                         step, sem, next_sem, curr_cbs[0], curr_cbs[1],
                         curr_cbs[num_codebooks - 1]);
        }
        for (int w = 0; w < kernels::kRasWindow - 1; w++) sem_history[w] = sem_history[w + 1];
        sem_history[kernels::kRasWindow - 1] = next_sem;
        sem = next_sem;
        curr_cbs.assign(h_frame.begin() + 1, h_frame.end());
        std::swap(d_frame, d_next_frame);
        if (sem == eos_id) break;
    }
    profiling.ar_decode_ms = elapsed_ms(ar_decode_start);
    profiling.cancelled = cancelled;
    }

    int code_len = static_cast<int>(generated.size()) / (1 + num_codebooks);
    profiling.generated_frames = code_len;
    spdlog::info("  Generated {} frames", code_len);
    if (code_len == 0) {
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

    profiling.total_ms = elapsed_ms(total_start);
    audio_result.profiling = profiling;
    log_profiling_summary(audio_result.profiling);
    return audio_result;
}

TTSOutput InferencePipeline::run_chunked_streaming(
    const ChunkedStreamingRequest& req,
    StreamCallback callback
) {
    try {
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
        if (callback.should_cancel && callback.should_cancel()) {
            aggregate.profiling.cancelled = true;
            break;
        }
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
            // Unsigned arithmetic: any client seed is valid.
            static_cast<int>(static_cast<uint32_t>(req.seed) +
                             static_cast<uint32_t>(chunk_idx) * 9973u),
            req.repetition_penalty,
            callback,
            dac_seed_frames > 0 ? &dac_seed_codes : nullptr,
            dac_seed_frames,
            // Only until the client has received its first audio.
            aggregate.profiling.streamed_audio_chunks == 0);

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
    } catch (...) {
        recover_after_failure();
        throw;
    }
}

InferencePipeline::RefCodeCacheEntry InferencePipeline::get_or_encode_ref_codes(
    const float* ref_audio,
    int ref_num_samples,
    TTSProfiling* profiling
) {
    if (!ref_audio || ref_num_samples <= 0)
        throw InvalidRequest("Reference audio is empty");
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

    {
        DeviceBuffer<float> d_audio(ref_num_samples);
        CUDA_CHECK(cudaMemcpy(d_audio.get(), ref_audio, ref_num_samples * sizeof(float),
                              cudaMemcpyHostToDevice));
        dac_->encode(d_audio.get(), 1, ref_num_samples, entry.codes.data(), &entry.code_len);
    }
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

    const bool has_history = input.prev_chunk_codes && input.prev_chunk_frames > 0;
    auto append_history = [&] {
        if (!has_history) return;
        // Preserve the upstream Conversation ordering: the previous text is a
        // user turn and its audio is an assistant voice turn. VQ history must
        // never be inserted into the next user message.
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
    };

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
        append_history();
        append_text_segment(rows, tokenizer_->encode_raw("<|im_start|>user\n"));
        append_text_segment(rows, tokenizer_->encode_raw(input.text_chunk));
        append_text_segment(rows, tokenizer_->encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
    } else {
        if (has_history) {
            append_text_segment(rows, tokenizer_->encode_raw(
                "<|im_start|>system\n"
                "convert the provided text to speech<|im_end|>\n"));
            append_history();
            append_text_segment(rows, tokenizer_->encode_raw("<|im_start|>user\n"));
        } else {
            append_text_segment(rows, tokenizer_->encode_raw(
                "<|im_start|>system\n"
                "convert the provided text to speech<|im_end|>\n"
                "<|im_start|>user\n"));
        }
        append_text_segment(rows, tokenizer_->encode_raw(input.text_chunk));
        append_text_segment(rows, tokenizer_->encode_raw(
            "<|im_end|>\n<|im_start|>assistant\n<|voice|>"));
    }

    const int prompt_len = static_cast<int>(rows[0].size());
    if (prompt_len_out) *prompt_len_out = prompt_len;
    return flatten_rows(rows);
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
}

}  // namespace fish
