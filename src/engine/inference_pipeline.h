// src/engine/inference_pipeline.h
#pragma once
#include "engine/dual_ar_engine.h"
#include "engine/dac_engine.h"
#include "engine/block_manager.h"
#include "engine/prefix_cache.h"
#include "tokenizer/tokenizer.h"
#include "utils/lru_cache.h"
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace fish {

struct TTSProfiling {
    double total_ms = 0.0;
    double tokenize_ms = 0.0;
    double prefill_ms = 0.0;
    double ar_decode_ms = 0.0;
    double decode_embed_ms = 0.0;
    double decode_step_ms = 0.0;
    double decode_logits_ms = 0.0;
    double semantic_sample_ms = 0.0;
    double codebook_decode_ms = 0.0;
    double codebook_sample_ms = 0.0;
    double seq_update_ms = 0.0;
    double dac_decode_ms = 0.0;
    double audio_copy_ms = 0.0;
    double first_audio_ms = 0.0;
    double ref_decode_ms = 0.0;
    double ref_encode_ms = 0.0;
    double prompt_build_ms = 0.0;
    double response_encode_ms = 0.0;
    int prompt_tokens = 0;
    int generated_frames = 0;
    int ref_code_frames = 0;
    int prefix_cached_tokens = 0;  // prompt tokens taken from the prefix KV cache
    int streamed_dac_calls = 0;
    int streamed_audio_chunks = 0;
    bool ref_cache_hit = false;
    bool cancelled = false;
};

struct TTSOutput {
    std::vector<float> audio_samples;  // PCM float32, mono
    std::vector<int32_t> generated_codes;  // [num_codebooks, generated_frames]
    int sample_rate = 0;
    TTSProfiling profiling;
};

// Callbacks for streaming inference.
// All callbacks are called from the inference thread.
struct StreamCallback {
    // Called once per AR decode step. current is 0-indexed step number.
    std::function<void(int current, int total)> on_progress;
    // Called while generation is still running for each stable incremental
    // DAC window: 4 frames (about 0.19 s at 44.1 kHz) at first, growing to 24
    // frames (about 1.1 s).
    std::function<void(const float* samples, int count)> on_audio_chunk;
    // Return true to stop generation early (for example after client disconnect).
    std::function<bool()> should_cancel;
};

struct ChunkedStreamingRequest {
    std::string target_text;
    int max_new_tokens = 512;
    float temperature = 0.7f;
    float top_p = 0.9f;
    float repetition_penalty = 1.1f;
    int top_k = 30;
    int seed = 42;
    int chunk_length = 0;
    int history_frames = 96;
    bool has_reference = false;
    std::string ref_text;
    const float* ref_audio = nullptr;
    int ref_num_samples = 0;
};

struct PromptChunkInput {
    std::string text_chunk;
    std::string prev_chunk_text;
    bool has_reference = false;
    std::string ref_text;
    const std::vector<int32_t>* ref_codes = nullptr;
    int ref_code_len = 0;
    const std::vector<int32_t>* prev_chunk_codes = nullptr;
    int prev_chunk_frames = 0;
    int history_frames = 96;
};

class InferencePipeline {
public:
    InferencePipeline(
        std::unique_ptr<DualAREngine> dual_ar,
        std::unique_ptr<DACEngine> dac,
        std::unique_ptr<BlockManager> block_mgr,
        std::unique_ptr<Tokenizer> tokenizer
    );

    ~InferencePipeline();

    // Non-copyable, movable
    InferencePipeline(const InferencePipeline&) = delete;
    InferencePipeline& operator=(const InferencePipeline&) = delete;

    // False once a failure has left the CUDA context unusable.
    bool healthy() const { return healthy_; }

    // Run TTS inference for a single text prompt (no reference audio)
    TTSOutput run(
        const std::string& text,
        int max_new_tokens = 512,
        float temperature = 0.7f,
        float top_p = 0.9f,
        int top_k = 30,
        int seed = 42,
        float repetition_penalty = 1.1f,
        int chunk_length = 0,
        int history_frames = 96
    );

    // Run TTS inference with an in-memory prompt tensor
    // [(num_codebooks+1) * prompt_len], row 0 = text tokens.
    TTSOutput run_with_prompt(
        const std::vector<int32_t>& prompt,
        int num_codebooks,
        int prompt_len,
        int max_new_tokens = 512,
        float temperature = 0.7f,
        float top_p = 0.9f,
        int top_k = 30,
        int seed = 42
    );

    // Run TTS inference with a pre-built prompt file (supports reference audio).
    // Prompt file format:
    //   int32: num_codebooks
    //   int32: prompt_len (T)
    //   int32[(num_codebooks+1) * T]: prompt tensor (row-major, row 0 = text tokens)
    TTSOutput run_with_prompt_file(
        const std::string& prompt_path,
        int max_new_tokens = 512,
        float temperature = 0.7f,
        float top_p = 0.9f,
        int top_k = 30,
        int seed = 42
    );

    // Streaming variant of run(). Reports progress during AR generation
    // and streams audio chunks after DAC decode. Returns full TTSOutput.
    TTSOutput run_streaming(
        const std::string& text,
        int max_new_tokens,
        float temperature, float top_p, int top_k, int seed,
        float repetition_penalty,
        StreamCallback callback,
        int chunk_length = 120,
        int history_frames = 96
    );

    // Run TTS with reference audio for voice cloning.
    // ref_audio: float32 mono PCM at model sample_rate (44.1kHz)
    // ref_text: transcript of the reference audio
    TTSOutput run_with_ref_audio(
        const float* ref_audio, int ref_num_samples,
        const std::string& ref_text,
        const std::string& target_text,
        int max_new_tokens, float temperature, float top_p, int top_k, int seed,
        float repetition_penalty = 1.1f,
        int chunk_length = 0,
        int history_frames = 96
    );

    // Streaming variant of run_with_ref_audio().
    TTSOutput run_with_ref_audio_streaming(
        const float* ref_audio, int ref_num_samples,
        const std::string& ref_text,
        const std::string& target_text,
        int max_new_tokens, float temperature, float top_p, int top_k, int seed,
        float repetition_penalty,
        int chunk_length,
        int history_frames,
        StreamCallback callback
    );

    // Expose the pipeline's output sample rate (from DAC config)
    int sample_rate() const;

private:
    struct RefCodeCacheEntry {
        std::vector<int32_t> codes;
        int code_len = 0;
    };
    TTSOutput run_chunked_streaming(
        const ChunkedStreamingRequest& req,
        StreamCallback callback
    );
    RefCodeCacheEntry get_or_encode_ref_codes(
        const float* ref_audio,
        int ref_num_samples,
        TTSProfiling* profiling
    );
    // reference_len_out: length of the leading part that depends only on the
    // reference (0 without one).
    std::vector<int32_t> build_chunk_prompt_tensor(
        const PromptChunkInput& input,
        int num_codebooks,
        int* prompt_len_out = nullptr,
        int* reference_len_out = nullptr
    );
    TTSOutput run_with_prompt_tensor(
        const std::vector<int32_t>& prompt,
        int num_codebooks,
        int prompt_len,
        int max_new_tokens,
        float temperature,
        float top_p,
        int top_k,
        int seed,
        float repetition_penalty = 1.1f,
        StreamCallback callback = {},
        // Tail VQ codes (codebook-major) from the previous text chunk, used only
        // to give the DAC decoder real left context for the first new frames of
        // this chunk. Not re-emitted as audio.
        const std::vector<int32_t>* dac_seed_codes = nullptr,
        int dac_seed_frames = 0,
        // Send smaller first audio chunks (see engine/stream_schedule.h).
        bool fast_audio_start = false,
        // Leading prompt tokens whose KV entries are worth keeping.
        int reusable_prefix_len = 0
    );
    void recover_after_failure() noexcept;
    std::atomic<bool> healthy_{true};
    std::unique_ptr<DualAREngine> dual_ar_;
    std::unique_ptr<DACEngine> dac_;
    std::unique_ptr<BlockManager> block_mgr_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::mutex ref_code_cache_mutex_;
    // Codes of recently used reference clips, about 100 KB per clip.
    static constexpr std::size_t kMaxRefCodeCacheEntries = 32;
    LruCache<std::size_t, RefCodeCacheEntry> ref_code_cache_{kMaxRefCodeCacheEntries};
    // KV entries of reference prompts; created in the constructor.
    std::unique_ptr<PrefixKvCache> prefix_cache_;
};

}  // namespace fish
