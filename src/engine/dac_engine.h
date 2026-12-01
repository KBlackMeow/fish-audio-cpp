// src/engine/dac_engine.h
#pragma once
#include "model/dac_config.h"
#include "model/loader.h"
#include "kernels/int8_workspace.h"
#include "utils/device_buffer.h"
#include "utils/lru_cache.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include <string>
#include <cudnn.h>

namespace fish {

// Total codebooks understood by the DAC:
//   1 semantic (index 0, codebook_size=4096) +
//   9 acoustic (indices 1-9, codebook_size=1024)
// = 10 codebooks matching DualARConfig::num_codebooks
static constexpr int DAC_TOTAL_CODEBOOKS = 10;
static constexpr int DAC_ACOUSTIC_CODEBOOKS = 9;
static constexpr int DAC_CODEBOOK_DIM = 8;     // internal dimension of each codebook entry
static constexpr int DAC_LATENT_DIM = 1024;    // dimension output by out_proj (decoder input)
static constexpr int DAC_SEMANTIC_CODEBOOK_SIZE = 4096;
static constexpr int DAC_ACOUSTIC_CODEBOOK_SIZE = 1024;
// Longer inputs are decoded in overlapping windows to bound memory use
// (decoder workspace is about 2 MB per frame).
static constexpr int DAC_MAX_DECODE_FRAMES = 1024;
static constexpr int DAC_DECODE_CONTEXT_FRAMES = 256;
// Most frames a stateful decode works on at once, which bounds its buffers.
static constexpr int DAC_STREAM_PIECE_FRAMES = 128;
// Attention window of the decoder's transformer (post_module), in frames.
static constexpr int DAC_ATTENTION_WINDOW = 128;
static constexpr int DAC_POST_LAYERS = 8;

// What the causal decoder remembers between the pieces of one stream: the last
// input frames of every temporal convolution and the K/V of the attention
// window. A default-constructed state is the start of a stream. After a decode
// failure the state is unusable.
struct DacStreamState {
    DacStreamState() = default;
    DacStreamState(const DacStreamState&) = delete;
    DacStreamState& operator=(const DacStreamState&) = delete;

    // Convolution inputs [channels, history], keyed by weight name.
    std::unordered_map<std::string, DeviceBuffer<__half>> history;
    // Per transformer layer, before rotary embedding: [heads, window, head_dim],
    // of which the first attention_frames columns are valid.
    DeviceBuffer<__half> keys[DAC_POST_LAYERS];
    DeviceBuffer<__half> values[DAC_POST_LAYERS];
    int attention_frames = 0;
};

class DACEngine {
public:
    DACEngine(const DACConfig& cfg, ModelLoader&& loader,
              cublasHandle_t cublas, cudnnHandle_t cudnn, cudaStream_t stream);
    ~DACEngine();

    DACEngine(const DACEngine&) = delete;
    DACEngine& operator=(const DACEngine&) = delete;

    // Allocate GPU memory and upload codebook weights
    void init();

    // Decode VQ codes to audio waveform.
    //   codes:          [B, num_codebooks, T_code] on GPU (int32)
    //   audio:          [B, T_audio] on GPU (float32) — caller allocates
    //   audio_len:      set to actual number of samples on return
    //   max_audio_cap:  maximum samples the caller allocated in `audio`
    //
    // Up to DAC_MAX_DECODE_FRAMES are decoded in one pass. Longer inputs
    // (batch size 1) use windows with DAC_DECODE_CONTEXT_FRAMES of left context.
    //
    // Pure C++ path. The RVQ stage is implemented; the convolutional decoder
    // must be present in the converted dac.bin weights.
    void decode(const int32_t* codes, int batch_size, int code_len,
                float* audio, int* audio_len, int max_audio_cap);

    // Decodes the next code_len frames of a stream: the output matches the
    // corresponding part of a one-pass decode of the whole stream. Memory use
    // does not grow with code_len.
    //   codes: [num_codebooks, code_len] on GPU
    void decode_stream(DacStreamState& state, const int32_t* codes, int code_len,
                       float* audio, int* audio_len, int max_audio_cap);

    // Encode audio waveform to VQ codes.
    void encode(const float* audio, int batch_size, int audio_len,
                int32_t* codes, int* code_len);

    const DACConfig& config() const { return cfg_; }

private:
    DACConfig cfg_;
    ModelLoader loader_;
    cublasHandle_t cublas_;
    cudnnHandle_t cudnn_;
    cudaStream_t stream_;

    bool use_int8_ = false;

    // --- RVQ weights on GPU ---
    // Codebook embeddings: [codebook_size, DAC_CODEBOOK_DIM] (FP16)
    // Index 0 = semantic, indices 1..9 = acoustic
    std::vector<__half*> gpu_codebooks_;        // [DAC_TOTAL_CODEBOOKS]

    // out_proj linear weights: [DAC_LATENT_DIM, DAC_CODEBOOK_DIM] (FP16, from [L,D,1] conv)
    std::vector<__half*> gpu_out_proj_w_;       // [DAC_TOTAL_CODEBOOKS]

    // out_proj biases: [DAC_LATENT_DIM] (FP16)
    std::vector<__half*> gpu_out_proj_b_;       // [DAC_TOTAL_CODEBOOKS]

    // --- Encoder (audio → codes) ---
    // in_proj linear weights + biases for RVQ quantization
    std::vector<__half*> gpu_in_proj_w_;        // [DAC_TOTAL_CODEBOOKS]
    std::vector<__half*> gpu_in_proj_b_;        // [DAC_TOTAL_CODEBOOKS]

    // Workspace for RVQ decode:
    //   latent_buf_: [B, DAC_LATENT_DIM, T] accumulator (FP32 then converted to FP16)
    DeviceBuffer<float> latent_buf_;

    struct ConvWeight {
        __half* weight = nullptr;
        __half* bias = nullptr;
        int c0 = 0;
        int c1 = 0;
        int k = 0;
        bool transpose = false;
    };

    struct DenseWeight {
        __half* weight = nullptr;
        __half* bias = nullptr;
        __half* scale = nullptr;      // INT8 per-channel scale (null if FP16)
        __half* act_scale = nullptr;  // static activation quant scale (null => dynamic)
        __half* smooth_inv = nullptr; // calibration smooth factor (null if none)
        int group_size = 0;           // K for row-wise, smaller for group-wise
        int out = 0;
        int in = 0;
    };

    std::unordered_map<std::string, ConvWeight> conv_weights_;
    std::unordered_map<std::string, DenseWeight> dense_weights_;
    std::unordered_map<std::string, __half*> vector_weights_;
    // Activation buffers shared by decoder and encoder
    DeviceBuffer<__half> decoder_buf_a_;
    DeviceBuffer<__half> decoder_buf_b_;
    DeviceBuffer<__half> decoder_buf_c_;
    DeviceBuffer<__half> decoder_buf_d_;

    // Per-operator scratch, reused so decoding does not allocate per convolution
    DeviceBuffer<__half> conv_pad_buf_;    // left-padded convolution input
    DeviceBuffer<__half> conv_full_buf_;   // uncropped transposed convolution output
    DeviceBuffer<uint8_t> conv_ws_buf_;    // cuDNN workspace
    DeviceBuffer<__half> attn_ws_buf_;     // transformer attention workspace
    DeviceBuffer<float> ffn_f32_buf_;      // encoder pre_module FP32 FFN output
    DeviceBuffer<float> input_audio_buf_;  // padded encoder input

    // cuDNN descriptors of recently used decoder convolutions
    struct ConvPlan;
    LruCache<std::string, std::unique_ptr<ConvPlan>> conv_plans_;
    // The cached plan for `key`, filled in by `describe` on first use. The
    // reference is valid until the next call.
    template <typename Describe>
    const ConvPlan& conv_plan(const std::string& key, const Describe& describe);
    // padded [B, Cin, paddedL] -> dst [B, cw.c0, outL], including the bias.
    // `key` names the weight.
    void conv_forward(const std::string& key, const ConvWeight& cw, const __half* padded,
                      __half* dst, int B, int Cin, int paddedL, int outL,
                      int dilation, int stride, int groups);
    void add_conv_bias(const ConvWeight& cw, const ConvPlan& plan, __half* y);

    // Attention inputs with the cached window in front (streaming)
    DeviceBuffer<__half> stream_q_buf_;
    DeviceBuffer<__half> stream_k_buf_;
    DeviceBuffer<__half> stream_v_buf_;

    // Decoding long inputs, and long stream pieces, in windows
    DeviceBuffer<int32_t> window_codes_buf_;
    DeviceBuffer<float> window_audio_buf_;

    // Encoder workspace
    DeviceBuffer<__half> encoder_buf_h_;  // FP16 scratch for encoder forward pass
    DeviceBuffer<float> encoder_buf_;     // FP32 latent
    kernels::Int8Workspace int8_ws_;

    void load_decoder_weights();
    // Free everything sized by the longest input (called after encoding).
    void release_activation_buffers();
    // stream: null for a self-contained decode.
    int decode_block(const int32_t* codes, int batch_size, int code_len,
                     float* audio, int max_audio_cap, DacStreamState* stream = nullptr);
    int decode_waveform_native(int batch_size, int code_len, float* audio, int max_audio_cap,
                               DacStreamState* stream);
    int encode_waveform_native(const float* audio, int batch_size, int audio_len,
                               float* latent_out);
};

}  // namespace fish
