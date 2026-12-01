// src/main.cc — Fish Audio S2 Pro TTS inference (pure C++)
//
// Pipeline (C++ throughout):
//   1. DualAREngine (Qwen3 transformer)  — text → VQ codes
//   2. DACEngine (audio codec)           — VQ codes → PCM audio
//   3. write_wav()                       — float32 PCM → WAV

#include "engine/inference_pipeline.h"
#include "engine/dual_ar_engine.h"
#include "engine/dac_engine.h"
#include "engine/block_manager.h"
#include "model/dual_ar_config.h"
#include "model/dac_config.h"
#include "model/loader.h"
#include "tokenizer/tokenizer.h"
#include "utils/cuda_utils.h"
#include "server/http_server.h"
#include "audio/wav.h"
#include <spdlog/spdlog.h>
#include <cxxopts.hpp>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <vector>
#include <algorithm>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <cmath>
#include <sstream>

// ---------------------------------------------------------------------------
// WAV writer (float32 PCM → 16-bit WAV)
// ---------------------------------------------------------------------------
static void write_wav(const std::string& path, const float* samples, int n_samples,
                      int sample_rate) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { spdlog::error("Cannot open WAV output: {}", path); return; }

    std::vector<int16_t> pcm(n_samples);
    for (int i = 0; i < n_samples; i++) {
        float v = std::max(-1.0f, std::min(1.0f, samples[i]));
        pcm[i] = static_cast<int16_t>(v * 32767.0f);
    }

    uint32_t data_bytes  = static_cast<uint32_t>(n_samples) * 2;
    uint32_t riff_size   = 36 + data_bytes;
    uint16_t num_ch      = 1;
    uint32_t byte_rate   = static_cast<uint32_t>(sample_rate) * 2;
    uint16_t block_align = 2;
    uint16_t bits        = 16;
    uint16_t audio_fmt   = 1;

    fwrite("RIFF",       1, 4, f); fwrite(&riff_size,   4, 1, f);
    fwrite("WAVE",       1, 4, f); fwrite("fmt ",       1, 4, f);
    uint32_t fmt_sz = 16;
    fwrite(&fmt_sz,      4, 1, f); fwrite(&audio_fmt,   2, 1, f);
    fwrite(&num_ch,      2, 1, f); fwrite(&sample_rate, 4, 1, f);
    fwrite(&byte_rate,   4, 1, f); fwrite(&block_align, 2, 1, f);
    fwrite(&bits,        2, 1, f); fwrite("data",       1, 4, f);
    fwrite(&data_bytes,  4, 1, f); fwrite(pcm.data(),   2, n_samples, f);
    fclose(f);
    spdlog::info("WAV saved: {} ({} samples, {}Hz)", path, n_samples, sample_rate);
}

static std::vector<float> read_wav_mono_f32(const std::string& path, int target_rate) {
    std::ifstream file(path, std::ios::binary);
    if (!file.good())
        throw std::runtime_error("Cannot open WAV file: " + path);
    const std::string bytes((std::istreambuf_iterator<char>(file)), {});

    fish::audio::Waveform wav;
    try {
        wav = fish::audio::parse_wav_mono(bytes);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string(e.what()) + ": " + path);
    }
    auto out = fish::audio::resample_sinc(wav.samples, wav.sample_rate, target_rate);
    spdlog::info("Read WAV: {} input={}Hz samples={} -> {}Hz samples={}",
                 path, wav.sample_rate, wav.samples.size(), target_rate, out.size());
    return out;
}

struct RefCodes {
    int num_codebooks = 0;
    int code_len = 0;
    std::vector<int32_t> codes;  // [num_codebooks, code_len], row-major
};

static RefCodes read_ref_codes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good())
        throw std::runtime_error("Cannot open ref codes file: " + path);

    int32_t hdr[2] = {0, 0};
    if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)))
        throw std::runtime_error("Ref codes file is too small: " + path);

    RefCodes out;
    out.num_codebooks = hdr[0];
    out.code_len = hdr[1];
    if (out.num_codebooks <= 0 || out.code_len <= 0)
        throw std::runtime_error("Invalid ref codes header: " + path);

    if (out.num_codebooks > 64 || out.code_len > (1 << 20))
        throw std::runtime_error("Implausible ref codes header: " + path);

    const size_t n = static_cast<size_t>(out.num_codebooks) * out.code_len;
    out.codes.resize(n);
    if (!f.read(reinterpret_cast<char*>(out.codes.data()), n * sizeof(int32_t)))
        throw std::runtime_error("Ref codes file is truncated: " + path);
    return out;
}

static void append_ids(std::vector<int32_t>& out, const std::vector<int>& ids) {
    for (int id : ids) out.push_back(static_cast<int32_t>(id));
}

// Prompt tensor kept in memory, so concurrent CLI runs cannot overwrite each
// other's files.
struct ReferencePrompt {
    std::vector<int32_t> tensor;  // [(num_codebooks+1) * length]
    int num_codebooks = 0;
    int length = 0;
};

static ReferencePrompt build_reference_prompt(
    fish::Tokenizer& tokenizer,
    const fish::DualARConfig& cfg,
    const std::string& target_text,
    const std::string& ref_text,
    const RefCodes& ref
) {
    if (ref.num_codebooks != cfg.num_codebooks) {
        throw std::runtime_error(
            "Ref codes num_codebooks does not match DualAR config: " +
            std::to_string(ref.num_codebooks) + " vs " + std::to_string(cfg.num_codebooks));
    }

    std::vector<int32_t> row0;
    append_ids(row0, tokenizer.encode_raw(
        "<|im_start|>system\n"
        "convert the provided text to speech reference to the following:\n\n"
        "Text:\n"));
    append_ids(row0, tokenizer.encode_raw(
        "<|speaker:0|>" + ref_text + "\n\nSpeech:\n"));

    const int vq_start = static_cast<int>(row0.size());
    for (int t = 0; t < ref.code_len; ++t)
        row0.push_back(ref.codes[t] + cfg.semantic_begin_id);

    append_ids(row0, tokenizer.encode_raw("<|im_end|>\n<|im_start|>user\n"));
    append_ids(row0, tokenizer.encode_raw(target_text));
    append_ids(row0, tokenizer.encode_raw("<|im_end|>\n<|im_start|>assistant\n<|voice|>"));

    const int cb_dim = ref.num_codebooks + 1;
    const int prompt_len = static_cast<int>(row0.size());
    std::vector<int32_t> prompt(static_cast<size_t>(cb_dim) * prompt_len, 0);
    std::copy(row0.begin(), row0.end(), prompt.begin());
    for (int cb = 0; cb < ref.num_codebooks; ++cb) {
        for (int t = 0; t < ref.code_len; ++t) {
            prompt[static_cast<size_t>(cb + 1) * prompt_len + vq_start + t] =
                ref.codes[static_cast<size_t>(cb) * ref.code_len + t];
        }
    }

    spdlog::info("Built C++ reference prompt ({} codebooks, {} tokens, ref frames={})",
                 ref.num_codebooks, prompt_len, ref.code_len);
    return {std::move(prompt), ref.num_codebooks, prompt_len};
}

// Resolve model file path.  Directory layout:
//   model_dir/models/model-fp16/dual_ar.bin    (new: recommended)
//   model_dir/models/model-int8-w8a8/dac.bin
//   model_dir/dual_ar_fp16.bin                 (legacy: flat, still works)
//   model_dir/dual_ar.bin                      (concrete model dir, still works)
// --dtype maps shorthand: int8 → int8-w8a8
// Auto-detect priority: int8-w8a8 > int8-w8a16 > fp16 > bf16 > unsuffixed.
static std::string resolve_model_path(
    const std::string& model_dir,
    const std::string& basename,   // "dual_ar" or "dac"
    const std::string& dtype_override = "")
{
    auto suffix_for = [](const std::string& dt) -> std::string {
        if (dt == "int8") return "int8-w8a8";
        return dt;
    };

    auto try_resolve = [&](const std::vector<std::string>& candidates) -> std::string {
        for (const auto& p : candidates) {
            if (std::filesystem::exists(p)) {
                spdlog::info("Resolved model: {}", p);
                return p;
            }
        }
        return "";
    };

    auto dir = std::filesystem::path(model_dir);
    auto model_name = dir.filename().string();  // e.g. "s2-pro"
    // Search models/<model>-<dtype>/ at project root, then parent, then
    // concrete files inside model_dir itself.
    auto candidates = [&](const std::string& suffix) -> std::vector<std::string> {
        auto sub = "/models/" + model_name + "-" + suffix + "/" + basename + ".bin";
        return {
            dir.parent_path().parent_path().string() + sub,  // ../../models/
            dir.parent_path().string() + sub,                // ../models/
            model_dir + sub,                                  // models/ inside model_dir
            model_dir + "/" + basename + ".bin",             // concrete model dir
            model_dir + "/" + basename + "_" + suffix + ".bin",  // legacy flat
        };
    };

    auto describe_candidates = [&](const std::vector<std::string>& paths) -> std::string {
        std::ostringstream oss;
        oss << "Searched paths:";
        for (const auto& p : paths)
            oss << "\n  - " << p;
        oss << "\nSee docs/model-layout.md for the expected runtime model layout.";
        return oss.str();
    };

    if (!dtype_override.empty()) {
        auto suf = suffix_for(dtype_override);
        auto paths = candidates(suf);
        auto path = try_resolve(paths);
        if (!path.empty()) return path;
        throw std::runtime_error(
            "Requested dtype '" + dtype_override + "', not found for '" +
            basename + "' in " + model_dir + "\n" + describe_candidates(paths));
    }

    static const char* suffixes[] = {"int8-w8a8", "int8-w8a16", "fp16", "bf16", ""};
    std::vector<std::string> searched;
    for (const char* suf : suffixes) {
        auto paths = candidates(suf);
        searched.insert(searched.end(), paths.begin(), paths.end());
        auto path = try_resolve(paths);
        if (!path.empty()) return path;
    }
    throw std::runtime_error(
        "Could not find required model file '" + basename + ".bin' in " +
        model_dir + "\n" + describe_candidates(searched));
}

static void require_existing_file(const std::string& path, const std::string& label) {
    if (std::filesystem::exists(path))
        return;

    throw std::runtime_error(
        "Missing required " + label + ": " + path +
        "\nSee docs/model-layout.md for setup details.");
}

static void require_tokenizer_assets(const std::string& model_dir) {
    const auto json_path = model_dir + "/tokenizer.json";
    const auto spm_path = model_dir + "/tokenizer.model";
    if (std::filesystem::exists(json_path) || std::filesystem::exists(spm_path))
        return;

    throw std::runtime_error(
        "Missing tokenizer in " + model_dir +
        "\nExpected one of:"
        "\n  - " + json_path +
        "\n  - " + spm_path +
        "\nSee docs/model-layout.md for setup details.");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
static int run_main(int argc, char* argv[]) {
    spdlog::set_pattern("[%H:%M:%S] [%^%l%$] %v");

    cxxopts::Options opts("fish-server", "Fish Audio S2 Pro TTS (pure C++)");
    opts.add_options()
        ("m,model-dir",    "Model directory (dual_ar_<dtype>.bin, dac_<dtype>.bin, configs)",
         cxxopts::value<std::string>()->default_value("checkpoints/s2-pro"))
        ("t,text",         "Text to synthesize",
         cxxopts::value<std::string>()->default_value("你好"))
        ("max-tokens",     "Max new codebook frames (per text segment)",
         cxxopts::value<int>()->default_value("512"))
        ("chunk-length",   "Split --text without a reference into segments of at most this "
                           "many characters (0: do not split)",
         cxxopts::value<int>()->default_value("200"))
        ("temperature",    "Sampling temperature",
         cxxopts::value<float>()->default_value("0.7"))
        ("top-p",          "Top-p nucleus sampling",
         cxxopts::value<float>()->default_value("0.9"))
        ("top-k",          "Top-k sampling",
         cxxopts::value<int>()->default_value("50"))
        ("seed",           "Random seed",
         cxxopts::value<int>()->default_value("42"))
        ("o,output",       "Output WAV path",
         cxxopts::value<std::string>()->default_value("output/speech.wav"))
        ("p,prompt-file",  "Pre-built prompt file for voice cloning",
         cxxopts::value<std::string>()->default_value(""))
        ("ref-audio",      "Reference audio file (WAV) for one-shot voice cloning — encodes internally",
         cxxopts::value<std::string>()->default_value(""))
        ("ref-codes",      "Reference VQ codes binary ([num_codebooks,T]+codes) for C++ prompt building",
         cxxopts::value<std::string>()->default_value(""))
        ("ref-text",       "Transcript text (or path to .txt file) for reference audio",
         cxxopts::value<std::string>()->default_value(""))
        ("tokenize-only",   "Only tokenize --text and print token IDs",
         cxxopts::value<bool>()->default_value("false"))
        ("encode-audio",    "Encode audio file to VQ codes (no TTS generation)",
         cxxopts::value<std::string>()->default_value(""))
        ("output-codes",    "Output path for encoded VQ codes (use with --encode-audio)",
         cxxopts::value<std::string>()->default_value(""))
        ("decode-codes", "Decode VQ codes file to WAV (roundtrip test)", cxxopts::value<std::string>()->default_value(""))
        ("server",          "Run in HTTP server mode instead of CLI",
         cxxopts::value<bool>()->default_value("false"))
        ("host",            "Server bind address (0.0.0.0 exposes it to the network)",
         cxxopts::value<std::string>()->default_value("127.0.0.1"))
        ("api-key",         "Require 'Authorization: Bearer <key>' (or set FISH_API_KEY)",
         cxxopts::value<std::string>()->default_value(""))
        ("cors-origin",     "Allow browser requests from this origin (default: none)",
         cxxopts::value<std::string>()->default_value(""))
        ("max-pending",     "Server requests admitted at once before returning 503",
         cxxopts::value<int>()->default_value("8"))
        ("max-text-chars",  "Server limit on text length, in characters",
         cxxopts::value<int>()->default_value("5000"))
        ("port",            "Server port",
         cxxopts::value<int>()->default_value("8080"))
        ("h,help",         "Print usage")
        ("dtype",          "Precision: fp16, int8 (→int8-w8a8). Default: auto-detect",
         cxxopts::value<std::string>()->default_value(""));

    auto args = opts.parse(argc, argv);
    if (args.count("help")) { spdlog::info("{}", opts.help()); return 0; }

    const std::string model_dir   = args["model-dir"].as<std::string>();
    const std::string text        = args["text"].as<std::string>();
    const int         max_tokens  = args["max-tokens"].as<int>();
    const int         chunk_length = args["chunk-length"].as<int>();
    const float       temperature = args["temperature"].as<float>();
    const float       top_p       = args["top-p"].as<float>();
    const int         top_k       = args["top-k"].as<int>();
    const int         seed        = args["seed"].as<int>();
    const std::string output_wav  = args["output"].as<std::string>();
    std::string       prompt_file = args["prompt-file"].as<std::string>();
    const std::string ref_audio   = args["ref-audio"].as<std::string>();
    const std::string ref_codes   = args["ref-codes"].as<std::string>();
    std::string       ref_text    = args["ref-text"].as<std::string>();
    const bool        tokenize_only = args["tokenize-only"].as<bool>();
    const std::string encode_audio  = args["encode-audio"].as<std::string>();
    const std::string output_codes  = args["output-codes"].as<std::string>();
    const std::string decode_codes = args["decode-codes"].as<std::string>();
    const bool        server_mode  = args["server"].as<bool>();
    const std::string server_host  = args["host"].as<std::string>();
    const int         server_port  = args["port"].as<int>();
    const std::string dtype_override = args["dtype"].as<std::string>();
    std::string       api_key = args["api-key"].as<std::string>();
    if (api_key.empty()) {
        if (const char* env = std::getenv("FISH_API_KEY")) api_key = env;
    }
    const std::string cors_origin = args["cors-origin"].as<std::string>();
    const int         max_pending = args["max-pending"].as<int>();
    const int         max_text_chars = args["max-text-chars"].as<int>();
    if (max_tokens <= 0)
        throw std::runtime_error("--max-tokens must be positive");
    if (chunk_length < 0 || chunk_length > fish::detail::kMaxChunkLength)
        throw std::runtime_error("--chunk-length must be in [0, 1000]");
    if (max_pending <= 0 || max_pending > 256)
        throw std::runtime_error("--max-pending must be in [1, 256]");
    if (max_text_chars <= 0)
        throw std::runtime_error("--max-text-chars must be positive");

    spdlog::info("=== Fish Audio S2 Pro TTS ===");
    spdlog::info("  model-dir : {}", model_dir);
    spdlog::info("  text      : '{}'", text);
    spdlog::info("  output    : {}", output_wav);
    if (!dtype_override.empty())
        spdlog::info("  dtype     : {}", dtype_override);

    if (!ref_codes.empty() && !prompt_file.empty())
        throw std::runtime_error("Use either --prompt-file or --ref-codes, not both");
    if (!ref_codes.empty() && ref_text.empty())
        throw std::runtime_error("--ref-text is required when --ref-codes is provided");

    const auto output_parent = std::filesystem::path(output_wav).parent_path();
    if (!output_parent.empty())
        std::filesystem::create_directories(output_parent);

    if (tokenize_only) {
        require_tokenizer_assets(model_dir);
        auto tokenizer = std::make_unique<fish::Tokenizer>();
        if (!tokenizer->load(model_dir))
            throw std::runtime_error("Failed to load tokenizer");
        auto ids = tokenizer->encode(text);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) std::printf(" ");
            std::printf("%d", ids[i]);
        }
        std::printf("\n");
        return 0;
    }

    // -----------------------------------------------------------------------
    // CUDA / cuBLAS / cuDNN
    // -----------------------------------------------------------------------
    cudaStream_t   stream;
    cublasHandle_t cublas;
    cudnnHandle_t  cudnn;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUDNN_CHECK(cudnnCreate(&cudnn));
    CUDNN_CHECK(cudnnSetStream(cudnn, stream));

    // -----------------------------------------------------------------------
    // DualAR model
    // -----------------------------------------------------------------------
    spdlog::info("Loading DualAR config …");
    require_existing_file(model_dir + "/dual_ar_config.json", "DualAR config");
    auto dual_ar_cfg = fish::DualARConfig::from_json(model_dir + "/dual_ar_config.json");
    spdlog::info("  text: layers={} dim={} n_head={} n_kv_head={} vocab={}",
                 dual_ar_cfg.n_layer, dual_ar_cfg.dim,
                 dual_ar_cfg.n_head, dual_ar_cfg.n_local_heads,
                 dual_ar_cfg.vocab_size);
    spdlog::info("  fast: layers={} codebook_size={} num_codebooks={}",
                 dual_ar_cfg.n_fast_layer,
                 dual_ar_cfg.codebook_size, dual_ar_cfg.num_codebooks);

    fish::ModelLoader dual_ar_loader;
    std::string dual_ar_path = resolve_model_path(model_dir, "dual_ar", dtype_override);
    if (!dual_ar_loader.load(dual_ar_path))
        throw std::runtime_error("Failed to load " + dual_ar_path);
    // pin_memory() registers 8 GB with CUDA which is very slow in WSL — skip it.

    auto dual_ar = std::make_unique<fish::DualAREngine>(
        dual_ar_cfg, std::move(dual_ar_loader), cublas, stream);
    spdlog::info("Uploading DualAR weights to GPU …");
    dual_ar->init();

    // -----------------------------------------------------------------------
    // DAC model
    // -----------------------------------------------------------------------
    spdlog::info("Loading DAC config …");
    require_existing_file(model_dir + "/dac_config.json", "DAC config");
    auto dac_cfg = fish::DACConfig::from_json(model_dir + "/dac_config.json");

    fish::ModelLoader dac_loader;
    std::string dac_path = resolve_model_path(model_dir, "dac", dtype_override);
    if (!dac_loader.load(dac_path))
        throw std::runtime_error("Failed to load " + dac_path);

    auto dac = std::make_unique<fish::DACEngine>(
        dac_cfg, std::move(dac_loader), cublas, cudnn, stream);
    dac->init();

    // ---- Encode-only path (audio → VQ codes) ----
    if (!encode_audio.empty()) {
        if (output_codes.empty())
            throw std::runtime_error("--output-codes is required with --encode-audio");

        std::vector<float> audio_f32 = read_wav_mono_f32(encode_audio, dac_cfg.sample_rate);
        int num_samples = static_cast<int>(audio_f32.size());

        spdlog::info("Read audio: {} samples ({:.2f}s)", num_samples,
                     static_cast<double>(num_samples) / dac_cfg.sample_rate);

        int max_code_len = (num_samples / (dac_cfg.hop_length() * 4)) + 16;
        int n_cb = fish::DAC_TOTAL_CODEBOOKS;
        std::vector<int32_t> codes(n_cb * max_code_len);
        int code_len = 0;
        dac->encode(audio_f32.data(), 1, num_samples, codes.data(), &code_len);

        std::ofstream cf(output_codes, std::ios::binary);
        int32_t hdr[2] = {n_cb, code_len};
        cf.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        cf.write(reinterpret_cast<const char*>(codes.data()),
                 static_cast<size_t>(n_cb) * code_len * sizeof(int32_t));
        spdlog::info("Wrote codes: {} ({} codebooks × {} frames)",
                     output_codes, n_cb, code_len);

        cudnnDestroy(cudnn);
        cublasDestroy(cublas);
        cudaStreamDestroy(stream);
        return 0;
    }

    // ---- Decode-only path (VQ codes → WAV) ----
    if (!decode_codes.empty()) {
        std::ifstream cf(decode_codes, std::ios::binary);
        if (!cf.good())
            throw std::runtime_error("Cannot open codes file: " + decode_codes);
        int32_t hdr[2] = {0, 0};
        if (!cf.read(reinterpret_cast<char*>(hdr), sizeof(hdr)))
            throw std::runtime_error("Codes file too small: " + decode_codes);
        int n_cb = hdr[0], code_len = hdr[1];
        // The decoder reads exactly DAC_TOTAL_CODEBOOKS rows.
        if (n_cb != fish::DAC_TOTAL_CODEBOOKS || code_len <= 0 || code_len > (1 << 18))
            throw std::runtime_error("Invalid codes header: " + decode_codes);
        std::vector<int32_t> codes(static_cast<size_t>(n_cb) * code_len);
        if (!cf.read(reinterpret_cast<char*>(codes.data()),
                     static_cast<size_t>(n_cb) * code_len * sizeof(int32_t)))
            throw std::runtime_error("Codes file truncated: " + decode_codes);

        spdlog::info("Decoding {} codes: {} codebooks x {} frames", decode_codes, n_cb, code_len);

        int32_t* d_codes;
        float* d_audio;
        size_t cb_bytes = static_cast<size_t>(n_cb) * code_len * sizeof(int32_t);
        CUDA_CHECK(cudaMalloc(&d_codes, cb_bytes));
        CUDA_CHECK(cudaMemcpy(d_codes, codes.data(), cb_bytes, cudaMemcpyHostToDevice));
        const int max_audio = code_len * dac_cfg.hop_length() * 4;
        CUDA_CHECK(cudaMalloc(&d_audio, max_audio * sizeof(float)));

        int audio_len = 0;
        dac->decode(d_codes, 1, code_len, d_audio, &audio_len, max_audio);

        std::vector<float> h_audio(audio_len);
        CUDA_CHECK(cudaMemcpy(h_audio.data(), d_audio, audio_len * sizeof(float), cudaMemcpyDeviceToHost));
        write_wav(output_wav, h_audio.data(), audio_len, dac_cfg.sample_rate);

        CUDA_CHECK(cudaFree(d_codes));
        CUDA_CHECK(cudaFree(d_audio));
        cudnnDestroy(cudnn);
        cublasDestroy(cublas);
        cudaStreamDestroy(stream);
        return 0;
    }

    // -----------------------------------------------------------------------
    // Tokenizer
    // -----------------------------------------------------------------------
    spdlog::info("Loading tokenizer …");
    require_tokenizer_assets(model_dir);
    auto tokenizer = std::make_unique<fish::Tokenizer>();
    if (!tokenizer->load(model_dir))
        throw std::runtime_error("Failed to load tokenizer");

    ReferencePrompt ref_prompt;
    if (!ref_audio.empty() && !ref_text.empty()) {
        // Auto-encode reference audio and build prompt.
        std::vector<float> audio_f32 = read_wav_mono_f32(ref_audio, dac_cfg.sample_rate);
        int n_samples = static_cast<int>(audio_f32.size());

        // 2. Read ref text (as file or literal)
        std::string resolved_ref_text = ref_text;
        std::ifstream tf(ref_text);
        if (tf.good()) {
            std::stringstream ss; ss << tf.rdbuf();
            resolved_ref_text = ss.str();
            // Trim trailing newline
            while (!resolved_ref_text.empty() && (resolved_ref_text.back() == '\n' || resolved_ref_text.back() == '\r'))
                resolved_ref_text.pop_back();
        }

        // 3. Encode
        spdlog::info("Encoding reference audio: {} samples", n_samples);
        int max_cb = (n_samples / (dac_cfg.hop_length() * 4)) + 16;
        RefCodes ref;
        ref.num_codebooks = fish::DAC_TOTAL_CODEBOOKS;
        ref.codes.resize(static_cast<size_t>(fish::DAC_TOTAL_CODEBOOKS) * max_cb);
        dac->encode(audio_f32.data(), 1, n_samples, ref.codes.data(), &ref.code_len);
        ref.codes.resize(static_cast<size_t>(ref.num_codebooks) * ref.code_len);

        // 4. Build the prompt in memory
        ref_prompt = build_reference_prompt(*tokenizer, dual_ar_cfg, text, resolved_ref_text, ref);
    }

    if (!ref_codes.empty())
        ref_prompt = build_reference_prompt(
            *tokenizer, dual_ar_cfg, text, ref_text, read_ref_codes(ref_codes));

    int prompt_context_len = std::max(256, ref_prompt.length);
    if (!prompt_file.empty() && ref_prompt.tensor.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        int32_t hdr[2] = {0, 0};
        if (pf.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
            prompt_context_len = std::max(prompt_context_len, hdr[1]);
            spdlog::info("  prompt    : {} ({} tokens)", prompt_file, hdr[1]);
        } else {
            spdlog::warn("Cannot read prompt header now; pipeline will report a detailed error later");
        }
    }

    // -----------------------------------------------------------------------
    // Block manager (paged KV cache)
    // -----------------------------------------------------------------------
    fish::BlockManager::Config bm_cfg;
    bm_cfg.block_size = 16;
    bm_cfg.n_layers   = dual_ar_cfg.n_layer;
    bm_cfg.n_heads    = dual_ar_cfg.n_local_heads;
    bm_cfg.head_dim   = dual_ar_cfg.head_dim;
    bm_cfg.max_blocks_per_seq =
        (dual_ar_cfg.max_seq_len + bm_cfg.block_size - 1) / bm_cfg.block_size;
    bm_cfg.max_blocks = std::min(
        static_cast<size_t>((max_tokens + prompt_context_len + 15) / 16 + 16),
        bm_cfg.max_blocks_per_seq);

    auto block_mgr = std::make_unique<fish::BlockManager>(bm_cfg, stream);
    block_mgr->init_gpu_memory();

    // -----------------------------------------------------------------------
    // Run inference
    // -----------------------------------------------------------------------
    fish::InferencePipeline pipeline(
        std::move(dual_ar),
        std::move(dac),
        std::move(block_mgr),
        std::move(tokenizer));

    if (server_mode) {
        fish::HttpServer::Config srv_cfg;
        srv_cfg.host = server_host;
        srv_cfg.port = server_port;
        srv_cfg.api_key = api_key;
        srv_cfg.cors_origin = cors_origin;
        srv_cfg.max_pending = max_pending;
        srv_cfg.max_text_chars = static_cast<std::size_t>(max_text_chars);
        const bool loopback = server_host == "127.0.0.1" || server_host == "localhost" ||
                              server_host == "::1";
        if (!loopback && api_key.empty())
            spdlog::warn("Listening on {} without an API key: anyone who can reach "
                         "this address can use the server", server_host);
        fish::HttpServer srv(srv_cfg, &pipeline);
        spdlog::info("Starting HTTP server on {}:{}", server_host, server_port);
        if (!srv.start()) {  // blocking
            cudnnDestroy(cudnn);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 1;
        }
        // server stopped -- cleanup below
    } else {
        fish::TTSOutput result;
        if (!ref_prompt.tensor.empty()) {
            result = pipeline.run_with_prompt(ref_prompt.tensor, ref_prompt.num_codebooks,
                                              ref_prompt.length, max_tokens, temperature,
                                              top_p, top_k, seed);
        } else if (!prompt_file.empty()) {
            spdlog::info("Using pre-built prompt file: {}", prompt_file);
            result = pipeline.run_with_prompt_file(prompt_file, max_tokens, temperature, top_p, top_k, seed);
        } else {
            result = pipeline.run(text, max_tokens, temperature, top_p, top_k, seed,
                                  1.1f, chunk_length);
        }

        if (result.audio_samples.empty()) {
            spdlog::error("No audio generated");
            cudnnDestroy(cudnn);
            cublasDestroy(cublas);
            cudaStreamDestroy(stream);
            return 1;
        }

        write_wav(output_wav, result.audio_samples.data(),
                  static_cast<int>(result.audio_samples.size()), result.sample_rate);
    }

    cudnnDestroy(cudnn);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
    spdlog::info("=== done ===");
    return 0;
}

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
// On Windows, argv[] uses the system ANSI code page (e.g. GBK on Chinese Windows),
// not UTF-8, so Chinese text gets garbled. wmain() receives UTF-16 from the OS
// and we convert to UTF-8 before parsing.
static std::string wide_to_utf8(const wchar_t* w) {
    if (!w || !*w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

int wmain(int argc, wchar_t* wargv[]) {
    std::vector<std::string> storage(static_cast<size_t>(argc));
    std::vector<char*> argv_ptrs(static_cast<size_t>(argc));
    for (int i = 0; i < argc; i++) {
        storage[static_cast<size_t>(i)] = wide_to_utf8(wargv[i]);
        argv_ptrs[static_cast<size_t>(i)] = storage[static_cast<size_t>(i)].data();
    }
    try {
        return run_main(argc, argv_ptrs.data());
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
}
#else
int main(int argc, char* argv[]) {
    try {
        return run_main(argc, argv);
    } catch (const std::exception& e) {
        spdlog::critical("{}", e.what());
        return 1;
    }
}
#endif
