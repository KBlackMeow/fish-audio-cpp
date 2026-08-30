// src/server/http_server.cc
#include "server/http_server.h"
#include "server/routes.h"
#include <spdlog/spdlog.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

namespace fish {

namespace {

nlohmann::json profiling_json(const TTSProfiling& p) {
    return {
        {"total_ms", p.total_ms},
        {"tokenize_ms", p.tokenize_ms},
        {"prefill_ms", p.prefill_ms},
        {"ar_decode_ms", p.ar_decode_ms},
        {"decode_embed_ms", p.decode_embed_ms},
        {"decode_step_ms", p.decode_step_ms},
        {"decode_logits_ms", p.decode_logits_ms},
        {"semantic_sample_ms", p.semantic_sample_ms},
        {"codebook_decode_ms", p.codebook_decode_ms},
        {"codebook_sample_ms", p.codebook_sample_ms},
        {"seq_update_ms", p.seq_update_ms},
        {"dac_decode_ms", p.dac_decode_ms},
        {"audio_copy_ms", p.audio_copy_ms},
        {"first_audio_ms", p.first_audio_ms},
        {"ref_decode_ms", p.ref_decode_ms},
        {"ref_encode_ms", p.ref_encode_ms},
        {"prompt_build_ms", p.prompt_build_ms},
        {"response_encode_ms", p.response_encode_ms},
        {"prompt_tokens", p.prompt_tokens},
        {"generated_frames", p.generated_frames},
        {"ref_code_frames", p.ref_code_frames},
        {"streamed_dac_calls", p.streamed_dac_calls},
        {"streamed_audio_chunks", p.streamed_audio_chunks},
        {"cancelled", p.cancelled},
        {"ref_cache_hit", p.ref_cache_hit},
    };
}

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

}  // namespace

namespace detail {

namespace {
constexpr double kMaxReferenceSeconds = 30.0;
}

void validate_reference_duration(const routes::DecodedAudio& audio) {
    if (audio.sample_rate <= 0) return;
    const double seconds = static_cast<double>(audio.samples.size()) / audio.sample_rate;
    if (seconds <= kMaxReferenceSeconds) return;

    std::ostringstream message;
    message << std::fixed << std::setprecision(1)
            << "参考音频过长：当前 " << seconds
            << " 秒，最大允许 " << kMaxReferenceSeconds << " 秒。请截取后重试。";
    throw std::runtime_error(message.str());
}

nlohmann::json parse_request_body(const httplib::Request& req, bool* msgpack) {
    const std::string content_type = req.get_header_value("Content-Type");
    *msgpack = content_type.find("application/msgpack") != std::string::npos ||
               content_type.find("application/x-msgpack") != std::string::npos;
    if (*msgpack) {
        const auto* first = reinterpret_cast<const std::uint8_t*>(req.body.data());
        return nlohmann::json::from_msgpack(first, first + req.body.size());
    }
    return nlohmann::json::parse(req.body);
}

std::string json_audio_bytes(const nlohmann::json& value) {
    if (value.is_binary()) {
        const auto& bytes = value.get_binary();
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    if (value.is_string()) return routes::base64_decode(value.get<std::string>());
    throw std::runtime_error("Reference 'audio' must be MessagePack bytes or a base64 string");
}

int compatible_seed(const nlohmann::json& body) {
    if (body.contains("seed") && !body["seed"].is_null()) return body["seed"].get<int>();
    std::random_device rd;
    return static_cast<int>(rd());
}

void append_reference(CompatibleTTSRequest& out,
                      const std::string& bytes,
                      const std::string& text,
                      int sample_rate,
                      const std::string& format = "auto") {
    routes::DecodedAudio audio =
        routes::decode_audio_bytes(bytes, sample_rate, sample_rate, format);
    validate_reference_duration(audio);
    out.references.push_back(std::move(audio));
    out.reference_texts.push_back(text);
}

void load_reference_id(CompatibleTTSRequest& out, int sample_rate) {
    if (out.reference_id.empty()) return;
    namespace fs = std::filesystem;
    const fs::path dir = fs::path("references") / out.reference_id;
    if (!fs::exists(dir) || !fs::is_directory(dir))
        throw std::runtime_error("Unknown reference_id: " + out.reference_id);
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".wav") continue;
        std::ifstream audio_file(entry.path(), std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(audio_file)), {});
        fs::path text_path = entry.path();
        text_path.replace_extension(".lab");
        if (!fs::exists(text_path)) text_path.replace_extension(".txt");
        if (!fs::exists(text_path)) continue;
        std::ifstream text_file(text_path, std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(text_file)), {});
        append_reference(out, bytes, text, sample_rate, "wav");
    }
    if (out.references.empty())
        throw std::runtime_error("reference_id contains no matching .wav + .lab/.txt pair");
}

CompatibleTTSRequest parse_compatible_tts(const nlohmann::json& body,
                                          bool msgpack,
                                          int sample_rate) {
    CompatibleTTSRequest out;
    out.upstream_response = msgpack || body.contains("references") ||
        body.contains("reference_id") || body.contains("streaming") ||
        body.contains("use_memory_cache") || body.contains("normalize") ||
        body.contains("repetition_penalty");
    out.text = body.value("text", std::string());
    out.format = body.value("response_format", body.value("format", std::string("wav")));
    out.max_new_tokens = body.value("max_new_tokens", 1024);
    out.chunk_length = body.value("chunk_length", 200);
    out.history_frames = body.value("history_frames", 96);
    out.top_p = body.value("top_p", 0.8f);
    out.repetition_penalty = body.value("repetition_penalty", 1.1f);
    out.temperature = body.value("temperature", 0.8f);
    out.speed = body.value("speed", 1.0f);
    out.top_k = body.value("top_k", 50);
    out.seed = compatible_seed(body);
    out.streaming = body.value("streaming", false);
    out.normalize = body.value("normalize", true);
    out.use_memory_cache = body.value("use_memory_cache", std::string("off"));
    out.latency = body.value("latency", std::string("normal"));
    if (body.contains("reference_id") && !body["reference_id"].is_null())
        out.reference_id = body["reference_id"].get<std::string>();

    if (body.contains("references")) {
        for (const auto& ref : body["references"]) {
            append_reference(out, json_audio_bytes(ref.at("audio")),
                             ref.value("text", std::string()), sample_rate);
        }
    }
    load_reference_id(out, sample_rate);

    // Legacy single-reference fields remain accepted.
    if (out.references.empty() && body.contains("ref_audio")) {
        append_reference(out, routes::base64_decode(body.at("ref_audio").get<std::string>()),
                         body.value("ref_text", std::string()), sample_rate,
                         body.value("ref_audio_format", std::string("auto")));
    }
    if (out.text.empty()) throw std::runtime_error("Missing 'text' field");
    if (out.max_new_tokens < 0) throw std::runtime_error("max_new_tokens must be >= 0");
    if (out.max_new_tokens == 0) out.max_new_tokens = 4096;
    if (out.top_p < 0.1f || out.top_p > 1.0f) throw std::runtime_error("top_p must be in [0.1, 1.0]");
    if (out.temperature < 0.1f || out.temperature > 1.0f) throw std::runtime_error("temperature must be in [0.1, 1.0]");
    if (out.speed < 0.5f || out.speed > 2.0f) throw std::runtime_error("speed must be in [0.5, 2.0]");
    if (out.repetition_penalty < 0.9f || out.repetition_penalty > 2.0f)
        throw std::runtime_error("repetition_penalty must be in [0.9, 2.0]");
    if (out.upstream_response && (out.chunk_length < 100 || out.chunk_length > 1000))
        throw std::runtime_error("chunk_length must be in [100, 1000]");
    if (out.use_memory_cache != "on" && out.use_memory_cache != "off")
        throw std::runtime_error("use_memory_cache must be 'on' or 'off'");
    if (out.latency != "normal" && out.latency != "balanced")
        throw std::runtime_error("latency must be 'normal' or 'balanced'");
    return out;
}

}  // namespace detail

namespace {

void merge_references(const detail::CompatibleTTSRequest& req, int sample_rate,
                      std::vector<float>* audio, std::string* text) {
    const int silence = sample_rate / 4;
    for (std::size_t i = 0; i < req.references.size(); ++i) {
        if (i) {
            audio->insert(audio->end(), silence, 0.0f);
            text->append("\n");
        }
        audio->insert(audio->end(), req.references[i].samples.begin(), req.references[i].samples.end());
        text->append(req.reference_texts[i]);
    }
}

}  // namespace

HttpServer::HttpServer(const Config& cfg, InferencePipeline* pipeline)
    : cfg_(cfg), pipeline_(pipeline)
{
    server_ = std::make_unique<httplib::Server>();
    spdlog::info("HttpServer: {}:{} ({} threads)", cfg_.host, cfg_.port, cfg_.num_threads);
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::start() {
    // CORS middleware
    server_->set_pre_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type");
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Health check
    server_->Get("/health", [](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j;
        j["status"] = "ok";
        res.set_content(j.dump(), "application/json");
    });
    server_->Get("/v1/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    // TTS endpoint
    server_->Post("/v1/tts", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            bool msgpack = false;
            auto body = detail::parse_request_body(req, &msgpack);
            detail::CompatibleTTSRequest parsed =
                detail::parse_compatible_tts(body, msgpack, pipeline_->sample_rate());
            std::vector<float> ref_audio;
            std::string ref_text;
            merge_references(parsed, pipeline_->sample_rate(), &ref_audio, &ref_text);

            if (parsed.format != "wav" && parsed.format != "pcm" &&
                parsed.format != "pcm_f32" && parsed.format != "float32" &&
                parsed.format != "mp3" && parsed.format != "opus") {
                throw std::runtime_error("format must be wav, pcm, mp3, or opus");
            }
            if (parsed.format == "mp3" || parsed.format == "opus") {
                res.status = 501;
                res.set_content(routes::error_json(
                    parsed.format + " encoding is unavailable in this build"), "application/json");
                return;
            }
            if (parsed.streaming && parsed.upstream_response) {
                const int sr = pipeline_->sample_rate();
                res.set_chunked_content_provider(
                    "application/octet-stream",
                    [this, parsed = std::move(parsed), ref_audio = std::move(ref_audio),
                     ref_text = std::move(ref_text), sr](size_t, httplib::DataSink& sink) mutable {
                        bool connected = true;
                        StreamCallback cb;
                        cb.should_cancel = [&connected]() { return !connected; };
                        cb.on_audio_chunk = [&sink, &connected](const float* samples, int count) {
                            std::string pcm = routes::encode_pcm_s16_bytes(samples, count);
                            connected = sink.write(pcm.data(), pcm.size());
                        };
                        try {
                            std::lock_guard<std::mutex> lock(inference_mutex_);
                            if (ref_audio.empty()) {
                                pipeline_->run_streaming(parsed.text, parsed.max_new_tokens,
                                    parsed.temperature, parsed.top_p, parsed.top_k, parsed.seed,
                                    parsed.repetition_penalty, cb);
                            } else {
                                pipeline_->run_with_ref_audio_streaming(
                                    ref_audio.data(), static_cast<int>(ref_audio.size()), ref_text,
                                    parsed.text, parsed.max_new_tokens, parsed.temperature,
                                    parsed.top_p, parsed.top_k, parsed.seed,
                                    parsed.repetition_penalty, parsed.chunk_length,
                                    parsed.history_frames, cb);
                            }
                        } catch (const std::exception& e) {
                            spdlog::error("Compatible TTS stream error: {}", e.what());
                        }
                        sink.done();
                        return true;
                    });
                return;
            }

            spdlog::info("TTS: '{}' (max_tokens={})", parsed.text.substr(0, 60), parsed.max_new_tokens);

            TTSOutput result;
            {
                std::lock_guard<std::mutex> lock(inference_mutex_);
                if (ref_audio.empty()) {
                    result = pipeline_->run(parsed.text, parsed.max_new_tokens, parsed.temperature,
                                            parsed.top_p, parsed.top_k, parsed.seed,
                                            parsed.repetition_penalty);
                } else {
                    result = pipeline_->run_with_ref_audio(
                        ref_audio.data(), static_cast<int>(ref_audio.size()), ref_text, parsed.text,
                        parsed.max_new_tokens, parsed.temperature, parsed.top_p,
                        parsed.top_k, parsed.seed, parsed.repetition_penalty,
                        parsed.chunk_length, parsed.history_frames);
                }
            }

            if (result.audio_samples.empty()) {
                res.status = 500;
                res.set_content(routes::error_json("Inference produced no audio"), "application/json");
                return;
            }
            result.audio_samples = routes::time_stretch(
                result.audio_samples, result.sample_rate, parsed.speed);

            const auto encode_start = std::chrono::steady_clock::now();
            if (parsed.upstream_response) {
                if (parsed.format == "wav") {
                    res.set_content(routes::encode_wav_bytes(result.audio_samples.data(),
                        static_cast<int>(result.audio_samples.size()), result.sample_rate), "audio/wav");
                } else {
                    res.set_content(routes::encode_pcm_s16_bytes(result.audio_samples.data(),
                        static_cast<int>(result.audio_samples.size())), "application/octet-stream");
                }
                return;
            }

            nlohmann::json resp;
            if (parsed.format == "pcm_f32" || parsed.format == "float32") {
                resp["audio"] = routes::encode_pcm_f32_base64(
                    result.audio_samples.data(),
                    static_cast<int>(result.audio_samples.size()));
                resp["audio_format"] = "pcm_f32";
                resp["audio_bytes"] = static_cast<int>(result.audio_samples.size() * sizeof(float));
            } else if (parsed.format == "wav") {
                resp["audio"] = routes::encode_wav_base64(
                    result.audio_samples.data(),
                    static_cast<int>(result.audio_samples.size()),
                    result.sample_rate);
                resp["audio_format"] = "wav";
                resp["audio_bytes"] = static_cast<int>(44 + result.audio_samples.size() * 2);
            } else {
                res.status = 400;
                res.set_content(routes::error_json(
                    "Unsupported legacy response format: use 'wav' or 'pcm_f32'"), "application/json");
                return;
            }
            result.profiling.response_encode_ms = elapsed_ms(encode_start);
            resp["sample_rate"] = result.sample_rate;
            resp["num_samples"] = static_cast<int>(result.audio_samples.size());
            resp["duration_s"] = static_cast<double>(result.audio_samples.size())
                                 / result.sample_rate;
            resp["profiling"] = profiling_json(result.profiling);
            res.set_content(resp.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(routes::error_json(e.what()), "application/json");
            spdlog::error("TTS error: {}", e.what());
        }
    });

    // TTS streaming endpoint (SSE)
    server_->Post("/v1/tts/stream", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = nlohmann::json::parse(req.body);
            std::string text = body.value("text", "");
            if (text.empty()) {
                res.status = 400;
                res.set_content(routes::error_json("Missing 'text' field"), "application/json");
                return;
            }

            int max_tokens  = body.value("max_new_tokens", 512);
            float temp      = body.value("temperature", 0.7f);
            float top_p     = body.value("top_p", 0.9f);
            int top_k       = body.value("top_k", 50);
            int seed        = body.value("seed", 42);

            spdlog::info("TTS stream: '{}' (max_tokens={})", text.substr(0, 60), max_tokens);

            // SSE headers
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");  // disable nginx buffering

            // Use chunked content provider for SSE
            int sr = pipeline_->sample_rate();
            res.set_chunked_content_provider(
                "text/event-stream",
                [this, text, max_tokens, temp, top_p, top_k, seed, sr](
                    size_t /*offset*/, httplib::DataSink& sink
                ) -> bool {
                    bool client_connected = true;
                    StreamCallback cb;
                    cb.should_cancel = [&client_connected]() { return !client_connected; };
                    cb.on_progress = [&sink, &client_connected](int current, int total) {
                        nlohmann::json ev;
                        ev["current"] = current;
                        ev["total"] = total;
                        auto se = routes::sse_event("progress", ev);
                        client_connected = sink.write(se.data(), se.size());
                    };

                    cb.on_audio_chunk = [&sink, &client_connected, sr, chunk_idx = 0](
                        const float* samples, int count
                    ) mutable {
                        nlohmann::json ev;
                        ev["data"] = routes::encode_pcm_f32_base64(samples, count);
                        ev["audio_format"] = "pcm_f32";
                        ev["sample_rate"] = sr;
                        ev["chunk_index"] = chunk_idx++;
                        ev["num_samples"] = count;
                        auto se = routes::sse_event("audio", ev);
                        client_connected = sink.write(se.data(), se.size());
                    };

                    try {
                        TTSOutput result;
                        {
                            std::lock_guard<std::mutex> lock(inference_mutex_);
                            result = pipeline_->run_streaming(
                                text, max_tokens, temp, top_p, top_k, seed, 1.1f, cb);
                        }

                        if (!client_connected || result.profiling.cancelled) {
                            sink.done();
                            return true;
                        }
                        nlohmann::json done_ev;
                        done_ev["total_samples"] = static_cast<int>(result.audio_samples.size());
                        done_ev["duration"] = static_cast<double>(result.audio_samples.size())
                                              / result.sample_rate;
                        done_ev["sample_rate"] = result.sample_rate;
                        done_ev["profiling"] = profiling_json(result.profiling);
                        auto se = routes::sse_event("done", done_ev);
                        client_connected = sink.write(se.data(), se.size());
                    } catch (const std::exception& e) {
                        nlohmann::json err_ev;
                        err_ev["message"] = e.what();
                        auto se = routes::sse_event("error", err_ev);
                        if (client_connected) sink.write(se.data(), se.size());
                        spdlog::error("TTS stream error: {}", e.what());
                    }

                    sink.done();
                    return true;
                }
            );
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(routes::error_json(e.what()), "application/json");
            spdlog::error("TTS stream setup error: {}", e.what());
        }
    });

    // Voice cloning endpoint (reference audio)
    server_->Post("/v1/tts/with-ref", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = nlohmann::json::parse(req.body);
            std::string text = body.value("text", "");
            std::string ref_text = body.value("ref_text", "");
            std::string ref_audio_b64 = body.value("ref_audio", "");

            if (text.empty() || ref_text.empty() || ref_audio_b64.empty()) {
                res.status = 400;
                res.set_content(routes::error_json(
                    "Missing fields: 'text', 'ref_text', and 'ref_audio' (base64 WAV or float32 PCM) are required"),
                    "application/json");
                return;
            }

            int max_tokens = body.value("max_new_tokens", 512);
            float temp     = body.value("temperature", 0.7f);
            float tp       = body.value("top_p", 0.9f);
            int top_k      = body.value("top_k", 50);
            int seed       = body.value("seed", 42);
            float speed    = body.value("speed", 1.0f);
            if (speed < 0.5f || speed > 2.0f)
                throw std::runtime_error("speed must be in [0.5, 2.0]");
            std::string response_format =
                body.value("response_format", body.value("format", std::string("wav")));
            std::string ref_audio_format = body.value("ref_audio_format", std::string("auto"));
            int ref_sample_rate = body.value("ref_sample_rate", pipeline_->sample_rate());

            const auto ref_decode_start = std::chrono::steady_clock::now();
            routes::DecodedAudio ref_audio = routes::decode_audio_base64(
                ref_audio_b64, pipeline_->sample_rate(), ref_sample_rate, ref_audio_format);
            detail::validate_reference_duration(ref_audio);
            const double ref_decode_ms = elapsed_ms(ref_decode_start);

            spdlog::info("TTS with-ref: '{}' ref_text='{}' ref_format={} ref_samples={}",
                         text.substr(0, 40), ref_text.substr(0, 40),
                         ref_audio.format, ref_audio.samples.size());

            TTSOutput result;
            {
                std::lock_guard<std::mutex> lock(inference_mutex_);
                result = pipeline_->run_with_ref_audio(
                    ref_audio.samples.data(),
                    static_cast<int>(ref_audio.samples.size()), ref_text, text,
                    max_tokens, temp, tp, top_k, seed, 1.1f);
            }

            if (result.audio_samples.empty()) {
                res.status = 500;
                res.set_content(routes::error_json("Inference produced no audio"), "application/json");
                return;
            }
            result.audio_samples = routes::time_stretch(
                result.audio_samples, result.sample_rate, speed);

            nlohmann::json resp;
            const auto encode_start = std::chrono::steady_clock::now();
            if (response_format == "pcm_f32" || response_format == "float32") {
                resp["audio"] = routes::encode_pcm_f32_base64(
                    result.audio_samples.data(),
                    static_cast<int>(result.audio_samples.size()));
                resp["audio_format"] = "pcm_f32";
                resp["audio_bytes"] = static_cast<int>(result.audio_samples.size() * sizeof(float));
            } else if (response_format == "wav") {
                resp["audio"] = routes::encode_wav_base64(
                    result.audio_samples.data(),
                    static_cast<int>(result.audio_samples.size()),
                    result.sample_rate);
                resp["audio_format"] = "wav";
                resp["audio_bytes"] = static_cast<int>(44 + result.audio_samples.size() * 2);
            } else {
                res.status = 400;
                res.set_content(routes::error_json(
                    "Unsupported response format: use 'wav' or 'pcm_f32'"), "application/json");
                return;
            }
            result.profiling.ref_decode_ms = ref_decode_ms;
            result.profiling.response_encode_ms = elapsed_ms(encode_start);
            resp["sample_rate"] = result.sample_rate;
            resp["num_samples"] = static_cast<int>(result.audio_samples.size());
            resp["duration_s"] = static_cast<double>(result.audio_samples.size()) / result.sample_rate;
            resp["profiling"] = profiling_json(result.profiling);
            res.set_content(resp.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(routes::error_json(e.what()), "application/json");
            spdlog::error("TTS with-ref error: {}", e.what());
        }
    });

    // Voice cloning streaming endpoint
    server_->Post("/v1/tts/with-ref/stream", [this](const httplib::Request& req, httplib::Response& res) {
        try {
            auto body = nlohmann::json::parse(req.body);
            std::string text = body.value("text", "");
            std::string ref_text = body.value("ref_text", "");
            std::string ref_audio_b64 = body.value("ref_audio", "");

            if (text.empty() || ref_text.empty() || ref_audio_b64.empty()) {
                res.status = 400;
                res.set_content(routes::error_json(
                    "Missing fields: 'text', 'ref_text', and 'ref_audio' (base64 WAV or float32 PCM) are required"),
                    "application/json");
                return;
            }

            int max_tokens = body.value("max_new_tokens", 512);
            float temp     = body.value("temperature", 0.7f);
            float tp       = body.value("top_p", 0.9f);
            int top_k      = body.value("top_k", 50);
            int seed       = body.value("seed", 42);
            int chunk_length = body.value("chunk_length", 0);
            int history_frames = body.value("history_frames", 96);
            std::string ref_audio_format = body.value("ref_audio_format", std::string("auto"));
            int ref_sample_rate = body.value("ref_sample_rate", pipeline_->sample_rate());

            const auto ref_decode_start = std::chrono::steady_clock::now();
            routes::DecodedAudio ref_audio = routes::decode_audio_base64(
                ref_audio_b64, pipeline_->sample_rate(), ref_sample_rate, ref_audio_format);
            detail::validate_reference_duration(ref_audio);
            const double ref_decode_ms = elapsed_ms(ref_decode_start);

            spdlog::info("TTS with-ref stream: '{}' ref_text='{}' ref_format={} ref_samples={}",
                         text.substr(0, 40), ref_text.substr(0, 40),
                         ref_audio.format, ref_audio.samples.size());

            int sr = pipeline_->sample_rate();
            res.set_header("Content-Type", "text/event-stream");
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_header("X-Accel-Buffering", "no");

            res.set_chunked_content_provider(
                "text/event-stream",
                [this, text, ref_text, ref_audio = std::move(ref_audio),
                 max_tokens, temp, tp, top_k, seed, chunk_length, history_frames, sr, ref_decode_ms](
                    size_t, httplib::DataSink& sink) -> bool {

                    bool client_connected = true;
                    StreamCallback cb;
                    cb.should_cancel = [&client_connected]() { return !client_connected; };
                    cb.on_progress = [&sink, &client_connected](int current, int total) {
                        nlohmann::json ev;
                        ev["current"] = current;
                        ev["total"] = total;
                        auto se = routes::sse_event("progress", ev);
                        client_connected = sink.write(se.data(), se.size());
                    };
                    cb.on_audio_chunk = [&sink, &client_connected, sr, chunk_idx = 0](const float* samples, int count) mutable {
                        nlohmann::json ev;
                        ev["data"] = routes::encode_pcm_f32_base64(samples, count);
                        ev["audio_format"] = "pcm_f32";
                        ev["sample_rate"] = sr;
                        ev["chunk_index"] = chunk_idx++;
                        ev["num_samples"] = count;
                        auto se = routes::sse_event("audio", ev);
                        client_connected = sink.write(se.data(), se.size());
                    };

                    try {
                        TTSOutput result;
                        {
                            std::lock_guard<std::mutex> lock(inference_mutex_);
                            result = pipeline_->run_with_ref_audio_streaming(
                                ref_audio.samples.data(),
                                static_cast<int>(ref_audio.samples.size()), ref_text, text,
                                max_tokens, temp, tp, top_k, seed, 1.1f,
                                chunk_length, history_frames, cb);
                        }

                        if (!client_connected || result.profiling.cancelled) {
                            sink.done();
                            return true;
                        }
                        nlohmann::json done_ev;
                        done_ev["total_samples"] = static_cast<int>(result.audio_samples.size());
                        done_ev["duration"] = static_cast<double>(result.audio_samples.size()) / result.sample_rate;
                        done_ev["sample_rate"] = result.sample_rate;
                        result.profiling.ref_decode_ms = ref_decode_ms;
                        done_ev["profiling"] = profiling_json(result.profiling);
                        auto se = routes::sse_event("done", done_ev);
                        client_connected = sink.write(se.data(), se.size());
                    } catch (const std::exception& e) {
                        auto se = routes::sse_event("error", {{"message", e.what()}});
                        if (client_connected) sink.write(se.data(), se.size());
                        spdlog::error("TTS with-ref stream error: {}", e.what());
                    }

                    sink.done();
                    return true;
                });
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(routes::error_json(e.what()), "application/json");
            spdlog::error("TTS with-ref stream setup error: {}", e.what());
        }
    });

    // Server info
    server_->Get("/v1/info", [](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j;
        j["engine"] = "fish-audio-cpp";
        j["version"] = "0.1.0";
        j["backend"] = "CUDA";
        res.set_content(j.dump(), "application/json");
    });

    spdlog::info("HttpServer listening on {}:{}", cfg_.host, cfg_.port);
    server_->new_task_queue = [this]() -> httplib::TaskQueue* {
        return new httplib::ThreadPool(cfg_.num_threads);
    };
    server_->listen(cfg_.host.c_str(), cfg_.port);
}

void HttpServer::stop() {
    if (server_) {
        server_->stop();
    }
}

}  // namespace fish
