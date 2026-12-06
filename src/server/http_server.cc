// src/server/http_server.cc
#include "server/http_server.h"
#include "server/connection_aware_server.h"
#include "server/routes.h"
#include "server/stream_relay.h"
#include "utils/errors.h"
#include <spdlog/spdlog.h>
#include <httplib.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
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
        {"prefix_cached_tokens", p.prefix_cached_tokens},
    };
}

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

}  // namespace

namespace detail {

void validate_generation_params(GenerationParams* p) {
    // Negated comparisons also reject NaN.
    if (p->max_new_tokens < 0 || p->max_new_tokens > kMaxNewTokens)
        throw InvalidRequest("max_new_tokens must be in [0, 4096]");
    if (p->max_new_tokens == 0) p->max_new_tokens = kMaxNewTokens;
    if (!(p->top_p >= 0.1f && p->top_p <= 1.0f))
        throw InvalidRequest("top_p must be in [0.1, 1.0]");
    if (!(p->temperature >= 0.1f && p->temperature <= 1.0f))
        throw InvalidRequest("temperature must be in [0.1, 1.0]");
    if (p->top_k < 0 || p->top_k > kMaxTopK)
        throw InvalidRequest("top_k must be in [0, 1000]");
    if (!(p->repetition_penalty >= 0.9f && p->repetition_penalty <= 2.0f))
        throw InvalidRequest("repetition_penalty must be in [0.9, 2.0]");
    if (!(p->speed >= 0.5f && p->speed <= 2.0f))
        throw InvalidRequest("speed must be in [0.5, 2.0]");
    if (p->chunk_length < 0 || p->chunk_length > kMaxChunkLength)
        throw InvalidRequest("chunk_length must be in [0, 1000]");
    if (p->history_frames < 0 || p->history_frames > kMaxHistoryFrames)
        throw InvalidRequest("history_frames must be in [0, 4096]");
}

void validate_reference_id(const std::string& id) {
    if (id.empty() || id.size() > 255)
        throw InvalidRequest("reference_id must be 1-255 bytes");
    for (const unsigned char c : id) {
        const bool ok = c >= 0x80 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ' ';
        if (!ok)
            throw InvalidRequest(
                "reference_id may only contain letters, digits, hyphens, underscores and spaces");
    }
}

nlohmann::json parse_request_body(const httplib::Request& req, bool* msgpack) {
    const std::string content_type = req.get_header_value("Content-Type");
    *msgpack = content_type.find("application/msgpack") != std::string::npos ||
               content_type.find("application/x-msgpack") != std::string::npos;
    nlohmann::json body;
    if (*msgpack) {
        const auto* first = reinterpret_cast<const std::uint8_t*>(req.body.data());
        body = nlohmann::json::from_msgpack(first, first + req.body.size());
    } else {
        body = nlohmann::json::parse(req.body);
    }
    if (!body.is_object()) throw InvalidRequest("Request body must be an object");
    return body;
}

std::string json_audio_bytes(const nlohmann::json& value) {
    if (value.is_binary()) {
        const auto& bytes = value.get_binary();
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    if (value.is_string()) return routes::base64_decode(value.get<std::string>());
    throw InvalidRequest("Reference 'audio' must be MessagePack bytes or a base64 string");
}

int compatible_seed(const nlohmann::json& body) {
    if (body.contains("seed") && !body["seed"].is_null()) return body["seed"].get<int>();
    std::random_device rd;
    return static_cast<int>(rd());
}

void check_total_reference_duration(const CompatibleTTSRequest& request) {
    double seconds = 0.0;
    for (const auto& ref : request.references) {
        if (ref.sample_rate > 0)
            seconds += static_cast<double>(ref.samples.size()) / ref.sample_rate;
    }
    if (seconds > kMaxTotalReferenceSeconds)
        throw InvalidRequest("Total reference audio must not exceed 90 seconds");
}

void append_reference(CompatibleTTSRequest& out,
                      const std::string& bytes,
                      const std::string& text,
                      int sample_rate,
                      int pcm_rate,
                      const std::string& format = "auto") {
    if (out.references.size() >= kMaxReferences)
        throw InvalidRequest("At most 8 reference clips are allowed");
    routes::DecodedAudio audio = routes::decode_audio_bytes(
        bytes, sample_rate, pcm_rate, format, kMaxReferenceSeconds);
    out.references.push_back(std::move(audio));
    out.reference_texts.push_back(text);
    check_total_reference_duration(out);
}

std::string read_file_limited(const std::filesystem::path& path, std::uintmax_t limit) {
    if (std::filesystem::file_size(path) > limit)
        throw InvalidRequest("Reference file is too large");
    std::ifstream file(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(file)), {});
}

void load_reference_id(CompatibleTTSRequest& out, int sample_rate) {
    if (out.reference_id.empty()) return;
    validate_reference_id(out.reference_id);
    namespace fs = std::filesystem;
    const fs::path dir = fs::path("references") / fs::u8path(out.reference_id);
    if (!fs::exists(dir) || !fs::is_directory(dir))
        throw InvalidRequest("Unknown reference_id: " + out.reference_id);
    std::vector<fs::path> clips;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".wav")
            clips.push_back(entry.path());
    }
    std::sort(clips.begin(), clips.end());  // stable order across filesystems
    for (const auto& clip : clips) {
        fs::path text_path = clip;
        text_path.replace_extension(".lab");
        if (!fs::exists(text_path)) text_path.replace_extension(".txt");
        if (!fs::exists(text_path)) continue;
        append_reference(out, read_file_limited(clip, 32 * 1024 * 1024),
                         read_file_limited(text_path, 64 * 1024),
                         sample_rate, sample_rate, "wav");
    }
    if (out.references.empty())
        throw InvalidRequest("reference_id contains no matching .wav + .lab/.txt pair");
}

void validate_text_length(const std::string& text, std::size_t max_chars) {
    std::size_t chars = 0;
    for (const unsigned char c : text) {
        if ((c & 0xC0) != 0x80) ++chars;  // not a UTF-8 continuation byte
    }
    if (chars > max_chars)
        throw InvalidRequest("Text is too long: " + std::to_string(chars) +
                             " characters, at most " + std::to_string(max_chars));
}

CompatibleTTSRequest parse_compatible_tts(const nlohmann::json& body,
                                          bool msgpack,
                                          int sample_rate,
                                          std::size_t max_text_chars) {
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

    // Reject bad parameters before doing any audio work.
    GenerationParams params;
    params.max_new_tokens = out.max_new_tokens;
    params.temperature = out.temperature;
    params.top_p = out.top_p;
    params.top_k = out.top_k;
    params.repetition_penalty = out.repetition_penalty;
    params.speed = out.speed;
    params.chunk_length = out.chunk_length;
    params.history_frames = out.history_frames;
    validate_generation_params(&params);
    out.max_new_tokens = params.max_new_tokens;

    if (out.text.empty()) throw InvalidRequest("Missing 'text' field");
    validate_text_length(out.text, max_text_chars);
    if (out.upstream_response && (out.chunk_length < 100 || out.chunk_length > 1000))
        throw InvalidRequest("chunk_length must be in [100, 1000]");
    if (out.use_memory_cache != "on" && out.use_memory_cache != "off")
        throw InvalidRequest("use_memory_cache must be 'on' or 'off'");
    if (out.latency != "normal" && out.latency != "balanced")
        throw InvalidRequest("latency must be 'normal' or 'balanced'");

    const int pcm_rate = body.value("ref_sample_rate", sample_rate);
    if (body.contains("references")) {
        for (const auto& ref : body["references"]) {
            append_reference(out, json_audio_bytes(ref.at("audio")),
                             ref.value("text", std::string()), sample_rate, pcm_rate);
        }
    }
    load_reference_id(out, sample_rate);

    // Legacy single-reference fields remain accepted.
    if (out.references.empty() && body.contains("ref_audio")) {
        append_reference(out, routes::base64_decode(body.at("ref_audio").get<std::string>()),
                         body.value("ref_text", std::string()), sample_rate, pcm_rate,
                         body.value("ref_audio_format", std::string("auto")));
    }
    // Includes transcripts read from references/<id>/.
    for (const auto& text : out.reference_texts) validate_text_length(text, max_text_chars);
    return out;
}

}  // namespace detail

namespace {

void set_error(httplib::Response& res, int status, const std::string& message) {
    res.status = status;
    res.set_content(routes::error_json(message), "application/json");
}

// Run a handler body and map exceptions to status codes: client mistakes are
// 4xx, engine failures 500.
template <typename Handler>
void guarded(const char* name, httplib::Response& res, Handler&& handler) {
    try {
        handler();
    } catch (const InvalidRequest& e) {
        set_error(res, 400, e.what());
        spdlog::warn("{} rejected: {}", name, e.what());
    } catch (const nlohmann::json::exception& e) {
        set_error(res, 400, std::string("Invalid request body: ") + e.what());
        spdlog::warn("{} rejected: {}", name, e.what());
    } catch (const std::exception& e) {
        set_error(res, 500, e.what());
        spdlog::error("{} error: {}", name, e.what());
    }
}

bool constant_time_equals(const std::string& a, const std::string& b) {
    unsigned char diff = a.size() == b.size() ? 0 : 1;
    for (std::size_t i = 0; i < a.size(); ++i)
        diff |= static_cast<unsigned char>(a[i] ^ (b.empty() ? 0 : b[i % b.size()]));
    return diff == 0;
}

// Parameters of the non-compatible endpoints (/v1/tts/stream, with-ref...).
detail::GenerationParams parse_generation_params(const nlohmann::json& body,
                                                 int default_chunk_length) {
    detail::GenerationParams p;
    p.max_new_tokens = body.value("max_new_tokens", 512);
    p.temperature = body.value("temperature", 0.7f);
    p.top_p = body.value("top_p", 0.9f);
    p.top_k = body.value("top_k", 50);
    p.speed = body.value("speed", 1.0f);
    p.chunk_length = body.value("chunk_length", default_chunk_length);
    p.history_frames = body.value("history_frames", 96);
    detail::validate_generation_params(&p);
    return p;
}

struct ReferenceInput {
    routes::DecodedAudio audio;
    std::string text;
    double decode_ms = 0.0;
};

ReferenceInput parse_reference(const nlohmann::json& body, int model_rate,
                               std::size_t max_text_chars) {
    ReferenceInput ref;
    ref.text = body.value("ref_text", std::string());
    const std::string encoded = body.value("ref_audio", std::string());
    if (body.value("text", std::string()).empty() || ref.text.empty() || encoded.empty())
        throw InvalidRequest(
            "Missing fields: 'text', 'ref_text', and 'ref_audio' (base64 WAV or float32 PCM) are required");
    detail::validate_text_length(body.value("text", std::string()), max_text_chars);
    detail::validate_text_length(ref.text, max_text_chars);
    const auto start = std::chrono::steady_clock::now();
    ref.audio = routes::decode_audio_base64(
        encoded, model_rate, body.value("ref_sample_rate", model_rate),
        body.value("ref_audio_format", std::string("auto")), detail::kMaxReferenceSeconds);
    ref.decode_ms = elapsed_ms(start);
    return ref;
}

// Non-streaming inference stops once nobody is waiting for the result. Must run
// on the handler thread.
StreamCallback cancel_on_disconnect() {
    StreamCallback cb;
    cb.should_cancel = [] { return !ConnectionAwareServer::client_connected(); };
    return cb;
}

// True if the request was cancelled that way: there is nothing to send.
bool abandoned(const TTSOutput& result, httplib::Response& res) {
    if (!result.profiling.cancelled) return false;
    spdlog::info("Client disconnected, inference cancelled");
    set_error(res, 499, "Client disconnected");
    return true;
}

// Legacy JSON response with base64 audio.
void set_json_audio(httplib::Response& res, TTSOutput& result, const std::string& format) {
    const int n = static_cast<int>(result.audio_samples.size());
    const auto encode_start = std::chrono::steady_clock::now();
    nlohmann::json resp;
    if (format == "pcm_f32" || format == "float32") {
        resp["audio"] = routes::encode_pcm_f32_base64(result.audio_samples.data(), n);
        resp["audio_format"] = "pcm_f32";
        resp["audio_bytes"] = static_cast<int>(result.audio_samples.size() * sizeof(float));
    } else {
        resp["audio"] = routes::encode_wav_base64(
            result.audio_samples.data(), n, result.sample_rate);
        resp["audio_format"] = "wav";
        resp["audio_bytes"] = static_cast<int>(44 + result.audio_samples.size() * 2);
    }
    result.profiling.response_encode_ms = elapsed_ms(encode_start);
    resp["sample_rate"] = result.sample_rate;
    resp["num_samples"] = n;
    resp["duration_s"] = static_cast<double>(result.audio_samples.size()) / result.sample_rate;
    resp["profiling"] = profiling_json(result.profiling);
    res.set_content(resp.dump(), "application/json");
}

void require_json_audio_format(const std::string& format) {
    if (format != "wav" && format != "pcm_f32" && format != "float32")
        throw InvalidRequest("Unsupported response format: use 'wav' or 'pcm_f32'");
}

// Server-sent events for the legacy streaming endpoints. `run` performs
// inference with the given callbacks on the producer thread.
void stream_sse(httplib::Response& res,
                std::shared_ptr<InferenceGate::Ticket> ticket,
                int sample_rate,
                double ref_decode_ms,
                std::function<TTSOutput(StreamCallback)> run,
                std::function<void()> after_run) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");  // disable nginx buffering
    res.set_chunked_content_provider(
        "text/event-stream",
        [ticket, sample_rate, ref_decode_ms, run, after_run](
            size_t /*offset*/, httplib::DataSink& sink) -> bool {
            auto write = [&sink](const std::string& event) {
                return sink.write(event.data(), event.size());
            };
            try {
                relay_stream(
                    [&](const std::function<void(std::string)>& emit,
                        const std::function<bool()>& cancelled) {
                        StreamCallback cb;
                        cb.should_cancel = cancelled;
                        cb.on_progress = [&emit](int current, int total) {
                            nlohmann::json ev;
                            ev["current"] = current;
                            ev["total"] = total;
                            emit(routes::sse_event("progress", ev));
                        };
                        // Local copy: MSVC 14.44 deduces `int&` for the const
                        // outer capture if only the nested lambda uses it.
                        const int rate = sample_rate;
                        cb.on_audio_chunk = [&emit, rate, chunk_idx = 0](
                            const float* samples, int count
                        ) mutable {
                            nlohmann::json ev;
                            ev["data"] = routes::encode_pcm_f32_base64(samples, count);
                            ev["audio_format"] = "pcm_f32";
                            ev["sample_rate"] = rate;
                            ev["chunk_index"] = chunk_idx++;
                            ev["num_samples"] = count;
                            emit(routes::sse_event("audio", ev));
                        };
                        // Free the engine as soon as inference ends, even if
                        // the client is still reading.
                        struct Release {
                            InferenceGate::Ticket& ticket;
                            const std::function<void()>& after_run;
                            ~Release() {
                                after_run();
                                ticket.release_engine();
                            }
                        } release{*ticket, after_run};
                        TTSOutput result = run(cb);
                        if (result.profiling.cancelled) return;
                        nlohmann::json done_ev;
                        done_ev["total_samples"] = static_cast<int>(result.audio_samples.size());
                        done_ev["duration"] = static_cast<double>(result.audio_samples.size())
                                              / result.sample_rate;
                        done_ev["sample_rate"] = result.sample_rate;
                        result.profiling.ref_decode_ms = ref_decode_ms;
                        done_ev["profiling"] = profiling_json(result.profiling);
                        emit(routes::sse_event("done", done_ev));
                    },
                    write);
            } catch (const std::exception& e) {
                spdlog::error("TTS stream error: {}", e.what());
                const std::string event = routes::sse_event("error", {{"message", e.what()}});
                // Fails harmlessly if the client is gone.
                write(event);
            }
            sink.done();
            return true;
        });
}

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
    : cfg_(cfg), pipeline_(pipeline),
      gate_(cfg.max_pending, std::chrono::seconds(cfg.queue_timeout_seconds))
{
    server_ = std::make_unique<ConnectionAwareServer>();
}

HttpServer::~HttpServer() {
    stop();
}

std::shared_ptr<InferenceGate::Ticket> HttpServer::admit(httplib::Response& res) {
    auto ticket = gate_.acquire();
    if (!ticket) {
        res.set_header("Retry-After", "5");
        set_error(res, 503, "Server is busy, retry later");
        return nullptr;
    }
    // Re-checked here: the request ahead of this one may have broken the engine.
    if (!pipeline_->healthy()) {
        set_error(res, 503, "Inference engine is unavailable");
        return nullptr;
    }
    return ticket;
}

void HttpServer::stop_if_unhealthy() {
    if (pipeline_->healthy()) return;
    spdlog::critical("Stopping the server: the inference engine cannot recover");
    stop();
}

bool HttpServer::start() {
    server_->set_payload_max_length(cfg_.max_body_bytes);

    // CORS headers (opt-in) and bearer-token authentication
    server_->set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        if (!cfg_.cors_origin.empty()) {
            res.set_header("Access-Control-Allow-Origin", cfg_.cors_origin);
            res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        }
        if (req.method == "OPTIONS") {
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        const bool is_health = req.path == "/health" || req.path == "/v1/health";
        if (!cfg_.api_key.empty() && !is_health &&
            !constant_time_equals(req.get_header_value("Authorization"),
                                  "Bearer " + cfg_.api_key)) {
            res.set_header("WWW-Authenticate", "Bearer");
            set_error(res, 401, "Missing or invalid API key");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    // Health check: never waits for the engine.
    auto health = [this](const httplib::Request&, httplib::Response& res) {
        if (pipeline_->healthy()) {
            res.set_content(R"({"status":"ok"})", "application/json");
        } else {
            res.status = 503;
            res.set_content(R"({"status":"unhealthy"})", "application/json");
        }
    };
    server_->Get("/health", health);
    server_->Get("/v1/health", health);

    // TTS endpoint
    server_->Post("/v1/tts", [this](const httplib::Request& req, httplib::Response& res) {
        guarded("TTS", res, [&] {
            bool msgpack = false;
            auto body = detail::parse_request_body(req, &msgpack);
            detail::CompatibleTTSRequest parsed =
                detail::parse_compatible_tts(body, msgpack, pipeline_->sample_rate(),
                                             cfg_.max_text_chars);
            std::vector<float> ref_audio;
            std::string ref_text;
            merge_references(parsed, pipeline_->sample_rate(), &ref_audio, &ref_text);

            if (parsed.format != "wav" && parsed.format != "pcm" &&
                parsed.format != "pcm_f32" && parsed.format != "float32" &&
                parsed.format != "mp3" && parsed.format != "opus") {
                throw InvalidRequest("format must be wav, pcm, mp3, or opus");
            }
            if (parsed.format == "mp3" || parsed.format == "opus") {
                set_error(res, 501, parsed.format + " encoding is unavailable in this build");
                return;
            }
            const bool streaming = parsed.streaming && parsed.upstream_response;
            if (streaming && std::abs(parsed.speed - 1.0f) > 1e-4f)
                throw InvalidRequest("speed is not supported with streaming");
            if (!parsed.upstream_response) require_json_audio_format(parsed.format);

            auto ticket = admit(res);
            if (!ticket) return;

            if (streaming) {
                res.set_chunked_content_provider(
                    "application/octet-stream",
                    [this, ticket, parsed = std::move(parsed), ref_audio = std::move(ref_audio),
                     ref_text = std::move(ref_text)](size_t, httplib::DataSink& sink) -> bool {
                        try {
                            const bool delivered = relay_stream(
                                [&](const std::function<void(std::string)>& emit,
                                    const std::function<bool()>& cancelled) {
                                    StreamCallback cb;
                                    cb.should_cancel = cancelled;
                                    cb.on_audio_chunk = [&emit](const float* samples, int count) {
                                        emit(routes::encode_pcm_s16_bytes(samples, count));
                                    };
                                    struct Release {
                                        HttpServer* server;
                                        InferenceGate::Ticket& ticket;
                                        ~Release() {
                                            server->stop_if_unhealthy();
                                            ticket.release_engine();
                                        }
                                    } release{this, *ticket};
                                    if (ref_audio.empty()) {
                                        pipeline_->run_streaming(parsed.text, parsed.max_new_tokens,
                                            parsed.temperature, parsed.top_p, parsed.top_k,
                                            parsed.seed, parsed.repetition_penalty, cb,
                                            parsed.chunk_length, parsed.history_frames);
                                    } else {
                                        pipeline_->run_with_ref_audio_streaming(
                                            ref_audio.data(), static_cast<int>(ref_audio.size()),
                                            ref_text, parsed.text, parsed.max_new_tokens,
                                            parsed.temperature, parsed.top_p, parsed.top_k,
                                            parsed.seed, parsed.repetition_penalty,
                                            parsed.chunk_length, parsed.history_frames, cb);
                                    }
                                },
                                [&sink](const std::string& pcm) {
                                    return sink.write(pcm.data(), pcm.size());
                                });
                            if (!delivered) return false;
                        } catch (const std::exception& e) {
                            // Headers are already sent. Dropping the connection
                            // without the final chunk tells the client the
                            // audio is incomplete.
                            spdlog::error("Compatible TTS stream error: {}", e.what());
                            return false;
                        }
                        sink.done();
                        return true;
                    });
                return;
            }

            spdlog::info("TTS: '{}' (max_tokens={})", routes::utf8_prefix(parsed.text, 60), parsed.max_new_tokens);

            TTSOutput result;
            try {
                if (ref_audio.empty()) {
                    result = pipeline_->run_streaming(
                        parsed.text, parsed.max_new_tokens, parsed.temperature, parsed.top_p,
                        parsed.top_k, parsed.seed, parsed.repetition_penalty,
                        cancel_on_disconnect(), parsed.chunk_length, parsed.history_frames);
                } else {
                    result = pipeline_->run_with_ref_audio_streaming(
                        ref_audio.data(), static_cast<int>(ref_audio.size()), ref_text, parsed.text,
                        parsed.max_new_tokens, parsed.temperature, parsed.top_p,
                        parsed.top_k, parsed.seed, parsed.repetition_penalty,
                        parsed.chunk_length, parsed.history_frames, cancel_on_disconnect());
                }
            } catch (...) {
                stop_if_unhealthy();
                throw;
            }
            ticket->release_engine();
            if (abandoned(result, res)) return;

            if (result.audio_samples.empty()) {
                set_error(res, 500, "Inference produced no audio");
                return;
            }
            result.audio_samples = routes::time_stretch(
                result.audio_samples, result.sample_rate, parsed.speed);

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
            set_json_audio(res, result, parsed.format);
        });
    });

    // TTS streaming endpoint (SSE)
    server_->Post("/v1/tts/stream", [this](const httplib::Request& req, httplib::Response& res) {
        guarded("TTS stream", res, [&] {
            auto body = nlohmann::json::parse(req.body);
            const std::string text = body.value("text", std::string());
            if (text.empty()) throw InvalidRequest("Missing 'text' field");
            detail::validate_text_length(text, cfg_.max_text_chars);
            detail::GenerationParams p = parse_generation_params(body, 120);
            if (std::abs(p.speed - 1.0f) > 1e-4f)
                throw InvalidRequest("speed is not supported with streaming");
            // Existing clients send 0 here; without a reference the text is
            // always split, so long input is not cut off at max_new_tokens.
            if (p.chunk_length == 0) p.chunk_length = 120;
            const int seed = body.value("seed", 42);

            spdlog::info("TTS stream: '{}' (max_tokens={})", routes::utf8_prefix(text, 60), p.max_new_tokens);

            auto ticket = admit(res);
            if (!ticket) return;
            stream_sse(res, ticket, pipeline_->sample_rate(), 0.0,
                [this, text, p, seed](StreamCallback cb) {
                    return pipeline_->run_streaming(
                        text, p.max_new_tokens, p.temperature, p.top_p, p.top_k, seed,
                        p.repetition_penalty, cb, p.chunk_length, p.history_frames);
                },
                [this] { stop_if_unhealthy(); });
        });
    });

    // Voice cloning endpoint (reference audio)
    server_->Post("/v1/tts/with-ref", [this](const httplib::Request& req, httplib::Response& res) {
        guarded("TTS with-ref", res, [&] {
            auto body = nlohmann::json::parse(req.body);
            const detail::GenerationParams p = parse_generation_params(body, 0);
            const std::string response_format =
                body.value("response_format", body.value("format", std::string("wav")));
            require_json_audio_format(response_format);
            const int seed = body.value("seed", 42);
            const ReferenceInput ref = parse_reference(body, pipeline_->sample_rate(),
                                                       cfg_.max_text_chars);
            const std::string text = body.value("text", std::string());

            spdlog::info("TTS with-ref: '{}' ref_text='{}' ref_format={} ref_samples={}",
                         routes::utf8_prefix(text, 40), routes::utf8_prefix(ref.text, 40),
                         ref.audio.format, ref.audio.samples.size());

            auto ticket = admit(res);
            if (!ticket) return;
            TTSOutput result;
            try {
                result = pipeline_->run_with_ref_audio_streaming(
                    ref.audio.samples.data(),
                    static_cast<int>(ref.audio.samples.size()), ref.text, text,
                    p.max_new_tokens, p.temperature, p.top_p, p.top_k, seed,
                    p.repetition_penalty, p.chunk_length, p.history_frames,
                    cancel_on_disconnect());
            } catch (...) {
                stop_if_unhealthy();
                throw;
            }
            ticket->release_engine();
            if (abandoned(result, res)) return;

            if (result.audio_samples.empty()) {
                set_error(res, 500, "Inference produced no audio");
                return;
            }
            result.audio_samples = routes::time_stretch(
                result.audio_samples, result.sample_rate, p.speed);
            result.profiling.ref_decode_ms = ref.decode_ms;
            set_json_audio(res, result, response_format);
        });
    });

    // Voice cloning streaming endpoint
    server_->Post("/v1/tts/with-ref/stream", [this](const httplib::Request& req, httplib::Response& res) {
        guarded("TTS with-ref stream", res, [&] {
            auto body = nlohmann::json::parse(req.body);
            const detail::GenerationParams p = parse_generation_params(body, 0);
            if (std::abs(p.speed - 1.0f) > 1e-4f)
                throw InvalidRequest("speed is not supported with streaming");
            const int seed = body.value("seed", 42);
            auto ref = std::make_shared<const ReferenceInput>(
                parse_reference(body, pipeline_->sample_rate(), cfg_.max_text_chars));
            const std::string text = body.value("text", std::string());

            spdlog::info("TTS with-ref stream: '{}' ref_text='{}' ref_format={} ref_samples={}",
                         routes::utf8_prefix(text, 40), routes::utf8_prefix(ref->text, 40),
                         ref->audio.format, ref->audio.samples.size());

            auto ticket = admit(res);
            if (!ticket) return;
            stream_sse(res, ticket, pipeline_->sample_rate(), ref->decode_ms,
                [this, text, ref, p, seed](StreamCallback cb) {
                    return pipeline_->run_with_ref_audio_streaming(
                        ref->audio.samples.data(),
                        static_cast<int>(ref->audio.samples.size()), ref->text, text,
                        p.max_new_tokens, p.temperature, p.top_p, p.top_k, seed,
                        p.repetition_penalty, p.chunk_length, p.history_frames, cb);
                },
                [this] { stop_if_unhealthy(); });
        });
    });

    // Server info
    server_->Get("/v1/info", [](const httplib::Request&, httplib::Response& res) {
        nlohmann::json j;
        j["engine"] = "fish-audio-cpp";
        j["version"] = "0.1.0";
        j["backend"] = "CUDA";
        res.set_content(j.dump(), "application/json");
    });

    // Every admitted request may hold a worker, so the pool must be larger.
    const int threads = cfg_.max_pending + cfg_.spare_threads;
    server_->new_task_queue = [threads]() -> httplib::TaskQueue* {
        return new httplib::ThreadPool(threads);
    };
    spdlog::info("HttpServer listening on {}:{} ({} threads, {} pending requests max)",
                 cfg_.host, cfg_.port, threads, cfg_.max_pending);
    const bool listened = server_->listen(cfg_.host.c_str(), cfg_.port);
    if (!listened && pipeline_->healthy())
        spdlog::error("Cannot listen on {}:{}", cfg_.host, cfg_.port);
    return listened && pipeline_->healthy();
}

void HttpServer::stop() {
    if (server_) {
        server_->stop();
    }
}

}  // namespace fish
