// src/server/http_server.h
#pragma once
#include "engine/inference_pipeline.h"
#include "server/routes.h"
#include "server/inference_gate.h"
#include <nlohmann/json.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <functional>

namespace httplib { struct Request; struct Response; class Server; }

namespace fish {

namespace detail {

struct CompatibleTTSRequest {
    std::string text;
    std::string format = "wav";
    int max_new_tokens = 1024;
    int chunk_length = 200;
    int history_frames = 96;
    float top_p = 0.8f;
    float repetition_penalty = 1.1f;
    float temperature = 0.8f;
    float speed = 1.0f;
    int top_k = 50;
    int seed = 0;
    bool streaming = false;
    bool normalize = true;
    bool upstream_response = false;
    std::string use_memory_cache = "off";
    std::string latency = "normal";
    std::string reference_id;
    std::vector<routes::DecodedAudio> references;
    std::vector<std::string> reference_texts;
};

// Request limits shared by every TTS endpoint.
constexpr int kMaxNewTokens = 4096;
constexpr int kMaxTopK = 1000;
constexpr int kMaxChunkLength = 1000;
constexpr int kMaxHistoryFrames = 4096;
constexpr std::size_t kMaxReferences = 8;
constexpr double kMaxReferenceSeconds = 30.0;        // each clip
constexpr double kMaxTotalReferenceSeconds = 90.0;   // all clips of a request
// Default for text and each reference transcript, in Unicode code points.
constexpr std::size_t kDefaultMaxTextChars = 5000;

struct GenerationParams {
    int max_new_tokens = 512;  // 0 selects kMaxNewTokens
    float temperature = 0.7f;
    float top_p = 0.9f;
    int top_k = 50;
    float repetition_penalty = 1.1f;
    float speed = 1.0f;
    int chunk_length = 0;
    int history_frames = 96;
};

// Throws InvalidRequest for out-of-range values; normalizes max_new_tokens == 0.
void validate_generation_params(GenerationParams* params);

// Throws InvalidRequest unless id is a single safe directory name: ASCII
// letters, digits, '-', '_', ' ' and non-ASCII (UTF-8) bytes.
void validate_reference_id(const std::string& id);

// Throws InvalidRequest if text holds more than max_chars Unicode code points.
void validate_text_length(const std::string& text, std::size_t max_chars);

nlohmann::json parse_request_body(const httplib::Request& req, bool* msgpack);
CompatibleTTSRequest parse_compatible_tts(const nlohmann::json& body,
                                          bool msgpack,
                                          int sample_rate,
                                          std::size_t max_text_chars = kDefaultMaxTextChars);

}  // namespace detail

// Simple HTTP REST server wrapping InferencePipeline.
// Uses cpp-httplib under the hood.
class HttpServer {
public:
    struct Config {
        std::string host = "127.0.0.1";
        int port = 8080;
        // Admitted requests (running + queued + sending); more get 503.
        int max_pending = 8;
        int queue_timeout_seconds = 120;
        // Threads beyond max_pending, kept free for health checks and errors.
        int spare_threads = 4;
        std::size_t max_body_bytes = 64 * 1024 * 1024;
        std::size_t max_text_chars = detail::kDefaultMaxTextChars;
        std::string api_key;      // empty: no authentication
        std::string cors_origin;  // empty: no CORS headers
    };

    HttpServer(const Config& cfg, InferencePipeline* pipeline);
    ~HttpServer();

    // Start listening (blocking). Returns when the server shuts down. Returns
    // false if it could not listen or stopped because the engine failed.
    bool start();

    // Request shutdown from another thread.
    void stop();

private:
    Config cfg_;
    InferencePipeline* pipeline_;
    std::unique_ptr<httplib::Server> server_;
    InferenceGate gate_;

    // Reserve the engine, or fill res with a 503 and return nullptr.
    std::shared_ptr<InferenceGate::Ticket> admit(httplib::Response& res);
    // Stop serving once the engine can no longer recover.
    void stop_if_unhealthy();
};

}  // namespace fish
