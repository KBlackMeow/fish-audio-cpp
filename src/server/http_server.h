// src/server/http_server.h
#pragma once
#include "engine/inference_pipeline.h"
#include "server/routes.h"
#include <nlohmann/json.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <functional>

namespace httplib { class Request; class Server; }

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

nlohmann::json parse_request_body(const httplib::Request& req, bool* msgpack);
CompatibleTTSRequest parse_compatible_tts(const nlohmann::json& body,
                                          bool msgpack,
                                          int sample_rate);
void validate_reference_duration(const routes::DecodedAudio& audio);

}  // namespace detail

// Simple HTTP REST server wrapping InferencePipeline.
// Uses cpp-httplib under the hood.
class HttpServer {
public:
    struct Config {
        std::string host = "0.0.0.0";
        int port = 8080;
        int num_threads = 4;
    };

    HttpServer(const Config& cfg, InferencePipeline* pipeline);
    ~HttpServer();

    // Start listening (blocking). Returns when the server shuts down.
    void start();

    // Request shutdown from another thread.
    void stop();

private:
    Config cfg_;
    InferencePipeline* pipeline_;
    std::unique_ptr<httplib::Server> server_;
    mutable std::mutex inference_mutex_;
};

}  // namespace fish
