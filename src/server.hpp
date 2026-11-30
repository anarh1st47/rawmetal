#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <string>

namespace mi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string model_id;
    std::string cache_dir;
    uint64_t cache_max_bytes = 6ull * 1024 * 1024 * 1024;
    int min_disk_cache_tokens = 1024;
    bool enable_keep_warm = true;
    std::string cors_origin = "*";
};

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg);

// Handle a single HTTP connection on `client_fd` (takes ownership and closes `client_fd`).
void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg, int client_fd);

} // namespace mi
