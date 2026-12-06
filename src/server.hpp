#pragma once

#include "model.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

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

struct ModelCatalogEntry {
    std::string id;                    // Canonical model ID exposed in /v1/models (e.g. "qwen4-35b-a3b")
    std::string spec;                  // Filesystem path or ollama:// spec passed to the loader
    std::string arch;                  // Optional arch hint for logs / discovery
    std::string format;                // Optional format hint ("GGUF", "Ollama-GGUF", "MLX/Safetensors")
    std::vector<std::string> aliases;  // Additional accepted request IDs (e.g. full ollama:// spec)
};

struct LoadedModelBundle {
    std::unique_ptr<Model> model;
    std::unique_ptr<Tokenizer> tok;
    std::string model_id;
};

// Invoked under infer_mtx + exclusive model lock AFTER unloading the previous Model/Tokenizer
// so full unified RAM/GPU budget is freed before loading the requested model.
using ModelLoaderFn = std::function<LoadedModelBundle(const ModelCatalogEntry& entry)>;

struct MultiModelServerConfig : ServerConfig {
    std::vector<ModelCatalogEntry> catalog;
    ModelLoaderFn loader;
};

void run_http_server(Model& model, const Tokenizer& tok, const ServerConfig& cfg);

// Multi-model on-demand auto-swap HTTP server (keeps 1 active model in GPU/RAM; swaps cleanly
// when a request selects another catalog entry, flushing MICACHE3 to disk before unloading).
// `initial` may be empty (lazy-load on first request) or preloaded.
void run_multi_model_http_server(LoadedModelBundle initial, const MultiModelServerConfig& cfg);

// Handle a single HTTP connection on `client_fd` (takes ownership and closes `client_fd`).
void serve_single_http_connection(Model& model, const Tokenizer& tok, const ServerConfig& cfg, int client_fd);

} // namespace mi
