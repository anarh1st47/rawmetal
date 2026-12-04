#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mi {

struct OllamaManifest {
    std::string manifest_path;
    std::string blobs_dir;
    std::string display_name;   // sanitized name e.g. "ollama-qwen3.8-27b"
    std::string fingerprint;    // 16-hex-char FNV-1a fingerprint of manifest file
    std::unordered_map<std::string, std::string> json_blobs;       // "config.json" -> full blob path
    std::vector<std::pair<std::string, std::string>> tensor_blobs; // (tensor_name, full blob path)
    bool is_gguf = false;
    std::string gguf_blob_path;
    std::string projector_blob_path;
    uint64_t total_tensor_bytes = 0;
};

// Returns true if `spec` is an `ollama://...` / `ollama:...` URI or an existing Ollama manifest JSON file.
bool is_ollama_model_spec(const std::string& spec);

// Parse an Ollama model URI (e.g. "ollama://qwen3.8:27b") or manifest file path.
// Throws std::runtime_error on missing or malformed manifest.
OllamaManifest parse_ollama_manifest(const std::string& spec);

// Resolve a metadata file ("config.json", "tokenizer.json", "tokenizer_config.json", etc.)
// from either a standard HF/MLX directory or an Ollama model spec.
// Returns empty string when an Ollama manifest does not carry that optional file.
std::string resolve_model_file(const std::string& model_spec, const std::string& filename);

// Clean identifier suitable for cache directories and HTTP server model IDs.
std::string model_spec_display_name(const std::string& model_spec);

// Bit-exact OCP FP8 E4M3FN byte (0..255) -> float32 LUT (NaN mapped to 0.0f).
const float* nvfp4_e4m3_lut();

// Bit-exact OCP FP4 E2M1 nibble (0..15) -> float32 LUT.
const float* nvfp4_e2m1_lut();

// Quantize one group of 64 float32 weights into MLX Q4_AFFINE_G64 (8x uint32 packed nibbles + BF16 scale + BF16 bias).
void quantize_f32_group64_q4_affine(const float* src64, uint32_t* dst_w8, uint16_t* dst_s_bf16, uint16_t* dst_b_bf16);

} // namespace mi
