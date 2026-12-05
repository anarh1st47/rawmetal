#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    IQ1_M   = 29,
    BF16    = 30,
    Q2_0    = 42,
};

enum class GgufVHeadPerm : uint8_t {
    NONE = 0,
    QKV_V_ROWS,    // rows >= 2*Hk*Dk permuted in blocks of Dv (attn_qkv, ssm_conv1d)
    Z_V_ROWS,      // all Hv*Dv rows permuted in blocks of Dv (attn_gate)
    AB_ROWS,       // Hv rows permuted 1-by-1 (ssm_alpha, ssm_beta)
    VEC_ELEMS,     // 1D Hv vector elements permuted 1-by-1 (ssm_a, ssm_dt.bias)
    OUT_V_COLS,    // Hv*Dv columns permuted in blocks of Dv before Q4 quant (ssm_out)
};

struct GgufTensorEntry {
    std::string gguf_name;
    std::string canonical_name; // rawmetal HF/MLX name (without .weight suffix for Q4 linear/MoE weights)
    uint32_t shard_idx = 0;
    uint64_t file_offset = 0;   // absolute byte offset in shard file
    uint64_t nbytes = 0;
    uint32_t ggml_type = 0;
    std::vector<uint64_t> dims; // row-major shape [E, O, K] or [O, K] or [N] (reversed from GGML ne[])
    bool quantize_to_q4 = false;
    bool is_moe_3d = false;     // 3D [E, O, K] expert tensor
    bool is_router = false;     // keep in FP16 for high-precision MoE routing / shared gate
    bool is_ssm_a = false;      // GGUF ssm_a stores -exp(A_log); convert to BF16 A_log = log(-x)
    GgufVHeadPerm vhead_perm = GgufVHeadPerm::NONE;
};

struct GgufModelMeta {
    std::vector<std::string> shard_paths;
    std::string display_name;
    std::string fingerprint;    // 16-hex-char FNV-1a fingerprint
    std::string arch;           // "qwen35", "qwen35moe", etc.
    std::string meta_dir;       // cached directory holding synthesized config.json, tokenizer.json, tokenizer_config.json
    uint64_t total_bytes = 0;

    int num_layers = 0;
    int nextn_layers = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int moe_intermediate_size = 0;
    int shared_expert_intermediate_size = 0;
    int num_experts = 0;
    int num_experts_per_tok = 0;
    int dense_intermediate_size = 0; // raw feed_forward_length (shared MLP in Gemma4 MoE, dense FFN in Gemma4 Dense)
    int bos_token_id = -1;
    int lin_num_k_heads = 16;
    int lin_num_v_heads = 32;
    int lin_head_k_dim = 128;
    int lin_head_v_dim = 128;
    int vocab_size = 0;
    bool is_moe = false;
    bool tie_word_embeddings = false;

    // Qwen4Exp (Qwen3.8-Flash-Next) extensions: mHC hyper-connections, QSA indexer, PLE n-gram table
    int hc_count = 0;
    int hc_low_rank = 0;
    int full_attn_interval = 4;
    int num_attn_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 256;
    int rope_dim = 64;
    double rope_freq_base = 10000000.0;
    double rms_eps = 1e-6;
    int idx_head_count = 0;
    int idx_key_dim = 128;
    int idx_top_k = 2048;
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_conv_kernel = 4;
    int ple_head_dim = 160;
    int32_t ple_eos_token_id = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint64_t> ple_head_vocab_sizes;
    std::vector<uint64_t> ple_head_offsets;
    std::vector<int> eos_token_ids;

    // Gemma 4 extensions: per-layer SWA/full KV heads, sliding window, KV sharing, proportional RoPE, logit softcap
    std::vector<int> kv_heads_per_layer;
    std::vector<uint8_t> swa_pattern;
    int sliding_window = 0;
    int shared_kv_layers = 0;
    int head_dim_swa = 256;
    int rope_dim_swa = 256;
    double rope_freq_base_swa = 10000.0;
    float final_logit_softcapping = 0.0f;
    int gemma4_ple_dim = 0;

    // UniversalLLM extensions (Llama 3/4, Qwen 2/3, Mistral/Mixtral, DeepSeek-V2/V3 MLA, GLM-4, Gemma 2/3)
    int v_head_dim = 0;
    int q_lora_rank = 0;
    int kv_lora_rank = 0;
    int leading_dense_blocks = 0;
    int expert_gating_func = 0;       // 0=default/softmax, 1=softmax, 2=sigmoid
    int expert_group_count = 0;
    int expert_group_used_count = 0;
    float expert_weights_scale = 1.0f;
    double rope_scaling_factor = 1.0;
    float attn_logit_softcapping = 0.0f;
    int sliding_window_pattern = 0;   // scalar pattern (e.g. Gemma 3 = 6)

    std::vector<GgufTensorEntry> tensors;
    std::unordered_map<std::string, size_t> by_canonical; // canonical_name -> index in tensors
};

// Returns true if `spec` is a .gguf file, a directory of .gguf files, or an Ollama manifest whose model blob is GGUF.
bool is_gguf_model_spec(const std::string& spec);

// Parse GGUF shard headers (cached in-process) and lazily synthesize config.json/tokenizer.json/tokenizer_config.json.
GgufModelMeta parse_gguf_model(const std::string& spec);

// Resolve synthesized metadata file ("config.json", "tokenizer.json", "tokenizer_config.json") for a GGUF spec.
std::string gguf_resolve_model_file(const std::string& spec, const std::string& filename);

struct GgufQuickInfo {
    bool valid = false;
    bool supported = false;
    bool is_moe = false;
    bool is_mtp_sidecar = false;
    std::string arch;
    std::string display_name;
    uint64_t total_bytes = 0;
    uint64_t shard0_bytes = 0;
    int num_layers = 0;
    int num_experts = 0;
    int top_k = 0;
    int nextn_layers = 0;
    int hidden_size = 0;
    int moe_intermediate_size = 0;
};

// Fast metadata-only GGUF header peek (<1 ms, never throws or writes cache).
GgufQuickInfo peek_gguf_model_info(const std::string& spec);

// Clean display name for cache dirs and HTTP model IDs.
std::string gguf_spec_display_name(const std::string& spec);

// GGML block / row sizing and exact float32 row dequantization.
const char* ggml_type_name(uint32_t ggml_type);
bool ggml_type_supported(uint32_t ggml_type);
size_t ggml_row_bytes(uint32_t ggml_type, size_t n_elems);
void gguf_dequantize_row_to_f32(uint32_t ggml_type, const uint8_t* src, float* dst, size_t n_elems);

} // namespace mi
