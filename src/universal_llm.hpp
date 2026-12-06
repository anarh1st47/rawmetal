#pragma once

// src/universal_llm.hpp - v1.0 Universal Multi-Family LLM Engine
// Built cleanly on ModelBlocks + LinearOps + SsdMoeArena + BlockPrefixCache.
// Supports GGUF (all 21 GGML formats), MLX safetensors (2/3/4/5/6/8-bit + mixed per-tensor),
// unquantized HF safetensors (BF16/F16/F32), and Ollama GGUF across:
//   - Llama 3 / 3.1 / 3.2 / 3.3 / 4 (llama, llama4, llama4_text)
//   - Qwen 2 / 2.5 / 3 / 3-MoE      (qwen2, qwen2_moe, qwen3, qwen3_moe)
//   - Mistral / Mixtral / Ministral (mistral, mixtral, ministral)
//   - DeepSeek-V2 / V3 / R1         (deepseek_v2, deepseek_v3, deepseek2 — full MLA + group MoE!)
//   - GLM-4 / GLM-4-MoE / GLM-4.5   (glm4, glm4_moe)
//   - Gemma 2 / Gemma 3             (gemma2, gemma3, gemma3_text — GeGLU, 4-norm, SWA 5:1, dual RoPE, softcap!)

#include "gguf_loader.hpp"
#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "model_blocks.hpp"
#include "safetensors.hpp"
#include "ssd_moe_arena.hpp"
#include "suffix_cache.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mi {

// Helper: returns true if `model_type` (from config.json or GGUF general.architecture)
// is handled by UniversalLLM.
bool is_universal_llm_arch(const std::string& arch);

class UniversalLLM : public Model {
public:
    UniversalLLM(MetalContext& ctx,
                 const std::string& model_spec,
                 int max_seq_len = 8192,
                 bool enable_pld = true,
                 int kv_bits = 16);
    ~UniversalLLM() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return enable_pld_; }
    int mtp_depth() const override { return enable_pld_ ? 6 : 0; }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override;
    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;
    void add_suffix_corpus(const int* tokens, int n_tokens) override;

    bool ssd_streaming_active() const { return ssd_arena_.active(); }
    uint64_t ssd_hits() const { return ssd_arena_.hits(); }
    uint64_t ssd_misses() const { return ssd_arena_.misses(); }

private:
    struct GgufShardMap {
        int fd = -1;
        void* addr = nullptr;
        size_t size = 0;
        id buf = nil;
    };

    struct LayerWeights {
        bool is_mla = false;
        bool is_moe = false;
        bool is_nope = false;
        bool separate_up_exps = true;
        bool has_shexp = false;
        bool has_sh_gate = false;
        bool has_post_norms = false;
        bool ssd_streamed = false;
        bool use_local_rope = false;
        uint32_t swa_win = 0;

        NormVec attn_norm;
        NormVec post_attn_norm;   // optional (GLM-4)
        NormVec ffn_norm;         // post_attention_layernorm (pre-FFN norm)
        NormVec post_ffn_norm;    // optional (GLM-4)

        // Standard GQA/MQA/SWA
        LinearWeight q_proj, k_proj, v_proj, o_proj;
        NormVec q_bias, k_bias, v_bias, o_bias;
        NormVec q_norm, k_norm;

        // DeepSeek-V2/V3 MLA
        LinearWeight q_a_proj, q_b_proj;
        NormVec q_a_norm;
        LinearWeight kv_a_proj, kv_b_proj;
        NormVec kv_a_norm;

        // Dense FFN
        LinearWeight ffn_gate, ffn_up, ffn_down;

        // MoE
        LinearWeight router_w;
        NormVec router_bias;       // e_score_correction_bias (DeepSeek-V3 / GLM-4)
        LinearWeight sh_gate, sh_up, sh_down, sh_gate_inp;
        LinearWeight exp_gate, exp_up, exp_down;
        std::vector<id> owned_exp_bufs; // holds packed 2D->3D raw HF per-expert buffers
    };

    struct KvLayer {
        id k = nil;
        id v = nil;
        id ksc = nil;
        id vsc = nil;
        uint32_t kv_cap = 0;
        uint32_t k_dim = 0;
        uint32_t v_dim = 0;
        uint32_t n_head_kv = 0;
    };

    MetalContext& ctx_;
    LinearOps lin_;
    ModelBlocks blk_;
    SsdMoeArena ssd_arena_;
    BlockPrefixCache prefix_cache_;
    ModelInfo info_;

    // Architecture parameters
    std::string family_;     // canonical family: llama, llama4, qwen2, qwen3, mistral, mixtral, deepseek_v3, glm4
    int n_layers_ = 0;
    int n_embd_ = 0;
    int n_ff_ = 0;
    int vocab_size_ = 0;
    int n_head_ = 0;
    int n_head_kv_ = 0;
    int head_dim_ = 128;
    int v_head_dim_ = 128;
    int rot_dim_ = 128;
    uint32_t rope_mode_ = 1u; // 1=NeoX, 2=Interleaved
    int swa_win_ = 0;
    int max_seq_len_ = 8192;
    int kv_bits_ = 16;
    float rms_eps_ = 1e-5f;
    float embed_scale_ = 1.0f;
    float attn_scale_ = 0.0f;
    float attn_softcap_ = 0.0f;
    float logit_softcap_ = 0.0f;
    float rope_mscale_ = 1.0f;
    float rope_local_mscale_ = 1.0f;
    double rope_local_theta_ = 0.0;
    float attn_temp_scale_ = 0.0f;
    float attn_floor_scale_ = 8192.0f;
    bool has_qk_norm_ = false;
    bool qk_norm_add_one_ = false;
    bool tie_word_embeddings_ = false;
    uint32_t ffn_act_mode_ = 0u; // 0=SiLU, 1=GeGLU-tanh

    // MLA parameters (DeepSeek-V2/V3)
    bool is_mla_ = false;
    int q_lora_rank_ = 0;
    int kv_lora_rank_ = 0;
    int qk_nope_dim_ = 0;
    int qk_rope_dim_ = 0;
    int mla_v_dim_ = 0;

    // MoE parameters
    bool is_moe_ = false;
    int n_expert_ = 0;
    int topk_ = 0;
    int n_ff_exp_ = 0;
    int n_ff_sh_ = 0;
    int first_k_dense_ = 0;
    int moe_step_ = 1;
    uint32_t moe_route_mode_ = 0u; // 0=Softmax, 1=Sigmoid
    uint32_t moe_n_group_ = 0u;
    uint32_t moe_topk_group_ = 0u;
    bool moe_norm_topk_ = true;
    float moe_routed_scale_ = 1.0f;

    bool enable_pld_ = true;
    uint32_t arch_hash_ = 0;

    // Weights & maps
    SafetensorsStore st_store_;
    std::vector<GgufShardMap> gguf_shards_;
    id f32_norms_buf_ = nil;
    LinearWeight tok_embd_;
    LinearWeight lm_head_;
    NormVec output_norm_;
    std::vector<LayerWeights> layers_;

    // Precomputed RoPE inv_freq (global + optional SWA local for Gemma 3)
    id buf_inv_freq_ = nil;
    id buf_inv_freq_local_ = nil;

    // Persistent KV cache
    std::vector<KvLayer> kv_;
    std::vector<StateBufferDesc> state_descs_;

    // Dynamic batch scratch buffers (grown on demand up to chunk T)
    uint32_t scratch_cap_t_ = 0;
    id buf_x_ = nil;
    id buf_norm_ = nil;
    id buf_q_ = nil;
    id buf_k_ = nil;
    id buf_v_ = nil;
    id buf_q_prep_ = nil;
    id buf_attn_out_ = nil;
    id buf_proj_out_ = nil;
    id buf_qa_ = nil;       // MLA q_a_proj / norm
    id buf_kva_ = nil;      // MLA kv_a_proj
    id buf_kvb_ = nil;      // MLA kv_b_proj
    id buf_ffn_g_ = nil;
    id buf_ffn_u_ = nil;
    id buf_ffn_h_ = nil;
    id buf_rlog_ = nil;
    id buf_rids_ = nil;
    id buf_rids_local_ = nil;
    id buf_rwts_ = nil;
    id buf_plan_ = nil;
    id buf_mh_ = nil;
    id buf_mye_ = nil;
    id buf_sh_g_ = nil;
    id buf_sh_u_ = nil;
    id buf_sh_y_ = nil;
    id buf_sh_gate_ = nil;
    id buf_act_f16_ = nil;
    id buf_logits_ = nil;
    id buf_argmax_ = nil;
    id buf_pld_logits_ = nil;
    id buf_pld_argmax_ = nil;
    uint32_t pld_cap_b_ = 0;

    int pos_ = 0;
    std::vector<int> token_history_;
    SuffixCache suffix_cache_;
    int pld_cursor_ = -1;
    uint32_t pld_cursor_sess_ = 0;

    void load_safetensors(const std::string& dir, size_t& total_bytes, std::string& display_name,
                          std::vector<int>& eos_ids, RopeSpec& rope_spec);
    void load_gguf(const std::string& spec, size_t& total_bytes, std::string& display_name,
                   std::vector<int>& eos_ids, RopeSpec& rope_spec);
    void alloc_kv_cache();
    void ensure_kv_capacity(uint32_t need_len);
    void rebuild_state_descs();
    void ensure_scratch(uint32_t T);
    void fill_embeddings(const int* tokens, uint32_t T, id dst_buf);
    void run_batch(const int* tokens, uint32_t T, int logits_mode, int* out_argmax);
};

} // namespace mi
