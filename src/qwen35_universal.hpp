#pragma once

#include "gguf_loader.hpp"
#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "safetensors.hpp"
#include "ssd_moe_arena.hpp"
#include "suffix_cache.hpp"
#include "vision.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mi {

// Universal zero-copy Metal engine for ALL Qwen 3.5 / 3.6 / 3.8 Dense & MoE architectures
// (qwen3_5, qwen3_5_text, qwen3_5_moe, qwen3_5_moe_text, GGUF qwen35 / qwen35moe):
//   - All 6 MLX Affine bit-widths (2, 3, 4, 5, 6, 8-bit), group_size in {32, 64, 128}, BF16/FP16 scales,
//     including mixed per-tensor bit-widths
//   - Unquantized HuggingFace / MLX safetensors (BF16, F16, F32) with automatic HF zero-centered (+1)
//     vs MLX-sanitized norm detection and 2-byte-safe zero-copy mmap
//   - All 18 GGUF quant & float formats directly via zero-copy mmap (no lossy Q4 repacking!)
//   - Full hardware acceleration: Metal 4 MPP/NAX prefill, fused M=1 SwiGLU, parallel 4-stage GDN prefill,
//     hardware MMA FlashAttention prefill + split-KV FlashDecoding, tile-split grouped MoE (<=512 experts),
//     lossless SuffixCache PLD speculative decoding, and GPU-blit RAM prefix snapshots.
class UniversalQwen35Model : public Model {
public:
    UniversalQwen35Model(MetalContext& ctx,
                         const std::string& model_spec,
                         int max_seq_len = 8192,
                         bool enable_pld = true,
                         int kv_bits = 16,
                         const std::string& mtp_dir = "auto",
                         int mtp_depth = 0);
    ~UniversalQwen35Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return mtp_.loaded || enable_pld_; }
    int mtp_depth() const override { return mtp_.loaded ? mtp_depth_ : (enable_pld_ ? (MAX_WIN - 1) : 0); }
    bool has_native_mtp() const { return mtp_.loaded; }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_mtp_sampled() const override { return mtp_.loaded || enable_pld_; }
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    // Vision / multimodal (QwenVisionTower lazy-loaded for safetensors models)
    bool has_vision() const override { return vision_ && vision_->ready(); }
    int image_token_id() const override { return (vision_ && vision_->ready()) ? image_token_id_ : -1; }
    EncodedImage encode_image_url(const std::string& url, int max_edge = 1280) override;
    int count_image_tokens_url(const std::string& url, int max_edge = 1280) const override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) override;

    void set_prefill_cancel_check(std::function<bool()> fn) override { cancel_check_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }
    void add_suffix_corpus(const int* tokens, int n_tokens) override { suffix_cache_.add_repo_doc(tokens, n_tokens); }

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

    bool ssd_streaming_active() const { return use_ssd_moe_ && ssd_arena_.active(); }
    uint64_t ssd_hits() const { return ssd_arena_.hits(); }
    uint64_t ssd_misses() const { return ssd_arena_.misses(); }

private:
    static constexpr int MAX_WIN = 8;
    static constexpr int MAX_PF  = 256;
    static constexpr size_t MAX_RAM_SNAPSHOTS = 4;

    struct ShardMap {
        int fd = -1;
        void* addr = nullptr;
        size_t mapped_len = 0;
        id buf = nil;
    };

    struct NormRef {
        id buf = nil;
        uint64_t offset = 0;
        uint32_t count = 0;
    };

    struct LayerWeights {
        bool is_linear = true;
        int sub_idx = 0; // 0..n_gdn-1 for GDN, 0..n_fa-1 for full attn

        NormRef input_norm;
        NormRef post_attn_norm;

        // GatedDeltaNet (linear attention)
        LinearWeight in_proj_qkv;
        LinearWeight in_proj_z;
        LinearWeight in_proj_a;
        LinearWeight in_proj_b;
        LinearWeight out_proj;
        NormRef conv1d_w;
        NormRef dt_bias;
        NormRef ssm_a;    // stored as -exp(A_log) F32
        NormRef gdn_norm;

        // Full attention (GQA + sigmoid output gate + partial NeoX RoPE)
        LinearWeight q_proj;
        LinearWeight k_proj;
        LinearWeight v_proj;
        LinearWeight o_proj;
        NormRef q_norm;
        NormRef k_norm;

        // Dense SwiGLU MLP
        LinearWeight ffn_gate;
        LinearWeight ffn_up;
        LinearWeight ffn_down;

        // Sparse MoE + Shared Expert
        bool is_moe = false;
        bool separate_up_exps = true;
        bool has_shexp = false;
        bool has_sh_gate_inp = false;
        LinearWeight router_w;
        LinearWeight sh_gate_inp;
        LinearWeight sh_gate;
        LinearWeight sh_up;
        LinearWeight sh_down;
        LinearWeight exp_gate;
        LinearWeight exp_up;
        LinearWeight exp_down;
    };

    struct KvLayerBuf {
        id k = nil;
        id v = nil;
        id ksc = nil;
        id vsc = nil;
    };

    struct PrefillScratch {
        int cap = 0;
        id x = nil, h = nil, delta = nil, xh = nil;
        id qkv = nil, z = nil, alpha = nil, beta = nil, gdn_y = nil;
        id qfull = nil, q_rot = nil, q_gate = nil, k = nil, v = nil, attn_y = nil;
        id ffn_gate = nil, ffn_up = nil, ffn_mid = nil;
        id rt_logits = nil, rt_ids = nil, rt_wts = nil;
        id moe_h = nil, moe_ye = nil;
        id sh_gate = nil, sh_up = nil, sh_mid = nil, sh_y = nil, sh_sg = nil;
    };

    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        int position = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        id state_buf = nil;
        id save_cb = nil;
        bool valid = false;
    };

    struct MtpWeights {
        bool loaded = false;
        LinearWeight fc; // [H, 2*H]
        NormRef pre_fc_norm_emb;
        NormRef pre_fc_norm_hid;
        NormRef norm;
        LayerWeights layer; // 1 full-attention + dense/MoE layer
        KvLayerBuf kv;
        id buf_last_x = nil;      // [H] F32 last target pre-norm hidden state
        id buf_ver_x = nil;       // [MAX_WIN, H] F32 target hidden states from verify window
        id buf_emb = nil;         // [H] F32 shared token embedding
        id buf_concat = nil;      // [2*H] F32
        id buf_x = nil;           // [H] F32
        id buf_h = nil;           // [H] F32
        int pos = 0;
        bool has_last_x = false;
    };

    void load_safetensors(const std::string& dir, size_t& total_mapped_bytes,
                          std::string& display_name, std::vector<int>& eos_ids, bool want_mtp);
    void load_gguf(const std::string& model_spec, size_t& total_mapped_bytes,
                   std::string& display_name, std::vector<int>& eos_ids, bool want_mtp);
    void build_rope_table();
    void alloc_runtime_buffers();
    void ensure_pf_buffers(int need_ntok);
    void fill_embeddings(const int* tokens, int ntok, id out_buf, const float* override_embd = nullptr) const;
    void encode_gdn_commit_saved(id enc, int n_keep);
    size_t compute_state_blob_bytes(int p) const;
    void encode_state_blit(id blit, id flat_buf, size_t base_off, int p, bool to_flat) const;
    int run_mtp_step(id hid_buf, uint64_t hid_off, int next_tok, int kv_pos, bool need_argmax,
                     id out_hid_buf = nil, uint64_t out_hid_off = 0);
    void ingest_mtp_range(id x_buf, const int* tokens, int ntok, bool had_prev_last_x);
    void run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                    bool head_last_only, int commit_n, bool save_gdn, StepStats* stats,
                    const float* override_embd = nullptr);
    void run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax, StepStats* stats,
                           const float* override_embd = nullptr);

    MetalContext& ctx_;
    LinearOps lin_;
    ModelInfo info_;

    // Architecture hyperparameters
    int n_embd_ = 1024;
    int n_ff_ = 3584;
    int n_layers_ = 24;
    int vocab_size_ = 248320;
    int full_attn_interval_ = 4;
    int n_head_ = 8;
    int n_head_kv_ = 2;
    int head_dim_ = 256;
    int rope_dim_ = 64;
    double rope_theta_ = 10000000.0;
    float rms_eps_ = 1e-6f;
    int ssm_k_heads_ = 16;
    int ssm_v_heads_ = 16;
    int ssm_head_dim_ = 128;
    int n_gdn_ = 0;
    int n_fa_ = 0;

    bool is_moe_ = false;
    int n_expert_ = 0;
    int topk_ = 0;
    int n_ff_exp_ = 0;
    int n_ff_sh_ = 0;

    int max_seq_len_ = 8192;
    int kv_bits_ = 16;
    bool gdn_bf16_ = true;
    bool gdn_grouped_v_ = true;
    int gdn_hp_ = 0;
    int pos_ = 0;

    // Weight storage
    SafetensorsStore st_store_;
    std::vector<ShardMap> gguf_shards_;
    id f32_norms_buf_ = nil;
    LinearWeight tok_embd_;
    LinearWeight lm_head_;
    NormRef output_norm_;
    std::vector<LayerWeights> layers_;

    // Persistent state buffers
    id buf_inv_freq_ = nil;
    std::vector<id> buf_gdn_state_;
    std::vector<id> buf_gdn_hist_[2];
    std::vector<KvLayerBuf> kv_;

    // Window scratch buffers (M = 1..8)
    id buf_dummy_f32_ = nil;
    id buf_x_ = nil, buf_h_ = nil, buf_delta_ = nil;
    id buf_qkv_ = nil, buf_z_ = nil, buf_alpha_ = nil, buf_beta_ = nil, buf_gdn_y_ = nil;
    id buf_gdn_qkvL_ = nil, buf_gdn_zL_ = nil, buf_gdn_alL_ = nil, buf_gdn_beL_ = nil;
    id buf_qfull_ = nil, buf_q_rot_ = nil, buf_q_gate_ = nil, buf_k_ = nil, buf_v_ = nil;
    id buf_attn_po_ = nil, buf_attn_pml_ = nil, buf_attn_y_ = nil;
    id buf_ffn_gate_ = nil, buf_ffn_up_ = nil, buf_ffn_mid_ = nil;
    id buf_rt_logits_ = nil, buf_rt_ids_ = nil, buf_rt_wts_ = nil, buf_moe_plan_ = nil;
    id buf_moe_h_ = nil, buf_moe_ye_ = nil;
    id buf_sh_gate_ = nil, buf_sh_up_ = nil, buf_sh_mid_ = nil, buf_sh_y_ = nil, buf_sh_sg_ = nil;
    id buf_logits_ = nil, buf_argmax_v_ = nil, buf_argmax_i_ = nil, buf_argmax_out_ = nil;

    PrefillScratch pf_;

    // Speculative PLD + RAM snapshot state
    bool enable_pld_ = true;
    int max_spec_tokens_ = 0;
    SuffixCache suffix_cache_;
    int32_t pld_cursor_ = -1;
    bool pld_cursor_sess_ = false;
    std::vector<int> token_history_;
    std::function<bool()> cancel_check_;
    bool prefill_cancelled_ = false;

    RamSnapshot ram_snaps_[MAX_RAM_SNAPSHOTS];
    uint64_t ram_snap_seq_ = 0;

    // Optional lazy-loaded Qwen Vision Tower (safetensors models)
    std::unique_ptr<QwenVisionTower> vision_;
    int image_token_id_ = 248056;

    // Optional Universal SSD MoE Streaming Arena (both GGUF & MLX safetensors)
    SsdMoeArena ssd_arena_;
    bool use_ssd_moe_ = false;
    std::vector<int> moe_ssd_idx_;
    id buf_rt_ids_local_ = nil;

    // Optional Bundled Native MTP Drafter (mtp.fc + mtp.layers.0.*)
    MtpWeights mtp_;
    int mtp_depth_ = 3;
};

} // namespace mi
