#pragma once

#include "gemma4_vision.hpp"
#include "gguf_loader.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "safetensors.hpp"
#include "suffix_cache.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mi {

// Native Apple Silicon Metal engine for Gemma 4 (both MoE 26B-A4B and Dense 31B/12B/E2B/E4B).
// Features zero-copy GGUF mmap, concurrent Metal dispatch, SWA ring-buffer + Full attention
// (hd=256 SWA & hd=512 Full, alternative attention V=K, proportional RoPE, optional KV sharing & PLE),
// Q8_0/FP16 KV cache, Metal 4 MPP prefill, fused GEGLU/MoE kernels, and SuffixCache PLD speculation.
class Gemma4Model final : public Model {
public:
    Gemma4Model(MetalContext& ctx,
                const std::string& model_spec,
                int max_seq_len = 8192,
                int kv_bits = 8,
                bool enable_pld = true,
                const std::string& mmproj_path = "");
    ~Gemma4Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return enable_pld_; }
    int mtp_depth() const override { return enable_pld_ ? (MAX_WIN - 1) : 0; }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_mtp_sampled() const override { return enable_pld_; }
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }

    bool has_vision() const override { return vision_ && vision_->ready(); }
    int image_token_id() const override { return (vision_ && vision_->ready()) ? vision_->image_token_id() : -1; }
    EncodedImage encode_image_url(const std::string& url, int max_edge = 1280) override;
    int count_image_tokens_url(const std::string& url, int max_edge = 1280) const override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override;
    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                            const std::vector<uint64_t>& image_hashes) override;
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                              std::vector<uint64_t>& out_image_hashes) override;

    bool save_ram_snapshot(const std::vector<int>& tokens,
                           const std::vector<uint64_t>& image_hashes = {},
                           int pin_priority = 0) override;
    int restore_best_ram_snapshot(const std::vector<int>& target_tokens,
                                  std::vector<int>& out_tokens,
                                  const std::vector<uint64_t>& target_image_hashes = {},
                                  std::vector<uint64_t>* out_image_hashes = nullptr) override;
    void clear_ram_snapshots() override;

    void add_suffix_corpus(const int* tokens, int n_tokens) override {
        if (enable_pld_ && tokens && n_tokens > 0) suffix_cache_.add_repo_doc(tokens, n_tokens);
    }

private:
    static constexpr int MAX_WIN = 8;
    static constexpr int PF_CHUNK = 4096;

    struct TensorRef {
        id buf = nil;
        uint64_t offset = 0;
        uint64_t bytes = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint32_t ggml_type = 0;
        uint32_t row_bytes = 0;
        // Optional MLX Affine quantization (bits in {2,3,4,5,6,8}, group_size in {32,64,128}, BF16/F16 scales & biases)
        id scales_buf = nil;
        uint64_t scales_off = 0;
        id biases_buf = nil;
        uint64_t biases_off = 0;
        uint32_t mlx_bits = 0;      // 0 = GGUF/dense, or 2/3/4/5/6/8 = MLX Affine
        uint32_t mlx_group = 64;    // 32, 64, or 128
        uint32_t mlx_sb_f16 = 0;    // 0 = BF16 scales/biases, 1 = FP16 scales/biases
        uint32_t sb_row_bytes = 0;
        uint64_t sb_exp_stride = 0;
        bool is_mlx() const { return mlx_bits != 0u; }
    };

    struct ShardMap {
        int fd = -1;
        void* addr = nullptr;
        size_t mapped_len = 0;
        id buf = nil;
    };

    struct LayerWeights {
        bool is_swa = true;
        bool has_kv = true;
        int kv_source = 0;
        int n_head_kv = 8;
        int head_dim = 256;
        bool has_v = true;
        bool is_moe = false;
        bool has_out_scale = false;
        bool separate_up_exps = false;

        TensorRef attn_norm;
        TensorRef attn_q, attn_k, attn_v, attn_output;
        TensorRef attn_q_norm, attn_k_norm, attn_post_norm;

        TensorRef ffn_norm;
        TensorRef ffn_gate, ffn_up, ffn_down;
        TensorRef ffn_post_norm;

        // MoE (26B-A4B)
        TensorRef ffn_pre_norm_2, ffn_post_norm_1, ffn_post_norm_2;
        TensorRef router_w;         // [n_expert, n_embd] (BF16 compressed from F32 at load)
        TensorRef router_scale;     // [n_embd] F32
        TensorRef exp_gu;           // [n_expert, 2*n_ff_exp, n_embd] or separate gate
        TensorRef exp_up;           // optional separate up_exps
        TensorRef exp_down;         // [n_expert, n_embd, n_ff_exp]
        TensorRef exp_down_scale;   // [n_expert] F32
        uint64_t exp_gu_stride = 0;
        uint64_t exp_dn_stride = 0;

        // Optional per-layer embedding (E2B/E4B/12B)
        TensorRef ple_inp_gate, ple_proj, ple_post_norm;

        // Layer scalar [1] F32
        TensorRef out_scale;
    };

    struct KvLayerBuf {
        id k = nil;
        id v = nil;
        id ksc = nil;
        id vsc = nil;
        uint32_t kv_cap = 0;
    };

    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        int pos = 0;
        int pin_priority = 0;
        uint64_t lru_tick = 0;
        // Compact KV copies for all layers with own KV
        std::vector<std::vector<uint8_t>> k_bytes;
        std::vector<std::vector<uint8_t>> v_bytes;
        std::vector<std::vector<uint8_t>> ksc_bytes;
        std::vector<std::vector<uint8_t>> vsc_bytes;
    };

    MetalContext& ctx_;
    ModelInfo info_;
    bool m4_loaded_ = false;
    bool enable_pld_ = true;
    int max_seq_len_ = 8192;
    int kv_bits_ = 8;
    int pos_ = 0;
    int max_spec_tokens_ = 0;

    // Model dimensions
    int n_layers_ = 0;
    int n_embd_ = 0;
    int n_ff_ = 0;
    int n_ff_exp_ = 0;
    int n_expert_ = 0;
    int topk_ = 0;
    int n_head_ = 0;
    int head_dim_full_ = 512;
    int head_dim_swa_ = 256;
    int rope_dim_full_ = 512;
    int rope_dim_swa_ = 256;
    double rope_base_full_ = 1000000.0;
    double rope_base_swa_ = 10000.0;
    double rope_partial_full_ = 1.0;
    int sliding_window_ = 1024;
    int pf_max_chunk_ = 1024;
    int swa_kv_cap_ = 2064;
    int shared_kv_layers_ = 0;
    int ple_dim_ = 0;
    int vocab_size_ = 0;
    float rms_eps_ = 1e-6f;
    float softcap_ = 30.0f;
    bool is_moe_ = false;
    bool is_mlx_ = false;

    std::vector<ShardMap> shards_;
    SafetensorsStore st_store_;
    id router_bf16_buf_ = nil;
    id mlx_f32_norms_buf_ = nil;

    TensorRef tok_embd_;
    TensorRef output_norm_;
    TensorRef lm_head_;
    TensorRef rope_freqs_;
    // Optional PLE globals
    TensorRef ple_tok_embd_;
    TensorRef ple_model_proj_;
    TensorRef ple_proj_norm_;
    std::vector<LayerWeights> layers_;

    // Precomputed RoPE inverse frequencies [rope_dim/2] F32
    id buf_inv_freq_swa_ = nil;
    id buf_inv_freq_full_ = nil;
    id buf_dummy_f32_ = nil; // tiny 16-byte dummy buffer for unused optional bindings

    // KV caches (indexed by layer; only allocated where layers_[il].has_kv)
    std::vector<KvLayerBuf> kv_;

    // Decode / Verify window scratch buffers (up to MAX_WIN tokens)
    id buf_x_ = nil;
    id buf_h_ = nil;
    id buf_h_moe_ = nil;
    id buf_r_in_ = nil;
    id buf_attn_out_ = nil;
    id buf_q_ = nil;
    id buf_q_rot_ = nil;
    id buf_k_ = nil;
    id buf_v_ = nil;
    id buf_attn_y_ = nil;
    id buf_attn_po_ = nil;
    id buf_attn_pml_ = nil;
    id buf_attn_proj_ = nil;
    id buf_ffn_gate_ = nil;
    id buf_ffn_up_ = nil;
    id buf_ffn_mid_ = nil;
    id buf_ffn_y_ = nil;
    id buf_rt_logits_ = nil;
    id buf_rt_ids_ = nil;
    id buf_rt_wts_ = nil;
    id buf_moe_plan_ = nil;
    id buf_moe_h_ = nil;
    id buf_moe_ye_ = nil;
    id buf_ple_tok_ = nil;
    id buf_ple_proj_ = nil;
    id buf_ple_all_ = nil;
    id buf_ple_gate_ = nil;
    id buf_ple_y_ = nil;
    id buf_logits_ = nil;
    id buf_argmax_v_ = nil;
    id buf_argmax_i_ = nil;
    id buf_argmax_out_ = nil;

    // Lazy Prefill scratch buffers (allocated on first prefill n_tokens >= 16)
    struct PfBufs {
        int cap = 0;
        id x = nil, h = nil, h_moe = nil, r_in = nil, attn_out = nil;
        id q = nil, q_rot = nil, k = nil, v = nil, attn_y = nil, attn_proj = nil;
        id ffn_gate = nil, ffn_up = nil, ffn_mid = nil, ffn_y = nil;
        id rt_logits = nil, rt_ids = nil, rt_wts = nil, moe_h = nil, moe_ye = nil;
        id ple_tok = nil, ple_proj = nil, ple_all = nil, ple_gate = nil, ple_y = nil;
        id xh = nil, wh = nil;
    } pf_;

    // PLD speculative decoding state
    SuffixCache suffix_cache_;
    std::vector<int> token_history_;
    int pld_cursor_ = -1;
    bool pld_cursor_sess_ = true;

    // RAM snapshots
    std::vector<RamSnapshot> ram_snaps_;
    uint64_t ram_snap_tick_ = 0;

    // Optional lazy-loaded Gemma 4 Vision encoder (safetensors vision_tower or GGUF mmproj)
    std::unique_ptr<Gemma4VisionTower> vision_;

    // Helpers
    void load_gguf(const std::string& model_spec, size_t& total_mapped_bytes,
                   std::string& display_name, std::vector<int>& eos_ids);
    void load_mlx_safetensors(const std::string& dir, size_t& total_mapped_bytes,
                              std::string& display_name, std::vector<int>& eos_ids);
    void build_routers_and_rope();
    void alloc_runtime_buffers();
    void ensure_pf_buffers(int chunk_cap);
    void fill_embeddings(const int* tokens, int ntok, id dst_x, id dst_ple_tok,
                         const float* override_embd = nullptr);
    void encode_gemv(id enc, const TensorRef& w, id x_buf, uint64_t x_off,
                     id y_buf, uint64_t y_off, int ntok, bool use_nr1 = false);
    void encode_gemm_pf(id enc, const TensorRef& w, id x_buf, uint64_t x_off,
                        id y_buf, uint64_t y_off, int ntok, id xh_ready = nil, bool out_f16 = false);
    void encode_ffn_gu1(id enc, const TensorRef& w_gate, const TensorRef& w_up,
                        id x_buf, id out_buf);
    void encode_mlx_moe_gu(id enc, const LayerWeights& lw, id x_buf, id moe_h_buf,
                           int ntok, uint32_t max_act, bool prefill_m4);
    void encode_mlx_moe_dn(id enc, const LayerWeights& lw, id moe_h_buf, id moe_ye_buf,
                           int ntok, uint32_t max_act, bool prefill_m4, bool ye_f16 = false);
    void run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                    bool head_last_only, int commit_n, StepStats* stats);
    void run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax, StepStats* stats,
                           const float* override_embd = nullptr, bool bidir_chunk = false);
};

} // namespace mi
