#pragma once

#include "ane_mlp.hpp"
#include "ane_share.hpp"
#include "dflash.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "moe_pager.hpp"
#include "radix_kv.hpp"
#include "safetensors.hpp"
#include "suffix_cache.hpp"
#include "vision.hpp"
#include "wide_dag.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace mi {

struct FullAttnParams;
struct QuestParams;

class Qwen38Model : public Model {
public:
    Qwen38Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len = 8192,
                const std::string& mtp_dir = "", int mtp_depth = 5, bool enable_pld = true,
                const std::string& ane_models_dir = "auto", const std::string& ane_tag = "auto",
                int kv_bits = 8, int ane_share_layers = 0, int sparse_kv_budget = 0,
                const std::string& dflash_dir = "", int ane_rows = 256,
                bool ane_conv4d = true, bool ane_share_explicit = false);
    ~Qwen38Model() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_mtp() const override { return mtp_loaded_ || dflash_loaded_ || pld_enabled_; }
    bool has_dflash() const override { return dflash_loaded_; }
    int mtp_depth() const override {
        return dflash_loaded_ ? (dflash_->config().block_size - 1)
                              : (mtp_loaded_ ? mtp_depth_ : (pld_enabled_ ? 6 : 0));
    }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_mtp_sampled() const override { return mtp_loaded_ || dflash_loaded_; }
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    bool has_vision() const override { return vision_ && vision_->ready(); }
    int image_token_id() const override { return image_token_id_; }
    EncodedImage encode_image_url(const std::string& url, int max_edge = 1280) override;
    int count_image_tokens_url(const std::string& url, int max_edge = 1280) const override;
    const float* forward_multimodal(
        const int* tokens, int n_tokens, const std::vector<EncodedImage>& images,
        int* out_argmax = nullptr, StepStats* stats = nullptr
    ) override;

    bool save_state_to_file(const std::string& path, const std::vector<int>& tokens) override {
        return save_state_to_file(path, tokens, {});
    }
    bool load_state_from_file(const std::string& path, std::vector<int>& out_tokens) override {
        std::vector<uint64_t> ignored;
        return load_state_from_file(path, out_tokens, ignored);
    }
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
    void wait_pending_save() override;
    bool has_pending_save() const override { return save_in_flight_.load(std::memory_order_acquire); }
    void keep_warm() override;
    void set_prefill_cancel_check(std::function<bool()> fn) override { prefill_cancel_fn_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void add_suffix_corpus(const int* tokens, int n_tokens) override;
    void init_suffix_delimiters(const Tokenizer& tok) override;
    // Hardware-scaled target verification latency estimate T(M) in ms for tree DP planning
    double moe_verify_base_prior_ms(int M) const;
    double estimate_verify_ms(int M, bool is_wide = true) const;

private:
    struct Q4Weight {
        TensorView w;
        TensorView s;
        TensorView b;
        uint32_t out_dim = 0;
        uint32_t in_dim = 0;
    };

    struct LayerWeights {
        bool is_linear = true;
        TensorView input_norm;
        TensorView post_attn_norm;

        // Linear attention (GatedDeltaNet)
        Q4Weight in_proj_qkv;
        Q4Weight in_proj_z;
        Q4Weight in_proj_b;
        Q4Weight in_proj_a;
        Q4Weight out_proj;
        TensorView conv1d_w;
        TensorView A_log;
        TensorView dt_bias;
        TensorView gdn_norm;

        // Full attention (GQA + gate + partial RoPE)
        Q4Weight q_proj;
        Q4Weight k_proj;
        Q4Weight v_proj;
        Q4Weight o_proj;
        TensorView q_norm;
        TensorView k_norm;

        // Dense SwiGLU MLP
        Q4Weight gate_proj;
        Q4Weight up_proj;
        Q4Weight down_proj;
        int ane_share_idx = -1;
        TensorView post_attn_norm_share;

        // Sparse MoE (active when is_moe == true)
        bool is_moe = false;
        int  moe_layer_idx = -1;
        TensorView router_w;     // [E, H] F16 or BF16
        TensorView sh_gate_w;    // [H] F16 or BF16 (optional)
        Q4Weight   sh_gate_proj; // [I_sh, H]
        Q4Weight   sh_up_proj;   // [I_sh, H]
        Q4Weight   sh_down_proj; // [H, I_sh]
        Q4Weight   exps_gate;    // 3D [E, I_exp, H]
        Q4Weight   exps_up;      // 3D [E, I_exp, H]
        Q4Weight   exps_down;    // 3D [E, H, I_exp]
    };

    struct alignas(8) KvSlabTableHost {
        uint64_t k_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t v_slab[RadixKvPool::MAX_SLABS]  = {};
        uint64_t ks_slab[RadixKvPool::MAX_SLABS] = {};
        uint64_t vs_slab[RadixKvPool::MAX_SLABS] = {};
    };

    struct LayerState {
        // Linear attention state
        id conv_state = nil; // f32 [3, conv_dim]
        id ssm_state = nil;  // bf16 [Hv, Dv, Dk]
        // Paged COW Radix KV slabs (<= 16 slabs, doubling exact-boundary schedule, 0 growth blits)
        id k_slabs[RadixKvPool::MAX_SLABS]  = {};
        id v_slabs[RadixKvPool::MAX_SLABS]  = {};
        id ks_slabs[RadixKvPool::MAX_SLABS] = {};
        id vs_slabs[RadixKvPool::MAX_SLABS] = {};
        KvSlabTableHost slab_table{};
        id buf_slab_table = nil; // shared 512B KvSlabTableHost buffer
        // Optional Quest query-aware block-sparse K min/max bounds (allocated ONLY when sparse_kv_budget_ > 0)
        id k_bounds = nil;   // half2 [max_pages, Hkv, D] (k_min, k_max) per logical 32-token page
        int quest_built_pages = 0;
    };

    struct MtpWeights {
        Q4Weight fc;
        TensorView pre_fc_norm_embedding;
        TensorView pre_fc_norm_hidden;
        LayerWeights layer; // 1 full-attention decoder layer
        TensorView norm;
    };

    MetalContext& ctx_;
    SafetensorsStore store_;
    SafetensorsStore mtp_store_;
    SafetensorsStore embed_store_; // Dedicated un-prefetched store for embed_tokens when MTP GPU drafting is active
    CpuMmapQ4Weight cpu_embed_;    // Zero-Metal-wiring CPU Q4 mmap embedder when !mtp_loaded_ (-682 MiB wired RAM!)
    bool use_cpu_embed_ = false;
    ModelInfo info_;

    // Hyperparameters
    int hidden_size_ = 5120;
    int intermediate_size_ = 17408;
    int num_layers_ = 64;
    int vocab_size_ = 248320;
    int full_attn_interval_ = 4;
    int num_heads_ = 24;
    int num_kv_heads_ = 4;
    int head_dim_ = 256;
    int rotary_dim_ = 64;
    float rope_theta_ = 10000000.0f;
    float rms_eps_ = 1e-6f;
    int lin_num_k_heads_ = 16;
    int lin_num_v_heads_ = 48;
    int lin_head_k_dim_ = 128;
    int lin_head_v_dim_ = 128;
    int lin_conv_dim_ = 10240;
    // Sparse MoE hyperparameters (Qwen3.5/3.6/3.8-MoE)
    bool is_moe_ = false;
    int  moe_num_experts_ = 0;
    int  moe_top_k_ = 8;
    int  moe_intermediate_size_ = 0;
    int  shared_expert_intermediate_size_ = 0;
    bool moe_norm_topk_ = true;
    int max_seq_len_ = 8192;
    int kv_cap_ = 0; // Lazy KV capacity grown on demand up to max_seq_len_
    int kv_bits_ = 8; // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    int mtp_kv_bits_ = 4; // Lossless KV4 for 1-layer MTP drafter (independent of target kv_bits_!)
    int sparse_kv_budget_ = 0; // Optional Quest block-sparse decode budget (0 = exact dense)
    static constexpr uint32_t QUEST_PAGE_SIZE = 32u;
    static constexpr uint32_t QUEST_SINK_PAGES = 4u;        // 128 sink tokens
    static constexpr uint32_t QUEST_RECENT_PAGES = 64u;     // 2048 recent tokens (always dense!)
    static constexpr uint32_t QUEST_MAX_ACTIVE_PAGES = 1024u;
    static constexpr uint32_t QUEST_SCORE_STRIDE = 8192u;   // up to 262k context pages
    int chunk_size_ = 512;
    int ane_min_ = 176;
    int pos_ = 0;
    int rope_delta_ = 0;
    int image_token_id_ = 248056;
    uint32_t special_tok_lo_ = 248000u;
    std::vector<uint32_t> special_tok_ids_;

    // Model weights & state
    Q4Weight embed_tokens_;
    TensorView final_norm_;
    Q4Weight lm_head_;
    std::vector<LayerWeights> layers_;
    std::vector<LayerState> states_;

    // MTP drafter state + Prompt-Lookup Drafting (PLD)
    static constexpr int MAX_VERIFY = 8;
    static constexpr uint32_t FAST_DRAFT_VOCAB = 32768u;
    static constexpr uint32_t MED_DRAFT_VOCAB  = 65536u;
    static constexpr uint32_t HI_DRAFT_VOCAB   = 151936u;
    static constexpr uint32_t MAX_DRAFT_ROW_MAP = 160128u;
    uint32_t draft_row_map_cap_ = MAX_DRAFT_ROW_MAP;
    bool mtp_loaded_ = false;
    bool pld_enabled_ = true;
    int mtp_depth_ = 5;           // base draft depth (1..7)
    float mtp_alpha_ema_ = 0.72f; // smooth EMA of MTP acceptance rate
    uint32_t draft_vocab_size_ = FAST_DRAFT_VOCAB;
    uint32_t draft_miss_mask_ = 0u; // 16-bit sliding window of out-of-range bonus tokens
    // Dynamic compact row_map for MTP tree draft lm_head (0 MB weight duplication, zero CJK bloat!)
    uint32_t draft_vbase_ = 24576u;
    uint32_t draft_base_count_ = 0u;
    uint32_t draft_row_count_ = 0u;
    id buf_draft_row_map_ = nil; // shared uint32 [MAX_DRAFT_ROW_MAP]
    std::vector<uint8_t> draft_in_map_;
    // BitScreen 1-bit sign(W) x 3-bitplane(X) draft lm_head pre-filter + exact Q4 top-256 rescore!
    bool     bs_enabled_ = false;
    uint32_t bs_vocab_ = 0u;
    uint32_t bs_extra_base_ = 0u;
    uint32_t bs_extra_count_ = 0u;
    std::vector<uint8_t> bs_in_extra_;
    id buf_bs_w_        = nil; // private uint [bs_vocab, 160] (62.9 MB for 98,304; stride-2048 interleaved)
    id buf_bs_meta_     = nil; // private float2 [bs_vocab] (0.78 MB)
    id buf_bs_xbp_      = nil; // private uint [8, 3, 160]
    id buf_bs_xpc_      = nil; // private float [8]
    id buf_bs_top2_     = nil; // private ArgmaxOut [8, 4096] (256 KB L2-resident fused top-2!)
    id buf_bs_cands_    = nil; // private uint [8, 256]
    id buf_bs_cand_cnt_ = nil; // private uint [8]
    id buf_bs_extra_    = nil; // shared uint [128] (special + session IDs >= bs_vocab)
    int mtp_pos_ = 0;
    bool mtp_seeded_ = false;
    std::vector<int> token_history_;
    std::vector<uint8_t> seen_tok_mask_;
    id buf_seen_tok_mask_ = nil; // shared uint8 [vocab_size] mirrored with seen_tok_mask_ for 1-CB GPU DFlash selector
    static constexpr uint32_t HIER_MIN_M = 256u;
    size_t max_split_slots_ = 49152ull;
    SuffixCache suffix_cache_;
    MtpWeights mtp_;
    id mtp_k_cache_ = nil;        // u4 / f16 [max_seq, Hkv, head_dim]
    id mtp_v_cache_ = nil;        // u4 / f16 [max_seq, Hkv, head_dim]
    id mtp_k_sb_ = nil;           // half2 [max_seq, Hkv, head_dim/64] when mtp_kv_bits_ < 16
    id mtp_v_sb_ = nil;           // half2 [max_seq, Hkv, head_dim/64] when mtp_kv_bits_ < 16
    id buf_mtp_seed_hid_ = nil;   // private f32 [hidden]
    id buf_mtp_last_hid_ = nil;   // private f32 [hidden] (last target normed hidden from forward)
    id buf_mtp_verify_hid_ = nil; // private f32 [MAX_VERIFY, hidden]
    id buf_mtp_in_hid_ = nil;     // private f32 [chunk_size + 1, hidden]
    id buf_mtp_logits_ = nil;     // shared f32 [MAX_VERIFY, vocab_size] (verify batch logits)
    id buf_mtp_argmax_ = nil;     // shared uint32 [MAX_VERIFY]
    id buf_mtp_sync_ids_ = nil;   // shared int [MAX_VERIFY + 2] for single-CB deferred sync
    // GPU verify candidate compaction + GPU sampled MTP draft distributions
    static constexpr uint32_t MAX_VERIFY_CANDS = 4096u;
    id buf_verify_row_max_ = nil; // private f32 [MAX_VERIFY]
    id buf_verify_cands_ = nil;   // shared LogitCand [MAX_VERIFY, MAX_VERIFY_CANDS]
    id buf_verify_cnt_ = nil;     // shared uint32 [MAX_VERIFY]
    id buf_draft_dists_ = nil;    // shared DraftDist [MAX_VERIFY]
    // Deferred MTP sync state (merges CB #2 into next round's CB #1 -> 1 CB/round!)
    bool pending_sync_ = false;
    int  pending_replay_m_ = 0;
    bool pending_seed_first_ = false;
    int  pending_mtp_pos_ = 0;
    int  pending_feed_count_ = 0;
    int  pending_feed_off_ = 0;
    int  pending_feed_tokens_[MAX_VERIFY + 10] = {};
    // Stage 2: Arbitrary speculative tree support (up to 16 nodes, 4 active GDN fork checkpoints)
    struct TreeParams {
        uint32_t is_tree = 0;
        uint32_t n_nodes = 0;
        uint32_t mask_base_pos = 0;
        uint32_t pad0 = 0;
        uint32_t mask[16] = {};
        uint32_t depth[16] = {};
        int32_t  parent[16] = {};
        int32_t  gdn_load[16] = {};
        int32_t  gdn_save[16] = {};
    };
    bool     pending_path_noncontig_ = false;
    int      pending_kv_pre_pos_ = 0;
    uint32_t pending_path_len_ = 0;
    uint32_t pending_path_[16] = {};
    int      pending_win_tokens_[16] = {};
    TreeParams cur_tree_{};
    id buf_tree_params_        = nil; // shared 256B TreeParams buffer for pre-encoded CB #2b
    id buf_gdn_tree_wy_params_ = nil; // shared 112B GdnTreeWyParams buffer for pre-encoded CB #2 Tree-WY verify
    id buf_dag_masks_          = nil; // shared [192, 8] uint32 192-bit DAG masks for unified attention
    float ema_cb2_ms_   = 0.0f;  // live GPU ms EMA (base non-attn) for MTP tree verify
    int last_t7_m_ = 0;
    bool last_t7_tree_ = false;
    static TreeParams make_tree_params(const int* parents, int n_nodes, uint32_t mask_base_pos = 0);
    // Ping-pong MAX_VERIFY-token record buffers for Lazy Fused GDN Replay & Tree-WY Rank-L Commit
    std::vector<int> lin_layer_index_; // layer_idx -> compact linear layer index [0..num_lin_layers_-1] (or -1)
    int num_lin_layers_ = 0;
    std::vector<id> rec_qkv_[2]; // f32 [MAX_VERIFY, conv_dim] per linear layer
    std::vector<id> rec_a_[2];   // f32 [MAX_VERIFY, Hv] per linear layer
    std::vector<id> rec_b_[2];   // f32 [MAX_VERIFY, Hv] per linear layer
    id buf_rec_wy_k_[2]     = {nil, nil}; // packed private f32 [num_lin, 8, Hk, Dk] for Tree-WY m8 Rank-L commit
    id buf_rec_wy_u_[2]     = {nil, nil}; // packed private f32 [num_lin, 8, Hv, Dv] for Tree-WY m8 Rank-L commit
    id buf_rec_wy_gamma_[2] = {nil, nil}; // packed private float2 [num_lin, 8, Hv] for Tree-WY m8 Rank-L commit
    size_t rec_wy_k_stride_     = 0;
    size_t rec_wy_u_stride_     = 0;
    size_t rec_wy_gamma_stride_ = 0;
    bool rec_slot_used_wy_[2]   = {false, false};
    int rec_slot_ = 0;           // slot holding LAST recorded verify round's projections
    uint32_t gdn_sr_step_ = 0u;  // monotonic salt counter for unbiased BF16 SR WY commits

    // Lazy Chunkwise Extended-WY GDN prefill scratch (allocated on first M >= 128 prefill)
    id buf_gdn_wy_scratch_ = nil;
    uint32_t gdn_wy_cap_chunks_ = 0u;
    size_t gdn_wy_off_W_      = 0;
    size_t gdn_wy_off_Utilde_ = 0;
    size_t gdn_wy_off_M_      = 0;
    size_t gdn_wy_off_decay_  = 0;

    // Native DFlash 2 block-diffusion speculative drafter (active when --dflash <dir> is provided)
    std::unique_ptr<DFlashEngine> dflash_;
    bool dflash_loaded_ = false;
    bool df_use_1cb_ = false;    // 1-CB GPU DFlash (bounded-V_eff lm_head + GPU CandidateSelector + verify)
    uint32_t df_sel_top_k_ = 32u; // streaming LM-head top-K (32 captures 100% of bigram top-K mass!)
    int df_kv_len_ = 0;
    int df_ring_valid_from_ = 0; // lowest seq pos with valid K/V in df_k_cache_/df_v_cache_ (passed in sink_tokens under mask_mode==2)
    int df_pending_commit_ = 0;
    int df_pending_pos_ = 0;
    size_t c_attn_ = 512;
    size_t df_cap_rows_ = 0;
    std::vector<id> df_k_cache_; // private half [Hkv, sliding_window, D] per DFlash layer
    std::vector<id> df_v_cache_; // private half [Hkv, sliding_window, D] per DFlash layer
    id buf_df_capture_   = nil;  // private half [df_cap_rows_, num_targets * hidden_size]
    id buf_df_ids_       = nil;  // shared int [block_size]
    id buf_df_h_         = nil;  // private float [block_size, hidden_size]
    id buf_df_x_         = nil;  // private half [block_size, hidden_size]
    id buf_df_x2_        = nil;  // private half [block_size, hidden_size]
    id buf_df_dyn_       = nil;  // private float [block_size, 2 * kernel_size * (H / group_size)]
    id buf_df_o_         = nil;  // private float [block_size, hidden_size]
    id buf_df_q_h_       = nil;  // private half [Hq, 8, D]
    id buf_df_kn_        = nil;  // private half [Hkv, block_size, D]
    id buf_df_vn_        = nil;  // private half [Hkv, block_size, D]
    id buf_df_attn_out_  = nil;  // private half [block_size, Hq * D]
    id buf_df_topk_part_ = nil;  // private LogitCand [P, num_chunks, K]
    id buf_df_topk_out_  = nil;  // shared LogitCand [P * K]
    id buf_df_sel_h_     = nil;  // shared half [P * selector_rank]
    std::vector<float> df_mask_embed_; // Pre-gathered MASK token embedding when use_cpu_embed_ is active (-682 MiB wired RAM!)

    // 32-token Content-Addressed COW Radix KV Pool + 6-slot RAM GDN Snapshot Ring
    RadixKvPool kv_pool_;
    std::vector<uint32_t> active_kv_pages_;   // logical page -> RadixKvPool slot
    std::vector<uint32_t> synced_page_table_; // cached packed_ids synced to buf_kv_page_table_ (dirty-only updates)
    id buf_kv_page_table_ = nil;              // shared uint32 [max_pages] packed (slab<<16 | page_in_slab)
    uint64_t active_img_sig_ = 0u;
    std::vector<uint64_t> active_image_hashes_;

    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    struct RamSnapshot {
        std::vector<int> tokens;
        std::vector<uint64_t> image_hashes;
        std::vector<uint32_t> page_slots; // retained RadixKvPool page slots (refcnt++ -> 0 B KV copy!)
        uint64_t img_sig = 0u;
        int position = 0;
        int rope_delta = 0;
        int mtp_pos = 0;
        int df_kv_len = 0;
        int df_ring_valid_from = 0;
        bool has_df_ring = false;
        uint64_t df_ring_epoch = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool kv_valid = false;
        id gdn_buf = nil; // private MTLBuffer holding all linear layers' conv_state + ssm_state (+ mtp_last_hid / DFlash rings)
        id save_cb = nil; // retained async save blit CB verified before restore so failed blits invalidate the slot
    };
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0;
    uint64_t df_ring_epoch_ = 1;
    int df_ring_max_written_ = 0;

    // Throttled ANE warmup timestamp (keep_warm_bufs_ declared after ane_share_/vision_ for safe destruction order)
    std::chrono::steady_clock::time_point last_ane_warm_{};
    bool has_ane_warm_ = false;

    // Multi-round wide SuffixCache streaming + cost-calibrated adaptive DFlash throttle & live GPU EMAs
    int   df_suffix_buf_[SuffixBranch::MAX_CONT] = {};
    int   df_suffix_pos_ = 0;
    int   df_suffix_len_ = 0;
    int   df_suffix_expect_anchor_ = -1;
    float df_ema_acc_ = 0.25f;
    float df_ema_d0_hit_  = 0.65f; // online d=0 top-1 hit rate for self-calibrating OOD tree temperature
    float df_ema_d0_pred_ = 0.65f; // online d=0 raw softmax(T=0.70) top-1 predicted prob
    float df_round_ms_ = 0.0f;
    float df_m1_ms_ = 0.0f;
    float ema_df_cb1_ms_ = 0.0f;             // live GPU ms EMA of DFlash CB #1
    float ema_df_base_ms_[2] = {0.0f, 0.0f}; // live non-attention GPU ms EMA for [0]=M<=4, [1]=M=5..8
    float ema_wide_scale_ = 1.0f;            // live multiplicative calibration ratio for Wide-DAG latency
    int   df_zero_streak_ = 0;
    int   df_throttle_skip_ = 0;
    int   last_m8_chosen_ = 0;
    uint32_t last_m8_pad0_ = 1u;
    int   max_spec_tokens_ = 0; // <= 0 means unlimited
    uint64_t last_suffix_compact_epoch_ = 0u;

    // Preemptible chunked prefill cancel + Wide-DAG (M <= 192) & Patch-Suffix state
    std::function<bool()> prefill_cancel_fn_;
    bool prefill_cancelled_ = false;
    bool ane_prefill_thermal_throttled_ = false;
    int  ane_thermal_over_streak_ = 0;
    int  ane_thermal_under_streak_ = 0;
    BetaGeomHazardEstimator wide_hazard_est_{BetaGeomHazardEstimator::Config{
        /*init_fails=*/1.0f, /*init_trials=*/40.0f, /*decay=*/0.90f,
        /*min_trials=*/20.0f, /*lcb_z=*/0.40f, /*min_hazard=*/0.002f, /*max_hazard=*/0.15f
    }};
    BayesRiskM1Gate m1_gate_;
    OnlineTempCalibrator temp_cal_;
    float last_bonus_entropy_ = -1.0f;
    std::vector<int> cal_p_ids_;
    std::vector<double> cal_p_probs_;
    bool turn_boundary_pending_ = false;
    int32_t last_suffix_src_pos_ = -1;
    bool    last_suffix_from_sess_ = true;
    int     last_suffix_stale_steps_ = 0;
    int     wide_last_acc_ = 0;
    int     wide_inpaint_cooldown_ = 0;
    int     wide_miss_cooldown_ = 0;
    static constexpr uint32_t WIDE_LM_STRIPE = 64u;
    uint32_t wide_rec_cap_ = 0u;
    std::vector<id> wide_rec_qkv_; // lazy private f32 [wide_rec_cap_, lin_conv_dim_] per linear layer
    std::vector<id> wide_rec_a_;   // lazy private f32 [wide_rec_cap_, Hv] per linear layer
    std::vector<id> wide_rec_b_;   // lazy private f32 [wide_rec_cap_, Hv] per linear layer
    // Lazy Wide-DAG Tree-WY (M <= 64) buffers for FP32 MMA verify + Rank-L commit
    id buf_wide_wy_k_       = nil; // packed private f32 [num_lin, 64, Hk, Dk]
    id buf_wide_wy_u_       = nil; // packed private f32 [num_lin, 64, Hv, Dv]
    id buf_wide_wy_gamma_   = nil; // packed private float2 [num_lin, 64, Hv]
    id buf_wide_wy_scratch_ = nil; // single-layer shared scratch for W, Utilde, M, decay_init (~3.8 MiB)
    size_t wide_wy_k_stride_     = 0;
    size_t wide_wy_u_stride_     = 0;
    size_t wide_wy_gamma_stride_ = 0;
    size_t wide_wy_off_W_        = 0;
    size_t wide_wy_off_Utilde_   = 0;
    size_t wide_wy_off_M_        = 0;
    size_t wide_wy_off_dec_      = 0;
    id buf_wide_boundary_     = nil; // lazy private bf16 [8, Hv, Dv, Dk] (SubDAG-A -> SubDAG-B handoff)
    id buf_wide_logits_       = nil; // lazy shared f32 [WIDE_LM_STRIPE, vocab_size]
    id buf_wide_am_parts_     = nil; // lazy private ArgmaxOut [WIDE_LM_STRIPE, max_am_parts]
    id buf_wide_argmax_       = nil; // lazy shared uint32 [192]
    id buf_wide_row_max_      = nil; // lazy private f32 [192]
    id buf_wide_cands_        = nil; // lazy shared LogitCand [192, MAX_VERIFY_CANDS]
    id buf_wide_cnt_          = nil; // lazy shared uint32 [192]
    id buf_wide_quest_scores_ = nil; // lazy private f32 [24 * Hkv * 7, QUEST_SCORE_STRIDE]
    id buf_wide_quest_pages_  = nil; // lazy private uint32 [24 * Hkv, QUEST_MAX_ACTIVE_PAGES]
    id buf_wide_quest_counts_ = nil; // lazy private uint32 [24 * Hkv]

    // Native CoreML/IOSurface ANE MLP accelerator for prefill (+ optional single-copy hf4 weight sharing!)
    std::unique_ptr<AneMlpEngine> ane_;
    std::unique_ptr<AneShareManager> ane_share_;
    bool metal4_nax_active_ = false;       // Metal 4 mpp::tensor_ops::matmul2d backend (Apple10/M5 NAX)
    bool metal4_mpp_2pass_active_ = false; // Metal 4 2-pass Q4->FP16 + SLC-swizzled MPP GEMM (Apple7-9)
    id pso_q4_g64_to_f16_       = nil;
    id pso_q4_g64_to_f16_a16_   = nil;
    id pso_qmm_mpp_f16_         = nil;
    id pso_qmm_mpp_f16_acc_     = nil;
    id pso_qmm_mpp_f16_128_     = nil;
    id pso_qmm_mpp_f16_128_acc_ = nil;
    id pso_qmm_mpp_f16_128_out16_ = nil;
    id pso_qmm_silu_mul_f16_    = nil;
    id buf_mpp_wh_              = nil;
    id buf_mpp_up_f16_          = nil;
    uint64_t mpp_wh_cap_elems_  = 0;
    id buf_hidden_alt_     = nil; // Half-B hidden buffer for 2-half GPU || ANE pipeline
    id buf_gdn_cancel_bak_ = nil; // Lazy persistent GDN rollback buffer reused across preemptible ANE chunks

    // Async background disk checkpoint writer thread
    std::thread save_thread_;
    std::atomic<bool> save_in_flight_{false};
    std::atomic<uint64_t> save_tmp_seq_{0};

    // Native Metal Vision Tower + M-RoPE / multimodal scatter scratch (allocated lazily!)
    std::unique_ptr<QwenVisionTower> vision_;
    // Cached keep_warm() / MTLResidencySet buffer list, destroyed BEFORE ane_share_/dflash_/vision_
    std::vector<id> keep_warm_bufs_;
    std::vector<id> resident_slab_bufs_; // KV slab buffers registered with ctx_.residency_set()
    id buf_mrope_pos_ = nil;    // shared int [2 * C_attn * 3]
    id buf_vis_embeds_ = nil;   // shared float [2 * C_attn * hidden_size]
    id buf_vis_rows_ = nil;     // shared uint32 [2 * C_attn]
    // Active per-chunk multimodal bindings (non-nil only during an image chunk)
    id cur_mrope_buf_ = nil;
    size_t cur_mrope_off_ = 0;
    id cur_vis_emb_buf_ = nil;
    size_t cur_vis_emb_off_ = 0;
    id cur_vis_rows_buf_ = nil;
    size_t cur_vis_rows_off_ = 0;
    uint32_t cur_vis_count_ = 0;
    int cur_chunk_end_rope_delta_ = 0;

    // Pre-allocated GPU scratch arena (placement heap aliases mutually-disjoint Attn/GDN, MLP, and MTP scratch!)
    id scratch_heap_ = nil;
    id buf_token_ids_ = nil;
    id buf_hidden_ = nil;
    id buf_normed_ = nil;
    id buf_qkv_ = nil;
    id buf_qkv_conv_ = nil;
    id buf_z_ = nil;
    id buf_a_ = nil;
    id buf_b_ = nil;
    id buf_g_ = nil;
    id buf_beta_ = nil;
    id buf_q_ = nil;
    id buf_k_ = nil;
    id buf_v_ = nil;
    id buf_attn_out_ = nil;
    id buf_gdn_normed_ = nil;
    id buf_mlp_gate_ = nil;
    id buf_mlp_up_ = nil;
    id buf_split_o_ = nil;
    id buf_mtp_concat_ = nil;     // heap-placed private f32 [chunk_size, 2*hidden]
    id buf_mtp_emb_ = nil;        // heap-placed private f32 [chunk_size, hidden]
    id buf_split_m_ = nil;
    id buf_dummy_ = nil;        // 256B private placeholder for optional Metal buffer slots (MTL_DEBUG_LAYER=1 safe)
    id buf_quest_scores_ = nil; // private float [Hkv*7, QUEST_SCORE_STRIDE] when sparse_kv_budget_ > 0
    id buf_quest_pages_ = nil;  // private uint32 [Hkv, QUEST_MAX_ACTIVE_PAGES]
    id buf_quest_counts_ = nil; // private uint32 [Hkv]
    id buf_sk_part_ = nil; // Split-K partial buffer for decode down_proj / out_proj (640 KB, stays in L2!)
    id buf_sk_part_sq_ = nil; // Multi-TG Split-K partial sum-of-squares scratch [M * n_tiles] (~2 KiB)
    id buf_logits_ = nil;
    id buf_argmax_parts_ = nil;
    id buf_argmax_out_ = nil;

    // Cached pipelines
    bool is_apple7_ = false;
    id pso_embed_ = nil;
    id pso_qmm_q4_ = nil;
    id pso_mma_qmm8_ = nil;
    id pso_mma_qmm8_f16x_ = nil;
    id pso_mma_qmm8_f16x_a16_ = nil;
    id pso_mma_qmm8_f16x_sk_ = nil;
    id pso_mma_qmm8_f16x_sk_a16_ = nil;
    id pso_mma_sk_reduce_ = nil;
    id pso_mma_sk_reduce_norm_f16_ = nil;
    id pso_mma_sk_reduce_dual_norm_f16_ = nil;
    id pso_mma_sk_reduce_rmsnorm_mt_p1_ = nil;
    id pso_mma_sk_reduce_rmsnorm_mt_p2_ = nil;
    id pso_mma_sk_reduce_dual_norm_mt_p2_ = nil;
    id pso_mma_lmhead_max_f16x_ = nil;
    id pso_mma_lmhead_max_f16x_a16_ = nil;
    id pso_mma_lmhead_max_f16x_indexed_ = nil;
    id pso_qmv_q4_f16x_max_ = nil;
    id pso_qmv_q4_f16x_max_a16_ = nil;
    id pso_qmv_q4_f16x_indexed_max_ = nil;
    id pso_mma_qmm8_swiglu_f16_ = nil;
    id pso_mma_qmm8_swiglu_f16_a16_ = nil;
    id pso_mma_qmm16_ = nil;
    id pso_mma_qmm16_f16x_ = nil;
    id pso_mma_qmm16_f16x_a16_ = nil;
    id pso_mma_qmm24_f16x_ = nil;
    id pso_mma_qmm24_f16x_a16_ = nil;
    id pso_mma_qmm16_swiglu_f16_ = nil;
    id pso_mma_qmm16_swiglu_f16_a16_ = nil;
    id pso_mma_qmm24_swiglu_f16_ = nil;
    id pso_mma_qmm24_swiglu_f16_a16_ = nil;
    id pso_qmm_q4_tiled_ = nil;
    id pso_qmm_q4_tiled_f16x_ = nil;
    id pso_qmm_q4_tiled_f16x_a16_ = nil;
    id pso_qmm_q4_tiled_lmhead_max_f16x_ = nil;
    id pso_qmm_q4_tiled_lmhead_max_f16x_a16_ = nil;
    id pso_qmm_q4_swiglu_f16x_ = nil;
    id pso_qmm_q4_swiglu_f16x_a16_ = nil;
    id pso_qmm_q4_smalln_f16x_ = nil;
    id pso_qmm_q4_in_proj_ab16_f16x_ = nil;
    id pso_mma_in_proj_ab_f16x_ = nil;
    id pso_qmv_q4_f16x_ = nil;
    id pso_qmv_q4_f16x_a16_ = nil;
    id pso_qmv_q4_f16x_sk_ = nil;
    id pso_qmv_q4_f16x_sk_a16_ = nil;
    id pso_qmv_q4_swiglu_f16x_ = nil;
    id pso_qmv_q4_swiglu_f16x_a16_ = nil;
    // Multi-row QMV specializations (FC_COMMON_MR = 2, 3 linear/Split-K; 2, 3, 4 SwiGLU; 16B-aligned)
    id pso_qmv_q4_f16x_mr_[2] = {};        // [0]=M2, [1]=M3 (alignment-agnostic packed_uchar4)
    id pso_qmv_q4_f16x_sk_mr_[2] = {};     // [0]=M2, [1]=M3
    id pso_qmv_q4_swiglu_f16x_mr_[3] = {}; // [0]=M2, [1]=M3, [2]=M4
    id pso_mtp_embed_concat_f16_ = nil;
    id pso_rmsnorm_ = nil;
    id pso_rmsnorm_f16_ = nil;
    id pso_rmsnorm_dual_ = nil;
    id pso_swiglu_f16_ = nil;
    id pso_copy_ = nil;
    id pso_gdn_conv_qknorm_gates_pf_ = nil;
    id pso_gdn_conv_qknorm_gates_pf_f16_ = nil;
    id pso_gdn_conv_upd_ = nil;
    id pso_gdn_prework_fused_ = nil;
    id pso_gdn_prework_tree_ = nil;
    id pso_gdn_prework_replay_path_ = nil;
    id pso_gdn_prework_lazy_ = nil;
    id pso_gdn_rec_ = nil;
    id pso_gdn_rec_f16_ = nil;
    id pso_gdn_rec_tree_ = nil;
    id pso_gdn_rec_lazy_ = nil;
    id pso_gdn_rec_tree_lazy_ = nil;
    id pso_gdn_rec_tree_lazy_s1_ = nil;
    id pso_gdn_rec_tree_lazy_s2_ = nil;
    id pso_gdn_wy_chunk_factor_ = nil;
    id pso_gdn_wy_chunk_recurrence_ = nil;
    id pso_gdn_tree_wy_verify_m8_ = nil;
    id pso_gdn_tree_wy_commit_ = nil;
    id pso_gdn_tree_wy_factor_m64_ = nil;
    id pso_gdn_tree_wy_verify_m64_ = nil;
    id pso_gdn_norm_f16_ = nil;
    id pso_gdn_norm_f16_in_ = nil;
    // Unified Q-prep ([is_hier 0..1][pos_mode 0=seq,1=mrope,2=tree,3=wide])
    id pso_fa_q_prep_[2][4] = {};
    // Unified KV-prep (paged target [pos_mode 0..3], flat MTP [pos_mode 0..2])
    id pso_fa_kv_prep_paged_[4] = {};
    id pso_fa_kv_prep_mtp_[3] = {};
    id pso_scatter_embeds_ = nil;
    // Unified Hierarchical FA-2 prefill (paged target / flat MTP)
    id pso_fa_prefill_hier_paged_ = nil;
    id pso_fa_prefill_hier_mtp_ = nil;
    // Paged COW Radix KV utilities
    id pso_kv_copy_page_ = nil;
    id pso_kv_compact_paged_ = nil;
    id pso_kv_paged_transfer_ = nil;
    // Unified Quest bounds builders (paged target / flat MTP)
    id pso_quest_build_bounds_paged_ = nil;
    id pso_quest_build_bounds_flat_ = nil;
    // Unified bucket-free FlashAttention / Split-KV PSOs (function-constant specialized on D, GQA, KV_QUANT)
    id pso_unified_attn_p1_ = nil;
    id pso_unified_attn_p1_2d_ = nil;
    id pso_unified_attn_p1_2d_bq48_ = nil;
    id pso_unified_attn_p1_m1_reg_ = nil;
    // Register-direct 1Q x 4D paged FlashDecoding PSOs (D=256, 128 thr, 0 sKV, full FP32 O_acc):
    // [0]=NQ1 (M=1), [1]=NQ2 (M=2 & 2x for M=5), [2]=NQ3 (M=3..4 & 2x for M=6..8)
    id pso_unified_attn_p1_reg4d_[3] = {};
    id pso_unified_attn_p2_ = nil;
    id pso_mtp_unified_attn_p1_ = nil;
    id pso_mtp_unified_attn_p1_2d_ = nil;
    id pso_mtp_unified_attn_p1_2d_bq48_ = nil;
    id pso_mtp_unified_attn_p1_m1_reg_ = nil;
    id pso_mtp_unified_attn_p2_ = nil;
    id pso_df_unified_attn_p1_ = nil;
    id pso_df_unified_attn_p2_ = nil;
    // Quest query-aware block-sparse decode pipelines (loaded ONLY when sparse_kv_budget_ > 0)
    id pso_quest_score_pages_ = nil;
    id pso_quest_select_topk_ = nil;
    id pso_copy_hid_path_ = nil;
    id pso_argmax1_ = nil;
    id pso_argmax2_ = nil;
    id pso_logit_max2_ = nil;
    id pso_logit_compact_ = nil;
    id pso_mtp_sample_draft_ = nil;
    id pso_mtp_sample_draft_batch_ = nil;
    id pso_mtp_embed_concat_gather_f16_ = nil;
    id pso_rmsnorm_dual_scatter_f16_ = nil;
    id pso_ane_pack_ = nil;
    id pso_ane_add_ = nil;
    id pso_ane_add_norm_f16_ = nil;
    id pso_ane_prep_f16_ = nil;
    id pso_ane_transpose_pack_ = nil;
    id pso_ane_add_tiled32_ = nil;
    id pso_ane_add_rmsnorm_conv4d_buf_ = nil;
    id pso_ane_prep_buf_f16_ = nil;
    id pso_ane_pack_conv4d_buf_ = nil;
    id pso_ane_hf4_swiglu_bf16_ = nil;
    id pso_ane_hf4_swiglu_m1_ = nil;
    id pso_ane_hf4_down_sk4_bf16_ = nil;
    id pso_ane_hf4_down_m1_sk_ = nil;
    id pso_ane_hf4_tiled_gateup_ = nil;
    id pso_ane_hf4_tiled_down_ = nil;
    id pso_ane_hf4_swiglu_tiled32_ = nil;
    id pso_ane_hf4_down_tiled32_sk_ = nil;
    id pso_ane_hf4_swiglu_m16_bf16_ = nil;
    id pso_ane_hf4_down_m16_sk4_bf16_ = nil;
    id pso_ane_hf4_swiglu_m24_bf16_ = nil;
    id pso_ane_hf4_down_m24_sk4_bf16_ = nil;
    id pso_lmh_build_bitscreen_ = nil;
    id pso_bs_quant_x_ = nil;
    id pso_bs_score_b1_ = nil;
    id pso_bs_score_b2_ = nil;
    id pso_bs_score_b3_ = nil;
    id pso_bs_select_cands_ = nil;
    id pso_bs_rescore_q4_ = nil;
    // DFlash 2 block-diffusion drafter pipelines (loaded ONLY when --dflash <dir> is active)
    // Sparse MoE scratch buffers & Metal pipelines (allocated ONLY when is_moe_ == true)
    id buf_moe_router_logits_  = nil; // private float [C_attn * E]
    id buf_moe_topk_idx_       = nil; // shared uint32 [C_attn * K_top]
    id buf_moe_topk_w_         = nil; // private float [C_attn * K_top]
    id buf_moe_sh_gate_        = nil; // private float [C_attn]
    id buf_moe_sh_inter_       = nil; // private half  [C_attn * I_sh]
    id buf_moe_sh_out_         = nil; // private float [C_attn * H]
    id buf_moe_inter_          = nil; // private half  [C_attn * K_top * I_exp]
    id buf_moe_out_sorted_     = nil; // private half  [C_attn * K_top * H]
    id buf_moe_exp_offsets_    = nil; // private uint32 [E + 1]
    id buf_moe_sorted_tok_     = nil; // private uint32 [C_attn * K_top]
    id buf_moe_sorted_w_       = nil; // private float  [C_attn * K_top]
    id buf_moe_inv_perm_       = nil; // private uint32 [C_attn * K_top]
    id buf_moe_tile_meta_      = nil; // private uint2  [E + (C_attn * K_top) / 32 + 16]
    id buf_moe_indirect_args_  = nil; // private uint32 [6] (SwiGLU & Down indirect grids)
    id buf_moe_identity_slots_ = nil; // shared uint32  [E] = {0, 1, ..., E-1}
    id buf_moe_slot_idx_       = nil; // shared uint32  [C_attn * K_top] (paged decode slot map)
    id buf_moe_exp_to_slot_    = nil; // shared uint32  [E] (paged prefill wave slot map)
    std::unique_ptr<MoeExpertPager> moe_pager_;
    id paged_cb_  = nil; // active MTLCommandBuffer during SSD-paged encode_chunk
    id paged_enc_ = nil; // active MTLComputeCommandEncoder during SSD-paged encode_chunk
    id pso_moe_router_gemv_f16_   = nil;
    id pso_moe_router_gemm_f16_   = nil;
    id pso_moe_router_topk_f16_   = nil;
    id pso_moe_qmv_swiglu_f16_    = nil;
    id pso_moe_qmv_down_acc_f16_  = nil;
    id pso_moe_group_tokens_      = nil;
    id pso_moe_grouped_swiglu_f16_= nil;
    id pso_moe_grouped_down_f16_  = nil;
    id pso_moe_scatter_add_f16_   = nil;

    id pso_df_rmsnorm_f16_ = nil;
    id pso_df_sk_reduce_rmsnorm_f16_ = nil;
    id pso_df_conv_prep_f16_ = nil;
    id pso_df_conv_fin_norm_f16_ = nil;
    id pso_df_sk_reduce_conv_fin_norm_f16_ = nil;
    id pso_df_kp_conv_prep_ = nil;
    id pso_df_qkv_fused_ = nil;
    id pso_df_oproj_conv_fin_add_ = nil;
    id pso_df_sk_conv_fin_add_p1_ = nil;
    id pso_df_sk_reduce_sq_p1_ = nil;
    id pso_df_rmsnorm_apply_f16_ = nil;
    id pso_df_kv_write_ = nil;
    id pso_df_qkv_prep_ = nil;
    id pso_df_topk16_p2_ = nil;
    id pso_df_lmhead_q4_ = nil;
    id pso_df_lmhead_q4_topk16_p1_ = nil;
    id pso_df_topk16_p1_idx_ = nil;
    id pso_df_cand_select_ = nil;
    id pso_df_capture_hidden_ = nil;
    id pso_df_hidden_proj_f16_ = nil;
    id pso_df_embed_inpaint_q4_ = nil;
    // Wide-DAG (M <= 192) Heavy-Light Tree-GDN, Wide Tree Replay/Compact & Per-m_block8 Quest
    id pso_gdn_prework_tree_wide_ = nil;
    id pso_gdn_rec_tree_hl_bf16_s4_ = nil;
    id pso_gdn_rec_tree_hl_bf16_ = nil;
    id pso_gdn_prework_replay_wide_ = nil;
    id pso_kv_compact_paged_wide_ = nil;
    id pso_quest_score_pages_mblock8_ = nil;
    id pso_quest_select_topk_mblock8_ = nil;

    void encode_fa_q_prep(id enc, const TensorView& q_norm, const FullAttnParams& fp,
                          bool is_hier, uint32_t pos_mode, bool use_tree_buf = false,
                          const void* wide_rope_params = nullptr);
    void encode_fa_kv_prep(id enc, const TensorView& k_norm, const FullAttnParams& fp,
                           bool is_paged, int paged_layer_idx, id k_cache, id v_cache,
                           id k_sb, id v_sb, uint32_t pos_mode, bool use_tree_buf = false,
                           const void* wide_rope_params = nullptr);
    void encode_fa_prefill_hier(id enc, const FullAttnParams& fp, bool is_paged, int paged_layer_idx,
                                id k_cache, id v_cache, id k_sb, id v_sb);
    void encode_quest_build_bounds(id enc, const QuestParams& qp, bool is_paged,
                                   int paged_layer_idx, id k_cache, id k_sb, id k_bounds);

    id encode_draft_lm_head(id enc, uint32_t B, uint32_t& out_V, uint32_t& out_n_parts);

    static Q4Weight as_q4(const DFlashQ4Weight& w) { return Q4Weight{w.w, w.s, w.b, w.out_dim, w.in_dim}; }
    Q4Weight load_q4(const SafetensorsStore& st, const std::string& prefix);
    Q4Weight load_moe_q4(const SafetensorsStore& st, const std::string& prefix);
    void encode_moe_q4(id enc, const LayerWeights& lw, uint32_t M, const TensorView* next_norm = nullptr,
                       id dual_out_f32 = nil, size_t hid_off = 0);
    void ensure_kv_capacity(int needed);
    void shrink_kv_capacity(int target_cap);
    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs = 1u);
    void replace_resident_buffers(const std::vector<id>& old_bufs, const std::vector<id>& new_bufs);
    void sync_page_table_gpu(size_t dirty_from = 0);
    void ensure_gdn_wy_scratch(uint32_t num_chunks);
    void ensure_wide_wy_buffers();
    void encode_sk_reduce_norm_mt(id enc, id part_y_buf, id hid_buf, size_t hid_off,
                                  const TensorView& next_norm, id dual_out_f32, id out_f16_buf,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t sk);
    void prepare_kv_write(int start_pos, int n_tokens, std::vector<RadixKvPool::CowCopyOp>& out_cow_ops);
    void use_kv_slab_resources(id enc, int layer_idx, bool write) const;
    void encode_cow_page_copies(id enc, const std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void flush_cow_page_copies(std::vector<RadixKvPool::CowCopyOp>& cow_ops);
    void invalidate_ram_snapshots_from(int write_start_pos, int mtp_write_start_pos = -1);
    void collect_keep_warm_buffers();
    void encode_ane_tail_mlp(id enc, const LayerWeights& lw, id hid_buf, size_t tail_hid_off, uint32_t gm);
    void init_draft_row_map();
    void reset_draft_row_map();
    void rebuild_draft_row_map_for_vocab(uint32_t new_vbase);
    void add_draft_token(int tok);
    void maybe_widen_draft_vocab(int tok);
    void push_history_token(int tok);
    void push_history_tokens_batch(const int* tokens, size_t n, bool deduplicate_suffix = false);
    bool evict_lru_ram_snapshot_for_kv();
    void update_mtp_depth_ema(int accepted, int K);
    void encode_qmm_q4(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res);
    void encode_qmm_q4_f16x(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M, bool add_res);
    void encode_qmm_q4_f16x_and_norm(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
                                     uint32_t M, const TensorView& next_norm, id normed_buf);
    void encode_qmm_q4_f16x_and_dual_norm(id enc, const Q4Weight& w, id x_buf, size_t x_off, id y_buf, size_t y_off,
                                          uint32_t M, const TensorView& next_norm, id out_f32_buf, id out_f16_buf);
    void encode_mlp_q4(id enc, const LayerWeights& lw, uint32_t M, const TensorView* next_norm = nullptr,
                       id dual_out_f32 = nil, size_t hid_off = 0);
    void encode_layer_attn_only(id enc, int layer_idx, id hid_buf, uint32_t M, int start_pos, bool record_gdn = false, bool skip_input_norm = false);
    void encode_full_attn_layer(id enc, const LayerWeights& lw, id k_cache, id v_cache,
                                uint32_t M, int start_pos, id k_sb = nil, id v_sb = nil,
                                bool skip_input_norm = false, const TensorView* next_norm = nullptr,
                                id dual_out_f32 = nil, id k_bounds = nil, int* quest_built_pages = nullptr,
                                bool is_mtp = false, bool use_tree_buf = false, int paged_layer_idx = -1);
    void encode_unified_attn(id enc, id q_buf, id k_cache, id v_cache, id k_sb, id v_sb,
                             id z_gate, id out_buf, uint32_t Q_batch, int start_pos, uint32_t kv_len,
                             bool is_mtp = false, bool is_tree = false, bool use_tree_buf = false,
                             bool use_quest = false, uint32_t quest_budget_pages = 0u,
                             uint32_t win_sink = 0u, uint32_t win_size = 0u, bool out_f16 = true,
                             int paged_layer_idx = -1);
    struct DraftSampleSpec {
        float temp = 0.0f;
        uint64_t seed = 0;
        id dist_buf = nil;
        size_t dist_off = 0;
        int top_k = 0;
        float top_p = 1.0f;
    };

    void encode_chunk(id enc, int M, int start_pos, bool compute_logits, bool compute_argmax,
                      bool verify_all_logits = false, bool record_gdn = false, float compact_margin = 0.0f,
                      bool use_tree_buf = false, int df_cap_src_row = -1, int df_cap_n_rows = 0,
                      float repeat_penalty = 1.0f);
    void encode_final_norm_and_mtp(id enc, id hid_buf, id tok_buf, size_t tok_off, uint32_t M, int start_pos,
                                   bool compute_logits, bool compute_argmax);
    void forward_ane_chunk(const int* tokens, int n_chunk, bool is_last, bool compute_argmax,
                           const int* pos3d = nullptr, const float* const* vis_ptrs = nullptr,
                           int df_capture_from_pos = INT_MAX, const int* prev_pos3d = nullptr,
                           bool allow_mid_chunk_cancel = true, int end_rope_delta = INT_MIN);
    void encode_dflash_capture(id enc, id src_hid_buf, int src_row_off, int dst_row_off, int n_rows, int slot_idx);
    void encode_dflash_context_commit(id enc, int cap_row_off, int n_rows, int pos_start,
                                      int rope_offset_override = INT_MIN);
    void encode_dflash_context_commit_mrope(id enc, int cap_row_off, int n_rows, int pos_start,
                                            const int* pos3d_cap, int end_rope_delta);
    void encode_dflash_draft_step(id enc, int start_pos, const DFlashInpaintArgs* inpaint = nullptr);
    void begin_decode_turn_if_needed();
    void forward_dflash_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void ensure_wide_dag_buffers(uint32_t cap_m, bool need_cands, bool need_boundary, bool need_logits = true);
    void encode_wide_dag_attn_gdn_subdag(id enc, int layer_idx, id hid_buf, const WideDag& dag,
                                         const HlDfsPlan& hl_plan, uint32_t node_start, uint32_t node_count,
                                         int pre_pos, uint32_t sub_min_q, uint32_t sub_max_kv, bool skip_input_norm);
    void encode_wide_dag_lmhead_verify(id enc, id hid_buf_a, uint32_t mA, id hid_buf_b, uint32_t mB,
                                       bool is_greedy, float compact_margin, float repeat_penalty = 1.0f);
    bool try_forward_wide_dag(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats,
                              SuffixResult* out_sr = nullptr);
    void encode_mtp_kv_prime(id enc, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M, int start_pos);
    void encode_mtp_steps(id enc, id tok_buf, size_t tok_off, id hid_buf, size_t hid_off, int M, int start_pos,
                          bool compute_argmax_last, id argmax_dst_buf = nil, size_t argmax_dst_off = 0,
                          const DraftSampleSpec* sample_spec = nullptr);
    void encode_mtp_tree_expand(id enc, const int* parents, int n_nodes, int pre_draft_mtp_pos,
                                bool is_greedy, float draft_temp, int top_k, float top_p,
                                uint64_t seed_base, const int* prefilled_mask = nullptr,
                                int start_depth = 1, int max_expand_depth = 16,
                                int init_kv_cursor = 0, const int* init_kv_slot = nullptr,
                                const uint32_t* init_kv_mask = nullptr, bool need_greedy_dist = false,
                                const int* init_hid_alias = nullptr);
    void forward_mtp_tree_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void forward_pld_only_impl(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats);
    void encode_gdn_replay_compute(id enc, int accepted_plus_one, const uint32_t* path = nullptr);
    void encode_kv_compact_path(id enc, int pre_pos, const uint32_t* path, int len);
    void flush_pending_mtp();
};

} // namespace mi
