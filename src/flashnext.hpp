#pragma once

#include "ane_builder.hpp"
#include "ane_mlp.hpp"
#include "gguf_loader.hpp"
#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "model.hpp"
#include "safetensors.hpp"
#include "ssd_moe_arena.hpp"
#include "suffix_cache.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace mi {

// Native Apple Silicon engine for Qwen3.8-Flash-Next (general.architecture = "qwen4exp"):
//   - Direct zero-copy GGUF execution (no dense.bin or 40 GB .experts duplicate needed)
//   - Supports all 17 GGML quant formats (GSQ-RCO IQ3_XXS/Q2_0/IQ2_XS/IQ3_S & Unsloth UD packs)
//   - Automatic resident zero-copy mmap mode (when shard 1 fits Metal working set, e.g. IQ3_XXS on 64 GB Mac)
//     with automatic fallback to wired Clock-LFU streaming arena + 12-thread concurrent NVMe pread
//   - Load-time Q8_0 compression of BF16 mHC hyper-connections & routers (~650 MB/tok saved)
//   - Direct F_NOCACHE shard-2 PLE n-gram reader with 131K-entry in-RAM row cache + parallel pread
//   - Native batched window M = 1..8 (decode, batched prefill, and DFlash2 speculative verify)
class FlashNextModel : public Model {
public:
    FlashNextModel(MetalContext& ctx,
                   const std::string& model_spec,
                   int max_seq_len = 16384,
                   const std::string& dflash_path = "",
                   double expert_cache_gb = -1.0,
                   bool enable_pld = true,
                   const std::string& mtp_path = "auto",
                   int mtp_depth = 0,
                   const std::string& ane_models_dir = "auto");
    ~FlashNextModel() override;

    const ModelInfo& info() const override { return info_; }
    void reset() override;
    int position() const override { return pos_; }

    const float* forward(const int* tokens, int n_tokens, int* out_argmax = nullptr, StepStats* stats = nullptr) override;
    int forward_greedy(int token, StepStats* stats = nullptr) override;

    bool has_dflash() const override { return df2_loaded_; }
    bool has_native_mtp() const { return mtp_loaded_; }
    bool has_ane() const { return ane_ && ane_->ready(); }
    bool has_mtp() const override { return df2_loaded_ || mtp_loaded_ || enable_pld_; }
    int mtp_depth() const override {
        return df2_loaded_ ? df2_spec_len_ : (mtp_loaded_ ? mtp_depth_ : (enable_pld_ ? (MAX_WIN - 1) : 0));
    }
    void set_max_spec_tokens(int max_tokens) override { max_spec_tokens_ = max_tokens; }
    void forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;
    bool supports_mtp_sampled() const override { return df2_loaded_ || mtp_loaded_ || enable_pld_; }
    void forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats = nullptr) override;

    void set_prefill_cancel_check(std::function<bool()> fn) override { cancel_check_ = std::move(fn); }
    bool was_prefill_cancelled() const override { return prefill_cancelled_; }
    void add_suffix_corpus(const int* tokens, int n_tokens) override { suffix_cache_.add_repo_doc(tokens, n_tokens); }

    // Prefix & multi-turn state caching (MICACHE3 disk cache + sub-ms GPU blit RAM snapshot ring)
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

    // Exposed static helpers for unit tests (exact Qwen4Exp PLE n-gram hash)
    static void compute_ngram_rows(const int32_t* tokens, const int32_t* prev2, int n_tokens,
                                   const uint64_t mult[3], const uint64_t vocab[16],
                                   const uint64_t offset[16], int32_t eos_id, uint32_t* out_rows16);

    struct DFlash2State; // opaque native DF2P block drafter state
    struct MtpState;     // opaque native qwen4exp GGUF MTP block drafter state

    uint64_t stream_hits() const { return (mlx_ssd_moe_ && mlx_ssd_arena_) ? mlx_ssd_arena_->hits() : stream_hits_; }
    uint64_t stream_misses() const { return (mlx_ssd_moe_ && mlx_ssd_arena_) ? mlx_ssd_arena_->misses() : stream_misses_; }
    bool mlx_ssd_active() const { return mlx_ssd_moe_ && mlx_ssd_arena_ && mlx_ssd_arena_->active(); }

private:
    struct MmapChunk {
        uint64_t base = 0;
        uint64_t len = 0;
        id buf = nil; // id<MTLBuffer>
    };

    struct TensorRef {
        id buf = nil;         // id<MTLBuffer> (non-owning pointer into mmap_chunks_, dense_buf_, q8_buf_, or st_store_)
        uint64_t offset = 0;  // byte offset inside buf
        uint64_t bytes = 0;
        uint32_t ggml_type = 0;
        uint32_t rows = 0;
        uint32_t cols = 0;
        uint32_t row_bytes = 0;
        uint64_t file_offset = 0; // original byte offset in shard 0 (for CPU embed or streaming pread)
        // Optional MLX Affine quantization (2/3/4/5/6/8-bit, group_size 32/64/128, BF16/F16 scales & biases)
        id scales_buf = nil;
        uint64_t scales_off = 0;
        id biases_buf = nil;
        uint64_t biases_off = 0;
        uint32_t mlx_bits = 0;
        uint32_t mlx_group = 64;
        uint32_t mlx_sb_f16 = 0;
        uint32_t sb_row_bytes = 0;
        uint64_t sb_exp_stride = 0;
        bool is_mlx() const { return mlx_bits != 0u; }
    };

    struct LayerWeights {
        bool is_qsa = false;
        int sub_idx = 0; // 0..35 for GDN, 0..11 for QSA

        // mHC attention read
        TensorRef hc_attn_norm;
        TensorRef hc_attn_down;
        TensorRef hc_attn_up;
        TensorRef hc_attn_inject;

        // GDN weights
        TensorRef attn_qkv;
        TensorRef attn_gate;
        TensorRef ssm_alpha;
        TensorRef ssm_beta;
        TensorRef ssm_conv1d;
        TensorRef ssm_dt_bias;
        TensorRef ssm_a;
        TensorRef ssm_norm;
        TensorRef ssm_out;

        // QSA weights
        TensorRef attn_q;
        TensorRef attn_k;
        TensorRef attn_v;
        TensorRef idx_q_proj;
        TensorRef idx_k_proj;
        TensorRef attn_q_norm;
        TensorRef attn_k_norm;
        TensorRef idx_q_norm;
        TensorRef idx_k_norm;
        TensorRef attn_output;

        // mHC FFN read
        TensorRef hc_ffn_norm;
        TensorRef hc_ffn_down;
        TensorRef hc_ffn_up;
        TensorRef hc_ffn_inject;

        // MoE router + shared expert
        TensorRef router_w;
        TensorRef shexp_gate_inp;
        TensorRef shexp_gate;
        TensorRef shexp_up;
        TensorRef shexp_down;

        // Routed experts (512 experts)
        uint32_t exp_gu_type = 0;
        uint32_t exp_dn_type = 0;
        uint32_t exp_gu_row_bytes = 0;
        uint32_t exp_dn_row_bytes = 0;
        uint64_t exp_gu_stride = 0;
        uint64_t exp_dn_stride = 0;
        // Direct mmap binding (resident mode): all 3 expert tensors rebased into one overlapping MmapChunk
        id exp_chunk_buf = nil;
        uint64_t exp_chunk_base_off = 0;
        uint64_t exp_gate_rel = 0;
        uint64_t exp_up_rel = 0;
        uint64_t exp_down_rel = 0;
        // Raw file offsets in shard 0 (streaming mode)
        uint64_t exp_gate_file_off = 0;
        uint64_t exp_up_file_off = 0;
        uint64_t exp_down_file_off = 0;
        int arena_cls = -1;
        // Native MLX/HF 3D MoE weights (zero-copy mmap via g4_mlx_moe / g4_m4_moe)
        bool use_g4_moe = false;
        TensorRef exp_gate_ref;
        TensorRef exp_up_ref;
        TensorRef exp_down_ref;
    };

    // Streaming arena (used only when streaming_ == true)
    struct ArenaSlot {
        int layer = -1;
        int expert = -1;
        uint64_t last_use = 0;
        uint32_t freq = 0;
        uint32_t smap_val = 0; // (chunk << 28) | page16k
        uint8_t* ptr = nullptr;
    };

    struct ArenaClass {
        uint64_t slot_bytes = 0;
        std::vector<ArenaSlot> slots;
        uint32_t clock_hand = 0;
    };

    struct ReadTask {
        uint8_t* dst = nullptr;
        uint64_t off = 0;
        size_t len = 0;
    };

    // PLE table (shard 2) with F_NOCACHE direct pread + 4-way set-associative in-RAM cache
    struct PleCacheSet {
        uint32_t key[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        uint8_t  raw[4][180]; // up to Q8_0 (170B) / IQ4_NL (90B)
        uint8_t  rr = 0;
    };

    void load_weights_resident(const GgufModelMeta& meta);
    void load_weights_streaming(const GgufModelMeta& meta, double cache_gb, const std::string& model_spec);
    void load_mlx_safetensors(const std::string& dir, std::string& display_name,
                              std::vector<int>& eos_ids, uint64_t& total_weight_bytes,
                              double expert_cache_gb, const std::string& mtp_path, int req_mtp_depth);
    void dequant_tensor_row(const TensorRef& t, uint32_t row, float* out_f32) const;
    struct G4MoeCmd {
        id cb = nil;
        id enc = nil;
    };
    void encode_g4_moe_window(G4MoeCmd& cmd, int layer_idx, const LayerWeights& lw, int ntok, bool concurrent);
    void encode_g4_moe_pf(G4MoeCmd& cmd, int layer_idx, const LayerWeights& lw, int ntok,
                          id xh_ready_buf = nil);
    size_t warm_profile_experts(const std::string& model_spec);
    void build_q8_hc_and_routers(const GgufModelMeta& meta);
    void init_ple_reader(const GgufModelMeta& meta);
    void init_dflash2(const std::string& dflash_path, const std::string& model_spec);
    void init_mtp(const GgufModelMeta& meta, const std::string& mtp_path, const std::string& model_spec, int mtp_depth);
    void init_ane(const std::string& ane_models_dir, const std::string& model_spec);
    void alloc_runtime_buffers();
    void build_rope_table();

    std::pair<id, uint64_t> bind_mmap_range(uint64_t file_off, uint64_t span) const;
    TensorRef make_tensor_ref(const GgufTensorEntry& e, bool from_dense_buf = false) const;

    // Parallel NVMe I/O worker pool (shared by PLE reads & streaming expert misses)
    void init_io_pool(int n_threads);
    void stop_io_pool();
    void parallel_for_io(int count, const std::function<void(int)>& fn);

    // PLE host helpers
    void gather_ple_rows_with_prev(const int* tokens, int ntok, const int32_t prev2[2], float* out_emb,
                                   int start_t = 0, const int* tree_parent = nullptr);
    void gather_ple_rows(const int* tokens, int ntok, float* out_emb, int start_t = 0, const int* tree_parent = nullptr);
    void commit_ple_history(int n_commit, const int* tokens, id normw_buf = nil, const int* node_map = nullptr);

    // Streaming arena helpers
    std::vector<ReadTask> plan_layer_experts_resident(int layer, const int* plan_host);
    void fault_in_layer_experts(const std::vector<ReadTask>& tasks);
    void ensure_layer_experts_resident(int layer, const int* plan_host);

    // Deferred GDN prefix fold (commits previous speculative round's n_keep tokens with 0 extra CBs!)
    void encode_pending_fold(id enc);
    void flush_pending_fold();

    // State snapshot & MICACHE3 helpers
    struct RamSnapshot {
        std::vector<int> tokens;
        int position = 0;
        int32_t ple_prev[2] = {-1, -1};
        bool has_ple = false;
        bool has_df2 = false;
        int df2_layers = 0;
        int df2_rows = 0;
        int df2_floor = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        id state_buf = nil; // private GPU buffer holding compact GDN + QSA + PLE + DF2 state
        id save_cb = nil;   // async commit CB so restore checks completion & error
        bool valid = false;
    };
    static constexpr size_t MAX_RAM_SNAPSHOTS = 4;

    void flush_state_for_snapshot();
    size_t compute_state_blob_bytes(int snap_pos, bool include_ple, bool include_df2,
                                    int df2_layers, int df2_rows) const;
    size_t encode_state_blit(id blit, id flat_buf, size_t base_off, int snap_pos,
                             bool include_ple, bool include_df2, int df2_layers, int df2_rows, bool to_flat);
    void finalize_restored_host_state(const std::vector<int>& restored_tokens,
                                      int32_t ple0, int32_t ple1, bool restored_df2, int df2_floor);

    // Native Flash-Next DFlash2 (DF2P) context & draft passes
    struct Df2DraftOut {
        int   tok[8]  = {}; // Primary chain
        float prob[8] = {};
        int   alt2[8] = {}; // Runner-up at each primary step
        float p2[8]   = {};
        int   alt3[8] = {}; // 3rd-best at each primary step
        float p3[8]   = {};
        int   b1[8]   = {}; // Conditioned secondary chain starting from alt2[0]
        float pb1[8]  = {};
    };
    void df2_context(id taps_buf, uint64_t taps_off, int n, int pos0);
    void df2_draft(int n_new, int pos0, int anchor_tok, Df2DraftOut& out,
                   bool overlap_anchor_ple = false);
    // Native qwen4exp GGUF MTP block catch-up & chained drafter
    bool mtp_active() const { return mtp_loaded_ && !df2_loaded_; }
    void encode_mtp_fuse_eh(id enc, id tok_emb_buf, uint64_t tok_emb_off,
                            id h_buf, uint64_t h_off, id dst_R_buf, uint64_t dst_R_off,
                            int sub, bool concurrent);
    void mtp_encode_block(id enc, int ntok, int pos0, bool need_logits, bool need_argmax, bool concurrent = false);
    void mtp_catchup(const int* toks, int n, int pos0, const float* tgt_h_rows, bool use_pending_first);
    void mtp_draft(int anchor_tok, int cap, int* out_toks, float* out_probs, int& out_n);
    void alloc_tree_scratch();
    void plan_spec_window(int anchor_token, int cap, int* out_toks, int* out_parent, int& out_M,
                          bool& out_is_tree, bool& out_used_pld, bool& out_row0_prefetched, SuffixResult& out_sr);

    // Core GPU forward pass for window M = 1..8 tokens (linear or multi-branch tree when tree_parent != nullptr)
    // commit_n: 0 = verify only (no state commit), M = commit all M tokens
    void run_window(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                    bool head_last_only, int commit_n, bool capture_taps, bool save_gdn_qsa,
                    StepStats* stats, bool row0_prefetched = false, bool commit_df2_ctx = false,
                    const int* tree_parent = nullptr);
    // Fast chunked prefill pass for PF = 9..512 tokens (Metal 4 MPP GEMM + grouped MoE prefill)
    void alloc_prefill_scratch(int need_ntok);
    void run_prefill_chunk(const int* tokens, int ntok, bool need_logits, bool need_argmax,
                           bool capture_taps, StepStats* stats, int df2_ctx_min_pos = -1,
                           bool ple_preloaded = false, const int* next_ple_tokens = nullptr,
                           int next_ple_ntok = 0, bool* out_next_ple_ready = nullptr);
    void encode_gr_read(id enc, const TensorRef& norm, const TensorRef& down, const TensorRef& up,
                        const TensorRef* inj_w, bool apply_prev, id out_buf, int ntok, bool has_inj,
                        bool concurrent = false, bool fused_moe_combine = false);
    bool encode_gr_read_pf(id enc, const TensorRef& norm, const TensorRef& down, const TensorRef& up,
                           const TensorRef* inj_w, bool apply_prev, id out_buf, int ntok, bool has_inj,
                           id out_f16_buf = nil, bool skip_f32_out = false);
    void encode_gemv(id enc, const TensorRef& w, id x_buf, uint64_t x_off, id y_buf, uint64_t y_off,
                     int ntok, bool use_nr1 = false);
    void encode_gemm_pf(id enc, const TensorRef& w, id x_buf, uint64_t x_off, id y_buf, uint64_t y_off,
                        int ntok, id xh_ready_buf = nil, bool out_f16 = false);

    MetalContext& ctx_;
    ModelInfo info_;

    // Architecture geometry (Flash-Next defaults, loaded from GGUF metadata)
    int n_embd_ = 2560;
    int n_layers_ = 48;
    int qsa_interval_ = 4;
    int n_qsa_ = 12;
    int n_gdn_ = 36;
    int vocab_size_ = 248320;
    int hc_ = 4;
    int hc_lr_ = 320;
    int n_ff_ = 640;
    int n_expert_ = 512;
    int topk_ = 10;
    int n_head_ = 24;
    int n_head_kv_ = 2;
    int head_dim_ = 256;
    int rope_dim_ = 64;
    double rope_freq_base_ = 10000000.0;
    float rms_eps_ = 1e-6f;
    int ssm_state_size_ = 128;
    int ssm_k_heads_ = 16;
    int ssm_v_heads_ = 48;
    int max_seq_len_ = 16384;
    int pos_ = 0;
    int gdn_hp_ = 0; // GDN conv history ping-pong parity (0 or 1)
    bool gdn_bf16_ = true; // Store 36-layer GDN state as BF16 (56.6 MB vs 113.2 MB, FP32 inner math; opt-out RAWMETAL_FNX_GDN_FP32=1)
    bool hc_q8_ = false; // Native BF16 mHC + simdgroup MMA is faster than Q8_0, saves 740 MB RAM, and is bit-exact!

    // Shard 0 raw file + mmap
    int shard0_fd_ = -1;
    void* shard0_mmap_ = nullptr;
    size_t shard0_mmap_len_ = 0;
    std::vector<MmapChunk> mmap_chunks_;

    // Streaming mode state
    bool streaming_ = false;
    id dense_buf_ = nil;
    std::unordered_map<std::string, uint64_t> dense_offs_;
    std::vector<id> arena_chunks_;
    std::vector<void*> arena_ptrs_;
    std::vector<size_t> arena_sizes_;
    std::vector<ArenaClass> arena_classes_;
    std::vector<int32_t> expert_slot_; // [n_layers * 512], -1 if not resident
    id buf_smap_ = nil;                // shared uint32[n_layers * 512]
    uint64_t arena_tick_ = 0;
    uint64_t stream_hits_ = 0;
    uint64_t stream_misses_ = 0;

    // Load-time Q8_0 compressed buffer for BF16 hyper-connections & routers
    id q8_buf_ = nil;

    // Global & per-layer weights
    TensorRef tok_embd_;
    TensorRef out_hc_norm_, out_hc_down_, out_hc_up_;
    TensorRef lm_head_;
    std::vector<LayerWeights> layers_;

    // PLE state (shard 2 or direct-disk MLX ngram safetensors shards)
    struct MlxPleHeadFile {
        int fd_w = -1, fd_s = -1, fd_b = -1;
        const uint8_t* ptr_w = nullptr;
        const uint8_t* ptr_s = nullptr;
        const uint8_t* ptr_b = nullptr;
        uint64_t off_w = 0, off_s = 0, off_b = 0;
        uint32_t w_row_bytes = 0, sb_row_bytes = 0;
        uint32_t bits = 0, group_size = 64, sb_is_f16 = 0;
        uint32_t ggml_type = 0;
        bool is_mlx = false;
    };
    struct MlxPleShard {
        uint64_t row_start = 0;
        uint64_t row_end = 0;
        MlxPleHeadFile hf;
    };
    bool is_mlx_safetensors_ = false;
    bool gdn_grouped_v_ = false;
    SafetensorsStore st_store_;
    id mlx_f32_norms_buf_ = nil;
    id buf_g4_moe_plan_ = nil;
    id buf_dummy_f32_ = nil;
    bool ple_is_mlx_ = false;
    bool ple_is_mlx_sharded_ = false;
    bool ple_all_mmapped_ = false;
    std::vector<int> ple_shard_fds_;
    std::vector<std::pair<void*, size_t>> ple_mmaps_;
    MlxPleHeadFile ple_mlx_heads_[16];
    std::vector<MlxPleShard> ple_mlx_shards_;
    float ple_weight_scale_ = 1.0f;
    bool ple_on_ = false;
    int ple_fd_ = -1;
    const uint8_t* ple_mmap_base_ = nullptr;
    size_t ple_mmap_size_ = 0;
    uint64_t ple_data_off_ = 0;
    uint32_t ple_type_ = 0;
    int ple_head_dim_ = 160;
    uint32_t ple_row_bytes_ = 90;
    uint64_t ple_mult_[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
    uint64_t ple_vocab_[16] = {};
    uint64_t ple_offset_[16] = {};
    int32_t ple_eos_id_ = 248044;
    int32_t ple_prev_[2] = {-1, -1}; // oldest first
    TensorRef ple_key_, ple_value_, ple_norm_key_, ple_norm_query_, ple_norm_conv_, ple_conv1d_;
    id ple_conv1d_f16_buf_ = nil; // if converted from F32/BF16
    std::vector<PleCacheSet> ple_cache_;
    std::atomic<uint64_t> ple_cache_hits_{0};
    std::atomic<uint64_t> ple_cache_misses_{0};

    // Persistent KV / GDN / PLE / RoPE state buffers
    id buf_rope_cs_ = nil;            // float2[max_seq_len * 32]
    std::vector<id> buf_gdn_state_;   // [36] float[128 * 48 * 128]
    std::vector<id> buf_gdn_hist_[2]; // [2][36] float[10240 * 3]
    std::vector<id> buf_qsa_kq_;      // [12] int8[max_seq_len * 2 * 256]
    std::vector<id> buf_qsa_vq_;      // [12] int8[max_seq_len * 2 * 256]
    std::vector<id> buf_qsa_ksc_;     // [12] half[max_seq_len * 2 * 4]
    std::vector<id> buf_qsa_vsc_;     // [12] half[max_seq_len * 2 * 4]
    std::vector<id> buf_qsa_tail_;    // [12] float[4 * 128]
    std::vector<id> buf_qsa_dead_;    // [12] float[128]
    std::vector<id> buf_qsa_pooled_;  // [12] float[(max_seq_len / 4 + 2) * 128]
    id buf_ple_hist_ = nil;           // shared float[9 * 10240]

    // Per-window scratch buffers (MAX_WIN = 8)
    static constexpr int MAX_WIN    = 8;
    static constexpr int MAX_PF     = 4096;
    static constexpr int PF_QSA_SUB = 64;

    // Lazily allocated size-adaptive chunked prefill scratch (cap grows 32 -> 64 -> 128 -> 256 -> 512)
    struct PrefillScratch {
        int cap = 0;
        id wh = nil, xh = nil; // reusable FP16 dequant weight & activation buffers for Metal 4 MPP matmul2d
        id R = nil, xn = nil, xnh = nil, lo = nil, up = nil;
        id inj[2] = {nil, nil};
        id x_attn = nil, x_ffn = nil, bo = nil;
        id qkv = nil, z = nil, alpha = nil, beta = nil, gdn_y = nil;
        id qfull = nil, kcur = nil, vcur = nil, iqr = nil, ikr = nil;
        id qcur = nil, qidx = nil, qsa_scores = nil, qsa_ids = nil, qsa_part = nil, qsa_y = nil;
        id rt_logits = nil, rt_ids = nil, rt_wts = nil, moe_plan = nil, moe_h = nil, moe_ye = nil;
        id sh_gate = nil, sh_up = nil, sh_h = nil, sh_y = nil, sh_sg = nil;
        id ple_emb = nil, ple_emb_bg = nil, ple_pkey = nil, ple_pval = nil, ple_kn = nil, ple_qn = nil, ple_gated = nil, ple_normw = nil;
        id taps = nil;
    };
    PrefillScratch pf_;
    bool m4_loaded_ = false;
    id buf_R_ = nil;          // shared float[MAX_WIN * 4 * 2560]
    id buf_xn_ = nil;         // private float[MAX_WIN * 4 * 2560]
    id buf_xnh_ = nil;        // shared half[MAX_WIN * 4 * 2560] (for zero-barrier MMA gr_down)
    id buf_lo_ = nil;         // private float[MAX_WIN * 320]
    id buf_up_ = nil;         // private float[MAX_WIN * HCD] (universal gr_read fallback for Q5_K/Q4_K/etc.)
    id buf_inj_[2] = {nil, nil}; // private float[MAX_WIN * 4]
    int cur_inj_ = 0;
    id buf_x_attn_ = nil;     // private float[MAX_WIN * 2560]
    id buf_x_ffn_ = nil;      // private float[MAX_WIN * 2560]
    id buf_bo_ = nil;         // private float[MAX_WIN * 2560]
    id buf_qkv_ = nil;        // private float[MAX_WIN * 10240]
    id buf_z_ = nil;          // private float[MAX_WIN * 6144]
    id buf_alpha_ = nil;      // private float[MAX_WIN * 48]
    id buf_beta_ = nil;       // private float[MAX_WIN * 48]
    id buf_gdn_y_ = nil;      // private float[MAX_WIN * 6144]
    id buf_qfull_ = nil;      // private float[MAX_WIN * 12288]
    id buf_kcur_ = nil;       // private float[MAX_WIN * 512]
    id buf_vcur_ = nil;       // private float[MAX_WIN * 512]
    id buf_iqr_ = nil;        // private float[MAX_WIN * 512]
    id buf_ikr_ = nil;        // private float[MAX_WIN * 128]
    id buf_qcur_ = nil;       // private float[MAX_WIN * 24 * 256]
    id buf_qidx_ = nil;       // private float[MAX_WIN * 4 * 128]
    id buf_qsa_scores_ = nil; // private float[MAX_WIN * (max_seq_len / 4 + 2)]
    id buf_qsa_ids_ = nil;    // private int32[MAX_WIN * 2051]
    id buf_qsa_part_ = nil;   // private float[MAX_WIN * 33 * 24 * 258]
    id buf_qsa_y_ = nil;      // private float[MAX_WIN * 6144]
    id buf_rt_logits_ = nil;  // private float[MAX_WIN * 512]
    id buf_rt_ids_ = nil;     // shared int32[MAX_WIN * 10]
    id buf_rt_wts_ = nil;     // private float[MAX_WIN * 10]
    id buf_moe_plan_ = nil;   // shared int32[768]
    id buf_moe_h_ = nil;      // private float[MAX_WIN * 10 * 640]
    id buf_moe_ye_ = nil;     // private float[MAX_WIN * 10 * 2560]
    id buf_sh_gate_ = nil;    // private float[MAX_WIN * 640]
    id buf_sh_up_ = nil;      // private float[MAX_WIN * 640]
    id buf_sh_h_ = nil;       // private float[MAX_WIN * 640]
    id buf_sh_y_ = nil;       // private float[MAX_WIN * 2560]
    id buf_sh_sg_ = nil;      // private float[MAX_WIN]
    id buf_ple_emb_ = nil;    // shared float[MAX_WIN * 2560]
    id buf_ple_pkey_ = nil;   // private float[MAX_WIN * 10240]
    id buf_ple_pval_ = nil;   // private float[MAX_WIN * 2560]
    id buf_ple_kn_ = nil;     // private float[MAX_WIN * 10240]
    id buf_ple_qn_ = nil;     // private float[MAX_WIN * 10240]
    id buf_ple_gated_ = nil;  // private float[MAX_WIN * 10240]
    id buf_ple_normw_ = nil;  // shared float[MAX_WIN * 10240]
    id buf_logits_ = nil;     // shared float[MAX_WIN * vocab_size]
    id buf_argmax_v_ = nil;   // private float[MAX_WIN * 128]
    id buf_argmax_i_ = nil;   // private uint32[MAX_WIN * 128]
    id buf_argmax_out_ = nil; // shared int32[MAX_WIN]

    // Per-layer GDN verify fold buffers (~18.9 MB total) + QSA tail rollback (~48 KB) + DFlash2 taps (400 KB)
    id buf_gdn_qkvL_ = nil;        // private float[36 * MAX_WIN * 10240]
    id buf_gdn_alL_ = nil;         // private float[36 * MAX_WIN * 48]
    id buf_gdn_beL_ = nil;         // private float[36 * MAX_WIN * 48]
    id buf_gdn_zL_ = nil;          // private float[36 * MAX_WIN * 6144]
    id buf_qsa_ikr_save_ = nil;    // shared float[12 * MAX_WIN * 128]
    std::vector<float> qsa_tail_snap_; // host snapshot [12 * 4 * 128] for exact QSA rollback
    id buf_taps_ = nil;            // shared float[MAX_WIN * 5 * 2560]
    int tap_slot_[64] = {};        // layer -> tap index 0..4, or -1
    int pend_fold_n_ = 0;          // pending GDN prefix-fold tokens from previous speculative verify
    uint32_t pend_fold_map_ = 0x76543210u; // packed 4-bit winning node indices for tree GDN fold
    int pend_qsa_n_ = 0;           // pending QSA tree KV compact + indexer commit count
    int pend_qsa_old_pos_ = 0;     // old_pos of pending QSA tree commit
    uint32_t pend_qsa_map_ = 0x76543210u;  // packed 4-bit winning node indices for QSA tree commit
    id buf_gdn_fork_st_ = nil;     // lazy 4-slot single-layer GDN fork state (~6.0 MiB BF16)
    id buf_gdn_fork_hst_ = nil;    // lazy 4-slot per-TG GDN conv history (~0.88 MiB)
    id buf_qsa_tree_pooled_ = nil; // lazy 4 KB per-node sparse QSA tree pooled keys
    int df2_pend_taps_ = 0;        // pending un-fed DFlash2 tap rows in buf_taps_[0..n-1]
    int df2_pend_pos0_ = 0;        // starting position of df2_pend_taps_
    id residency_set_ = nil;       // optional macOS 15+ id<MTLResidencySet> for zero-copy mmap & runtime buffers
    float df2_conf_ = 0.50f;       // cumulative probability cutoff when RAWMETAL_FNX_DF2_CONF is explicitly set
    bool df2_conf_override_ = false;
    bool tree_enabled_ = true;     // BTV tree DFlash2 & multi-branch PLD verify (opt-out RAWMETAL_FNX_NO_TREE=1)
    double verify_ema_ms_[9] = {0.0, 28.6, 44.5, 54.0, 61.5, 68.5, 74.0, 85.0, 89.0};
    double draft_ema_ms_ = 4.5;
    double df2_cal_scale_ = 1.00;  // online empirical acceptance/predicted calibration around positional curve
    double last_pred_eacc_ = 0.0;  // predicted E[acc] of last DFlash2 round for online calibration update

    // Parallel NVMe I/O thread pool
    std::vector<std::thread> io_workers_;
    std::mutex io_mtx_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    bool io_stop_ = false;
    uint64_t io_gen_ = 0;
    int io_total_ = 0;
    std::atomic<int> io_next_{0};
    int io_finished_ = 0;
    const std::function<void(int)>* io_fn_ = nullptr;

    // Cancellation, Prompt-Lookup (SuffixCache), & DFlash2 speculative state
    std::function<bool()> cancel_check_;
    bool prefill_cancelled_ = false;
    bool enable_pld_ = true;
    SuffixCache suffix_cache_;
    std::vector<int> token_history_;
    int32_t pld_cursor_ = -1;
    bool pld_cursor_sess_ = true;
    bool df2_loaded_ = false;
    int df2_spec_len_ = 4;
    bool mtp_loaded_ = false;
    int mtp_depth_ = 4;
    int max_spec_tokens_ = 0;
    std::unique_ptr<DFlash2State> df2_;
    std::unique_ptr<MtpState> mtp_;

    // Optional Flash-Next ANE co-execution engine (48-layer shared expert SwiGLU overlapped with GPU MoE!)
    std::unique_ptr<AneMlpEngine> ane_;
    uint64_t ane_ev_seq_ = 0;

    // In-RAM GPU blit snapshot ring (for instant multi-turn chat/serve prefix reuse)
    std::vector<RamSnapshot> ram_snapshots_;
    uint64_t ram_snap_seq_ = 0;

    // Optional Format-Agnostic SSD MoE Streaming Arena for MLX/HF safetensors mode
    std::unique_ptr<SsdMoeArena> mlx_ssd_arena_;
    bool mlx_ssd_moe_ = false;
    id buf_mlx_rids_local_ = nil;
};

} // namespace mi
