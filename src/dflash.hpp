#pragma once

#include "metal_ctx.hpp"
#include "safetensors.hpp"
#include "sampler.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mi {

struct DFlashMmapOwner;

struct DFlashConfig {
    int num_layers = 5;
    int hidden_size = 5120;
    int intermediate_size = 17408;
    int num_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;
    int vocab_size = 248320;
    int sliding_window = 2048;
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    int block_size = 8;          // 1 anchor + (block_size - 1) MASK tokens
    int mask_token_id = 248070;
    int conv_group_size = 16;
    int conv_kernel_size = 2;
    int selector_rank = 256;
    int selector_top_k = 16;
    std::vector<int> target_layer_ids; // 0-indexed target layer IDs, e.g. {5, 19, 33, 47, 61}
};

// MLX Q4_AFFINE_G64 weight layout — 100% natively compatible with common.metal Q4_g64 kernels:
//   w: DType::U32  [out_dim, in_dim / 8]  (8 x 4-bit unsigned nibbles per uint32)
//   s: DType::BF16 [out_dim, in_dim / 64] (uint16 BF16 per-group scales)
//   b: DType::BF16 [out_dim, in_dim / 64] (uint16 BF16 per-group biases)
struct DFlashQ4Weight {
    TensorView w;
    TensorView s;
    TensorView b;
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
};

struct DFlashLayerWeights {
    // IEEE FP16 (half, DType::F16) Metal buffers
    TensorView input_layernorm;          // F16 [hidden_size]
    TensorView post_attention_layernorm; // F16 [hidden_size]
    TensorView q_norm;                   // F16 [head_dim]
    TensorView k_norm;                   // F16 [head_dim]
    TensorView attn_base_kernel;         // F16 [2, 2, hidden_size] (stage, tap, ch)
    TensorView mlp_base_kernel;          // F16 [2, 2, hidden_size] (stage, tap, ch)

    // On-the-fly NEON-quantized MLX Q4_AFFINE_G64 Metal buffers (BF16 scales & biases)
    DFlashQ4Weight attn_kernel_proj;     // Q4_g64 [2 * conv_kernel_size * (H / conv_group_size), H] = [1280, 5120]
    DFlashQ4Weight mlp_kernel_proj;      // Q4_g64 [1280, 5120]
    DFlashQ4Weight q_proj;               // Q4_g64 [num_heads * head_dim, H] = [4096, 5120]
    DFlashQ4Weight k_proj;               // Q4_g64 [num_kv_heads * head_dim, H] = [1024, 5120]
    DFlashQ4Weight v_proj;               // Q4_g64 [num_kv_heads * head_dim, H] = [1024, 5120]
    DFlashQ4Weight o_proj;               // Q4_g64 [H, num_heads * head_dim] = [5120, 4096]
    DFlashQ4Weight gate_proj;            // Q4_g64 [intermediate_size, H]
    DFlashQ4Weight up_proj;              // Q4_g64 [intermediate_size, H]
    DFlashQ4Weight down_proj;            // Q4_g64 [H, intermediate_size]
};

struct DFlashGpuLmHeadArgs {
    id       x_f16_buf       = nil; // half [P, H] (e.g. buf_df_x_)
    size_t   x_f16_off       = 0;
    id       row_map_buf     = nil; // optional uint32 [v_eff]; nil -> contiguous [0..v_eff-1]
    size_t   row_map_off     = 0;
    id       logits_buf      = nil; // optional float [P, v_eff] scratch (e.g. buf_mtp_logits_); non-nil enables fastest full-BW path!
    size_t   logits_off      = 0;
    id       part_cands_buf  = nil; // LogitCand [P, max_part_chunks, top_k] (e.g. buf_df_topk_part_)
    size_t   part_cands_off  = 0;
    id       out_cands_buf   = nil; // LogitCand [P, top_k] (e.g. buf_df_topk_out_)
    size_t   out_cands_off   = 0;
    uint32_t num_rows        = 0;   // 0 -> cfg.block_size - 1
    uint32_t v_eff           = 0;   // 0 -> cfg.vocab_size (or bounded e.g. 32768 / draft_row_count_)
    uint32_t max_part_chunks = 256; // capacity of part_cands_buf per row (supports wide Max/Ultra & K=32!)
    uint32_t top_k           = 0;   // 0 -> cfg.selector_top_k (supports 1..32, e.g. 32 for KH-BTV/CanOT2-BTV)
};

struct DFlashGpuShortlistArgs {
    id       logits_buf      = nil; // float [P, stride] rescored logits (e.g. BitScreen output)
    size_t   logits_off      = 0;
    id       cand_ids_buf    = nil; // uint32 [P, stride] token IDs
    size_t   cand_ids_off    = 0;
    id       cand_cnt_buf    = nil; // optional uint32 [P] per-row valid counts; nil -> full stride
    size_t   cand_cnt_off    = 0;
    id       out_cands_buf   = nil; // LogitCand [P, top_k]
    size_t   out_cands_off   = 0;
    uint32_t num_rows        = 0;   // 0 -> cfg.block_size - 1
    uint32_t stride          = 256; // <= 2048
    uint32_t top_k           = 0;   // 0 -> cfg.selector_top_k
};

struct DFlashInpaintArgs {
    id       out_ids_buf       = nil; // optional int [B] for encode_embed_inpaint_q4
    size_t   out_ids_off       = 0;
    id       out_h_f32_buf     = nil; // float [B, H] (used by encode_embed_inpaint_q4)
    size_t   out_h_f32_off     = 0;
    int      anchor_token      = 0;
    uint32_t fixed_mask        = 0u;  // bit b (1..B-1) clamps block position b to fixed_tokens[b] (bit 0 always anchor)
    int      fixed_tokens[32]  = {};  // pre-filled token IDs indexed by block position b in [0..B-1]
    uint32_t block_size        = 0u;  // 0 -> cfg.block_size
};

struct DFlashGpuSelectArgs {
    id       topk_cands_buf      = nil; // LogitCand [P, K] (output of topk16_p2 / shortlist_topk16)
    size_t   topk_cands_off      = 0;
    id       sel_h_f16_buf       = nil; // half [P, R] (output of dflash_hidden_proj_f16)
    size_t   sel_h_f16_off       = 0;
    id       out_token_ids_buf   = nil; // int [P] or [P+1] when write_anchor_at_0=true
    size_t   out_token_ids_off   = 0;
    id       out_draft_dists_buf = nil; // optional DraftDist [P] (written iff non-nil)
    size_t   out_draft_dists_off = 0;
    id       seen_mask_buf       = nil; // optional uint8 [seen_mask_len]
    size_t   seen_mask_off       = 0;
    uint32_t seen_mask_len       = 0;
    int      anchor_token        = 0;
    bool     sampled             = false;
    bool     write_anchor_at_0   = true;
    float    temperature         = 0.0f;
    uint64_t seed                = 0;
    int      top_k               = 0;
    float    top_p               = 1.0f;
    float    repeat_penalty      = 1.0f;
    float    presence_penalty    = 0.0f;
    uint32_t fixed_mask          = 0u;  // Bidirectional inpaint: bit (pos+1) clamps proposal pos to fixed_tokens[pos+1]
    int      fixed_tokens[32]    = {};  // pre-filled token IDs indexed by block position b in [0..B-1]
    uint32_t cand_k              = 0u;  // 0 -> cfg.selector_top_k (override e.g. 32 for K_sel=32 KH-BTV/CanOT2-BTV!)
};

class DFlashEngine {
public:
    DFlashEngine(MetalContext& ctx, const std::string& dflash_dir);
    ~DFlashEngine();

    DFlashEngine(const DFlashEngine&) = delete;
    DFlashEngine& operator=(const DFlashEngine&) = delete;

    bool ready() const { return ready_; }
    const DFlashConfig& config() const { return cfg_; }

    // Global weights
    const DFlashQ4Weight& fc() const { return fc_; }                              // Q4_g64 [H, num_target * H]
    const TensorView& hidden_norm() const { return hidden_norm_; }                // F16 [H]
    const TensorView& norm() const { return norm_; }                              // F16 [H]
    const TensorView& selector_hidden_proj() const { return sel_hidden_proj_; }   // F16 [selector_rank, H]
    const DFlashLayerWeights& layer(int i) const { return layers_[static_cast<size_t>(i)]; }

    // Zero-copy MAP_SHARED Metal codebook views (0 B dirty footprint; enables 1-CB GPU CandidateSelector!)
    bool has_gpu_codebooks() const { return pred_cb_tv_.buffer != nil && succ_cb_tv_.buffer != nil; }
    const TensorView& pred_codebook() const { return pred_cb_tv_; }               // BF16 [V, R]
    const TensorView& succ_codebook() const { return succ_cb_tv_; }               // BF16 [V, R]
    size_t gpu_codebook_bytes() const { return pred_cb_tv_.nbytes + succ_cb_tv_.nbytes; }

    // Returns 0..(target_layer_ids.size()-1) if target_layer_idx is captured, else -1
    int target_capture_slot(int target_layer_idx) const;

    size_t gpu_weight_bytes() const { return gpu_weight_bytes_; }
    double load_time_ms() const { return load_time_ms_; }
    uint64_t fingerprint() const { return fingerprint_; }

    // Single-CB GPU DFlash Helpers (zero CPU sync between DFlash draft, lm_head top-k, and selector!):
    static uint32_t recommended_lmhead_tgs(uint32_t v_eff, uint32_t top_k,
                                           uint32_t max_part_chunks = 256u, int gpu_cores = 16);

    // Required scratch bytes for high-occupancy parallel RMSNorm partial sum-of-squares (can alias buf_df_o_!).
    static size_t part_sq_bytes(uint32_t max_rows, uint32_t hidden_size) {
        return static_cast<size_t>(max_rows) * ((static_cast<size_t>(hidden_size) + 31u) >> 5) * sizeof(float);
    }

    // Fused kernel_projection (Q4_g64 [4*G, H]) + stage=0 conv_prepare -> writes dyn [M, 4*G] & y [M, H].
    //   Eliminates 10 dispatches & 10 barriers/round and lifts occupancy 4x (40 -> 160 TGs)!
    //   pso_kp_conv: pipeline("dflash", "dflash_kernel_proj_conv_prep_f16")
    void encode_kernel_proj_conv_prep(id enc,
                                      id pso_kp_conv,
                                      const DFlashQ4Weight& kernel_proj,
                                      const TensorView& base_kernel,
                                      id x_f16_buf, size_t x_f16_off,
                                      id dyn_f32_buf, size_t dyn_f32_off,
                                      id y_f16_buf, size_t y_f16_off,
                                      uint32_t M) const;

    // Unified 1-grid Q4_g64 Q+K+V (or KV-only when q_proj == nullptr) projection -> eliminates 10 dispatches/round!
    //   pso_qkv_fused: pipeline("dflash", "dflash_qkv_fused_q4_f16x")
    void encode_qkv_fused(id enc,
                          id pso_qkv_fused,
                          const DFlashQ4Weight* q_proj,
                          const DFlashQ4Weight& k_proj,
                          const DFlashQ4Weight& v_proj,
                          id x_f16_buf, size_t x_f16_off,
                          id yq_f32_buf, size_t yq_off,
                          id yk_f32_buf, size_t yk_off,
                          id yv_f32_buf, size_t yv_off,
                          uint32_t M) const;

    // Fused o_proj + stage=1 attn_conv finish + residual add + high-occupancy (160-TG) RMSNorm!
    //   Eliminates buf_df_o_ DRAM round-trip and 8-TG norm starvation (part_sq_buf can alias buf_df_o_!).
    //   pso_oproj_conv: pipeline("dflash", "dflash_o_proj_conv_fin_add_f16x")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_o_proj_conv_fin_norm(id enc,
                                     id pso_oproj_conv,
                                     id pso_norm_apply,
                                     const DFlashQ4Weight& o_proj,
                                     const TensorView& base_kernel,
                                     const TensorView& next_norm_w,
                                     id attn_out_f16_buf, size_t attn_out_off,
                                     id dyn_f32_buf, size_t dyn_off,
                                     id h_f32_buf, size_t h_off,
                                     id part_sq_buf, size_t part_sq_off,
                                     id y_f16_buf, size_t y_off,
                                     uint32_t M,
                                     uint32_t norm_row_start = 0u) const;

    // High-occupancy (160-TG) Split-K reduce (1x read of partY!) + mlp_conv finish + residual add + RMSNorm!
    //   pso_sk_conv:    pipeline("dflash", "dflash_sk_reduce_conv_fin_add_p1")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_sk_reduce_conv_fin_norm(id enc,
                                        id pso_sk_conv,
                                        id pso_norm_apply,
                                        const TensorView& base_kernel,
                                        const TensorView& next_norm_w,
                                        id part_y_buf, size_t part_y_off,
                                        id dyn_f32_buf, size_t dyn_off,
                                        id h_f32_buf, size_t h_off,
                                        id part_sq_buf, size_t part_sq_off,
                                        id y_f16_buf, size_t y_off,
                                        uint32_t M,
                                        uint32_t sk,
                                        uint32_t norm_row_start = 0u) const;

    // High-occupancy (160-TG) Split-K reduce + RMSNorm for fc context commit (replaces 1..8-TG reducer!).
    //   pso_sk_sq:      pipeline("dflash", "dflash_sk_reduce_sq_p1")
    //   pso_norm_apply: pipeline("dflash", "dflash_rmsnorm_apply_f16")
    void encode_sk_reduce_rmsnorm(id enc,
                                  id pso_sk_sq,
                                  id pso_norm_apply,
                                  const TensorView& norm_w,
                                  id part_y_buf, size_t part_y_off,
                                  id tmp_h_f32_buf, size_t tmp_h_off,
                                  id part_sq_buf, size_t part_sq_off,
                                  id y_f16_buf, size_t y_off,
                                  uint32_t M,
                                  uint32_t sk) const;

    // Zero-spill full-BW bounded-V_eff / row_map Q4_g64 lm_head + exact Top-K (32k: ~0.29 ms, 248k: 1.82 ms!)
    //   pso_lmhead_q4:       pipeline("dflash", "dflash_lmhead_q4_f16x")
    //   pso_topk_p1_indexed: pipeline("dflash", "dflash_lmhead_topk16_p1_indexed")
    //   pso_topk_p2:         pipeline("dflash", "dflash_lmhead_topk16_p2")
    void encode_lmhead_topk_fast(id enc,
                                 id pso_lmhead_q4,
                                 id pso_topk_p1_indexed,
                                 id pso_topk_p2,
                                 const TensorView& lm_w,
                                 const TensorView& lm_s,
                                 const TensorView& lm_b,
                                 const DFlashGpuLmHeadArgs& args) const;

    // Zero-scratch fused Q4_g64 bounded-V_eff / row_map lm_head + exact Top-K (needs no logits_buf!)
    //   pso_q4_topk_p1: pipeline("dflash", "dflash_lmhead_q4_topk16_p1")
    //   pso_topk_p2:    pipeline("dflash", "dflash_lmhead_topk16_p2")
    void encode_lmhead_topk(id enc,
                            id pso_q4_topk_p1,
                            id pso_topk_p2,
                            const TensorView& lm_w,
                            const TensorView& lm_s,
                            const TensorView& lm_b,
                            const DFlashGpuLmHeadArgs& args,
                            int gpu_cores = 16) const;

    // 1-pass exact Top-K over per-row shortlist logits (e.g. BitScreen [P, 256] rescored candidates)
    //   pso_shortlist_topk: pipeline("dflash", "dflash_lmhead_shortlist_topk16")
    void encode_shortlist_topk(id enc,
                               id pso_shortlist_topk,
                               const DFlashGpuShortlistArgs& args) const;

    // Bidirectional Inpainting helpers:
    //   Clamps block positions b in [0..B-1] where ((fixed_mask >> b) & 1u) != 0u to fixed_tokens[b]
    //   (position 0 is always anchor_token; unfixed positions use cfg.mask_token_id).
    static void build_inpaint_block_ids(int anchor_token,
                                        int mask_token_id,
                                        int block_size,
                                        int vocab_size,
                                        uint32_t fixed_mask,
                                        const int* fixed_tokens,
                                        int* out_ids);

    //   pso_embed_inpaint_q4: pipeline("dflash", "dflash_embed_inpaint_q4")
    void encode_embed_inpaint_q4(id enc,
                                 id pso_embed_inpaint_q4,
                                 const TensorView& emb_w,
                                 const TensorView& emb_s,
                                 const TensorView& emb_b,
                                 const DFlashInpaintArgs& args) const;

    // 1-CB GPU-resident CandidateSelector (greedy & sampled, ABI-exact DraftDist output, 0 B dirty RAM!)
    //   Supports bidirectional inpainting via args.fixed_mask / args.fixed_tokens.
    //   pso_select: pipeline("dflash", "dflash_candidate_select")
    void encode_candidate_select(id enc,
                                 id pso_select,
                                 const DFlashGpuSelectArgs& args) const;

    // CPU ARM64 NEON CandidateSelector (<20 us, 0 B Metal wired RAM for codebooks!).
    //   n_pos = config().block_size - 1 (7 proposal positions), topk = config().selector_top_k (16).
    //   topk_cands: flat [n_pos * topk] LogitCand{val = unary_logit, id = token_id}.
    //   sel_h_f16:  flat [n_pos * selector_rank] IEEE FP16 (uint16_t) from dflash_hidden_proj_f16.
    //   out_draft_ids: [n_pos] selected draft token IDs.
    //   Optional fixed_mask/fixed_tokens (indexed by block pos b = p + 1) mirror GPU bidirectional inpainting.
    void select_greedy(int anchor_token,
                       const LogitCand* topk_cands,
                       const uint16_t* sel_h_f16,
                       int* out_draft_ids,
                       float repeat_penalty = 1.0f,
                       float presence_penalty = 0.0f,
                       const uint8_t* seen_mask = nullptr,
                       size_t seen_mask_len = 0,
                       uint32_t fixed_mask = 0u,
                       const int* fixed_tokens = nullptr,
                       int cand_k = 0) const;

    // Sampled CandidateSelector (T > 0):
    //   Samples n_pos draft tokens autoregressively via top_k/top_p-filtered, 0.85x-sharpened
    //   softmax(score / (0.85 * temperature)) over each row's candidates, writing out_draft_ids[0..n_pos-1]
    //   and (if non-null) filling out_draft_dists[0..n_pos-1] with exact q(x) probabilities ready for
    //   Sampler::sample_or_accept_draft_dist().
    void select_sampled(int anchor_token,
                        const LogitCand* topk_cands,
                        const uint16_t* sel_h_f16,
                        float temperature,
                        uint64_t seed,
                        int* out_draft_ids,
                        DraftDist* out_draft_dists = nullptr,
                        int top_k = 0,
                        float top_p = 1.0f,
                        float repeat_penalty = 1.0f,
                        float presence_penalty = 0.0f,
                        const uint8_t* seen_mask = nullptr,
                        size_t seen_mask_len = 0,
                        uint32_t fixed_mask = 0u,
                        const int* fixed_tokens = nullptr,
                        int cand_k = 0) const;

    // Optional FP32 sel_h overloads in case caller outputs float32 from hidden_proj
    void select_greedy_f32(int anchor_token,
                           const LogitCand* topk_cands,
                           const float* sel_h_f32,
                           int* out_draft_ids,
                           float repeat_penalty = 1.0f,
                           float presence_penalty = 0.0f,
                           const uint8_t* seen_mask = nullptr,
                           size_t seen_mask_len = 0,
                           uint32_t fixed_mask = 0u,
                           const int* fixed_tokens = nullptr,
                           int cand_k = 0) const;
    void select_sampled_f32(int anchor_token,
                            const LogitCand* topk_cands,
                            const float* sel_h_f32,
                            float temperature,
                            uint64_t seed,
                            int* out_draft_ids,
                            DraftDist* out_draft_dists = nullptr,
                            int top_k = 0,
                            float top_p = 1.0f,
                            float repeat_penalty = 1.0f,
                            float presence_penalty = 0.0f,
                            const uint8_t* seen_mask = nullptr,
                            size_t seen_mask_len = 0,
                            uint32_t fixed_mask = 0u,
                            const int* fixed_tokens = nullptr,
                            int cand_k = 0) const;

private:
    bool ready_ = false;
    DFlashConfig cfg_;
    std::vector<int> target_slot_lut_; // [max_target_layer + 1] -> capture slot or -1

    // Backing Metal arenas:
    //   - Native MLX Q4 checkpoint: q4_sub_bufs_ (zero-copy MAP_SHARED sub-ranges over mmap_ptr_, 0 B dirty Q4!)
    //   - BF16 checkpoint w/ disk cache: buf_q4_arena_ (zero-copy MAP_SHARED over q4_mmap_ptr_, 0 B dirty Q4!)
    //   - Fallback (unwritable cache dir): buf_q4_arena_ (in-memory alloc_shared)
    id buf_q4_arena_ = nil;
    std::vector<id> q4_sub_bufs_;
    std::vector<id> cb_sub_bufs_; // zero-copy MAP_SHARED Metal sub-buffers for pred_cb & succ_cb (0 B dirty RAM!)
    id buf_f16_arena_ = nil;
    id buf_dummy_ = nil; // tiny 2080B placeholder for optional nil Metal buffer args under MTL_DEBUG_LAYER=1
    size_t gpu_weight_bytes_ = 0;
    double load_time_ms_ = 0.0;

    DFlashQ4Weight fc_;
    TensorView hidden_norm_;
    TensorView norm_;
    TensorView sel_hidden_proj_;
    TensorView pred_cb_tv_;
    TensorView succ_cb_tv_;
    std::vector<DFlashLayerWeights> layers_;

    // RAII mmap owners (shared with Metal newBufferWithBytesNoCopy deallocator blocks so ::munmap
    // never runs while any MTLBuffer / in-flight command buffer still references backing pages).
    std::vector<std::shared_ptr<DFlashMmapOwner>> shard_mmaps_;
    // Optional read-only MAP_SHARED mmap of disk-cached 256B-aligned Q4 arena (~/.cache/rawmetal/dflash/*.q4bin)
    std::shared_ptr<DFlashMmapOwner> q4_mmap_;
    const uint8_t* pred_cb_bytes_ = nullptr; // [vocab_size, selector_rank] BF16 (unaligned-safe byte ptr)
    const uint8_t* succ_cb_bytes_ = nullptr; // [vocab_size, selector_rank] BF16 (unaligned-safe byte ptr)
    uint64_t fingerprint_ = 0;
};

} // namespace mi
