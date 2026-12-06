#pragma once

// src/model_blocks.hpp - v1.0 Modular Transformer Building-Block Library
// Reusable C++20/Metal primitives built on top of LinearOps + SsdMoeArena + shaders/blocks.metal:
//   - RoPE frequency table builders (Default, Llama3, YaRN)
//   - Norms (RMSNorm, fused Add+RMSNorm, Post-Norm+Add)
//   - Universal Attention (GQA/MQA/SWA + DeepSeek-V2/V3 MLA, FP16/Q8_0 KV)
//   - Universal FFN / MoE (Dense SwiGLU/GeGLU + Softmax/Sigmoid/Group-Limited MoE + SSD Streaming)
//   - Generic Binary State Persistence (MICACHE3) & GPU-blit RAM Snapshot Ring

#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "ssd_moe_arena.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi {

struct NormVec {
    id buf = nil;
    uint64_t offset = 0;
    uint32_t count = 0;
    bool valid() const { return buf != nil && count > 0; }
};

enum class RopeSchedule : uint32_t {
    DEFAULT = 0,
    LINEAR  = 1,
    LLAMA3  = 2,
    YARN    = 3,
};

struct RopeSpec {
    uint32_t rot_dim = 128;
    double theta = 500000.0;
    RopeSchedule schedule = RopeSchedule::DEFAULT;
    double factor = 1.0;
    double low_freq_factor = 1.0;
    double high_freq_factor = 4.0;
    double orig_max_pos = 8192.0;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    float mscale = 1.0f;
    float mscale_all_dim = 0.0f; // >0 for DeepSeek-V2/V3 YaRN (attn_scale *= yarn_mscale(mscale_all_dim)^2)
};

struct BlockAttnConfig {
    uint32_t n_head = 32;
    uint32_t n_head_kv = 8;
    uint32_t head_dim = 128;
    uint32_t v_head_dim = 128;
    uint32_t rot_dim = 128;
    uint32_t rope_mode = 1; // 0=NoPE, 1=NeoX, 2=Interleaved
    uint32_t kv_cap = 8192;
    uint32_t swa_win = 0;
    uint32_t kv_bits = 16;
    float eps = 1e-6f;
    float scale = 0.0f;     // 0 -> auto 1/sqrt(head_dim)
    float softcap = 0.0f;
    float mscale = 1.0f;
    float attn_temp_scale = 0.0f;
    float attn_floor_scale = 8192.0f;
    bool has_qk_norm = false;
    bool qk_norm_add_one = false;
};

struct BlockMlaConfig {
    uint32_t n_head = 128;
    uint32_t q_lora_rank = 1536;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_dim = 128;
    uint32_t qk_rope_dim = 64;
    uint32_t v_dim = 128;
    uint32_t rope_mode = 2; // DeepSeek-V2/V3 uses interleaved RoPE
    uint32_t kv_cap = 8192;
    uint32_t kv_bits = 16;
    float eps = 1e-6f;
    float scale = 0.0f;
    float mscale = 1.0f;
};

struct BlockMoeConfig {
    uint32_t n_expert = 8;
    uint32_t topk = 2;
    uint32_t mode = 0;          // 0=Softmax, 1=Sigmoid
    uint32_t n_group = 0;       // DeepSeek-V3 group-limited routing
    uint32_t topk_group = 0;
    bool norm_topk = true;
    float routed_scale = 1.0f;
    bool is_silu = true;        // true=SwiGLU, false=GeGLU
};

// Generic GPU buffer slab descriptor for MICACHE3 disk save/load & RAM snapshot ring
struct StateBufferDesc {
    id buf = nil;
    size_t bytes = 0;
};

// Generic GPU-blit RAM Snapshot Ring + MICACHE3 Disk Checkpoint Helper
class BlockPrefixCache {
public:
    explicit BlockPrefixCache(MetalContext& ctx, size_t max_ram_slots = 4);

    void clear_ram();
    bool save_ram(const std::vector<int>& tokens,
                  const std::vector<StateBufferDesc>& state_bufs,
                  int extra_meta = 0,
                  int pin_priority = 0);
    int restore_best_ram(const std::vector<int>& target_tokens,
                         std::vector<int>& out_tokens,
                         const std::vector<StateBufferDesc>& state_bufs,
                         int* out_extra_meta = nullptr);

    // Standard MICACHE3 binary checkpoint format (100% compatible with DiskPrefixCache + 64-bit V3 checksum!):
    //   PrefixCacheHeader("MICACHE3", model_hash, pos, MICACHE_FLAG_ALIGNED16, state_bytes)
    //   + tokens[pos] + MultimodalCacheMeta + MicacheV3Ext(payload_hash) + 16B pad
    //   + BlockStateMeta(ver=3, arch_hash, extra_meta, nbuf) + u64 lengths[nbuf] + raw GPU slabs
    bool save_disk(const std::string& path,
                   uint64_t model_hash,
                   uint32_t arch_hash,
                   const std::vector<int>& tokens,
                   const std::vector<StateBufferDesc>& state_bufs,
                   int extra_meta = 0);
    bool load_disk(const std::string& path,
                   uint64_t model_hash,
                   uint32_t arch_hash,
                   std::vector<int>& out_tokens,
                   const std::vector<StateBufferDesc>& state_bufs,
                   int* out_extra_meta = nullptr);
    static bool peek_disk_meta(const std::string& path,
                               uint64_t model_hash,
                               uint32_t arch_hash,
                               int* out_extra_meta,
                               uint32_t* out_ntok = nullptr);

private:
    struct RamSlot {
        std::vector<int> tokens;
        int extra_meta = 0;
        int pin_priority = 0;
        std::vector<id> bufs;
        std::vector<size_t> saved_bytes;
        uint64_t stamp = 0;
    };

    MetalContext& ctx_;
    size_t max_slots_ = 4;
    uint64_t next_stamp_ = 1;
    std::vector<RamSlot> slots_;
};

class ModelBlocks {
public:
    ModelBlocks(MetalContext& ctx, LinearOps& lin);

    void init();

    // Build precomputed [rot_dim / 2] FP32 inv_freq buffer (Default / Linear / Llama3 / YaRN)
    id build_inv_freq_buffer(const RopeSpec& spec, float* out_effective_mscale = nullptr) const;

    // 1. Norms & Elementwise
    void encode_rmsnorm(id enc, id x, uint64_t x_off, const NormVec& w, id y, uint64_t y_off,
                        uint32_t H, uint32_t T, float eps, bool add_one = false, float scale = 1.0f,
                        uint32_t src_stride = 0u, uint32_t dst_stride = 0u, bool out_f16 = false);
    void encode_add_rmsnorm(id enc, id x, uint64_t x_off, id dx, uint64_t dx_off,
                            const NormVec& w, id y, uint64_t y_off,
                            uint32_t H, uint32_t T, float eps, bool add_one = false, float scale = 1.0f,
                            bool out_f16 = false);
    void encode_post_norm_add(id enc, id x, uint64_t x_off, id dy, uint64_t dy_off,
                              const NormVec& w, uint32_t H, uint32_t T, float eps, bool add_one = false);
    void encode_post_norm_add_rmsnorm(id enc, id x, uint64_t x_off, id dy, uint64_t dy_off,
                                      const NormVec& w_post, const NormVec& w_next, id y, uint64_t y_off,
                                      uint32_t H, uint32_t T, float eps,
                                      bool add_one_post = false, bool add_one_next = false,
                                      float scale = 1.0f, bool out_f16 = false);
    void encode_add_bias(id enc, id y, uint64_t y_off, const NormVec& b, uint32_t N, uint32_t T);
    void encode_add_inplace(id enc, id a, uint64_t a_off, id b, uint64_t b_off, uint32_t N);
    void encode_ffn_act(id enc, id g, uint64_t g_off, id u, uint64_t u_off, id out, uint64_t out_off,
                        uint32_t N, uint32_t act_mode = 0u);
    void encode_ffn_act_f16(id enc, id g_f16, uint64_t g_off, id u_f16, uint64_t u_off,
                            uint32_t N, uint32_t act_mode = 0u);

    // 2. Attention
    void encode_qkv_prep(id enc, id q_in, id k_in, id v_in,
                         const NormVec& q_bias, const NormVec& k_bias, const NormVec& v_bias,
                         const NormVec& q_norm, const NormVec& k_norm,
                         id inv_freq, id q_out,
                         id kv_k, id kv_v, id kv_ksc, id kv_vsc,
                         uint32_t n_tok, uint32_t pos0, const BlockAttnConfig& cfg);

    void encode_mla_prep(id enc, id q_in, id kv_b, id kv_a,
                         id inv_freq, id q_out,
                         id kv_k, id kv_v, id kv_ksc, id kv_vsc,
                         uint32_t n_tok, uint32_t pos0, const BlockMlaConfig& cfg);

    // Returns true if out was written directly in FP16 (only when out_f16=true and a FlashAttention kernel handled it).
    bool encode_attn_causal(id enc, id q_in, id kv_k, id kv_v, id kv_ksc, id kv_vsc, id out,
                            uint32_t n_tok, uint32_t pos0, const BlockAttnConfig& cfg, bool out_f16 = false);

    // 3. MoE routing & combine (works with LinearOps::encode_moe_gu / encode_moe_dn + SsdMoeArena!)
    void encode_moe_route(id enc, id logits, const NormVec& e_bias,
                          id out_ids, id out_wts, id plan,
                          uint32_t n_tok, const BlockMoeConfig& cfg,
                          uint32_t gx_gu, uint32_t gx_dn);

    void encode_moe_plan_build(id enc, id rids, id plan,
                               uint32_t n_tok, uint32_t topk, uint32_t n_expert,
                               uint32_t gx_gu, uint32_t gx_dn, uint32_t tile_m);

    void encode_moe_combine(id enc, id exp_y, id rwts, id sh_y, id sh_g, id dst,
                            uint32_t H, uint32_t T, uint32_t topk,
                            bool has_shexp, bool has_sh_gate, bool add_to_dst);

    void encode_argmax(id enc, id logits, uint64_t off, id out_id, uint32_t vocab);
    void encode_argmax_batch(id enc, id logits, uint64_t off, id out_ids, uint32_t vocab, uint32_t n_tok);
    void encode_softcap(id enc, id logits, uint64_t off, uint32_t count, float cap);

    id dummy_buf() const { return dummy_; }

private:
    MetalContext& ctx_;
    LinearOps& lin_;
    bool initialized_ = false;
    id dummy_ = nil;
    id buf_attn_part_ = nil;
    size_t attn_part_bytes_ = 0;
    id buf_am_v_ = nil;
    id buf_am_i_ = nil;
    size_t am_part_cap_ = 0;
    std::unordered_map<std::string, id> pso_;

    id pso_blk(const std::string& name);
    id pso_m4(const std::string& name);
    void ensure_attn_part(size_t bytes);
    void ensure_am_part(size_t count);
};

} // namespace mi
