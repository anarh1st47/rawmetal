#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "model_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace mi {

namespace {

struct BlkNormArgsCPU {
    uint32_t H, T;
    float eps, scale;
    uint32_t flags;
};

struct BlkElemArgsCPU {
    uint32_t N, T, mode, pad;
};

struct BlkQkvArgsCPU {
    uint32_t n_tok, pos0, n_head, n_head_kv;
    uint32_t head_dim, v_head_dim, rot_dim, rope_mode;
    uint32_t kv_cap, kv_bits, flags;
    float eps, mscale, attn_temp_scale, attn_floor_scale;
    uint32_t pad;
};

struct BlkMlaArgsCPU {
    uint32_t n_tok, pos0, n_head;
    uint32_t qk_nope_dim, qk_rope_dim, v_dim, kv_lora_rank;
    uint32_t rope_mode, kv_cap, kv_bits;
    float mscale;
    uint32_t pad;
};

struct BlkAttnArgsCPU {
    uint32_t n_tok, pos0, n_head, n_head_kv;
    uint32_t k_dim, v_dim, kv_cap, swa_win, kv_bits;
    float scale, softcap;
    uint32_t pad;
};

struct BlkMoeRouteArgsCPU {
    uint32_t n_tok, n_expert, topk, mode;
    uint32_t n_group, topk_group, norm_topk, has_bias;
    float routed_scale;
    uint32_t gx_gu, gx_dn, pad;
};

struct BlkMoeCombArgsCPU {
    uint32_t H, T, topk, flags;
};

// Mirrors G4MoeArgs in shaders/gemma4.metal for g4_moe_plan_build
struct G4MoePlanArgsCPU {
    uint64_t gate_off, up_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff_exp, n_tok, topk, n_expert;
    uint32_t gx_gu, gx_dn, has_down_scale, separate_up, tile_m;
};

} // namespace

// =================================================================================================
// BlockPrefixCache (GPU-Blit RAM Snapshot Ring + MICACHE3 Disk Persistence)
// =================================================================================================
BlockPrefixCache::BlockPrefixCache(MetalContext& ctx, size_t max_ram_slots)
    : ctx_(ctx), max_slots_(std::max<size_t>(1u, max_ram_slots)) {}

void BlockPrefixCache::clear_ram() {
    slots_.clear();
}

bool BlockPrefixCache::save_ram(const std::vector<int>& tokens,
                                const std::vector<StateBufferDesc>& state_bufs,
                                int extra_meta) {
    if (tokens.empty() || state_bufs.empty()) return false;
    RamSlot* target = nullptr;
    for (auto& s : slots_) {
        if (s.tokens == tokens) {
            target = &s;
            break;
        }
    }
    if (!target) {
        if (slots_.size() < max_slots_) {
            slots_.emplace_back();
            target = &slots_.back();
        } else {
            auto oldest = std::min_element(slots_.begin(), slots_.end(),
                                           [](const RamSlot& a, const RamSlot& b) { return a.stamp < b.stamp; });
            target = &(*oldest);
        }
    }
    if (target->bufs.size() != state_bufs.size()) {
        target->bufs.resize(state_bufs.size(), nil);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (size_t i = 0; i < state_bufs.size(); ++i) {
            if (!state_bufs[i].buf || state_bufs[i].bytes == 0) continue;
            if (!target->bufs[i] || [(id<MTLBuffer>)target->bufs[i] length] < state_bufs[i].bytes) {
                target->bufs[i] = ctx_.alloc_private(state_bufs[i].bytes);
            }
            [blit copyFromBuffer:(id<MTLBuffer>)state_bufs[i].buf sourceOffset:0
                        toBuffer:(id<MTLBuffer>)target->bufs[i] destinationOffset:0
                            size:state_bufs[i].bytes];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "blk_ram_save");
    }
    target->tokens = tokens;
    target->extra_meta = extra_meta;
    target->stamp = next_stamp_++;
    return true;
}

int BlockPrefixCache::restore_best_ram(const std::vector<int>& target_tokens,
                                       std::vector<int>& out_tokens,
                                       const std::vector<StateBufferDesc>& state_bufs,
                                       int* out_extra_meta) {
    if (slots_.empty() || target_tokens.empty()) return 0;
    const RamSlot* best = nullptr;
    size_t best_len = 0;
    for (const auto& s : slots_) {
        if (s.tokens.empty() || s.tokens.size() > target_tokens.size()) continue;
        if (s.bufs.size() != state_bufs.size()) continue;
        bool ok = true;
        for (size_t i = 0; i < s.tokens.size(); ++i) {
            if (s.tokens[i] != target_tokens[i]) { ok = false; break; }
        }
        if (ok && s.tokens.size() > best_len) {
            best = &s;
            best_len = s.tokens.size();
        }
    }
    if (!best) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (size_t i = 0; i < state_bufs.size(); ++i) {
            if (!state_bufs[i].buf || state_bufs[i].bytes == 0 || !best->bufs[i]) continue;
            [blit copyFromBuffer:(id<MTLBuffer>)best->bufs[i] sourceOffset:0
                        toBuffer:(id<MTLBuffer>)state_bufs[i].buf destinationOffset:0
                            size:state_bufs[i].bytes];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "blk_ram_restore");
    }
    out_tokens = best->tokens;
    if (out_extra_meta) *out_extra_meta = best->extra_meta;
    return static_cast<int>(best_len);
}

bool BlockPrefixCache::save_disk(const std::string& path,
                                 uint32_t arch_hash,
                                 const std::vector<int>& tokens,
                                 const std::vector<StateBufferDesc>& state_bufs,
                                 int extra_meta) {
    if (path.empty() || tokens.empty() || state_bufs.empty()) return false;
    try {
        size_t max_b = 0;
        for (const auto& d : state_bufs) max_b = std::max(max_b, d.bytes);
        if (max_b == 0) return false;
        id stage = ctx_.alloc_shared_uninit(max_b);

        const std::string tmp = path + ".tmp";
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        auto wr = [&](const void* p, size_t n) {
            os.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
        };
        const char magic[8] = {'M','I','C','A','C','H','E','3'};
        const uint32_t ver = 2u;
        const uint32_t ntok = static_cast<uint32_t>(tokens.size());
        const uint32_t nbuf = static_cast<uint32_t>(state_bufs.size());
        wr(magic, 8);
        wr(&ver, 4);
        wr(&arch_hash, 4);
        wr(&extra_meta, 4);
        wr(&ntok, 4);
        wr(tokens.data(), tokens.size() * sizeof(int));
        wr(&nbuf, 4);

        for (const auto& d : state_bufs) {
            const uint64_t b = static_cast<uint64_t>(d.bytes);
            wr(&b, 8);
            if (b == 0) continue;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)d.buf sourceOffset:0
                            toBuffer:(id<MTLBuffer>)stage destinationOffset:0
                                size:d.bytes];
                [blit endEncoding];
                ctx_.commit_and_wait(cb, "blk_disk_save");
            }
            wr([(id<MTLBuffer>)stage contents], d.bytes);
        }
        os.flush();
        if (!os.good()) {
            os.close();
            std::remove(tmp.c_str());
            return false;
        }
        os.close();
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    } catch (...) {
        return false;
    }
}

bool BlockPrefixCache::load_disk(const std::string& path,
                                 uint32_t arch_hash,
                                 std::vector<int>& out_tokens,
                                 const std::vector<StateBufferDesc>& state_bufs,
                                 int* out_extra_meta) {
    if (path.empty() || state_bufs.empty()) return false;
    try {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        auto rd = [&](void* p, size_t n) -> bool {
            is.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
            return is.gcount() == static_cast<std::streamsize>(n);
        };
        char magic[8] = {};
        uint32_t ver = 0, f_hash = 0, ntok = 0, nbuf = 0;
        int extra = 0;
        if (!rd(magic, 8) || std::memcmp(magic, "MICACHE3", 8) != 0) return false;
        if (!rd(&ver, 4) || ver != 2u) return false;
        if (!rd(&f_hash, 4) || f_hash != arch_hash) return false;
        if (!rd(&extra, 4)) return false;
        if (!rd(&ntok, 4) || ntok == 0 || ntok > 1048576u) return false;
        std::vector<int> toks(ntok);
        if (!rd(toks.data(), toks.size() * sizeof(int))) return false;
        if (!rd(&nbuf, 4) || nbuf != state_bufs.size()) return false;

        size_t max_b = 0;
        for (const auto& d : state_bufs) max_b = std::max(max_b, d.bytes);
        if (max_b == 0) return false;
        id stage = ctx_.alloc_shared_uninit(max_b);
        void* stage_ptr = [(id<MTLBuffer>)stage contents];

        for (size_t i = 0; i < state_bufs.size(); ++i) {
            uint64_t b = 0;
            if (!rd(&b, 8) || b != state_bufs[i].bytes) return false;
            if (b == 0) continue;
            if (!rd(stage_ptr, static_cast<size_t>(b))) return false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:(id<MTLBuffer>)stage sourceOffset:0
                            toBuffer:(id<MTLBuffer>)state_bufs[i].buf destinationOffset:0
                                size:static_cast<size_t>(b)];
                [blit endEncoding];
                ctx_.commit_and_wait(cb, "blk_disk_load");
            }
        }
        out_tokens = std::move(toks);
        if (out_extra_meta) *out_extra_meta = extra;
        return true;
    } catch (...) {
        return false;
    }
}

// =================================================================================================
// ModelBlocks
// =================================================================================================
ModelBlocks::ModelBlocks(MetalContext& ctx, LinearOps&) : ctx_(ctx) {}

void ModelBlocks::init() {
    if (initialized_) return;
    ctx_.load_shader_file("blocks", std::string(RAWMETAL_SHADER_DIR) + "/blocks.metal");
    dummy_ = ctx_.alloc_shared(64u);
    std::memset([(id<MTLBuffer>)dummy_ contents], 0, 64u);
    initialized_ = true;
}

id ModelBlocks::pso_blk(const std::string& name) {
    auto it = pso_.find(name);
    if (it != pso_.end()) return it->second;
    id p = ctx_.pipeline("blocks", name);
    pso_.emplace(name, p);
    return p;
}

id ModelBlocks::build_inv_freq_buffer(const RopeSpec& sp, float* out_effective_mscale) const {
    const uint32_t half = std::max(1u, sp.rot_dim / 2u);
    std::vector<float> inv_f(half);
    float eff_mscale = sp.mscale;

    for (uint32_t i = 0; i < half; ++i) {
        double f = std::pow(sp.theta, -2.0 * static_cast<double>(i) / static_cast<double>(std::max(2u, sp.rot_dim)));
        if (sp.schedule == RopeSchedule::LINEAR && sp.factor > 1.0) {
            f /= sp.factor;
        } else if (sp.schedule == RopeSchedule::LLAMA3 && sp.factor > 1.0) {
            const double wavelen = 2.0 * M_PI / f;
            const double low_w  = sp.orig_max_pos / std::max(1e-6, sp.low_freq_factor);
            const double high_w = sp.orig_max_pos / std::max(1e-6, sp.high_freq_factor);
            if (wavelen > low_w) {
                f /= sp.factor;
            } else if (wavelen >= high_w) {
                const double smooth = (sp.orig_max_pos / wavelen - sp.low_freq_factor) /
                                      std::max(1e-6, sp.high_freq_factor - sp.low_freq_factor);
                f = (1.0 - smooth) * (f / sp.factor) + smooth * f;
            }
        } else if (sp.schedule == RopeSchedule::YARN && sp.factor > 1.0) {
            auto find_corr_dim = [&](double n_rot) {
                return (static_cast<double>(sp.rot_dim) *
                        std::log(sp.orig_max_pos / (n_rot * 2.0 * M_PI))) /
                       (2.0 * std::log(sp.theta));
            };
            const double low  = std::max(std::floor(find_corr_dim(sp.beta_fast)), 0.0);
            const double high = std::min(std::ceil(find_corr_dim(sp.beta_slow)), static_cast<double>(sp.rot_dim - 1));
            const double ramp = std::clamp((static_cast<double>(i) - low) / std::max(high - low, 1e-3), 0.0, 1.0);
            const double interp = 1.0 - ramp;
            f = (f / sp.factor) * (1.0 - interp) + f * interp;
            if (eff_mscale == 1.0f) {
                eff_mscale = static_cast<float>(0.1 * std::log(sp.factor) + 1.0);
            }
        }
        inv_f[i] = static_cast<float>(f);
    }
    if (out_effective_mscale) *out_effective_mscale = eff_mscale;
    return ctx_.alloc_shared_copy(inv_f.data(), inv_f.size() * sizeof(float));
}

void ModelBlocks::encode_rmsnorm(id enc_id, id x, uint64_t x_off, const NormVec& w, id y, uint64_t y_off,
                                 uint32_t H, uint32_t T, float eps, bool add_one, float scale) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkNormArgsCPU a{H, T, eps, scale, (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u)};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_rmsnorm")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)(w.valid() ? w.buf : dummy_) offset:(w.valid() ? w.offset : 0) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_rmsnorm(id enc_id, id x, uint64_t x_off, id dx, uint64_t dx_off,
                                     const NormVec& w, id y, uint64_t y_off,
                                     uint32_t H, uint32_t T, float eps, bool add_one, float scale) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkNormArgsCPU a{H, T, eps, scale, (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u)};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_add_rmsnorm")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)dx offset:dx_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(w.valid() ? w.buf : dummy_) offset:(w.valid() ? w.offset : 0) atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_post_norm_add(id enc_id, id x, uint64_t x_off, id dy, uint64_t dy_off,
                                       const NormVec& w, uint32_t H, uint32_t T, float eps, bool add_one) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkNormArgsCPU a{H, T, eps, 1.0f, (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u)};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_post_norm_add")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)dy offset:dy_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(w.valid() ? w.buf : dummy_) offset:(w.valid() ? w.offset : 0) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_bias(id enc_id, id y, uint64_t y_off, const NormVec& b, uint32_t N, uint32_t T) {
    if (!b.valid()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkElemArgsCPU a{N, T, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_add_bias")];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b.buf offset:b.offset atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((T * N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_inplace(id enc_id, id a_buf, uint64_t a_off, id b_buf, uint64_t b_off, uint32_t N) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkElemArgsCPU p{N, 1u, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_add_inplace")];
    [enc setBuffer:(id<MTLBuffer>)a_buf offset:a_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b_buf offset:b_off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_ffn_act(id enc_id, id g, uint64_t g_off, id u, uint64_t u_off, id out, uint64_t out_off,
                                 uint32_t N, uint32_t act_mode) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkElemArgsCPU a{N, 1u, act_mode, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_ffn_act")];
    [enc setBuffer:(id<MTLBuffer>)g offset:g_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)u offset:u_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out offset:out_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_qkv_prep(id enc_id, id q_in, id k_in, id v_in,
                                  const NormVec& q_bias, const NormVec& k_bias, const NormVec& v_bias,
                                  const NormVec& q_norm, const NormVec& k_norm,
                                  id inv_freq, id q_out,
                                  id kv_k, id kv_v, id kv_ksc, id kv_vsc,
                                  uint32_t n_tok, uint32_t pos0, const BlockAttnConfig& cfg) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    uint32_t flags = 0u;
    if (q_bias.valid()) flags |= 1u;
    if (k_bias.valid()) flags |= 2u;
    if (v_bias.valid()) flags |= 4u;
    if (cfg.has_qk_norm) {
        flags |= 8u;
        if (!q_norm.valid() || !k_norm.valid()) flags |= 32u;
    }
    if (cfg.qk_norm_add_one) flags |= 16u;

    BlkQkvArgsCPU a{};
    a.n_tok = n_tok;
    a.pos0 = pos0;
    a.n_head = cfg.n_head;
    a.n_head_kv = cfg.n_head_kv;
    a.head_dim = cfg.head_dim;
    a.v_head_dim = cfg.v_head_dim;
    a.rot_dim = cfg.rot_dim;
    a.rope_mode = cfg.rope_mode;
    a.kv_cap = cfg.kv_cap;
    a.kv_bits = cfg.kv_bits;
    a.flags = flags;
    a.eps = cfg.eps;
    a.mscale = cfg.mscale;
    a.attn_temp_scale = cfg.attn_temp_scale;
    a.attn_floor_scale = cfg.attn_floor_scale;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_qkv_prep")];
    [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)k_in offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)v_in offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(q_bias.valid() ? q_bias.buf : dummy_) offset:(q_bias.valid() ? q_bias.offset : 0) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)(k_bias.valid() ? k_bias.buf : dummy_) offset:(k_bias.valid() ? k_bias.offset : 0) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)(v_bias.valid() ? v_bias.buf : dummy_) offset:(v_bias.valid() ? v_bias.offset : 0) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)(q_norm.valid() ? q_norm.buf : dummy_) offset:(q_norm.valid() ? q_norm.offset : 0) atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)(k_norm.valid() ? k_norm.buf : dummy_) offset:(k_norm.valid() ? k_norm.offset : 0) atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)(inv_freq ? inv_freq : dummy_) offset:0 atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)q_out offset:0 atIndex:9];
    [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:10];
    [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:11];
    [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:12];
    [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:13];
    [enc setBytes:&a length:sizeof(a) atIndex:14];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head + 2u * cfg.n_head_kv, n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_mla_prep(id enc_id, id q_in, id kv_b, id kv_a,
                                  id inv_freq, id q_out,
                                  id kv_k, id kv_v, id kv_ksc, id kv_vsc,
                                  uint32_t n_tok, uint32_t pos0, const BlockMlaConfig& cfg) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkMlaArgsCPU a{};
    a.n_tok = n_tok;
    a.pos0 = pos0;
    a.n_head = cfg.n_head;
    a.qk_nope_dim = cfg.qk_nope_dim;
    a.qk_rope_dim = cfg.qk_rope_dim;
    a.v_dim = cfg.v_dim;
    a.kv_lora_rank = cfg.kv_lora_rank;
    a.rope_mode = cfg.rope_mode;
    a.kv_cap = cfg.kv_cap;
    a.kv_bits = cfg.kv_bits;
    a.mscale = cfg.mscale;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_mla_prep")];
    [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)kv_b offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)kv_a offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(inv_freq ? inv_freq : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)q_out offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:7];
    [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:8];
    [enc setBytes:&a length:sizeof(a) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_attn_causal(id enc_id, id q_in, id kv_k, id kv_v, id kv_ksc, id kv_vsc, id out,
                                     uint32_t n_tok, uint32_t pos0, const BlockAttnConfig& cfg) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkAttnArgsCPU a{};
    a.n_tok = n_tok;
    a.pos0 = pos0;
    a.n_head = cfg.n_head;
    a.n_head_kv = cfg.n_head_kv;
    a.k_dim = cfg.head_dim;
    a.v_dim = cfg.v_head_dim;
    a.kv_cap = cfg.kv_cap;
    a.swa_win = cfg.swa_win;
    a.kv_bits = cfg.kv_bits;
    a.scale = (cfg.scale > 0.0f) ? cfg.scale : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
    a.softcap = cfg.softcap;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_attn_causal")];
    [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)out offset:0 atIndex:5];
    [enc setBytes:&a length:sizeof(a) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, n_tok, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void ModelBlocks::encode_moe_route(id enc_id, id logits, const NormVec& e_bias,
                                   id out_ids, id out_wts, id plan,
                                   uint32_t n_tok, const BlockMoeConfig& cfg,
                                   uint32_t gx_gu, uint32_t gx_dn) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkMoeRouteArgsCPU a{};
    a.n_tok = n_tok;
    a.n_expert = cfg.n_expert;
    a.topk = cfg.topk;
    a.mode = cfg.mode;
    a.n_group = cfg.n_group;
    a.topk_group = cfg.topk_group;
    a.norm_topk = cfg.norm_topk ? 1u : 0u;
    a.has_bias = e_bias.valid() ? 1u : 0u;
    a.routed_scale = cfg.routed_scale;
    a.gx_gu = gx_gu;
    a.gx_dn = gx_dn;

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_moe_route")];
    [enc setBuffer:(id<MTLBuffer>)logits offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)(e_bias.valid() ? e_bias.buf : dummy_) offset:(e_bias.valid() ? e_bias.offset : 0) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out_ids offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)out_wts offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)plan offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_moe_plan_build(id enc_id, id rids, id plan,
                                        uint32_t n_tok, uint32_t topk, uint32_t n_expert,
                                        uint32_t gx_gu, uint32_t gx_dn, uint32_t tile_m) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    G4MoePlanArgsCPU ma{};
    ma.n_tok = n_tok;
    ma.topk = topk;
    ma.n_expert = n_expert;
    ma.gx_gu = gx_gu;
    ma.gx_dn = gx_dn;
    ma.tile_m = tile_m | (1u << 16);
    [enc setComputePipelineState:ctx_.pipeline("gemma4", "g4_moe_plan_build")];
    [enc setBuffer:(id<MTLBuffer>)rids offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)plan offset:0 atIndex:1];
    [enc setBytes:&ma length:sizeof(ma) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_moe_combine(id enc_id, id exp_y, id rwts, id sh_y, id sh_g, id dst,
                                     uint32_t H, uint32_t T, uint32_t topk,
                                     bool has_shexp, bool has_sh_gate, bool add_to_dst) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkMoeCombArgsCPU a{H, T, topk,
                        (has_shexp ? 1u : 0u) | (has_sh_gate ? 2u : 0u) | (add_to_dst ? 4u : 0u)};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_moe_combine")];
    [enc setBuffer:(id<MTLBuffer>)exp_y offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)rwts offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(sh_y ? sh_y : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(sh_g ? sh_g : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)dst offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((T * H + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_argmax(id enc_id, id logits, uint64_t off, id out_id, uint32_t vocab) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_argmax")];
    [enc setBuffer:(id<MTLBuffer>)logits offset:off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)out_id offset:0 atIndex:1];
    [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace mi
