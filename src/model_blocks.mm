#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "model_blocks.hpp"
#include "prefix_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace mi {

namespace {

struct BlkNormArgsCPU {
    uint32_t H, T;
    float eps, scale;
    uint32_t flags, src_stride, dst_stride, pad;
};

struct BlkElemArgsCPU {
    uint32_t N, T, mode, flags;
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
    uint32_t n_part;
};

struct BlkArgmaxArgsCPU {
    uint32_t vocab, n_tok, n_part, pad;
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
                                int extra_meta,
                                int pin_priority) {
    if (tokens.empty() || state_bufs.empty()) return false;
    RamSlot* target = nullptr;
    bool exact_hit = false;
    for (auto& s : slots_) {
        if (s.tokens == tokens) {
            target = &s;
            exact_hit = true;
            break;
        }
    }
    if (!target) {
        if (slots_.size() < max_slots_) {
            slots_.emplace_back();
            target = &slots_.back();
        } else {
            auto victim = std::min_element(slots_.begin(), slots_.end(),
                                           [](const RamSlot& a, const RamSlot& b) {
                                               if (a.pin_priority != b.pin_priority) return a.pin_priority < b.pin_priority;
                                               return a.stamp < b.stamp;
                                           });
            target = &(*victim);
        }
    }
    if (target->bufs.size() != state_bufs.size()) {
        target->bufs.resize(state_bufs.size(), nil);
    }
    target->saved_bytes.assign(state_bufs.size(), 0u);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (size_t i = 0; i < state_bufs.size(); ++i) {
            const size_t sb = state_bufs[i].bytes;
            if (!state_bufs[i].buf || sb == 0) {
                target->bufs[i] = nil;
                continue;
            }
            const size_t cur_len = target->bufs[i] ? static_cast<size_t>([(id<MTLBuffer>)target->bufs[i] length]) : 0u;
            if (!target->bufs[i] || cur_len < sb || cur_len > sb * 2u + (1ull << 20)) {
                target->bufs[i] = ctx_.alloc_private(sb);
            }
            target->saved_bytes[i] = sb;
            [blit copyFromBuffer:(id<MTLBuffer>)state_bufs[i].buf sourceOffset:0
                        toBuffer:(id<MTLBuffer>)target->bufs[i] destinationOffset:0
                            size:sb];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "blk_ram_save");
    }
    target->tokens = tokens;
    target->extra_meta = extra_meta;
    target->pin_priority = exact_hit ? std::max(target->pin_priority, pin_priority) : pin_priority;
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
            const size_t rb = (i < best->saved_bytes.size() && best->saved_bytes[i] > 0u)
                                  ? std::min(best->saved_bytes[i], state_bufs[i].bytes)
                                  : state_bufs[i].bytes;
            if (!state_bufs[i].buf || rb == 0 || !best->bufs[i]) continue;
            [blit copyFromBuffer:(id<MTLBuffer>)best->bufs[i] sourceOffset:0
                        toBuffer:(id<MTLBuffer>)state_bufs[i].buf destinationOffset:0
                            size:rb];
        }
        [blit endEncoding];
        ctx_.commit_and_wait(cb, "blk_ram_restore");
    }
    out_tokens = best->tokens;
    if (out_extra_meta) *out_extra_meta = best->extra_meta;
    return static_cast<int>(best_len);
}

struct BlockStateMetaCPU {
    uint32_t ver;
    uint32_t arch_hash;
    int32_t  extra_meta;
    uint32_t nbuf;
};

bool BlockPrefixCache::save_disk(const std::string& path,
                                 uint64_t model_hash,
                                 uint32_t arch_hash,
                                 const std::vector<int>& tokens,
                                 const std::vector<StateBufferDesc>& state_bufs,
                                 int extra_meta) {
    if (path.empty() || tokens.empty() || state_bufs.empty()) return false;
    try {
        const size_t nbuf = state_bufs.size();
        const size_t hdr_slab_off = sizeof(BlockStateMetaCPU) + nbuf * sizeof(uint64_t);
        size_t total_raw = 0u;
        for (const auto& d : state_bufs) total_raw += d.bytes;
        if (total_raw == 0u) return false;
        const size_t total_state_bytes = hdr_slab_off + total_raw;

        id stage = ctx_.alloc_shared_uninit(total_state_bytes);
        uint8_t* stage_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        BlockStateMetaCPU bmeta{3u, arch_hash, static_cast<int32_t>(extra_meta), static_cast<uint32_t>(nbuf)};
        std::memcpy(stage_ptr, &bmeta, sizeof(bmeta));

        // Single GPU blit command buffer copies all active KV/state slabs at once!
        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t cur = hdr_slab_off;
            for (size_t i = 0; i < nbuf; ++i) {
                const uint64_t b = static_cast<uint64_t>(state_bufs[i].bytes);
                std::memcpy(stage_ptr + sizeof(BlockStateMetaCPU) + i * sizeof(uint64_t), &b, sizeof(uint64_t));
                if (b > 0u && state_bufs[i].buf != nil) {
                    [blit copyFromBuffer:(id<MTLBuffer>)state_bufs[i].buf sourceOffset:0
                                toBuffer:(id<MTLBuffer>)stage destinationOffset:cur
                                    size:static_cast<NSUInteger>(b)];
                    cur += static_cast<size_t>(b);
                }
            }
            [blit endEncoding];
            ctx_.commit_and_wait(cb, "blk_disk_save");
        }

        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash  = model_hash;
        hdr.pos         = static_cast<uint32_t>(tokens.size());
        hdr.reserved    = MICACHE_FLAG_ALIGNED16;
        hdr.state_bytes = static_cast<uint64_t>(total_state_bytes);

        const MultimodalCacheMeta mmeta{0, 0u};
        MicacheV3Ext v3{};
        v3.df_ring_valid_from = 0u;
        v3.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;
        v3.payload_hash = compute_micache_v3_hash(
            hdr, v3,
            tokens.data(), tokens.size() * sizeof(int),
            mmeta, nullptr, 0u,
            stage_ptr, total_state_bytes);

        const std::string tmp = path + ".tmp";
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        auto wr = [&](const void* p, size_t n) {
            os.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(n));
        };
        wr(&hdr, sizeof(hdr));
        wr(tokens.data(), tokens.size() * sizeof(int));
        wr(&mmeta, sizeof(mmeta));
        wr(&v3, sizeof(v3));
        const uint64_t cursor = sizeof(hdr) + tokens.size() * sizeof(int) + sizeof(mmeta) + sizeof(v3);
        const uint64_t aligned = micache_align16(cursor);
        if (aligned > cursor) {
            const uint8_t z[16] = {};
            wr(z, static_cast<size_t>(aligned - cursor));
        }
        wr(stage_ptr, total_state_bytes);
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
                                 uint64_t model_hash,
                                 uint32_t arch_hash,
                                 std::vector<int>& out_tokens,
                                 const std::vector<StateBufferDesc>& state_bufs,
                                 int* out_extra_meta) {
    if (path.empty() || state_bufs.empty()) return false;
    try {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        is.seekg(0, std::ios::end);
        const std::streamoff end_off = is.tellg();
        if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(end_off);
        is.seekg(0, std::ios::beg);

        auto rd = [&](void* p, size_t n) -> bool {
            is.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
            return is.gcount() == static_cast<std::streamsize>(n);
        };

        PrefixCacheHeader hdr{};
        if (!rd(&hdr, sizeof(hdr)) || !is_micache_v3(hdr)) return false;
        if (hdr.model_hash != model_hash || hdr.pos == 0u || hdr.pos > 1048576u) return false;

        std::vector<int> toks(hdr.pos);
        const uint64_t tok_bytes = static_cast<uint64_t>(hdr.pos) * sizeof(int);
        MultimodalCacheMeta mmeta{};
        MicacheV3Ext v3{};
        uint64_t cursor = sizeof(hdr) + tok_bytes + sizeof(mmeta) + sizeof(v3);
        if (cursor > fsz) return false;
        if (!rd(toks.data(), static_cast<size_t>(tok_bytes))) return false;
        if (!rd(&mmeta, sizeof(mmeta)) || mmeta.num_images != 0u) return false;
        if (!rd(&v3, sizeof(v3)) || (v3.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) return false;

        const uint64_t state_off = micache_align16(cursor);
        if (state_off > fsz || hdr.state_bytes != fsz - state_off) return false;
        if (hdr.state_bytes < sizeof(BlockStateMetaCPU)) return false;
        is.seekg(static_cast<std::streamoff>(state_off), std::ios::beg);

        id stage = ctx_.alloc_shared_uninit(static_cast<size_t>(hdr.state_bytes));
        uint8_t* stage_ptr = static_cast<uint8_t*>([(id<MTLBuffer>)stage contents]);
        if (!rd(stage_ptr, static_cast<size_t>(hdr.state_bytes))) return false;

        const uint64_t got_hash = compute_micache_v3_hash(
            hdr, v3,
            toks.data(), static_cast<size_t>(tok_bytes),
            mmeta, nullptr, 0u,
            stage_ptr, static_cast<size_t>(hdr.state_bytes));
        if (got_hash != v3.payload_hash) return false;

        BlockStateMetaCPU bmeta{};
        std::memcpy(&bmeta, stage_ptr, sizeof(bmeta));
        if (bmeta.ver != 3u || bmeta.arch_hash != arch_hash || bmeta.nbuf != state_bufs.size()) return false;
        const size_t hdr_slab_off = sizeof(BlockStateMetaCPU) + state_bufs.size() * sizeof(uint64_t);
        if (hdr.state_bytes < hdr_slab_off) return false;

        size_t sum_b = 0u;
        for (size_t i = 0; i < state_bufs.size(); ++i) {
            uint64_t b = 0u;
            std::memcpy(&b, stage_ptr + sizeof(BlockStateMetaCPU) + i * sizeof(uint64_t), sizeof(uint64_t));
            if (b > state_bufs[i].bytes || b > hdr.state_bytes - hdr_slab_off - sum_b) return false;
            sum_b += static_cast<size_t>(b);
        }
        if (hdr_slab_off + sum_b != hdr.state_bytes) return false;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t cur = hdr_slab_off;
            for (size_t i = 0; i < state_bufs.size(); ++i) {
                uint64_t b = 0u;
                std::memcpy(&b, stage_ptr + sizeof(BlockStateMetaCPU) + i * sizeof(uint64_t), sizeof(uint64_t));
                if (b > 0u && state_bufs[i].buf != nil) {
                    [blit copyFromBuffer:(id<MTLBuffer>)stage sourceOffset:cur
                                toBuffer:(id<MTLBuffer>)state_bufs[i].buf destinationOffset:0
                                    size:static_cast<NSUInteger>(b)];
                    cur += static_cast<size_t>(b);
                }
            }
            [blit endEncoding];
            ctx_.commit_and_wait(cb, "blk_disk_load");
        }
        out_tokens = std::move(toks);
        if (out_extra_meta) *out_extra_meta = static_cast<int>(bmeta.extra_meta);
        return true;
    } catch (...) {
        return false;
    }
}

bool BlockPrefixCache::peek_disk_meta(const std::string& path,
                                      uint64_t model_hash,
                                      uint32_t arch_hash,
                                      int* out_extra_meta,
                                      uint32_t* out_ntok) {
    if (path.empty()) return false;
    try {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        is.seekg(0, std::ios::end);
        const std::streamoff end_off = is.tellg();
        if (end_off < static_cast<std::streamoff>(sizeof(PrefixCacheHeader))) return false;
        const uint64_t fsz = static_cast<uint64_t>(end_off);
        is.seekg(0, std::ios::beg);

        auto rd = [&](void* p, size_t n) -> bool {
            is.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n));
            return is.gcount() == static_cast<std::streamsize>(n);
        };
        PrefixCacheHeader hdr{};
        if (!rd(&hdr, sizeof(hdr)) || !is_micache_v3(hdr)) return false;
        if (hdr.model_hash != model_hash || hdr.pos == 0u || hdr.pos > 1048576u) return false;

        const uint64_t cursor = sizeof(hdr) + static_cast<uint64_t>(hdr.pos) * sizeof(int) +
                                sizeof(MultimodalCacheMeta) + sizeof(MicacheV3Ext);
        const uint64_t state_off = micache_align16(cursor);
        if (state_off + sizeof(BlockStateMetaCPU) > fsz) return false;
        is.seekg(static_cast<std::streamoff>(state_off), std::ios::beg);
        BlockStateMetaCPU bmeta{};
        if (!rd(&bmeta, sizeof(bmeta)) || bmeta.ver != 3u || bmeta.arch_hash != arch_hash) return false;
        if (out_extra_meta) *out_extra_meta = static_cast<int>(bmeta.extra_meta);
        if (out_ntok) *out_ntok = hdr.pos;
        return true;
    } catch (...) {
        return false;
    }
}

// =================================================================================================
// ModelBlocks
// =================================================================================================
ModelBlocks::ModelBlocks(MetalContext& ctx, LinearOps& lin) : ctx_(ctx), lin_(lin) {}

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

id ModelBlocks::pso_m4(const std::string& name) {
    const std::string key = "m4:" + name;
    auto it = pso_.find(key);
    if (it != pso_.end()) return it->second;
    id p = ctx_.pipeline("fnx_m4", name);
    pso_.emplace(key, p);
    return p;
}

void ModelBlocks::ensure_attn_part(size_t bytes) {
    if (bytes <= attn_part_bytes_ && buf_attn_part_ != nil) return;
    attn_part_bytes_ = std::max<size_t>(bytes, 256u * 1024u);
    buf_attn_part_ = ctx_.alloc_private(attn_part_bytes_);
}

void ModelBlocks::ensure_am_part(size_t count) {
    if (count <= am_part_cap_ && buf_am_v_ != nil && buf_am_i_ != nil) return;
    am_part_cap_ = std::max<size_t>(count, 1024u);
    buf_am_v_ = ctx_.alloc_private(am_part_cap_ * sizeof(float));
    buf_am_i_ = ctx_.alloc_private(am_part_cap_ * sizeof(uint32_t));
}

id ModelBlocks::build_inv_freq_buffer(const RopeSpec& sp, float* out_effective_mscale) const {
    const uint32_t half = std::max(1u, sp.rot_dim / 2u);
    std::vector<float> inv_f(half);
    float eff_mscale = 1.0f;
    auto yarn_mscale = [](double scale, double m) -> double {
        return (scale <= 1.0) ? 1.0 : (0.1 * m * std::log(scale) + 1.0);
    };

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
        }
        inv_f[i] = static_cast<float>(f);
    }
    if (sp.schedule == RopeSchedule::YARN && sp.factor > 1.0) {
        if (sp.mscale_all_dim > 0.0f) {
            eff_mscale = static_cast<float>(yarn_mscale(sp.factor, sp.mscale) /
                                            yarn_mscale(sp.factor, sp.mscale_all_dim));
        } else {
            eff_mscale = static_cast<float>(yarn_mscale(sp.factor, sp.mscale));
        }
    }
    if (out_effective_mscale) *out_effective_mscale = eff_mscale;
    return ctx_.alloc_shared_copy(inv_f.data(), inv_f.size() * sizeof(float));
}

void ModelBlocks::encode_rmsnorm(id enc_id, id x, uint64_t x_off, const NormVec& w, id y, uint64_t y_off,
                                 uint32_t H, uint32_t T, float eps, bool add_one, float scale,
                                 uint32_t src_stride, uint32_t dst_stride, bool out_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t s_str = src_stride ? src_stride : H;
    const uint32_t d_str = dst_stride ? dst_stride : H;
    const bool vec4 = ((H & 3u) == 0u) && ((s_str & 3u) == 0u) && ((d_str & 3u) == 0u) &&
                      ((x_off & 15ull) == 0ull) && ((y_off & (out_f16 ? 7ull : 15ull)) == 0ull) &&
                      (!w.valid() || (w.offset & 15ull) == 0ull);
    BlkNormArgsCPU a{H, T, eps, scale,
                     (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u) | (vec4 ? 4u : 0u) | (out_f16 ? 8u : 0u),
                     src_stride, dst_stride, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_rmsnorm")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)(w.valid() ? w.buf : dummy_) offset:(w.valid() ? w.offset : 0) atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_rmsnorm(id enc_id, id x, uint64_t x_off, id dx, uint64_t dx_off,
                                     const NormVec& w, id y, uint64_t y_off,
                                     uint32_t H, uint32_t T, float eps, bool add_one, float scale,
                                     bool out_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool vec4 = ((H & 3u) == 0u) && ((x_off & 15ull) == 0ull) && ((dx_off & 15ull) == 0ull) &&
                      ((y_off & (out_f16 ? 7ull : 15ull)) == 0ull) && (!w.valid() || (w.offset & 15ull) == 0ull);
    BlkNormArgsCPU a{H, T, eps, scale,
                     (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u) | (vec4 ? 4u : 0u) | (out_f16 ? 8u : 0u),
                     0u, 0u, 0u};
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
    const bool vec4 = ((H & 3u) == 0u) && ((x_off & 15ull) == 0ull) && ((dy_off & 15ull) == 0ull) &&
                      (!w.valid() || (w.offset & 15ull) == 0ull);
    BlkNormArgsCPU a{H, T, eps, 1.0f,
                     (w.valid() ? 1u : 0u) | (add_one ? 2u : 0u) | (vec4 ? 4u : 0u),
                     0u, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_post_norm_add")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)dy offset:dy_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(w.valid() ? w.buf : dummy_) offset:(w.valid() ? w.offset : 0) atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_post_norm_add_rmsnorm(id enc_id, id x, uint64_t x_off, id dy, uint64_t dy_off,
                                               const NormVec& w_post, const NormVec& w_next, id y, uint64_t y_off,
                                               uint32_t H, uint32_t T, float eps,
                                               bool add_one_post, bool add_one_next, float scale, bool out_f16) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool vec4 = ((H & 3u) == 0u) && ((x_off & 15ull) == 0ull) && ((dy_off & 15ull) == 0ull) &&
                      ((y_off & (out_f16 ? 7ull : 15ull)) == 0ull) &&
                      (!w_post.valid() || (w_post.offset & 15ull) == 0ull) &&
                      (!w_next.valid() || (w_next.offset & 15ull) == 0ull);
    const uint32_t flags = (w_post.valid() ? 1u : 0u) | (add_one_post ? 2u : 0u) |
                           (vec4 ? 4u : 0u) | (out_f16 ? 8u : 0u) |
                           (w_next.valid() ? 16u : 0u) | (add_one_next ? 32u : 0u);
    BlkNormArgsCPU a{H, T, eps, scale, flags, 0u, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_post_norm_add_rmsnorm")];
    [enc setBuffer:(id<MTLBuffer>)x offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)dy offset:dy_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(w_post.valid() ? w_post.buf : dummy_) offset:(w_post.valid() ? w_post.offset : 0) atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(w_next.valid() ? w_next.buf : dummy_) offset:(w_next.valid() ? w_next.offset : 0) atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_bias(id enc_id, id y, uint64_t y_off, const NormVec& b, uint32_t N, uint32_t T) {
    if (!b.valid()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool vec4 = ((N & 3u) == 0u) && ((y_off & 15ull) == 0ull) && ((b.offset & 15ull) == 0ull);
    BlkElemArgsCPU a{N, T, 0u, vec4 ? 1u : 0u};
    const uint32_t tot = vec4 ? (T * (N >> 2)) : (T * N);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_add_bias")];
    [enc setBuffer:(id<MTLBuffer>)y offset:y_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b.buf offset:b.offset atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_add_inplace(id enc_id, id a_buf, uint64_t a_off, id b_buf, uint64_t b_off, uint32_t N) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool vec4 = ((N & 3u) == 0u) && ((a_off & 15ull) == 0ull) && ((b_off & 15ull) == 0ull);
    BlkElemArgsCPU p{N, 1u, 0u, vec4 ? 1u : 0u};
    const uint32_t tot = vec4 ? (N >> 2) : N;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_add_inplace")];
    [enc setBuffer:(id<MTLBuffer>)a_buf offset:a_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b_buf offset:b_off atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_ffn_act(id enc_id, id g, uint64_t g_off, id u, uint64_t u_off, id out, uint64_t out_off,
                                 uint32_t N, uint32_t act_mode) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool vec4 = ((N & 3u) == 0u) && ((g_off & 15ull) == 0ull) &&
                      ((u_off & 15ull) == 0ull) && ((out_off & 15ull) == 0ull);
    BlkElemArgsCPU a{N, 1u, act_mode, vec4 ? 1u : 0u};
    const uint32_t tot = vec4 ? (N >> 2) : N;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_ffn_act")];
    [enc setBuffer:(id<MTLBuffer>)g offset:g_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)u offset:u_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out offset:out_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_ffn_act_f16(id enc_id, id g_f16, uint64_t g_off, id u_f16, uint64_t u_off,
                                     uint32_t N, uint32_t act_mode) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    BlkElemArgsCPU a{N, 1u, act_mode, 1u};
    const uint32_t tot = N >> 2;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_ffn_act_f16")];
    [enc setBuffer:(id<MTLBuffer>)g_f16 offset:g_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)u_f16 offset:u_off atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

bool ModelBlocks::encode_attn_causal(id enc_id, id q_in, id kv_k, id kv_v, id kv_ksc, id kv_vsc, id out,
                                     uint32_t n_tok, uint32_t pos0, const BlockAttnConfig& cfg, bool out_f16) {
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
    a.n_part = 0u;

    static const bool disable_fa = []() {
        const char* e = std::getenv("RAWMETAL_BLK_NO_FA");
        return e && std::atoi(e) != 0;
    }();
    static const bool disable_m4_fa = []() {
        const char* e = std::getenv("RAWMETAL_BLK_NO_M4_FA");
        return e && std::atoi(e) != 0;
    }();
    static const bool force_m4_fa = []() {
        const char* e = std::getenv("RAWMETAL_BLK_FORCE_M4_FA");
        return e && std::atoi(e) != 0;
    }();

    // Fast path A0: Metal 4 MPP / Apple10 NAX FlashAttention2 Prefill (3-4x faster on M5 Max!)
    if (!disable_fa && !disable_m4_fa && lin_.has_metal4() && (ctx_.is_apple10_m5() || force_m4_fa) && n_tok >= 32u) {
        const char* m4_fa = nullptr;
        uint32_t bq = 32u;
        if (cfg.head_dim == 64u && cfg.v_head_dim == 64u)        { m4_fa = "blk_attn_pf_m4_64_64";   bq = 32u; }
        else if (cfg.head_dim == 128u && cfg.v_head_dim == 128u) { m4_fa = "blk_attn_pf_m4_128_128"; bq = 32u; }
        else if (cfg.head_dim == 192u && cfg.v_head_dim == 128u) { m4_fa = "blk_attn_pf_m4_192_128"; bq = 32u; }
        else if (cfg.head_dim == 256u && cfg.v_head_dim == 256u) { m4_fa = "blk_attn_pf_m4_256_256"; bq = 16u; }
        if (m4_fa) {
            a.n_part = out_f16 ? 1u : 0u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(m4_fa)];
            [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)out offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((n_tok + bq - 1u) / bq, cfg.n_head, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return out_f16;
        }
    }

    // Fast path A: Hardware Tiled simdgroup_half8x8 FlashAttention Prefill (n_tok >= 16)
    if (!disable_fa && n_tok >= 16u) {
        const char* fa_name = nullptr;
        uint32_t bq = 32u;
        if (cfg.head_dim == 64u && cfg.v_head_dim == 64u)        { fa_name = "blk_attn_pf_mma_64_64";   bq = 32u; }
        else if (cfg.head_dim == 128u && cfg.v_head_dim == 128u) { fa_name = "blk_attn_pf_mma_128_128"; bq = 16u; }
        else if (cfg.head_dim == 192u && cfg.v_head_dim == 128u) { fa_name = "blk_attn_pf_mma_192_128"; bq = 16u; }
        else if (cfg.head_dim == 256u && cfg.v_head_dim == 256u) { fa_name = "blk_attn_pf_mma_256_256"; bq = 8u;  }
        if (fa_name) {
            a.n_part = out_f16 ? 1u : 0u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk(fa_name)];
            [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)out offset:0 atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((n_tok + bq - 1u) / bq, cfg.n_head, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return out_f16;
        }
    }

    // Fast path B: Vectorized Split-K FlashDecoding for long-context decode / PLD verify (n_tok <= 8, eff_seq >= 256)
    const uint32_t max_pos = pos0 + n_tok;
    const uint32_t eff_seq = (cfg.swa_win > 0u) ? std::min(max_pos, cfg.swa_win) : max_pos;
    if (!disable_fa && n_tok <= 8u && eff_seq >= 256u) {
        const uint32_t gqa = (cfg.n_head_kv > 0u && (cfg.n_head % cfg.n_head_kv) == 0u)
                                 ? (cfg.n_head / cfg.n_head_kv)
                                 : 1u;
        const bool use_gqa_splitk = (cfg.head_dim == 128u && cfg.v_head_dim == 128u &&
                                     (gqa == 2u || gqa == 3u || gqa == 4u));
        const bool use_gqa2_d256  = (cfg.head_dim == 256u && cfg.v_head_dim == 256u && gqa == 2u);
        const uint32_t grid_x = (use_gqa_splitk || use_gqa2_d256) ? cfg.n_head_kv : cfg.n_head;
        const uint32_t max_p  = std::min<uint32_t>(32u, eff_seq / 64u);
        const uint32_t base_p = (eff_seq >= 1024u) ? 16u : 8u;
        const uint32_t want_p = (256u + grid_x * n_tok - 1u) / std::max<uint32_t>(1u, grid_x * n_tok);
        const uint32_t n_part = std::clamp(std::max(base_p, want_p), 4u, std::max<uint32_t>(4u, max_p));
        a.n_part = n_part;

        const size_t need_bytes = static_cast<size_t>(n_tok) * cfg.n_head * n_part * (cfg.v_head_dim + 2u) * sizeof(float);
        ensure_attn_part(need_bytes);

        const char* sk_name = "blk_attn_decode_splitk";
        if (use_gqa_splitk) {
            if (gqa == 2u)      sk_name = "blk_attn_decode_splitk_gqa2";
            else if (gqa == 3u) sk_name = "blk_attn_decode_splitk_gqa3";
            else                sk_name = "blk_attn_decode_splitk_gqa4";
        } else if (use_gqa2_d256) {
            sk_name = "blk_attn_decode_splitk_gqa2_d256";
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk(sk_name)];
        [enc setBuffer:(id<MTLBuffer>)q_in offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)kv_k offset:0 atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)kv_v offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)(kv_ksc ? kv_ksc : dummy_) offset:0 atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)(kv_vsc ? kv_vsc : dummy_) offset:0 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)buf_attn_part_ offset:0 atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, n_tok, n_part)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_attn_decode_merge")];
        BlkAttnArgsCPU am = a;
        if (out_f16) am.n_part |= 0x80000000u;
        [enc setBuffer:(id<MTLBuffer>)buf_attn_part_ offset:0 atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out offset:0 atIndex:1];
        [enc setBytes:&am length:sizeof(am) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(cfg.n_head, n_tok, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return out_f16;
    }

    // Fallback C: Vectorized single-stage causal attention
    if (out_f16) a.n_part = 0x80000000u;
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
    return out_f16;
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
    const bool vec4 = ((H & 3u) == 0u);
    BlkMoeCombArgsCPU a{H, T, topk,
                        (has_shexp ? 1u : 0u) | (has_sh_gate ? 2u : 0u) |
                        (add_to_dst ? 4u : 0u) | (vec4 ? 8u : 0u)};
    const uint32_t tot = vec4 ? (T * (H >> 2)) : (T * H);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_moe_combine")];
    [enc setBuffer:(id<MTLBuffer>)exp_y offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)rwts offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)(sh_y ? sh_y : dummy_) offset:0 atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)(sh_g ? sh_g : dummy_) offset:0 atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)dst offset:0 atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((tot + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void ModelBlocks::encode_argmax_batch(id enc_id, id logits, uint64_t off, id out_ids, uint32_t vocab, uint32_t n_tok) {
    if (n_tok == 0u || vocab == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (n_tok == 1u && vocab < 4096u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_argmax")];
        [enc setBuffer:(id<MTLBuffer>)logits offset:off atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_ids offset:0 atIndex:1];
        [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    const uint32_t n_part = std::clamp<uint32_t>((vocab + 1023u) / 1024u, 1u, 128u);
    ensure_am_part(static_cast<size_t>(n_tok) * n_part);
    BlkArgmaxArgsCPU a{vocab, n_tok, n_part, 0u};

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_argmax_part")];
    [enc setBuffer:(id<MTLBuffer>)logits offset:off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_am_v_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)buf_am_i_ offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_part, n_tok, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_argmax_final")];
    [enc setBuffer:(id<MTLBuffer>)buf_am_v_ offset:0 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)buf_am_i_ offset:0 atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out_ids offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void ModelBlocks::encode_argmax(id enc_id, id logits, uint64_t off, id out_id, uint32_t vocab) {
    encode_argmax_batch(enc_id, logits, off, out_id, vocab, 1u);
}

void ModelBlocks::encode_softcap(id enc_id, id logits, uint64_t off, uint32_t count, float cap) {
    if (count == 0u || cap <= 0.0f) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    struct { uint32_t count; float cap; } a{count, cap};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_blk("blk_softcap")];
    [enc setBuffer:(id<MTLBuffer>)logits offset:off atIndex:0];
    [enc setBytes:&a length:sizeof(a) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace mi
