#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace mi {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline float fp16_bits_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Mirrors shaders/flashnext.metal::FnxGemvArgs
struct FnxGemvArgsCPU {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t row_bytes;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t n_tok;
    uint32_t hc;
    float eps;
};

// Mirrors shaders/flashnext_m4.metal::FnxMppArgs
struct FnxMppArgsCPU {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t pad;
};

// Mirrors shaders/flashnext_m4.metal::FnxM4MlxGemmArgs
struct FnxM4MlxGemmArgsCPU {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t w_row_u32;
    uint32_t sb_row_u16;
    uint32_t group_shift;
    uint32_t sb_is_f16;
    uint32_t flags;
};

inline uint32_t mlx_fused_max_m(bool is_apple10) {
    static const int env_v = []() {
        const char* e = std::getenv("RAWMETAL_MLX_FUSED_MAX_M");
        return e ? std::atoi(e) : -1;
    }();
    if (env_v >= 0) return static_cast<uint32_t>(env_v);
    // 1-pass TGSM matmul2d beats 2-pass dq+fnx_mpp below the DRAM/compute ridge point (M<=32 on Apple7, M<=128 on Apple10).
    return is_apple10 ? 128u : 32u;
}

// Mirrors shaders/gemma4.metal::G4SgGemmArgs
struct G4SgGemmArgsCPU {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t row_bytes;
};

// Mirrors shaders/gemma4.metal::G4FfnGuArgs
struct G4FfnGuArgsCPU {
    uint32_t n_in;
    uint32_t n_ff;
    uint32_t row_bytes;
    uint32_t flags;
};

// Mirrors shaders/gemma4.metal::G4MlxArgs
struct G4MlxArgsCPU {
    uint32_t n_in;
    uint32_t n_out;
    uint32_t w_row_u32;
    uint32_t sb_row_u16;
    uint32_t n_tok;
    uint32_t group_shift;
    uint32_t sb_is_f16;
    uint32_t flags;
};

// Mirrors shaders/gemma4.metal::G4MlxMoeArgs & G4M4MlxMoeArgs
struct G4MlxMoeArgsCPU {
    uint64_t w_gu_stride_u32;
    uint64_t sb_gu_stride_u16;
    uint64_t w_dn_stride_u32;
    uint64_t sb_dn_stride_u16;
    uint32_t w_gu_row_u32;
    uint32_t sb_gu_row_u16;
    uint32_t w_dn_row_u32;
    uint32_t sb_dn_row_u16;
    uint32_t n_embd;
    uint32_t n_ff_exp;
    uint32_t n_tok;
    uint32_t topk;
    uint32_t n_expert;
    uint32_t group_shift;
    uint32_t sb_is_f16;
    uint32_t tile_m;
};

// Mirrors shaders/gemma4.metal::G4MoeArgs & shaders/flashnext_m4.metal::G4M4MoeArgs
struct G4MoeArgsCPU {
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t gu_stride;
    uint64_t d_stride;
    uint32_t gu_row;
    uint32_t d_row;
    uint32_t n_embd;
    uint32_t n_ff_exp;
    uint32_t n_tok;
    uint32_t topk;
    uint32_t n_expert;
    uint32_t gx_gu;
    uint32_t gx_dn;
    uint32_t has_down_scale;
    uint32_t separate_up;
    uint32_t tile_m;
};

// Mirrors shaders/gemma4.metal::G4MlxEmbedArgs
struct G4MlxEmbedArgsCPU {
    uint32_t n_embd;
    uint32_t w_row_u32;
    uint32_t sb_row_u16;
    uint32_t n_tok;
    uint32_t group_shift;
    uint32_t sb_is_f16;
    float scale;
    uint32_t pad;
};

inline uint32_t fnx_unit_for_type(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q8_0:
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::IQ4_NL:
        case GgmlType::IQ4_XS:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return 32u;
        default:
            return 16u;
    }
}

} // namespace

const char* linear_mlx_suffix(uint32_t type) {
    switch (linear_mlx_bits(type)) {
        case 2u: return "q2";
        case 3u: return "q3";
        case 4u: return "q4";
        case 5u: return "q5";
        case 6u: return "q6";
        case 8u: return "q8";
        default: return nullptr;
    }
}

const char* linear_ggml_suffix(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:     return "f32";
        case GgmlType::F16:     return "f16";
        case GgmlType::BF16:    return "bf16";
        case GgmlType::Q8_0:    return "q8_0";
        case GgmlType::Q4_0:    return "q4_0";
        case GgmlType::Q4_1:    return "q4_1";
        case GgmlType::Q5_0:    return "q5_0";
        case GgmlType::Q5_1:    return "q5_1";
        case GgmlType::Q2_0:    return "q2_0";
        case GgmlType::Q2_K:    return "q2_k";
        case GgmlType::Q3_K:    return "q3_k";
        case GgmlType::Q4_K:    return "q4_k";
        case GgmlType::Q5_K:    return "q5_k";
        case GgmlType::Q6_K:    return "q6_k";
        case GgmlType::IQ4_NL:  return "iq4_nl";
        case GgmlType::IQ4_XS:  return "iq4_xs";
        case GgmlType::IQ3_S:   return "iq3_s";
        case GgmlType::IQ3_XXS: return "iq3_xxs";
        case GgmlType::IQ2_XXS: return "iq2_xxs";
        case GgmlType::IQ2_XS:  return "iq2_xs";
        case GgmlType::IQ2_S:   return "iq2_s";
        default:                return nullptr;
    }
}

bool linear_g4_fused_supported(uint32_t type) {
    if (linear_mlx_suffix(type) != nullptr) return true;
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q8_0:
        case GgmlType::Q6_K:
        case GgmlType::Q5_K:
        case GgmlType::Q4_K:
        case GgmlType::Q4_0:
        case GgmlType::BF16:
        case GgmlType::F16:
        case GgmlType::F32:
            return true;
        default:
            return false;
    }
}

std::string linear_format_label(const LinearWeight& w) {
    if (w.is_mlx()) {
        return "MLX-Q" + std::to_string(w.mlx_bits) + "_G" + std::to_string(w.mlx_group);
    }
    return std::string(ggml_type_name(w.type));
}

const Json* find_mlx_quant_override(const Json* qcfg, const std::string& base) {
    if (!qcfg || !qcfg->is_object()) return nullptr;
    auto lookup = [&](const std::string& k) -> const Json* {
        if (qcfg->contains(k)) {
            const Json& v = (*qcfg)[k];
            if (v.is_object()) return &v;
        }
        return nullptr;
    };
    if (const Json* p = lookup(base)) return p;
    static const char* kStrips[] = {"language_model.", "model."};
    for (const char* pfx : kStrips) {
        size_t len = std::strlen(pfx);
        if (base.size() > len && base.compare(0, len, pfx) == 0) {
            if (const Json* p = lookup(base.substr(len))) return p;
        }
    }
    if (base.size() > 15 && base.compare(0, 15, "language_model.") == 0) {
        std::string tail = base.substr(15);
        if (tail.size() > 6 && tail.compare(0, 6, "model.") == 0) {
            if (const Json* p = lookup(tail.substr(6))) return p;
        }
    }
    return nullptr;
}

LinearWeight bind_safetensors_linear(const SafetensorsStore& store,
                                     const std::string& base,
                                     const Json* qcfg,
                                     uint32_t default_group,
                                     bool required) {
    LinearWeight r{};
    TensorView wv = store.get_optional(base + ".weight");
    if (!wv.valid()) {
        if (required) throw std::runtime_error("LinearOps: missing required safetensors weight '" + base + ".weight'");
        return r;
    }
    const size_t nd = wv.shape.size();
    if (nd < 1 || nd > 3) {
        throw std::runtime_error("LinearOps: unexpected rank " + std::to_string(nd) + " for '" + base + ".weight'");
    }
    TensorView sv = store.get_optional(base + ".scales");
    TensorView bv = store.get_optional(base + ".biases");
    if (sv.valid() && bv.valid() && wv.dtype == DType::U32) {
        uint32_t grp = default_group;
        uint32_t cfg_bits = 0u;
        if (const Json* sub = find_mlx_quant_override(qcfg, base)) {
            if (sub->contains("group_size")) grp = static_cast<uint32_t>((*sub)["group_size"].as_int(default_group));
            if (sub->contains("bits"))       cfg_bits = static_cast<uint32_t>((*sub)["bits"].as_int(0));
        }
        if (grp != 32u && grp != 64u && grp != 128u) {
            throw std::runtime_error("LinearOps: unsupported MLX group_size=" + std::to_string(grp) + " for " + base);
        }
        if (sv.dtype != DType::BF16 && sv.dtype != DType::F16) {
            throw std::runtime_error("LinearOps: unsupported MLX scales dtype for " + base);
        }
        const uint32_t n_exp = (nd == 3) ? static_cast<uint32_t>(wv.shape[0]) : 0u;
        const uint32_t rows  = static_cast<uint32_t>(wv.shape[nd - 2]);
        const uint32_t w_u32 = static_cast<uint32_t>(wv.shape[nd - 1]);
        const uint32_t n_grp = static_cast<uint32_t>(sv.shape[nd - 1]);
        const uint32_t cols  = n_grp * grp;
        const uint32_t bits  = (cols > 0u) ? ((w_u32 * 32u) / cols) : 0u;
        if (bits != 2u && bits != 3u && bits != 4u && bits != 5u && bits != 6u && bits != 8u) {
            throw std::runtime_error("LinearOps: unsupported MLX bits=" + std::to_string(bits) +
                                     " (w_u32=" + std::to_string(w_u32) + ", cols=" + std::to_string(cols) +
                                     ", grp=" + std::to_string(grp) + ") for " + base);
        }
        if ((w_u32 * 32u) != (cols * bits)) {
            throw std::runtime_error("LinearOps: MLX packed width mismatch for " + base +
                                     " (w_u32=" + std::to_string(w_u32) + ", cols=" + std::to_string(cols) +
                                     ", bits=" + std::to_string(bits) + ")");
        }
        if (cfg_bits != 0u && cfg_bits != bits) {
            throw std::runtime_error("LinearOps: config bits=" + std::to_string(cfg_bits) +
                                     " disagrees with tensor bits=" + std::to_string(bits) + " for " + base);
        }
        r.buf           = wv.buffer;
        r.offset        = wv.offset;
        r.bytes         = wv.nbytes;
        r.rows          = rows;
        r.cols          = cols;
        r.row_bytes     = w_u32 * 4u;
        r.type          = linear_mlx_type_from_bits(bits);
        r.n_experts     = n_exp;
        r.exp_stride    = (nd == 3) ? (static_cast<uint64_t>(rows) * static_cast<uint64_t>(r.row_bytes)) : 0ull;
        r.scales_buf    = sv.buffer;
        r.scales_off    = sv.offset;
        r.biases_buf    = bv.buffer;
        r.biases_off    = bv.offset;
        r.mlx_bits      = bits;
        r.mlx_group     = grp;
        r.mlx_sb_f16    = (sv.dtype == DType::F16) ? 1u : 0u;
        r.sb_row_bytes  = n_grp * 2u;
        r.sb_exp_stride = (nd == 3) ? (static_cast<uint64_t>(rows) * static_cast<uint64_t>(r.sb_row_bytes)) : 0ull;
        return r;
    }

    // Unquantized HF/MLX dense weight (BF16, F16, or F32)
    uint32_t ggml_t = 0u;
    uint32_t elem_b = 2u;
    if (wv.dtype == DType::BF16) {
        ggml_t = static_cast<uint32_t>(GgmlType::BF16);
        elem_b = 2u;
    } else if (wv.dtype == DType::F16) {
        ggml_t = static_cast<uint32_t>(GgmlType::F16);
        elem_b = 2u;
    } else if (wv.dtype == DType::F32) {
        ggml_t = static_cast<uint32_t>(GgmlType::F32);
        elem_b = 4u;
    } else {
        throw std::runtime_error("LinearOps: unsupported unquantized weight dtype for " + base);
    }
    r.buf        = wv.buffer;
    r.offset     = wv.offset;
    r.bytes      = wv.nbytes;
    r.n_experts  = (nd == 3) ? static_cast<uint32_t>(wv.shape[0]) : 0u;
    r.rows       = (nd >= 2) ? static_cast<uint32_t>(wv.shape[nd - 2]) : 1u;
    r.cols       = static_cast<uint32_t>(wv.shape[nd - 1]);
    r.row_bytes  = r.cols * elem_b;
    r.type       = ggml_t;
    r.exp_stride = (nd == 3) ? (static_cast<uint64_t>(r.rows) * static_cast<uint64_t>(r.row_bytes)) : 0ull;
    return r;
}

LinearWeight bind_gguf_linear(const GgufModelMeta& meta,
                              const std::vector<id>& shard_bufs,
                              const std::string& name,
                              bool required) {
    LinearWeight r{};
    auto it = meta.by_canonical.find(name);
    if (it == meta.by_canonical.end()) {
        if (required) throw std::runtime_error("LinearOps: missing required GGUF tensor '" + name + "'");
        return r;
    }
    const GgufTensorEntry& e = meta.tensors[it->second];
    if (e.shard_idx >= shard_bufs.size() || shard_bufs[e.shard_idx] == nil) {
        throw std::runtime_error("LinearOps: invalid shard index for GGUF tensor '" + name + "'");
    }
    r.buf    = shard_bufs[e.shard_idx];
    r.offset = e.file_offset;
    r.bytes  = e.nbytes;
    r.type   = e.ggml_type;
    if (e.dims.size() == 1) {
        r.rows = static_cast<uint32_t>(e.dims[0]);
        r.cols = 1u;
        r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.rows));
    } else if (e.dims.size() == 2) {
        r.rows = static_cast<uint32_t>(e.dims[0]);
        r.cols = static_cast<uint32_t>(e.dims[1]);
        r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.cols));
    } else if (e.dims.size() == 3) {
        r.n_experts = static_cast<uint32_t>(e.dims[0]);
        r.rows = static_cast<uint32_t>(e.dims[1]);
        r.cols = static_cast<uint32_t>(e.dims[2]);
        r.row_bytes = static_cast<uint32_t>(ggml_row_bytes(e.ggml_type, r.cols));
        r.exp_stride = static_cast<uint64_t>(r.rows) * static_cast<uint64_t>(r.row_bytes);
    } else {
        throw std::runtime_error("LinearOps: unsupported GGUF tensor rank " + std::to_string(e.dims.size()) + " for '" + name + "'");
    }
    return r;
}

void dequantize_linear_row(const LinearWeight& w, uint32_t row, float* out_f32, uint32_t expert_idx) {
    if (!w.valid() || row >= w.rows) {
        throw std::runtime_error("dequantize_linear_row: invalid weight or out-of-range row");
    }
    const uint8_t* w_base = static_cast<const uint8_t*>([(id<MTLBuffer>)w.buf contents]);
    if (!w_base) throw std::runtime_error("dequantize_linear_row: weight buffer not CPU-accessible");
    const uint64_t row_off = w.offset + static_cast<uint64_t>(expert_idx) * w.exp_stride +
                             static_cast<uint64_t>(row) * static_cast<uint64_t>(w.row_bytes);
    if (!w.is_mlx()) {
        gguf_dequantize_row_to_f32(w.type, w_base + row_off, out_f32, w.cols);
        return;
    }

    const uint8_t* s_base = static_cast<const uint8_t*>([(id<MTLBuffer>)w.scales_buf contents]);
    const uint8_t* b_base = static_cast<const uint8_t*>([(id<MTLBuffer>)w.biases_buf contents]);
    const uint64_t sb_off = static_cast<uint64_t>(expert_idx) * w.sb_exp_stride +
                            static_cast<uint64_t>(row) * static_cast<uint64_t>(w.sb_row_bytes);
    const uint16_t* sr = reinterpret_cast<const uint16_t*>(s_base + w.scales_off + sb_off);
    const uint16_t* br = reinterpret_cast<const uint16_t*>(b_base + w.biases_off + sb_off);
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w_base + row_off);

    const uint32_t bits = w.mlx_bits;
    const uint32_t gshift = w.group_shift();
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t nc32 = w.cols >> 5;
    for (uint32_t c32 = 0u; c32 < nc32; ++c32) {
        const uint32_t g = (c32 << 5) >> gshift;
        const float sc = w.mlx_sb_f16 ? fp16_bits_to_f32(sr[g]) : bf16_bits_to_f32(sr[g]);
        const float bi = w.mlx_sb_f16 ? fp16_bits_to_f32(br[g]) : bf16_bits_to_f32(br[g]);
        const uint32_t* p = wr + static_cast<size_t>(c32) * bits;
        float* dst = out_f32 + (c32 << 5);
        for (uint32_t k = 0u; k < 32u; ++k) {
            const uint32_t bit = k * bits;
            const uint32_t wi  = bit >> 5;
            const uint32_t sh  = bit & 31u;
            uint32_t v = (p[wi] >> sh) & mask;
            if (sh + bits > 32u) v |= (p[wi + 1u] << (32u - sh)) & mask;
            dst[k] = std::fma(sc, static_cast<float>(v), bi);
        }
    }
}

LinearOps::LinearOps(MetalContext& ctx) : ctx_(ctx) {}

void LinearOps::init(bool allow_metal4) {
    if (initialized_) return;
    ctx_.load_shader_file("flashnext", std::string(RAWMETAL_SHADER_DIR) + "/flashnext.metal");
    ctx_.load_shader_file("gemma4",    std::string(RAWMETAL_SHADER_DIR) + "/gemma4.metal");
    has_metal4_ = false;
    const char* no_m4 = std::getenv("RAWMETAL_NO_M4");
    const char* dis_m4 = std::getenv("RAWMETAL_DISABLE_METAL4");
    const bool env_disable_m4 = (no_m4 && std::atoi(no_m4) != 0) || (dis_m4 && std::atoi(dis_m4) != 0);
    if (allow_metal4 && !env_disable_m4) {
        has_metal4_ = ctx_.load_library_metal4(
            "fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal",
            /*allow_all_apple_gpus=*/true);
    }
    initialized_ = true;
}

id LinearOps::pso_fnx(const std::string& name) {
    const std::string key = "flashnext:" + name;
    auto it = pso_cache_.find(key);
    if (it != pso_cache_.end()) return it->second;
    id p = ctx_.pipeline("flashnext", name);
    pso_cache_.emplace(key, p);
    return p;
}

id LinearOps::pso_g4(const std::string& name) {
    const std::string key = "gemma4:" + name;
    auto it = pso_cache_.find(key);
    if (it != pso_cache_.end()) return it->second;
    id p = ctx_.pipeline("gemma4", name);
    pso_cache_.emplace(key, p);
    return p;
}

id LinearOps::pso_m4(const std::string& name) {
    const std::string key = "m4:" + name;
    auto it = pso_cache_.find(key);
    if (it != pso_cache_.end()) return it->second;
    id p = ctx_.pipeline("fnx_m4", name);
    pso_cache_.emplace(key, p);
    return p;
}

id LinearOps::pso_qmv_q4_f16x(bool aligned16) {
    if (!common_loaded_) {
        ctx_.load_shader_file("common", std::string(RAWMETAL_SHADER_DIR) + "/common.metal");
        common_loaded_ = true;
    }
    const std::string key = aligned16 ? "common:qmv_q4_f16x_a16" : "common:qmv_q4_f16x";
    auto it = pso_cache_.find(key);
    if (it != pso_cache_.end()) return it->second;
    const bool is_apple7 = (ctx_.gpu_tier() == GpuTier::APPLE7);
    std::vector<std::pair<uint32_t, bool>> bc = {{1u, false}};
    if (aligned16) bc.push_back({30u, true});
    if (is_apple7 && aligned16) bc.push_back({8u, true});
    PipelineHints h = PipelineHints::q4_weights(/*tg_mult32=*/true);
    id p = ctx_.pipeline_u32_constants("common", "qmv_q4_g64_f16x_unified", "", {}, bc, h);
    pso_cache_.emplace(key, p);
    return p;
}

id LinearOps::pso_qmv_q4_swiglu_f16x(bool aligned16) {
    if (!common_loaded_) {
        ctx_.load_shader_file("common", std::string(RAWMETAL_SHADER_DIR) + "/common.metal");
        common_loaded_ = true;
    }
    const std::string key = aligned16 ? "common:qmv_q4_swiglu_f16x_a16" : "common:qmv_q4_swiglu_f16x";
    auto it = pso_cache_.find(key);
    if (it != pso_cache_.end()) return it->second;
    const bool is_apple7 = (ctx_.gpu_tier() == GpuTier::APPLE7);
    std::vector<std::pair<uint32_t, bool>> bc;
    if (aligned16) bc.push_back({30u, true});
    if (is_apple7 && aligned16) bc.push_back({8u, true});
    PipelineHints h = PipelineHints::immutable_buffers(0x3Fu, /*tg_mult32=*/true);
    id p = ctx_.pipeline_u32_constants("common", "qmv_q4_g64_swiglu_f16x", "", {}, bc, h);
    pso_cache_.emplace(key, p);
    return p;
}

void LinearOps::ensure_scratch(size_t max_dq_elems, size_t max_act_f16_elems) {
    const size_t dq_need = static_cast<size_t>(align_up_u64(max_dq_elems * 2ull, 16384ull));
    if (dq_need > dq_scratch_bytes_) {
        dq_scratch_ = ctx_.alloc_private(dq_need);
        dq_scratch_bytes_ = dq_need;
    }
    const size_t x_need = static_cast<size_t>(align_up_u64(max_act_f16_elems * 2ull, 16384ull));
    if (x_need > x_f16_scratch_bytes_) {
        x_f16_scratch_ = ctx_.alloc_private(x_need);
        x_f16_scratch_bytes_ = x_need;
    }
}

void LinearOps::encode_act_f16(id enc_id, id x_f32, uint64_t x_off,
                               id x_f16, uint64_t x_f16_off, uint32_t n_elems) {
    if (n_elems == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_act_f16")];
    [enc setBuffer:(id<MTLBuffer>)x_f32 offset:x_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_f16 offset:x_f16_off atIndex:1];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
    const uint32_t n4 = (n_elems + 3u) / 4u;
    const uint32_t gx = (n4 + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearOps::encode_dq_f16(id enc_id, const LinearWeight& w, id out_f16, uint64_t out_f16_off) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (w.is_mlx()) {
        const char* suf = linear_mlx_suffix(w.type);
        if (!suf) throw std::runtime_error("LinearOps::encode_dq_f16: unsupported MLX bits");
        G4MlxArgsCPU a{};
        a.n_in        = w.cols;
        a.n_out       = w.rows;
        a.w_row_u32   = w.row_bytes >> 2;
        a.sb_row_u16  = w.sb_row_bytes >> 1;
        a.n_tok       = 1u;
        a.group_shift = w.group_shift();
        a.sb_is_f16   = w.mlx_sb_f16;
        a.flags       = 0u;
        const uint32_t tot_u16 = w.rows * (w.cols >> 4);
        const uint32_t gx = (tot_u16 + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_dq_f16_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_f16      offset:out_f16_off  atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (w.type == static_cast<uint32_t>(GgmlType::BF16) &&
        w.row_bytes == w.cols * 2u && ((w.rows * w.cols) & 7u) == 0u && (w.offset & 1ull) == 0ull) {
        const uint32_t n8 = (w.rows * w.cols) >> 3;
        const uint32_t gx = (n8 + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_dq_f16_bf16_flat")];
        [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
        [enc setBytes:&n8 length:sizeof(n8) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (w.type == static_cast<uint32_t>(GgmlType::Q8_0) &&
        (w.cols & 31u) == 0u && w.row_bytes == (w.cols / 32u) * 34u && (w.offset & 1ull) == 0ull) {
        const uint32_t n4 = (w.rows * w.cols) >> 2;
        const uint32_t gx = (n4 + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_dq_f16_q8_0_flat")];
        [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
        [enc setBytes:&n4 length:sizeof(n4) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (w.type == static_cast<uint32_t>(GgmlType::Q4_K) &&
        (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 144u && (w.offset & 3ull) == 0ull) {
        const uint32_t n_th = ((w.rows * w.cols) >> 8) * 8u;
        const uint32_t gx = (n_th + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_dq_f16_q4_k_flat")];
        [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
        [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (w.type == static_cast<uint32_t>(GgmlType::Q5_K) &&
        (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 176u && (w.offset & 3ull) == 0ull) {
        const uint32_t n_th = ((w.rows * w.cols) >> 8) * 8u;
        const uint32_t gx = (n_th + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_dq_f16_q5_k_flat")];
        [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
        [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (w.type == static_cast<uint32_t>(GgmlType::Q6_K) &&
        (w.cols & 255u) == 0u && w.row_bytes == (w.cols / 256u) * 210u && (w.offset & 1ull) == 0ull) {
        const uint32_t n_th = ((w.rows * w.cols) >> 8) * 16u;
        const uint32_t gx = (n_th + 255u) / 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx("fnx_dq_f16_q6_k_flat")];
        [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
        [enc setBytes:&n_th length:sizeof(n_th) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    const char* suf = linear_ggml_suffix(w.type);
    if (!suf) throw std::runtime_error("LinearOps::encode_dq_f16: unsupported GGML type " + std::to_string(w.type));
    FnxGemvArgsCPU a{};
    a.n_in      = w.cols;
    a.n_out     = w.rows;
    a.row_bytes = w.row_bytes;
    a.n_tok     = 1u;
    const uint32_t gx = (w.rows + 7u) / 8u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx(std::string("fnx_dq_f16_") + suf)];
    [enc setBuffer:(id<MTLBuffer>)w.buf   offset:w.offset    atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)out_f16 offset:out_f16_off atIndex:1];
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void LinearOps::encode_mpp_f16(id enc_id, id a_f16, uint64_t a_off,
                               id b_f16, uint64_t b_off,
                               id y_f32, uint64_t y_off,
                               uint32_t M, uint32_t N, uint32_t K) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const char* kname = "fnx_mpp_64_64_4";
    uint32_t tm = 64u, tn = 64u, threads = 128u;
    if (M <= 16u) {
        kname = "fnx_mpp_16_32_4";
        tm = 16u; tn = 32u; threads = 128u;
    } else if (M <= 32u) {
        if (N >= 1024u) { kname = "fnx_mpp_32_64_4"; tm = 32u; tn = 64u; }
        else            { kname = "fnx_mpp_32_32_4"; tm = 32u; tn = 32u; }
        threads = 128u;
    } else if (N <= 512u) {
        kname = "fnx_mpp_64_32_4";
        tm = 64u; tn = 32u; threads = 128u;
    } else if (ctx_.is_apple10_m5() && M >= 64u && N >= 1024u) {
        // Apple10 (M5 Max NAX): 64x128x4 sustains 63.6-65.0 TFLOPS across both M=512 and M=1024 (vs 50.3 for 128x64 sw=0)!
        kname = "fnx_mpp_64_128_4";
        tm = 64u; tn = 128u; threads = 128u;
    } else if (!ctx_.is_apple10_m5() && N >= 4096u && M <= 128u) {
        kname = "fnx_mpp_64_128_4";
        tm = 64u; tn = 128u; threads = 128u;
    }
    const uint32_t gn = (N + tn - 1u) / tn;
    const uint32_t gm = (M + tm - 1u) / tm;
    // Pad a.M to a multiple of tm when both A and Y scratch buffers have headroom (eliminates Apple Metal 4
    // matmul2d's +10..20% bounds-checked slow path on real-world non-multiple-of-64 prompt lengths!).
    const uint32_t m_pad = gm * tm;
    const bool can_pad_m = (m_pad > M) && (a_off == 0ull) && (y_off == 0ull) &&
                           (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(K) * 2ull <=
                            static_cast<uint64_t>([(id<MTLBuffer>)a_f16 length])) &&
                           (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(N) * 4ull <=
                            static_cast<uint64_t>([(id<MTLBuffer>)y_f32 length]));
    const uint32_t eff_m = can_pad_m ? m_pad : M;
    // SLC/L2 swizzle: Apple7 swaps tg.x/tg.y (pad=1); Apple10 uses 4-N-tile SLC swizzle (pad=2) when Wh >= 32 MiB!
    const bool large_wh = (static_cast<uint64_t>(N) * static_cast<uint64_t>(K) * 2ull >= (32ull << 20));
    const int32_t sw_mode = (!ctx_.is_apple10_m5() && gm >= 2u && gn >= 4u)
                                ? 1
                                : ((ctx_.is_apple10_m5() && large_wh && gm >= 4u && gn >= 4u) ? 2 : 0);
    FnxMppArgsCPU a{};
    a.M   = static_cast<int32_t>(eff_m);
    a.N   = static_cast<int32_t>(N);
    a.K   = static_cast<int32_t>(K);
    a.pad = sw_mode;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(kname)];
    [enc setBuffer:(id<MTLBuffer>)a_f16 offset:a_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b_f16 offset:b_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_f32 offset:y_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(sw_mode == 1 ? gm : gn, sw_mode == 1 ? gn : gm, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

void LinearOps::encode_linear(id enc_id, const LinearWeight& w,
                              id x_buf, uint64_t x_off,
                              id y_buf, uint64_t y_off,
                              uint32_t M,
                              id x_f16_buf, uint64_t x_f16_off,
                              id dq_buf) {
    if (M == 0u || !w.valid()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;

    // 1. MLX Affine path (2, 3, 4, 5, 6, 8-bit)
    if (w.is_mlx()) {
        const char* suf = linear_mlx_suffix(w.type);
        if (!suf) throw std::runtime_error("LinearOps::encode_linear: unsupported MLX bits");
        G4MlxArgsCPU a{};
        a.n_in        = w.cols;
        a.n_out       = w.rows;
        a.w_row_u32   = w.row_bytes >> 2;
        a.sb_row_u16  = w.sb_row_bytes >> 1;
        a.n_tok       = M;
        a.group_shift = w.group_shift();
        a.sb_is_f16   = w.mlx_sb_f16;
        a.flags       = 0u;

        if (M == 1u) {
            if (x_f16_buf != nil && supports_qmv_q4_f16x(w)) {
                struct QmmParamsCPU { uint32_t M, N, K, add_residual; };
                const bool a16 = ((w.offset & 15ull) == 0ull) && ((w.scales_off & 15ull) == 0ull) &&
                                 ((w.biases_off & 15ull) == 0ull) && ((x_f16_off & 15ull) == 0ull);
                const QmmParamsCPU qp{1u, w.rows, w.cols, 0u};
                [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_f16x(a16)];
                [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)x_f16_buf    offset:x_f16_off    atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)y_buf        offset:y_off        atIndex:4];
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.rows + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                return;
            }
            std::string kname;
            uint32_t rows_per_tg = 32u, thr = 256u;
            if (w.rows <= 512u) {
                kname = std::string("g4_mlx_gemv1_nr1_") + suf;
                rows_per_tg = 4u; thr = 128u;
            } else if (w.rows <= 8192u) {
                kname = std::string("g4_mlx_gemv1_s_") + suf;
                rows_per_tg = 8u; thr = 128u;
            } else {
                kname = std::string("g4_mlx_gemv1_") + suf;
                rows_per_tg = 32u; thr = 256u;
            }
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(kname)];
            [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)x_buf        offset:x_off        atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_buf        offset:y_off        atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
            return;
        }
        if (M <= 8u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_gemv_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)x_buf        offset:x_off        atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_buf        offset:y_off        atIndex:4];
            [enc setBytes:&a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 15u) / 16u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return;
        }

        // M >= 9 Prefill: skinny N<=8 loops batched GEMV (zero DQ/MPP padding overhead)
        if (w.rows <= 8u || (w.cols & 15u) != 0u) {
            for (uint32_t off = 0u; off < M; off += 8u) {
                const uint32_t take = std::min(8u, M - off);
                encode_linear(enc_id, w, x_buf, x_off + static_cast<uint64_t>(off) * w.cols * 4ull,
                              y_buf, y_off + static_cast<uint64_t>(off) * w.rows * 4ull, take);
            }
            return;
        }
        // Fast path: 1-pass Fused MLX Q4/Q8 Metal 4 matmul2d (ZERO Wh DRAM round-trip, 4-N-tile SLC swizzle!)
        const bool is_q4_or_q8 = (w.mlx_bits == 4u || w.mlx_bits == 8u);
        if (has_metal4_ && is_q4_or_q8 && ((w.cols & 31u) == 0u) &&
            M <= mlx_fused_max_m(ctx_.is_apple10_m5()) &&
            (x_f16_buf == nil || (x_f16_off & 15ull) == 0ull) &&
            (y_off & 15ull) == 0ull) {
            const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
            id use_xf16 = x_f16_buf;
            uint64_t use_xoff = x_f16_off;
            if (use_xf16 == nil) {
                ensure_scratch(0u, x_elems);
                use_xf16 = x_f16_scratch_;
                use_xoff = 0u;
                encode_act_f16(enc_id, x_buf, x_off, use_xf16, 0u, static_cast<uint32_t>(x_elems));
                if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
            const uint32_t bm = (M <= 32u) ? 32u : 64u;
            const uint32_t gx = (w.rows + 63u) >> 6;
            const uint32_t gy = (M + bm - 1u) / bm;
            const uint32_t sw = (gy >= 2u && gx >= 4u) ? 2u : 0u;
            FnxM4MlxGemmArgsCPU ga{};
            ga.M           = M;
            ga.N           = w.rows;
            ga.K           = w.cols;
            ga.w_row_u32   = w.row_bytes >> 2;
            ga.sb_row_u16  = w.sb_row_bytes >> 1;
            ga.group_shift = w.group_shift();
            ga.sb_is_f16   = w.mlx_sb_f16;
            ga.flags       = sw;
            const std::string kname = "fnx_m4_mlx_gemm_" + std::to_string(bm) + "_64_" + suf;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(kname)];
            [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)use_xf16     offset:use_xoff     atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)y_buf        offset:y_off        atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        const size_t w_elems = static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols);
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
        const size_t x_pad_elems = static_cast<size_t>((M + 63u) & ~63u) * static_cast<size_t>(w.cols);
        id use_dq = dq_buf;
        if (use_dq == nil) {
            ensure_scratch(w_elems, x_f16_buf == nil ? x_pad_elems : 0u);
            use_dq = dq_scratch_;
        } else if (x_f16_buf == nil) {
            ensure_scratch(0u, x_pad_elems);
        }
        id use_xf16 = x_f16_buf;
        uint64_t use_xoff = x_f16_off;
        if (use_xf16 == nil) {
            use_xf16 = x_f16_scratch_;
            use_xoff = 0u;
            encode_act_f16(enc_id, x_buf, x_off, use_xf16, 0u, static_cast<uint32_t>(x_elems));
        }
        encode_dq_f16(enc_id, w, use_dq, 0u);
        if (has_metal4_) {
            encode_mpp_f16(enc_id, use_xf16, use_xoff, use_dq, 0u, y_buf, y_off, M, w.rows, w.cols);
        } else {
            G4SgGemmArgsCPU ga{M, w.rows, w.cols, w.cols * 2u};
            const uint32_t bm = (M <= 32u) ? 32u : ((M <= 48u) ? 48u : 64u);
            const std::string kname = "g4_sg_gemm" + std::to_string(bm) + "_4sg_f16";
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(kname)];
            [enc setBuffer:(id<MTLBuffer>)use_dq   offset:0        atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)use_xf16 offset:use_xoff atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_buf    offset:y_off    atIndex:2];
            [enc setBytes:&ga length:sizeof(ga) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 63u) / 64u, (M + bm - 1u) / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // 2. GGML / HF unquantized path (18 formats including BF16, F16, F32, Q8_0..IQ2_XXS)
    const char* suf = linear_ggml_suffix(w.type);
    if (!suf) throw std::runtime_error("LinearOps::encode_linear: unsupported GGML type " + std::to_string(w.type));

    FnxGemvArgsCPU a{};
    a.n_in      = w.cols;
    a.n_out     = w.rows;
    a.row_bytes = w.row_bytes;
    a.x_stride  = w.cols;
    a.y_stride  = w.rows;
    a.n_tok     = M;

    if (M == 1u) {
        const bool skinny = (w.rows <= 512u);
        const std::string kname = (skinny ? "fnx_gemv1_" : "fnx_gemv_") + std::string(suf);
        const uint32_t unit = fnx_unit_for_type(w.type);
        const uint32_t rows_per_tg = skinny ? 4u : ((unit == 32u) ? 32u : 16u);
        const uint32_t thr = skinny ? 128u : 256u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx(kname)];
        [enc setBuffer:(id<MTLBuffer>)w.buf offset:w.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off    atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off    atIndex:2];
        [enc setBytes:&a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        return;
    }
    if (M <= 8u) {
        // Coalesced fnx_gemv2..4 (~300 GB/s) wins for Q8_0/Q6_K at M<=4; BK=64 MMA8 wins at M=5..8!
        const bool is_q8_q6 = (w.type == static_cast<uint32_t>(GgmlType::Q8_0) ||
                               w.type == static_cast<uint32_t>(GgmlType::Q6_K));
        const bool is_q4_q5 = (w.type == static_cast<uint32_t>(GgmlType::Q4_K) ||
                               w.type == static_cast<uint32_t>(GgmlType::Q5_K));
        const bool use_mma8 = ((w.cols & 31u) == 0u) &&
                              ((is_q8_q6 && M >= 5u && w.rows >= 512u) ||
                               (is_q4_q5 && M >= 4u && w.rows >= 512u) ||
                               (!is_q8_q6 && !is_q4_q5 && M >= 6u && w.rows >= 2048u));
        if (use_mma8) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx(std::string("fnx_gemv_mma8_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off    atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off    atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const uint32_t unit = fnx_unit_for_type(w.type);
            const uint32_t rows_per_tg = (unit == 32u) ? 32u : 16u;
            const std::string kname = "fnx_gemv" + std::to_string(M) + "_" + suf;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx(kname)];
            [enc setBuffer:(id<MTLBuffer>)w.buf offset:w.offset atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off    atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off    atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    // M >= 9 Prefill
    if (w.rows <= 8u) {
        for (uint32_t off = 0u; off < M; off += 8u) {
            const uint32_t take = std::min(8u, M - off);
            encode_linear(enc_id, w, x_buf, x_off + static_cast<uint64_t>(off) * w.cols * 4ull,
                          y_buf, y_off + static_cast<uint64_t>(off) * w.rows * 4ull, take);
        }
        return;
    }

    // Fused on-the-fly simdgroup_half8x8 GEMM for M=9..64 (or all M when Metal 4 is unavailable!):
    // Reads quantized weights ONCE with ZERO intermediate FP16 Wh DRAM write/read (1.5-4x faster at M<=64)!
    if ((M <= 64u || !has_metal4_) && ((w.cols & 31u) == 0u) && linear_g4_fused_supported(w.type) &&
        (x_f16_buf == nil || (x_f16_off & 15ull) == 0ull)) {
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
        id use_xf16 = x_f16_buf;
        uint64_t use_xoff = x_f16_off;
        if (use_xf16 == nil) {
            ensure_scratch(0u, x_elems);
            use_xf16 = x_f16_scratch_;
            use_xoff = 0u;
            encode_act_f16(enc_id, x_buf, x_off, use_xf16, 0u, static_cast<uint32_t>(x_elems));
            if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        const uint32_t bm = (M <= 32u) ? 32u : ((M <= 48u) ? 48u : 64u);
        const bool use_2sg = (w.rows <= 4096u);
        const uint32_t bn  = use_2sg ? 32u : 64u;
        const uint32_t thr = use_2sg ? 64u : 128u;
        const std::string kname = "g4_sg_gemm" + std::to_string(bm) + (use_2sg ? "_2sg_" : "_4sg_") + suf;
        G4SgGemmArgsCPU ga{M, w.rows, w.cols, w.row_bytes};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(kname)];
        [enc setBuffer:(id<MTLBuffer>)w.buf    offset:w.offset  atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)use_xf16 offset:use_xoff  atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)y_buf    offset:y_off     atIndex:2];
        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((w.rows + bn - 1u) / bn, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        return;
    }
    if (has_metal4_ && (w.cols % 16u) == 0u) {
        const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(w.cols);
        const size_t x_pad_elems = static_cast<size_t>((M + 63u) & ~63u) * static_cast<size_t>(w.cols);
        const bool direct_f16 = (w.type == static_cast<uint32_t>(GgmlType::F16)) && ((w.offset % 16u) == 0u);
        const size_t w_elems = direct_f16 ? 0u : (static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols));
        id use_dq = dq_buf;
        if (!direct_f16 && use_dq == nil) {
            ensure_scratch(w_elems, x_f16_buf == nil ? x_pad_elems : 0u);
            use_dq = dq_scratch_;
        } else if (x_f16_buf == nil) {
            ensure_scratch(0u, x_pad_elems);
        }
        id use_xf16 = x_f16_buf;
        uint64_t use_xoff = x_f16_off;
        if (use_xf16 == nil) {
            use_xf16 = x_f16_scratch_;
            use_xoff = 0u;
            encode_act_f16(enc_id, x_buf, x_off, use_xf16, 0u, static_cast<uint32_t>(x_elems));
        }
        id b_buf = direct_f16 ? w.buf : use_dq;
        uint64_t b_off = direct_f16 ? w.offset : 0u;
        if (!direct_f16) {
            encode_dq_f16(enc_id, w, use_dq, 0u);
        }
        encode_mpp_f16(enc_id, use_xf16, use_xoff, b_buf, b_off, y_buf, y_off, M, w.rows, w.cols);
        return;
    }

    // Metal 3.2 on-the-fly MMA fallback (fnx_gemm_pf_*: 32 rows x 64 tokens per 128-thread TG)
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_fnx(std::string("fnx_gemm_pf_") + suf)];
    [enc setBuffer:(id<MTLBuffer>)w.buf offset:w.offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf offset:x_off    atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_buf offset:y_off    atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w.rows + 31u) / 32u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

bool LinearOps::encode_linear_f16(id enc_id, const LinearWeight& w,
                                  id x_f16_buf, uint64_t x_f16_off,
                                  id y_f16_buf, uint64_t y_f16_off,
                                  uint32_t M,
                                  id dq_buf) {
    if (!has_metal4_ || !w.valid() || x_f16_buf == nil || y_f16_buf == nil ||
        M < 32u || w.rows < 512u || (w.cols & 15u) != 0u) {
        return false;
    }
    if (!w.is_mlx() && linear_ggml_suffix(w.type) == nullptr) {
        return false;
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;

    // Fast path: 1-pass Fused MLX Q4/Q8 Metal 4 matmul2d with direct FP16 output (ZERO Wh DRAM round-trip!)
    if (w.is_mlx() && (w.mlx_bits == 4u || w.mlx_bits == 8u) &&
        ((w.cols & 31u) == 0u) && M <= mlx_fused_max_m(ctx_.is_apple10_m5()) &&
        ((x_f16_off & 15ull) == 0ull) && ((y_f16_off & 15ull) == 0ull)) {
        const char* suf = linear_mlx_suffix(w.type);
        const uint32_t bm = (M <= 32u) ? 32u : 64u;
        const uint32_t gx = (w.rows + 63u) >> 6;
        const uint32_t gy = (M + bm - 1u) / bm;
        const uint32_t sw = (gy >= 2u && gx >= 4u) ? 2u : 0u;
        FnxM4MlxGemmArgsCPU ga{};
        ga.M           = M;
        ga.N           = w.rows;
        ga.K           = w.cols;
        ga.w_row_u32   = w.row_bytes >> 2;
        ga.sb_row_u16  = w.sb_row_bytes >> 1;
        ga.group_shift = w.group_shift();
        ga.sb_is_f16   = w.mlx_sb_f16;
        ga.flags       = sw;
        const std::string kname = "fnx_m4_mlx_gemm_" + std::to_string(bm) + "_64_" + suf + "_f16";
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(kname)];
        [enc setBuffer:(id<MTLBuffer>)w.buf        offset:w.offset     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w.scales_buf offset:w.scales_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w.biases_buf offset:w.biases_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)x_f16_buf    offset:x_f16_off    atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)y_f16_buf    offset:y_f16_off    atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    const bool direct_f16 = (!w.is_mlx()) && (w.type == static_cast<uint32_t>(GgmlType::F16)) && ((w.offset % 16u) == 0u);
    id b_buf = nil;
    uint64_t b_off = 0u;
    if (direct_f16) {
        b_buf = w.buf;
        b_off = w.offset;
    } else {
        const size_t w_elems = static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols);
        id use_dq = dq_buf;
        if (use_dq == nil) {
            ensure_scratch(w_elems, 0u);
            use_dq = dq_scratch_;
        }
        encode_dq_f16(enc_id, w, use_dq, 0u);
        b_buf = use_dq;
        b_off = 0u;
    }

    const char* kname = "fnx_mpp_64_64_4_f16";
    uint32_t tm = 64u, tn = 64u;
    if (M <= 32u) {
        kname = "fnx_mpp_32_64_4_f16";
        tm = 32u; tn = 64u;
    } else if (ctx_.is_apple10_m5() && M >= 64u && w.rows >= 1024u) {
        kname = "fnx_mpp_64_128_4_f16";
        tm = 64u; tn = 128u;
    } else if (!ctx_.is_apple10_m5() && w.rows >= 4096u && M <= 128u) {
        kname = "fnx_mpp_64_128_4_f16";
        tm = 64u; tn = 128u;
    }
    const uint32_t gn = (w.rows + tn - 1u) / tn;
    const uint32_t gm = (M + tm - 1u) / tm;
    const uint32_t m_pad = gm * tm;
    const bool can_pad_m = (m_pad > M) && (x_f16_off == 0ull) && (y_f16_off == 0ull) &&
                           (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.cols) * 2ull <=
                            static_cast<uint64_t>([(id<MTLBuffer>)x_f16_buf length])) &&
                           (static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(w.rows) * 2ull <=
                            static_cast<uint64_t>([(id<MTLBuffer>)y_f16_buf length]));
    const uint32_t eff_m = can_pad_m ? m_pad : M;
    const bool large_wh = (static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) * 2ull >= (32ull << 20));
    const int32_t sw_mode = (!ctx_.is_apple10_m5() && gm >= 2u && gn >= 4u)
                                ? 1
                                : ((ctx_.is_apple10_m5() && large_wh && gm >= 4u && gn >= 4u) ? 2 : 0);
    FnxMppArgsCPU a{};
    a.M   = static_cast<int32_t>(eff_m);
    a.N   = static_cast<int32_t>(w.rows);
    a.K   = static_cast<int32_t>(w.cols);
    a.pad = sw_mode;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(kname)];
    [enc setBuffer:(id<MTLBuffer>)x_f16_buf offset:x_f16_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b_buf     offset:b_off     atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)y_f16_buf offset:y_f16_off atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(sw_mode == 1 ? gm : gn, sw_mode == 1 ? gn : gm, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return true;
}

bool LinearOps::encode_fused_gu1_f16x(id enc_id, const LinearWeight& w_gate, const LinearWeight& w_up,
                                      id x_f16_buf, uint64_t x_f16_off,
                                      id out_f16_buf, uint64_t out_f16_off) {
    if (x_f16_buf == nil || out_f16_buf == nil ||
        !supports_qmv_q4_f16x(w_gate) || !supports_qmv_q4_f16x(w_up) ||
        w_gate.rows != w_up.rows || w_gate.cols != w_up.cols) {
        return false;
    }
    struct QmmParamsCPU { uint32_t M, N, K, add_residual; };
    const bool a16 = ((w_gate.offset & 15ull) == 0ull) && ((w_gate.scales_off & 15ull) == 0ull) &&
                     ((w_gate.biases_off & 15ull) == 0ull) &&
                     ((w_up.offset & 15ull) == 0ull) && ((w_up.scales_off & 15ull) == 0ull) &&
                     ((w_up.biases_off & 15ull) == 0ull) && ((x_f16_off & 15ull) == 0ull);
    const QmmParamsCPU qp{1u, w_gate.rows, w_gate.cols, 0u};
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_qmv_q4_swiglu_f16x(a16)];
    [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:w_gate.offset     atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:w_gate.scales_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:w_gate.biases_off atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:w_up.offset       atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:w_up.scales_off   atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:w_up.biases_off   atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)x_f16_buf         offset:x_f16_off         atIndex:6];
    [enc setBuffer:(id<MTLBuffer>)out_f16_buf       offset:out_f16_off       atIndex:7];
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    return true;
}

void LinearOps::encode_fused_gu1(id enc_id, const LinearWeight& w_gate, const LinearWeight& w_up,
                                 id x_buf, uint64_t x_off,
                                 id out_buf, uint64_t out_off,
                                 bool is_silu,
                                 id scratch_gate, id scratch_up) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    if (w_gate.is_mlx() && w_up.is_mlx() &&
        w_gate.type == w_up.type &&
        w_gate.mlx_group == w_up.mlx_group &&
        w_gate.mlx_sb_f16 == w_up.mlx_sb_f16) {
        const char* suf = linear_mlx_suffix(w_gate.type);
        G4MlxArgsCPU a{};
        a.n_in        = w_gate.cols;
        a.n_out       = w_gate.rows;
        a.w_row_u32   = w_gate.row_bytes >> 2;
        a.sb_row_u16  = w_gate.sb_row_bytes >> 1;
        a.n_tok       = 1u;
        a.group_shift = w_gate.group_shift();
        a.sb_is_f16   = w_gate.mlx_sb_f16;
        a.flags       = is_silu ? 1u : 0u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_ffn_gu1_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:w_gate.offset     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:w_gate.scales_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:w_gate.biases_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:w_up.offset       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:w_up.scales_off   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:w_up.biases_off   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)x_buf             offset:x_off             atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)out_buf           offset:out_off           atIndex:7];
        [enc setBytes:&a length:sizeof(a) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + 15u) / 16u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (!w_gate.is_mlx() && !w_up.is_mlx() &&
        w_gate.type == w_up.type &&
        linear_g4_fused_supported(w_gate.type)) {
        const char* suf = linear_ggml_suffix(w_gate.type);
        G4FfnGuArgsCPU a{w_gate.cols, w_gate.rows, w_gate.row_bytes, is_silu ? 1u : 0u};
        const uint32_t rows_per_tg = (w_gate.type == static_cast<uint32_t>(GgmlType::Q5_K)) ? 32u : 16u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_ffn_gu1_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf offset:w_gate.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_up.buf   offset:w_up.offset   atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)x_buf      offset:x_off         atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)out_buf    offset:out_off       atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + rows_per_tg - 1u) / rows_per_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // Fallback for mismatched bit-widths or IQ* formats
    if (scratch_gate == nil || scratch_up == nil) {
        throw std::runtime_error("LinearOps::encode_fused_gu1: scratch buffers required for fallback format pair");
    }
    encode_linear(enc_id, w_gate, x_buf, x_off, scratch_gate, 0u, 1u);
    encode_linear(enc_id, w_up,   x_buf, x_off, scratch_up,   0u, 1u);
    if ([enc dispatchType] == MTLDispatchTypeConcurrent) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    if (is_silu) encode_swiglu(enc_id, scratch_gate, 0u, scratch_up, 0u, out_buf, out_off, w_gate.rows);
    else         encode_geglu(enc_id,  scratch_gate, 0u, scratch_up, 0u, out_buf, out_off, w_gate.rows);
}

void LinearOps::encode_moe_gu(id enc_id, const LinearWeight& w_gate, const LinearWeight& w_up,
                              bool separate_up,
                              id x_buf, uint64_t x_off,
                              id x_f16_buf, uint64_t x_f16_off,
                              id moe_h_buf, uint64_t moe_h_off,
                              id plan_buf, uint32_t M, uint32_t topk, uint32_t n_expert,
                              bool is_silu, uint32_t tile_m, uint32_t max_act) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const uint32_t tile_word = (tile_m & 0xFFFFu) | (is_silu ? (1u << 16) : 0u) | (tile_m & (1u << 17));
    const bool m4_ok = use_m4_moe(M, w_gate) && (x_f16_buf != nil);

    if (w_gate.is_mlx()) {
        const char* suf = linear_mlx_suffix(w_gate.type);
        if (!suf) throw std::runtime_error("LinearOps::encode_moe_gu: unsupported MLX bits");
        G4MlxMoeArgsCPU a{};
        a.w_gu_stride_u32  = w_gate.exp_stride >> 2;
        a.sb_gu_stride_u16 = w_gate.sb_exp_stride >> 1;
        a.w_gu_row_u32     = w_gate.row_bytes >> 2;
        a.sb_gu_row_u16    = w_gate.sb_row_bytes >> 1;
        a.n_embd           = w_gate.cols;
        a.n_ff_exp         = w_gate.rows;
        a.n_tok            = M;
        a.topk             = topk;
        a.n_expert         = n_expert;
        a.group_shift      = w_gate.group_shift();
        a.sb_is_f16        = w_gate.mlx_sb_f16;
        a.tile_m           = tile_word;

        auto dispatch_gu = [&](uint32_t thr, uint32_t rows_per_tg) {
            if (max_act > 0u) {
                [enc dispatchThreadgroups:MTLSizeMake((w_gate.rows + rows_per_tg - 1u) / rows_per_tg, max_act, 1)
                    threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
            } else {
                [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)plan_buf
                                       indirectBufferOffset:4u
                                      threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
            }
        };

        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_moe_gu1_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:w_gate.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:w_gate.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:w_gate.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:w_up.offset       atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:w_up.scales_off   atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:w_up.biases_off   atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)x_buf             offset:x_off             atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:8];
            [enc setBytes:&a length:sizeof(a) atIndex:9];
            dispatch_gu(256u, 16u);
            return;
        }
        if (m4_ok) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(std::string("g4_m4_moe_gu_pf_mlx_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:w_gate.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:w_gate.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:w_gate.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:w_up.offset       atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:w_up.scales_off   atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:w_up.biases_off   atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)x_f16_buf         offset:x_f16_off         atIndex:6];
            [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:7];
            [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:8];
            [enc setBytes:&a length:sizeof(a) atIndex:9];
            dispatch_gu(128u, 32u);
            return;
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_moe_gu_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf        offset:w_gate.offset     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_gate.scales_buf offset:w_gate.scales_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_gate.biases_buf offset:w_gate.biases_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)w_up.buf          offset:w_up.offset       atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)w_up.scales_buf   offset:w_up.scales_off   atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)w_up.biases_buf   offset:w_up.biases_off   atIndex:5];
        [enc setBuffer:(id<MTLBuffer>)x_buf             offset:x_off             atIndex:6];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:8];
        [enc setBytes:&a length:sizeof(a) atIndex:9];
        dispatch_gu(256u, 16u);
        return;
    }

    // GGML / HF unquantized MoE GU (ALL 21 GGML formats!)
    const char* suf = linear_ggml_suffix(w_gate.type);
    if (!suf) {
        throw std::runtime_error("LinearOps::encode_moe_gu: unsupported GGML MoE type " + std::to_string(w_gate.type));
    }
    const bool use_g4_kern = linear_g4_fused_supported(w_gate.type);
    const uint32_t n_ff_exp = separate_up ? w_gate.rows : (w_gate.rows / 2u);
    G4MoeArgsCPU a{};
    a.gate_off    = 0ull;
    a.up_off      = separate_up ? 0ull : (static_cast<uint64_t>(n_ff_exp) * static_cast<uint64_t>(w_gate.row_bytes));
    a.gu_stride   = w_gate.exp_stride;
    a.gu_row      = w_gate.row_bytes;
    a.n_embd      = w_gate.cols;
    a.n_ff_exp    = n_ff_exp;
    a.n_tok       = M;
    a.topk        = topk;
    a.n_expert    = n_expert;
    a.separate_up = separate_up ? 1u : 0u;
    a.tile_m      = tile_word;

    id up_buf = separate_up ? w_up.buf : w_gate.buf;
    uint64_t up_off = separate_up ? w_up.offset : w_gate.offset;

    auto dispatch_gu = [&](uint32_t thr, uint32_t rows_per_tg) {
        if (max_act > 0u) {
            [enc dispatchThreadgroups:MTLSizeMake((n_ff_exp + rows_per_tg - 1u) / rows_per_tg, max_act, 1)
                threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        } else {
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)plan_buf
                                   indirectBufferOffset:4u
                                  threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        }
    };

    if (M == 1u) {
        id pso = use_g4_kern ? pso_g4(std::string("g4_moe_gu1_") + suf)
                             : pso_fnx(std::string("fnx_g4_moe_gu1_") + suf);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf offset:w_gate.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_buf      offset:x_off         atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)up_buf     offset:up_off        atIndex:5];
        dispatch_gu(256u, 16u);
        return;
    }
    if (m4_ok) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(std::string("g4_m4_moe_gu_pf_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_gate.buf offset:w_gate.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)x_f16_buf  offset:x_f16_off     atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)up_buf     offset:up_off        atIndex:5];
        dispatch_gu(128u, 32u);
        return;
    }
    id pso = use_g4_kern ? pso_g4(std::string("g4_moe_gu_") + suf)
                         : pso_fnx(std::string("fnx_g4_moe_gu_") + suf);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)w_gate.buf offset:w_gate.offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)x_buf      offset:x_off         atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)up_buf     offset:up_off        atIndex:5];
    dispatch_gu(256u, 16u);
}

void LinearOps::encode_moe_dn(id enc_id, const LinearWeight& w_down,
                              id moe_h_buf, uint64_t moe_h_off,
                              id moe_ye_buf, uint64_t moe_ye_off,
                              id plan_buf, uint32_t M, uint32_t topk, uint32_t n_expert,
                              uint32_t tile_m, uint32_t max_act) {
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const bool m4_ok = use_m4_moe(M, w_down);

    auto dispatch_dn = [&](uint32_t thr, uint32_t rows_per_tg) {
        if (max_act > 0u) {
            [enc dispatchThreadgroups:MTLSizeMake((w_down.rows + rows_per_tg - 1u) / rows_per_tg, max_act, 1)
                threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        } else {
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)plan_buf
                                   indirectBufferOffset:16u
                                  threadsPerThreadgroup:MTLSizeMake(thr, 1, 1)];
        }
    };

    if (w_down.is_mlx()) {
        const char* suf = linear_mlx_suffix(w_down.type);
        if (!suf) throw std::runtime_error("LinearOps::encode_moe_dn: unsupported MLX bits");
        G4MlxMoeArgsCPU a{};
        a.w_dn_stride_u32  = w_down.exp_stride >> 2;
        a.sb_dn_stride_u16 = w_down.sb_exp_stride >> 1;
        a.w_dn_row_u32     = w_down.row_bytes >> 2;
        a.sb_dn_row_u16    = w_down.sb_row_bytes >> 1;
        a.n_embd           = w_down.rows;
        a.n_ff_exp         = w_down.cols;
        a.n_tok            = M;
        a.topk             = topk;
        a.n_expert         = n_expert;
        a.group_shift      = w_down.group_shift();
        a.sb_is_f16        = w_down.mlx_sb_f16;
        a.tile_m           = tile_m;

        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_moe_dn1_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w_down.buf        offset:w_down.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_down.scales_buf offset:w_down.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_down.biases_buf offset:w_down.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_ye_buf        offset:moe_ye_off        atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            dispatch_dn(256u, 32u);
            return;
        }
        if (m4_ok) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(std::string("g4_m4_moe_dn_pf_mlx_") + suf)];
            [enc setBuffer:(id<MTLBuffer>)w_down.buf        offset:w_down.offset     atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)w_down.scales_buf offset:w_down.scales_off atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)w_down.biases_buf offset:w_down.biases_off atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)moe_ye_buf        offset:moe_ye_off        atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:5];
            [enc setBytes:&a length:sizeof(a) atIndex:6];
            dispatch_dn(128u, 64u);
            return;
        }
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_moe_dn_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_down.buf        offset:w_down.offset     atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)w_down.scales_buf offset:w_down.scales_off atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)w_down.biases_buf offset:w_down.biases_off atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf         offset:moe_h_off         atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)moe_ye_buf        offset:moe_ye_off        atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)plan_buf          offset:0                 atIndex:5];
        [enc setBytes:&a length:sizeof(a) atIndex:6];
        dispatch_dn(256u, 32u);
        return;
    }

    const char* suf = linear_ggml_suffix(w_down.type);
    if (!suf) {
        throw std::runtime_error("LinearOps::encode_moe_dn: unsupported GGML MoE type " + std::to_string(w_down.type));
    }
    const bool use_g4_kern = linear_g4_fused_supported(w_down.type);
    G4MoeArgsCPU a{};
    a.d_stride = w_down.exp_stride;
    a.d_row    = w_down.row_bytes;
    a.n_embd   = w_down.rows;
    a.n_ff_exp = w_down.cols;
    a.n_tok    = M;
    a.topk     = topk;
    a.n_expert = n_expert;
    a.tile_m   = tile_m;

    if (M == 1u) {
        id pso = use_g4_kern ? pso_g4(std::string("g4_moe_dn1_") + suf)
                             : pso_fnx(std::string("fnx_g4_moe_dn1_") + suf);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        [enc setBuffer:(id<MTLBuffer>)w_down.buf offset:w_down.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_ye_buf offset:moe_ye_off    atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        dispatch_dn(256u, 32u);
        return;
    }
    if (m4_ok) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_m4(std::string("g4_m4_moe_down_pf_") + suf)];
        [enc setBuffer:(id<MTLBuffer>)w_down.buf offset:w_down.offset atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)moe_ye_buf offset:moe_ye_off    atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
        [enc setBytes:&a length:sizeof(a) atIndex:4];
        dispatch_dn(128u, 64u);
        return;
    }
    id pso = use_g4_kern ? pso_g4(std::string("g4_moe_dn_") + suf)
                         : pso_fnx(std::string("fnx_g4_moe_dn_") + suf);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
    [enc setBuffer:(id<MTLBuffer>)w_down.buf offset:w_down.offset atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)moe_h_buf  offset:moe_h_off     atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)moe_ye_buf offset:moe_ye_off    atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)plan_buf   offset:0             atIndex:3];
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    dispatch_dn(256u, 32u);
}

void LinearOps::encode_mlx_embed(id enc_id, const LinearWeight& w_embd,
                                 id tok_ids_buf, uint64_t tok_off,
                                 id out_buf, uint64_t out_off,
                                 uint32_t M, float scale) {
    if (M == 0u || !w_embd.is_mlx()) return;
    const char* suf = linear_mlx_suffix(w_embd.type);
    if (!suf) throw std::runtime_error("LinearOps::encode_mlx_embed: unsupported MLX bits");
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    G4MlxEmbedArgsCPU a{};
    a.n_embd      = w_embd.cols;
    a.w_row_u32   = w_embd.row_bytes >> 2;
    a.sb_row_u16  = w_embd.sb_row_bytes >> 1;
    a.n_tok       = M;
    a.group_shift = w_embd.group_shift();
    a.sb_is_f16   = w_embd.mlx_sb_f16;
    a.scale       = scale;
    a.pad         = 0u;
    const uint32_t tot_u16 = M * (w_embd.cols >> 4);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4(std::string("g4_mlx_embed_") + suf)];
    [enc setBuffer:(id<MTLBuffer>)w_embd.buf        offset:w_embd.offset     atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)w_embd.scales_buf offset:w_embd.scales_off atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)w_embd.biases_buf offset:w_embd.biases_off atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)tok_ids_buf       offset:tok_off           atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)out_buf           offset:out_off           atIndex:4];
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((tot_u16 + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearOps::encode_swiglu(id enc_id, id gate_buf, uint64_t gate_off,
                              id up_buf, uint64_t up_off,
                              id out_buf, uint64_t out_off, uint32_t n_elems) {
    if (n_elems == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4("g4_swiglu")];
    [enc setBuffer:(id<MTLBuffer>)gate_buf offset:gate_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)up_buf   offset:up_off   atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out_buf  offset:out_off  atIndex:2];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearOps::encode_geglu(id enc_id, id gate_buf, uint64_t gate_off,
                             id up_buf, uint64_t up_off,
                             id out_buf, uint64_t out_off, uint32_t n_elems) {
    if (n_elems == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4("g4_geglu")];
    [enc setBuffer:(id<MTLBuffer>)gate_buf offset:gate_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)up_buf   offset:up_off   atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)out_buf  offset:out_off  atIndex:2];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void LinearOps::encode_add_inplace(id enc_id, id dst_buf, uint64_t dst_off,
                                   id src_buf, uint64_t src_off, uint32_t n_elems) {
    if (n_elems == 0u) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_g4("g4_add_inplace")];
    [enc setBuffer:(id<MTLBuffer>)dst_buf offset:dst_off atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)src_buf offset:src_off atIndex:1];
    [enc setBytes:&n_elems length:sizeof(n_elems) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_elems + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

} // namespace mi
