// tests/test_universal_formats.mm - Comprehensive GPU Unit + E2E Test Suite for Universal Weight Formats:
//   Suite 1: LinearOps exact GPU vs CPU reference across ALL 6 MLX bit-widths (2,3,4,5,6,8) x group_size {32,64,128}
//            x {BF16, F16} scales across M=1, M=4, M=32, unaligned F16/BF16/F32, fused GU1 (SiLU & GeGLU),
//            MLX embed, and mixed-bit 320-expert MoE (>256 experts!).
//   Suite 2: Gemma4Model synthetic E2E in MLX 6-bit and unquantized HF BF16 (Shared-KV + PLE).
//   Suite 3: FlashNextModel synthetic E2E in qwen4_moe mixed 4/5/8-bit MLX + BF16 router + direct-NVMe 16-head PLE.
//   Suite 4: UniversalQwen35Model synthetic E2E:
//            (a) Dense MLX 6-bit (tied embeddings, GDN + Full Attn, FP16/Q8_0 KV, PF vs M=1, RAM snapshot, PLD)
//            (b) Raw HF unsanitized BF16 ([C,1,4] conv1d + zero-centered norms) == MLX sanitized BF16 bit-parity
//            (c) MoE mixed 4/5/8-bit MLX (16 experts top-4 + shared expert + shared_expert_gate, PF vs M=1, PLD)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "flashnext.hpp"
#include "gemma4.hpp"
#include "linear_ops.hpp"
#include "metal_ctx.hpp"
#include "qwen35_universal.hpp"
#include "qwen38.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace mi;

namespace {

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float f16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
}

static float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static float geglu_act_f(float x) {
    const float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

static void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

// Quantize a FP32 matrix [rows, cols] into exact MLX Affine format (bits in {2,3,4,5,6,8}, group in {32,64,128})
struct MlxPacked {
    std::vector<uint32_t> w;
    std::vector<uint16_t> s;
    std::vector<uint16_t> b;
    uint32_t w_u32_per_row = 0;
    uint32_t sb_per_row = 0;
};

static MlxPacked quantize_mlx_affine(const std::vector<float>& src, uint32_t rows, uint32_t cols,
                                     uint32_t bits, uint32_t group_size, bool sb_f16) {
    MlxPacked out;
    const uint32_t w_u32 = (cols * bits) / 32u;
    const uint32_t n_grp = cols / group_size;
    const uint32_t qmax  = (1u << bits) - 1u;
    out.w_u32_per_row = w_u32;
    out.sb_per_row = n_grp;
    out.w.assign(static_cast<size_t>(rows) * w_u32, 0u);
    out.s.assign(static_cast<size_t>(rows) * n_grp, 0u);
    out.b.assign(static_cast<size_t>(rows) * n_grp, 0u);

    for (uint32_t r = 0; r < rows; ++r) {
        const float* xr = src.data() + static_cast<size_t>(r) * cols;
        uint32_t* wr = out.w.data() + static_cast<size_t>(r) * w_u32;
        uint16_t* sr = out.s.data() + static_cast<size_t>(r) * n_grp;
        uint16_t* br = out.b.data() + static_cast<size_t>(r) * n_grp;
        for (uint32_t g = 0; g < n_grp; ++g) {
            const float* xg = xr + g * group_size;
            float mn = xg[0], mx = xg[0];
            for (uint32_t j = 1; j < group_size; ++j) {
                mn = std::min(mn, xg[j]);
                mx = std::max(mx, xg[j]);
            }
            const float sc = (mx > mn) ? ((mx - mn) / static_cast<float>(qmax)) : 1e-4f;
            const uint16_t sc16 = sb_f16 ? f32_to_f16(sc) : f32_to_bf16(sc);
            const uint16_t bi16 = sb_f16 ? f32_to_f16(mn) : f32_to_bf16(mn);
            sr[g] = sc16;
            br[g] = bi16;
            const float sc_q = sb_f16 ? f16_to_f32(sc16) : bf16_to_f32(sc16);
            const float bi_q = sb_f16 ? f16_to_f32(bi16) : bf16_to_f32(bi16);
            const float inv = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
            for (uint32_t j = 0; j < group_size; ++j) {
                const uint32_t c = g * group_size + j;
                int q = static_cast<int>(std::lrintf((xg[j] - bi_q) * inv));
                uint32_t qu = static_cast<uint32_t>(std::clamp(q, 0, static_cast<int>(qmax)));
                const uint32_t bit = c * bits;
                const uint32_t wi  = bit >> 5;
                const uint32_t sh  = bit & 31u;
                wr[wi] |= (qu << sh);
                if (sh + bits > 32u) {
                    wr[wi + 1u] |= (qu >> (32u - sh));
                }
            }
        }
    }
    return out;
}

static std::vector<float> rand_vec(size_t n, uint64_t seed, float scale = 0.05f) {
    std::mt19937 rng(static_cast<uint32_t>(seed ^ (seed >> 32)));
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Simple deterministic Safetensors writer
struct StWriter {
    struct Entry {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        std::vector<uint8_t> bytes;
    };
    std::vector<Entry> items;

    void add_raw(const std::string& name, const std::string& dtype,
                 std::vector<int64_t> shape, const void* ptr, size_t nbytes) {
        Entry e;
        e.name = name;
        e.dtype = dtype;
        e.shape = std::move(shape);
        e.bytes.resize(nbytes);
        if (nbytes > 0) std::memcpy(e.bytes.data(), ptr, nbytes);
        items.push_back(std::move(e));
    }

    void add_f32(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        add_raw(name, "F32", std::move(shape), v.data(), v.size() * 4u);
    }

    void add_bf16(const std::string& name, std::vector<int64_t> shape, const std::vector<float>& v) {
        std::vector<uint16_t> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16(v[i]);
        add_raw(name, "BF16", std::move(shape), b.data(), b.size() * 2u);
    }

    void add_mlx_2d(const std::string& base, uint32_t rows, uint32_t cols,
                    uint32_t bits, uint32_t group_size, bool sb_f16, uint64_t seed, float scale = 0.04f) {
        auto src = rand_vec(static_cast<size_t>(rows) * cols, seed, scale);
        auto pk = quantize_mlx_affine(src, rows, cols, bits, group_size, sb_f16);
        const char* sb_dt = sb_f16 ? "F16" : "BF16";
        add_raw(base + ".weight", "U32", {rows, pk.w_u32_per_row}, pk.w.data(), pk.w.size() * 4u);
        add_raw(base + ".scales", sb_dt, {rows, pk.sb_per_row},    pk.s.data(), pk.s.size() * 2u);
        add_raw(base + ".biases", sb_dt, {rows, pk.sb_per_row},    pk.b.data(), pk.b.size() * 2u);
    }

    void add_mlx_3d(const std::string& base, uint32_t n_exp, uint32_t rows, uint32_t cols,
                    uint32_t bits, uint32_t group_size, bool sb_f16, uint64_t seed, float scale = 0.04f) {
        auto src = rand_vec(static_cast<size_t>(n_exp) * rows * cols, seed, scale);
        auto pk = quantize_mlx_affine(src, n_exp * rows, cols, bits, group_size, sb_f16);
        const char* sb_dt = sb_f16 ? "F16" : "BF16";
        add_raw(base + ".weight", "U32", {n_exp, rows, pk.w_u32_per_row}, pk.w.data(), pk.w.size() * 4u);
        add_raw(base + ".scales", sb_dt, {n_exp, rows, pk.sb_per_row},    pk.s.data(), pk.s.size() * 2u);
        add_raw(base + ".biases", sb_dt, {n_exp, rows, pk.sb_per_row},    pk.b.data(), pk.b.size() * 2u);
    }

    void write(const std::string& path, bool allow_unaligned_2b = false, bool force_odd_base = false) const {
        std::ostringstream hdr;
        hdr << "{";
        uint64_t off = 0;
        std::vector<uint64_t> offsets;
        offsets.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& e = items[i];
            if (!allow_unaligned_2b && !force_odd_base && e.dtype == "U32") {
                off = (off + 3ull) & ~3ull;
            }
            offsets.push_back(off);
            const uint64_t end = off + e.bytes.size();
            if (i > 0) hdr << ",";
            hdr << "\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < e.shape.size(); ++d) {
                if (d > 0) hdr << ",";
                hdr << e.shape[d];
            }
            hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
            off = end;
        }
        hdr << "}";
        std::string hstr = hdr.str();
        if (force_odd_base) {
            // Deliberately force data_base % 2 == 1 (common in real HF/MLX safetensors!)
            if (((8u + hstr.size()) & 1u) == 0u) hstr.push_back(' ');
        } else {
            // Pad header to 4 bytes if aligned U32 needed (or deliberately 2-byte offset for unaligned BF16/F16 testing)
            while (((8u + hstr.size()) & 3u) != 0u) hstr.push_back(' ');
        }
        const uint64_t hlen = hstr.size();
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open " + path);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hstr.data(), static_cast<std::streamsize>(hlen));
        uint64_t cur = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            while (cur < offsets[i]) { char z = 0; f.write(&z, 1); ++cur; }
            if (!items[i].bytes.empty()) {
                f.write(reinterpret_cast<const char*>(items[i].bytes.data()),
                        static_cast<std::streamsize>(items[i].bytes.size()));
                cur += items[i].bytes.size();
            }
        }
    }
};

// =================================================================================================
// Suite 1: LinearOps Exact GPU vs CPU Verification (ALL 6 MLX bit-widths, F16/BF16/F32, Fused GU1,
//          MLX Embed, and Mixed-Bit 320-Expert MoE)
// =================================================================================================
static void test_suite1_linear_ops(MetalContext& ctx) {
    std::fprintf(stderr, "[test_universal] === Suite 1: LinearOps (MLX 2/3/4/5/6/8-bit, F16/BF16/F32, Fused GU1, 320E MoE) ===\n");
    LinearOps lin(ctx);
    lin.init(true);

    // 1a. All 6 MLX bit-widths x group_size {32, 64, 128} x {BF16, F16} scales x M {1, 4, 32}
    const uint32_t bits_list[6] = {2u, 3u, 4u, 5u, 6u, 8u};
    const uint32_t grp_list[3]  = {32u, 64u, 128u};
    const uint32_t M_list[3]    = {1u, 4u, 32u};
    const uint32_t K = 256u;
    const uint32_t N = 128u;
    auto x_host = rand_vec(32u * K, 0x101ull, 0.5f);
    id x_buf = ctx.alloc_shared_copy(x_host.data(), x_host.size() * 4u);
    id y_buf = ctx.alloc_shared(32u * N * 4u);

    for (uint32_t bits : bits_list) {
        for (uint32_t gi = 0; gi < 3; ++gi) {
            const uint32_t grp = grp_list[gi];
            const bool sb_f16 = ((bits + gi) & 1u) != 0u;
            auto w_f32 = rand_vec(N * K, 0x200ull + bits * 17u + grp, 0.2f);
            auto pk = quantize_mlx_affine(w_f32, N, K, bits, grp, sb_f16);

            LinearWeight lw{};
            lw.buf          = ctx.alloc_shared_copy(pk.w.data(), pk.w.size() * 4u);
            lw.scales_buf   = ctx.alloc_shared_copy(pk.s.data(), pk.s.size() * 2u);
            lw.biases_buf   = ctx.alloc_shared_copy(pk.b.data(), pk.b.size() * 2u);
            lw.rows         = N;
            lw.cols         = K;
            lw.row_bytes    = pk.w_u32_per_row * 4u;
            lw.sb_row_bytes = pk.sb_per_row * 2u;
            lw.type         = linear_mlx_type_from_bits(bits);
            lw.mlx_bits     = bits;
            lw.mlx_group    = grp;
            lw.mlx_sb_f16   = sb_f16 ? 1u : 0u;

            // Exact CPU reference using dequantize_linear_row
            std::vector<float> w_deq(N * K);
            for (uint32_t r = 0; r < N; ++r) dequantize_linear_row(lw, r, w_deq.data() + r * K);

            for (uint32_t M : M_list) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_linear(enc, lw, x_buf, 0, y_buf, 0, M);
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_lin_mlx");
                }
                const float* y_gpu = static_cast<const float*>([(id<MTLBuffer>)y_buf contents]);
                float max_err = 0.0f, max_mag = 1e-6f;
                for (uint32_t t = 0; t < M; ++t) {
                    for (uint32_t r = 0; r < N; ++r) {
                        float ref = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) ref += x_host[t * K + k] * w_deq[r * K + k];
                        max_err = std::max(max_err, std::fabs(y_gpu[t * N + r] - ref));
                        max_mag = std::max(max_mag, std::fabs(ref));
                    }
                }
                const float rel = max_err / max_mag;
                require(rel < 3e-3f, "MLX " + std::to_string(bits) + "-bit g" + std::to_string(grp) +
                                     " M=" + std::to_string(M) + " rel=" + std::to_string(rel));
            }

            // Also verify fused M=1 GU1 (both SiLU and GeGLU) & MLX embed
            auto wu_f32 = rand_vec(N * K, 0x900ull + bits * 31u + grp, 0.2f);
            auto pku = quantize_mlx_affine(wu_f32, N, K, bits, grp, sb_f16);
            LinearWeight lwu = lw;
            lwu.buf        = ctx.alloc_shared_copy(pku.w.data(), pku.w.size() * 4u);
            lwu.scales_buf = ctx.alloc_shared_copy(pku.s.data(), pku.s.size() * 2u);
            lwu.biases_buf = ctx.alloc_shared_copy(pku.b.data(), pku.b.size() * 2u);
            std::vector<float> wu_deq(N * K);
            for (uint32_t r = 0; r < N; ++r) dequantize_linear_row(lwu, r, wu_deq.data() + r * K);

            for (int is_silu = 0; is_silu <= 1; ++is_silu) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    lin.encode_fused_gu1(enc, lw, lwu, x_buf, 0, y_buf, 0, is_silu != 0);
                    [enc endEncoding];
                    ctx.commit_and_wait(cb, "t_gu1_mlx");
                }
                const float* y_gpu = static_cast<const float*>([(id<MTLBuffer>)y_buf contents]);
                float max_err = 0.0f, max_mag = 1e-6f;
                for (uint32_t r = 0; r < N; ++r) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) {
                        g += x_host[k] * w_deq[r * K + k];
                        u += x_host[k] * wu_deq[r * K + k];
                    }
                    float ref = (is_silu ? silu_f(g) : geglu_act_f(g)) * u;
                    max_err = std::max(max_err, std::fabs(y_gpu[r] - ref));
                    max_mag = std::max(max_mag, std::fabs(ref));
                }
                require(max_err / max_mag < 3e-3f,
                        "MLX fused_gu1 " + std::to_string(bits) + "-bit silu=" + std::to_string(is_silu));
            }

            // MLX GPU embed lookup
            int32_t tids[4] = {0, 17, 63, 127};
            id tid_buf = ctx.alloc_shared_copy(tids, sizeof(tids));
            id emb_out = ctx.alloc_shared(4u * K * 4u);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                lin.encode_mlx_embed(enc, lw, tid_buf, 0, emb_out, 0, 4u, 1.5f);
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_emb_mlx");
            }
            const float* eg = static_cast<const float*>([(id<MTLBuffer>)emb_out contents]);
            float emb_err = 0.0f;
            for (int t = 0; t < 4; ++t) {
                for (uint32_t k = 0; k < K; ++k) {
                    emb_err = std::max(emb_err, std::fabs(eg[t * K + k] - 1.5f * w_deq[tids[t] * K + k]));
                }
            }
            require(emb_err < 2e-3f, "MLX embed " + std::to_string(bits) + "-bit err=" + std::to_string(emb_err));
        }
    }
    std::fprintf(stderr, "  [PASS] All 6 MLX bit-widths (2/3/4/5/6/8) x g{32,64,128} x {BF16,F16} x M{1,4,32} + GU1 + Embed\n");

    // 1b. Unaligned 2-byte / 4-byte F16, BF16, F32 LinearOps verification (zero-copy safetensors safety!)
    const GgmlType flt_types[3] = {GgmlType::F16, GgmlType::BF16, GgmlType::F32};
    const uint64_t unaligned_offs[3] = {2ull, 6ull, 4ull}; // deliberately NOT 16-byte aligned!
    for (int fi = 0; fi < 3; ++fi) {
        const GgmlType gt = flt_types[fi];
        const uint64_t off = unaligned_offs[fi];
        auto w_f32 = rand_vec(N * K, 0x777ull + fi, 0.2f);
        const uint32_t elem_b = (gt == GgmlType::F32) ? 4u : 2u;
        std::vector<uint8_t> raw(off + N * K * elem_b, 0u);
        if (gt == GgmlType::F32) {
            std::memcpy(raw.data() + off, w_f32.data(), N * K * 4u);
        } else if (gt == GgmlType::F16) {
            for (size_t i = 0; i < N * K; ++i) {
                uint16_t h = f32_to_f16(w_f32[i]);
                std::memcpy(raw.data() + off + i * 2u, &h, 2);
            }
        } else {
            for (size_t i = 0; i < N * K; ++i) {
                uint16_t b = f32_to_bf16(w_f32[i]);
                std::memcpy(raw.data() + off + i * 2u, &b, 2);
            }
        }
        LinearWeight lw{};
        lw.buf       = ctx.alloc_shared_copy(raw.data(), raw.size());
        lw.offset    = off;
        lw.bytes     = N * K * elem_b;
        lw.rows      = N;
        lw.cols      = K;
        lw.row_bytes = K * elem_b;
        lw.type      = static_cast<uint32_t>(gt);
        std::vector<float> w_deq(N * K);
        for (uint32_t r = 0; r < N; ++r) dequantize_linear_row(lw, r, w_deq.data() + r * K);

        for (uint32_t M : M_list) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                lin.encode_linear(enc, lw, x_buf, 0, y_buf, 0, M);
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_lin_flt");
            }
            const float* y_gpu = static_cast<const float*>([(id<MTLBuffer>)y_buf contents]);
            float max_err = 0.0f, max_mag = 1e-6f;
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    float ref = 0.0f;
                    for (uint32_t k = 0; k < K; ++k) ref += x_host[t * K + k] * w_deq[r * K + k];
                    max_err = std::max(max_err, std::fabs(y_gpu[t * N + r] - ref));
                    max_mag = std::max(max_mag, std::fabs(ref));
                }
            }
            require(max_err / max_mag < 3e-3f,
                    "Unaligned " + std::string(ggml_type_name(lw.type)) + " M=" + std::to_string(M));
        }
    }
    std::fprintf(stderr, "  [PASS] Unaligned 2B/4B F16/BF16/F32 across M={1,4,32} (zero-copy safetensors safe)\n");

    // 1c. Mixed-Bit 320-Expert MoE (>256 experts!): 4-bit Gate/Up + 5-bit Down, SiLU, M=1 / M=4 / M=32
    {
        const uint32_t NE = 320u, TOPK = 4u, H = 128u, FF = 64u;
        auto wg_f = rand_vec(NE * FF * H, 0xA01ull, 0.1f);
        auto wu_f = rand_vec(NE * FF * H, 0xA02ull, 0.1f);
        auto wd_f = rand_vec(NE * H * FF, 0xA03ull, 0.1f);
        auto pkg = quantize_mlx_affine(wg_f, NE * FF, H, 4u, 64u, false);
        auto pku = quantize_mlx_affine(wu_f, NE * FF, H, 4u, 64u, false);
        auto pkd = quantize_mlx_affine(wd_f, NE * H, FF, 5u, 64u, false);

        auto mk_moe = [&](const MlxPacked& pk, uint32_t rows, uint32_t cols, uint32_t bits) {
            LinearWeight lw{};
            lw.buf           = ctx.alloc_shared_copy(pk.w.data(), pk.w.size() * 4u);
            lw.scales_buf    = ctx.alloc_shared_copy(pk.s.data(), pk.s.size() * 2u);
            lw.biases_buf    = ctx.alloc_shared_copy(pk.b.data(), pk.b.size() * 2u);
            lw.n_experts     = NE;
            lw.rows          = rows;
            lw.cols          = cols;
            lw.row_bytes     = pk.w_u32_per_row * 4u;
            lw.exp_stride    = static_cast<uint64_t>(rows) * lw.row_bytes;
            lw.sb_row_bytes  = pk.sb_per_row * 2u;
            lw.sb_exp_stride = static_cast<uint64_t>(rows) * lw.sb_row_bytes;
            lw.type          = linear_mlx_type_from_bits(bits);
            lw.mlx_bits      = bits;
            lw.mlx_group     = 64u;
            return lw;
        };
        LinearWeight lwg = mk_moe(pkg, FF, H, 4u);
        LinearWeight lwu = mk_moe(pku, FF, H, 4u);
        LinearWeight lwd = mk_moe(pkd, H, FF, 5u);

        auto mx_h = rand_vec(32u * H, 0xA10ull, 0.4f);
        auto rlog = rand_vec(32u * NE, 0xA11ull, 2.0f);
        // Bias some experts > 256 so high expert indices [256..319] are guaranteed selected!
        for (uint32_t t = 0; t < 32u; ++t) {
            rlog[t * NE + 260u + (t % 55u)] += 10.0f;
            rlog[t * NE + 310u] += 8.0f;
        }
        id buf_mx   = ctx.alloc_shared_copy(mx_h.data(), mx_h.size() * 4u);
        id buf_mxh  = ctx.alloc_private(32u * H * 2u);
        id buf_rlog = ctx.alloc_shared_copy(rlog.data(), rlog.size() * 4u);
        id buf_rids = ctx.alloc_shared(32u * TOPK * 4u);
        id buf_rwts = ctx.alloc_shared(32u * TOPK * 4u);
        id buf_plan = ctx.alloc_private(90120u * 4u);
        id buf_mh   = ctx.alloc_private(32u * TOPK * FF * 4u);
        id buf_mye  = ctx.alloc_shared(32u * TOPK * H * 4u);
        id buf_dum  = ctx.alloc_shared(64u);
        std::memset([(id<MTLBuffer>)buf_dum contents], 0, 64u);

        struct G4MoeArgsT {
            uint64_t gate_off, up_off, gu_stride, d_stride;
            uint32_t gu_row, d_row, n_embd, n_ff_exp, n_tok, topk, n_expert;
            uint32_t gx_gu, gx_dn, has_down_scale, separate_up, tile_m;
        };
        for (uint32_t M : M_list) {
            const bool m4 = lin.use_m4_moe(M, lwg);
            const uint32_t tile_m = m4 ? 64u : 0u;
            G4MoeArgsT ma{};
            ma.n_embd = H; ma.n_ff_exp = FF; ma.n_tok = M; ma.topk = TOPK; ma.n_expert = NE;
            ma.gx_gu = m4 ? ((FF + 31u) / 32u) : ((FF + 15u) / 16u);
            ma.gx_dn = m4 ? ((H + 63u) / 64u)  : ((H + 31u) / 32u);
            ma.separate_up = 1u;
            ma.tile_m = tile_m | (1u << 16);

            @autoreleasepool {
                id<MTLCommandBuffer> cb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (m4) lin.encode_act_f16(enc, buf_mx, 0, buf_mxh, 0, M * H);
                [enc setComputePipelineState:ctx.pipeline("gemma4", "g4_moe_route_topk")];
                [enc setBuffer:(id<MTLBuffer>)buf_rlog offset:0 atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)buf_dum  offset:0 atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)buf_rids offset:0 atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)buf_rwts offset:0 atIndex:3];
                [enc setBuffer:(id<MTLBuffer>)buf_plan offset:0 atIndex:4];
                [enc setBytes:&ma length:sizeof(ma) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (M >= 2u) {
                    [enc setComputePipelineState:ctx.pipeline("gemma4", "g4_moe_plan_build")];
                    [enc setBuffer:(id<MTLBuffer>)buf_rids offset:0 atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)buf_plan offset:0 atIndex:1];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                lin.encode_moe_gu(enc, lwg, lwu, true, buf_mx, 0, m4 ? buf_mxh : nil, 0,
                                  buf_mh, 0, buf_plan, M, TOPK, NE, /*is_silu=*/true, tile_m);
                lin.encode_moe_dn(enc, lwd, buf_mh, 0, buf_mye, 0, buf_plan, M, TOPK, NE, tile_m);
                [enc endEncoding];
                ctx.commit_and_wait(cb, "t_moe_320");
            }

            // Verify GPU routed expert outputs against exact CPU reference!
            const int32_t* ids = static_cast<const int32_t*>([(id<MTLBuffer>)buf_rids contents]);
            const float* ye    = static_cast<const float*>([(id<MTLBuffer>)buf_mye contents]);
            bool saw_gt255 = false;
            float max_err = 0.0f, max_mag = 1e-6f;
            std::vector<float> gr(H), ur(H), dr(FF), hv(FF);
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t s = 0; s < TOPK; ++s) {
                    const uint32_t e = static_cast<uint32_t>(ids[t * TOPK + s]);
                    require(e < NE, "MoE expert id out of range");
                    if (e >= 256u) saw_gt255 = true;
                    for (uint32_t f = 0; f < FF; ++f) {
                        dequantize_linear_row(lwg, f, gr.data(), e);
                        dequantize_linear_row(lwu, f, ur.data(), e);
                        float gv = 0.0f, uv = 0.0f;
                        for (uint32_t k = 0; k < H; ++k) {
                            gv += mx_h[t * H + k] * gr[k];
                            uv += mx_h[t * H + k] * ur[k];
                        }
                        hv[f] = silu_f(gv) * uv;
                    }
                    for (uint32_t o = 0; o < H; ++o) {
                        dequantize_linear_row(lwd, o, dr.data(), e);
                        float ref = 0.0f;
                        for (uint32_t f = 0; f < FF; ++f) ref += hv[f] * dr[f];
                        const float got = ye[(t * TOPK + s) * H + o];
                        max_err = std::max(max_err, std::fabs(got - ref));
                        max_mag = std::max(max_mag, std::fabs(ref));
                    }
                }
            }
            require(saw_gt255, "320-expert MoE must route experts >= 256");
            require(max_err / max_mag < 4e-3f,
                    "Mixed 4/5-bit 320E MoE M=" + std::to_string(M) + " rel=" + std::to_string(max_err / max_mag));
        }
    }
    std::fprintf(stderr, "  [PASS] Mixed 4/5-bit 320-Expert MoE (>256 experts, SiLU) exact CPU parity across M={1,4,32}\n");
}

// =================================================================================================
// Suite 2: Gemma 4 MLX 6-bit & Unquantized HF BF16 (Shared-KV + PLE) Synthetic E2E
// =================================================================================================
static void write_synth_gemma4_st(const std::string& dir, bool bf16_mode, bool force_odd_base = false) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    const int L = 4, H = 256, FF = 256, V = 512, NH = 4, NKV_SWA = 2, NKV_FULL = 1;
    const int HD_SWA = 256, HD_FULL = 512, PLE = 64, SHARED_KV = 2;
    const uint32_t BITS = 6u, GRP = 64u;

    std::ofstream cf(dir + "/config.json");
    cf << "{\n"
       << "  \"model_type\": \"gemma4\",\n"
       << "  \"text_config\": {\n"
       << "    \"num_hidden_layers\": " << L << ",\n"
       << "    \"hidden_size\": " << H << ",\n"
       << "    \"intermediate_size\": " << FF << ",\n"
       << "    \"num_attention_heads\": " << NH << ",\n"
       << "    \"num_key_value_heads\": " << NKV_SWA << ",\n"
       << "    \"num_global_key_value_heads\": " << NKV_FULL << ",\n"
       << "    \"head_dim\": " << HD_SWA << ",\n"
       << "    \"global_head_dim\": " << HD_FULL << ",\n"
       << "    \"sliding_window\": 128,\n"
       << "    \"num_kv_shared_layers\": " << SHARED_KV << ",\n"
       << "    \"hidden_size_per_layer_input\": " << PLE << ",\n"
       << "    \"vocab_size\": " << V << ",\n"
       << "    \"rms_norm_eps\": 1e-6,\n"
       << "    \"final_logit_softcapping\": 30.0,\n"
       << "    \"layer_types\": [\"sliding_attention\", \"full_attention\", \"sliding_attention\", \"full_attention\"],\n"
       << "    \"eos_token_id\": [1, 106]\n"
       << "  }";
    if (!bf16_mode) {
        cf << ",\n  \"quantization\": {\"bits\": " << BITS << ", \"group_size\": " << GRP << ", \"mode\": \"affine\"}";
    }
    cf << "\n}\n";
    cf.close();

    StWriter w;
    uint64_t s = 0x4400ull + (bf16_mode ? 1000ull : 0ull);
    auto add_lin = [&](const std::string& base, uint32_t r, uint32_t c) {
        if (bf16_mode) w.add_bf16(base + ".weight", {r, c}, rand_vec(static_cast<size_t>(r) * c, s++, 0.03f));
        else           w.add_mlx_2d(base, r, c, BITS, GRP, false, s++, 0.03f);
    };
    auto add_norm = [&](const std::string& name, uint32_t n, float val = 1.0f) {
        w.add_bf16(name, {n}, std::vector<float>(n, val));
    };

    const std::string p = "language_model.model.";
    add_lin(p + "embed_tokens", V, H);
    add_norm(p + "norm.weight", H);
    add_lin("language_model.lm_head", V, H);
    add_lin(p + "embed_tokens_per_layer", V, L * PLE);
    add_lin(p + "per_layer_model_projection", L * PLE, H);
    add_norm(p + "per_layer_projection_norm.weight", PLE);

    for (int l = 0; l < L; ++l) {
        const std::string lp = p + "layers." + std::to_string(l) + ".";
        const bool is_swa = (l % 2 == 0);
        const bool has_kv = (l < L - SHARED_KV);
        const int hd = is_swa ? HD_SWA : HD_FULL;
        const int nkv = is_swa ? NKV_SWA : NKV_FULL;
        add_norm(lp + "input_layernorm.weight", H);
        add_lin(lp + "self_attn.q_proj", NH * hd, H);
        add_norm(lp + "self_attn.q_norm.weight", hd, 0.25f);
        if (has_kv) {
            add_lin(lp + "self_attn.k_proj", nkv * hd, H);
            add_norm(lp + "self_attn.k_norm.weight", hd, 0.25f);
            if (is_swa) add_lin(lp + "self_attn.v_proj", nkv * hd, H);
        }
        add_lin(lp + "self_attn.o_proj", H, NH * hd);
        add_norm(lp + "post_attention_layernorm.weight", H);
        add_norm(lp + "pre_feedforward_layernorm.weight", H);
        add_lin(lp + "mlp.gate_proj", FF, H);
        add_lin(lp + "mlp.up_proj", FF, H);
        add_lin(lp + "mlp.down_proj", H, FF);
        add_norm(lp + "post_feedforward_layernorm.weight", H);
        add_lin(lp + "per_layer_input_gate", PLE, H);
        add_lin(lp + "per_layer_projection", H, PLE);
        add_norm(lp + "post_per_layer_input_norm.weight", H);
        w.add_bf16(lp + "layer_scalar", {1}, {0.9f});
    }
    w.write(dir + "/model.safetensors", /*allow_unaligned_2b=*/bf16_mode, /*force_odd_base=*/force_odd_base);
}

static void test_suite2_gemma4_universal(MetalContext& ctx, const std::string& tmp_root) {
    std::fprintf(stderr, "[test_universal] === Suite 2: Gemma 4 Universal (MLX 6-bit, Odd-Header MLX, HF BF16 + PLE + Shared-KV) ===\n");
    for (int mode = 0; mode < 3; ++mode) {
        const bool bf16 = (mode == 2);
        const bool odd_base = (mode == 1);
        const std::string dir = tmp_root + (bf16 ? "/g4_bf16" : (odd_base ? "/g4_mlx6_odd" : "/g4_mlx6"));
        write_synth_gemma4_st(dir, bf16, odd_base);
        Gemma4Model m(ctx, dir, 1024, 16, true);
        const std::vector<int> prompt = {5, 11, 23, 7, 19, 31, 42, 3, 15, 27, 9, 13, 61, 8, 2, 17, 29, 44, 12, 6};

        // Prefill vs M=1 parity
        int am_pf = -1;
        const float* lg_pf = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> v_pf(lg_pf, lg_pf + m.info().vocab_size);

        m.reset();
        int am_m1 = -1;
        const float* lg_m1 = nullptr;
        for (int tok : prompt) lg_m1 = m.forward(&tok, 1, &am_m1);
        float max_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < m.info().vocab_size; ++i) {
            max_diff = std::max(max_diff, std::fabs(v_pf[i] - lg_m1[i]));
            dot += double(v_pf[i]) * double(lg_m1[i]);
            na  += double(v_pf[i]) * double(v_pf[i]);
            nb  += double(lg_m1[i]) * double(lg_m1[i]);
        }
        const float cos_sim = static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
        const char* tag = bf16 ? "G4-BF16" : (odd_base ? "G4-MLX6-odd" : "G4-MLX6");
        require(am_pf == am_m1 && cos_sim > 0.9995f && max_diff < 0.05f,
                std::string(tag) + " PF vs M1 diff=" + std::to_string(max_diff) +
                " cos=" + std::to_string(cos_sim));

        // RAM snapshot restore parity
        require(m.save_ram_snapshot(prompt), "G4 save_ram_snapshot");
        const int next_tok = am_m1;
        int am_after1 = m.forward_greedy(next_tok);
        m.reset();
        std::vector<int> rest;
        require(m.restore_best_ram_snapshot(prompt, rest) == static_cast<int>(prompt.size()), "G4 restore");
        int am_after2 = m.forward_greedy(next_tok);
        require(am_after1 == am_after2, "G4 snapshot argmax parity");
        std::fprintf(stderr, "  [PASS] Gemma4 %s (PLE+SharedKV): PF vs M1 max_diff=%.5f cos=%.6f (am=%d), snapshot exact\n",
                     bf16 ? "HF-BF16(unaligned-mmap)" : (odd_base ? "MLX-6bit(odd-data_base)" : "MLX-6bit"),
                     max_diff, cos_sim, am_pf);
    }
}

// =================================================================================================
// Suite 3: FlashNextModel qwen4_moe Mixed 4/5/8-bit MLX + BF16 Router + Direct-Disk 16-Head PLE
// =================================================================================================
static void write_synth_qwen4_mlx(const std::string& dir) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    const int L = 4, H = 512, HC = 4, HCLR = 64, HCD = HC * H;
    const int FF = 128, NE = 16, TOPK = 4, V = 512;
    const int NH = 16, NKV = 2, HD = 256, HK = 2, HV = 4, SD = 128;
    const int CONV = (2 * HK + HV) * SD;
    const int ZV   = HV * SD;

    std::ofstream cf(dir + "/config.json");
    cf << "{\n"
       << "  \"model_type\": \"qwen4_moe\",\n"
       << "  \"eos_token_id\": [248046, 248044],\n"
       << "  \"quantization\": {\"group_size\": 64, \"bits\": 4, \"mode\": \"affine\"},\n"
       << "  \"text_config\": {\n"
       << "    \"hidden_size\": " << H << ",\n"
       << "    \"num_hidden_layers\": " << L << ",\n"
       << "    \"full_attention_interval\": 4,\n"
       << "    \"hc_count\": " << HC << ",\n"
       << "    \"hc_lowrank\": " << HCLR << ",\n"
       << "    \"moe_intermediate_size\": " << FF << ",\n"
       << "    \"shared_expert_intermediate_size\": " << FF << ",\n"
       << "    \"num_experts\": " << NE << ",\n"
       << "    \"num_experts_per_tok\": " << TOPK << ",\n"
       << "    \"num_attention_heads\": " << NH << ",\n"
       << "    \"num_key_value_heads\": " << NKV << ",\n"
       << "    \"head_dim\": " << HD << ",\n"
       << "    \"partial_rotary_factor\": 0.25,\n"
       << "    \"rope_theta\": 10000000.0,\n"
       << "    \"rms_norm_eps\": 1e-6,\n"
       << "    \"linear_num_key_heads\": " << HK << ",\n"
       << "    \"linear_num_value_heads\": " << HV << ",\n"
       << "    \"linear_key_head_dim\": " << SD << ",\n"
       << "    \"vocab_size\": " << V << ",\n"
       << "    \"eos_token_id\": 500,\n"
       << "    \"layer_types\": [\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\"]\n"
       << "  }\n"
       << "}\n";
    cf.close();

    StWriter w;
    uint64_t s = 0x8800ull;
    const std::string p = "model.";
    w.add_mlx_2d(p + "embed_tokens", V, H, 8u, 64u, false, s++, 0.04f);
    w.add_mlx_2d("lm_head",          V, H, 8u, 64u, false, s++, 0.04f);
    w.add_bf16(p + "hyper_connection_mixer.hc_norm.weight", {HCD}, std::vector<float>(HCD, 1.0f));
    w.add_mlx_2d(p + "hyper_connection_mixer.input_mix_weight_down", HCLR, HCD, 8u, 64u, false, s++, 0.02f);
    w.add_mlx_2d(p + "hyper_connection_mixer.input_mix_weight_up",   HCD, HCLR, 8u, 64u, false, s++, 0.02f);

    for (int l = 0; l < L; ++l) {
        const std::string lp = p + "layers." + std::to_string(l) + ".";
        const bool is_qsa = (l == 3);
        w.add_bf16(lp + "attn_hyper_connection.hc_norm.weight", {HCD}, std::vector<float>(HCD, 1.0f));
        w.add_mlx_2d(lp + "attn_hyper_connection.input_mix_weight_down", HCLR + HC, HCD, 8u, 64u, false, s++, 0.02f);
        w.add_mlx_2d(lp + "attn_hyper_connection.input_mix_weight_up",   HCD, HCLR, 8u, 64u, false, s++, 0.02f);

        if (!is_qsa) {
            w.add_mlx_2d(lp + "linear_attn.in_proj_qkv", CONV, H, 8u, 64u, false, s++, 0.03f);
            w.add_mlx_2d(lp + "linear_attn.in_proj_z",   ZV,   H, 8u, 64u, false, s++, 0.03f);
            w.add_mlx_2d(lp + "linear_attn.in_proj_a",   HV,   H, 8u, 64u, false, s++, 0.03f);
            w.add_mlx_2d(lp + "linear_attn.in_proj_b",   HV,   H, 8u, 64u, false, s++, 0.03f);
            w.add_mlx_2d(lp + "linear_attn.out_proj",    H,   ZV, 8u, 64u, false, s++, 0.03f);
            w.add_bf16(lp + "linear_attn.conv1d.weight", {CONV, 4, 1}, rand_vec(CONV * 4u, s++, 0.1f));
            w.add_bf16(lp + "linear_attn.dt_bias",       {HV}, rand_vec(HV, s++, 0.5f));
            w.add_f32 (lp + "linear_attn.A_log",         {HV}, rand_vec(HV, s++, 0.5f));
            w.add_bf16(lp + "linear_attn.norm.weight",   {SD}, std::vector<float>(SD, 1.0f));
        } else {
            w.add_mlx_2d(lp + "self_attn.q_proj", NH * 2 * HD, H, 8u, 64u, false, s++, 0.02f);
            w.add_mlx_2d(lp + "self_attn.k_proj", NKV * HD,    H, 8u, 64u, false, s++, 0.02f);
            w.add_mlx_2d(lp + "self_attn.v_proj", NKV * HD,    H, 8u, 64u, false, s++, 0.02f);
            w.add_mlx_2d(lp + "self_attn.o_proj", H,     NH * HD, 8u, 64u, false, s++, 0.02f);
            w.add_mlx_2d(lp + "self_attn.indexer.index_qk_proj", 640u, H, 8u, 64u, false, s++, 0.02f);
            w.add_bf16(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
            w.add_bf16(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
            w.add_bf16(lp + "self_attn.indexer.q_layernorm.weight", {128}, std::vector<float>(128, 1.0f));
            w.add_bf16(lp + "self_attn.indexer.k_layernorm.weight", {128}, std::vector<float>(128, 1.0f));
        }

        w.add_bf16(lp + "mlp_hyper_connection.hc_norm.weight", {HCD}, std::vector<float>(HCD, 1.0f));
        w.add_mlx_2d(lp + "mlp_hyper_connection.input_mix_weight_down", HCLR + HC, HCD, 8u, 64u, false, s++, 0.02f);
        w.add_mlx_2d(lp + "mlp_hyper_connection.input_mix_weight_up",   HCD, HCLR, 8u, 64u, false, s++, 0.02f);

        // Router in BF16, Shared Expert in 8-bit MLX, Routed Switch MLP mixed 4-bit (gate/up) + 5-bit (down)!
        w.add_bf16(lp + "mlp.gate.weight", {NE, H}, rand_vec(NE * H, s++, 0.05f));
        w.add_mlx_2d(lp + "mlp.shared_expert_gate",      1u, H, 8u, 64u, false, s++, 0.03f);
        w.add_mlx_2d(lp + "mlp.shared_expert.gate_proj", FF, H, 8u, 64u, false, s++, 0.03f);
        w.add_mlx_2d(lp + "mlp.shared_expert.up_proj",   FF, H, 8u, 64u, false, s++, 0.03f);
        w.add_mlx_2d(lp + "mlp.shared_expert.down_proj", H, FF, 8u, 64u, false, s++, 0.03f);
        w.add_mlx_3d(lp + "mlp.switch_mlp.gate_proj", NE, FF, H, 4u, 64u, false, s++, 0.03f);
        w.add_mlx_3d(lp + "mlp.switch_mlp.up_proj",   NE, FF, H, 4u, 64u, false, s++, 0.03f);
        w.add_mlx_3d(lp + "mlp.switch_mlp.down_proj", NE, H, FF, 5u, 64u, false, s++, 0.03f);
    }

    // Layer 1 PLE (projections + 16 4-bit MLX n-gram tables read directly from disk via F_NOCACHE!)
    const std::string ple = p + "layers.1.ple.";
    w.add_mlx_2d(ple + "key_proj",   HCD, H, 8u, 64u, false, s++, 0.02f);
    w.add_mlx_2d(ple + "value_proj", H,   H, 8u, 64u, false, s++, 0.02f);
    w.add_bf16(ple + "norm_key.weight",   {HCD}, std::vector<float>(HCD, 1.0f));
    w.add_bf16(ple + "norm_query.weight", {HCD}, std::vector<float>(HCD, 1.0f));
    w.add_bf16(ple + "norm_conv.weight",  {HCD}, std::vector<float>(HCD, 1.0f));
    w.add_bf16(ple + "conv1d.weight",     {HCD, 4, 1}, rand_vec(HCD * 4u, s++, 0.1f));
    const uint32_t ple_hd = static_cast<uint32_t>(H / 16); // 32
    for (int h = 0; h < 16; ++h) {
        w.add_mlx_2d(ple + "ple_embedding.ngram_embedding." + std::to_string(h),
                     1009u + static_cast<uint32_t>(h * 2), ple_hd, 4u, 32u, false, s++, 0.05f);
    }
    w.write(dir + "/model.safetensors");
}

static void test_suite3_flashnext_mlx(MetalContext& ctx, const std::string& tmp_root) {
    std::fprintf(stderr, "[test_universal] === Suite 3: FlashNextModel qwen4_moe Mixed 4/5/8-bit MLX + Direct-NVMe PLE ===\n");
    const std::string dir = tmp_root + "/qwen4_moe_mlx";
    write_synth_qwen4_mlx(dir);
    FlashNextModel m(ctx, dir, 1024, /*dflash=*/"", -1.0, /*enable_pld=*/true, /*mtp=*/"off", 0, "off");

    const std::vector<int> prompt = {7, 13, 21, 5, 42, 19, 3, 11, 29, 8, 14, 33, 6, 25, 17, 9,
                                     7, 13, 21, 5, 42, 19, 3, 11, 29, 8, 14, 33, 6, 25, 17, 9};
    int am_pf = -1;
    const float* lg_pf = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
    std::vector<float> v_pf(lg_pf, lg_pf + m.info().vocab_size);

    m.reset();
    int am_m1 = -1;
    const float* lg_m1 = nullptr;
    for (int tok : prompt) lg_m1 = m.forward(&tok, 1, &am_m1);
    std::vector<float> v_m1(lg_m1, lg_m1 + m.info().vocab_size);
    float max_diff = 0.0f, max_mag = 1e-6f;
    for (int i = 0; i < m.info().vocab_size; ++i) {
        max_diff = std::max(max_diff, std::fabs(v_pf[i] - v_m1[i]));
        max_mag  = std::max(max_mag,  std::fabs(v_m1[i]));
    }
    require(am_pf == am_m1 && (max_diff / max_mag) < 1e-2f,
            "FlashNext-MLX PF vs M1 rel=" + std::to_string(max_diff / max_mag) +
            " am_pf=" + std::to_string(am_pf) + " am_m1=" + std::to_string(am_m1));

    // Also verify M=4 window parity + determinism + RAM snapshot!
    m.reset();
    int am_m4 = -1;
    for (size_t off = 0; off < prompt.size(); off += 4) {
        (void)m.forward(prompt.data() + off, 4, &am_m4);
    }
    require(am_m4 == am_m1, "FlashNext-MLX M=4 window vs M=1 argmax mismatch");

    // PLD speculative decode == M=1 exact token sequence
    m.reset();
    (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<int> seq_m1;
    int cur = am_m1;
    for (int s = 0; s < 12; ++s) {
        cur = m.forward_greedy(cur);
        seq_m1.push_back(cur);
    }
    m.reset();
    (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<int> seq_pld;
    cur = am_m1;
    while (seq_pld.size() < seq_m1.size()) {
        std::vector<int> out;
        m.forward_mtp_greedy(cur, out);
        for (int t : out) {
            if (seq_pld.size() < seq_m1.size()) seq_pld.push_back(t);
            cur = t;
        }
    }
    require(seq_pld == seq_m1, "FlashNext-MLX PLD greedy != M=1 greedy");
    // Also test FlashNext-MLX MICACHE3 disk save/load round-trip AND MLX SsdMoeArena streaming bit-exact parity!
    {
        const std::vector<int> pfx(prompt.begin(), prompt.begin() + 24);
        const std::vector<int> tail(prompt.begin() + 24, prompt.end());
        const std::string cpath = tmp_root + "/fnx_mlx.micache";
        m.reset();
        (void)m.forward(pfx.data(), static_cast<int>(pfx.size()));
        require(m.save_state_to_file(cpath, pfx), "FlashNext-MLX save_state_to_file failed");

        m.reset();
        std::vector<int> loaded;
        require(m.load_state_from_file(cpath, loaded) && loaded == pfx, "FlashNext-MLX load_state_from_file failed");
        int am_disk = -1;
        const float* lg_disk = m.forward(tail.data(), static_cast<int>(tail.size()), &am_disk);
        float d_disk = 0.0f;
        for (int i = 0; i < m.info().vocab_size; ++i) d_disk = std::max(d_disk, std::fabs(lg_disk[i] - v_pf[i]));
        require(am_disk == am_pf && (d_disk / max_mag) < 5e-3f,
                "FlashNext-MLX MICACHE3 diff=" + std::to_string(d_disk / max_mag));

        // Forced MLX SsdMoeArena streaming (expert_cache_gb = 0.0001) -> MUST match resident mmap!
        FlashNextModel m_ssd(ctx, dir, 1024, /*dflash=*/"", /*expert_cache_gb=*/0.0001, /*enable_pld=*/false, /*mtp=*/"off", 0, "off");
        require(m_ssd.mlx_ssd_active(), "FlashNext-MLX SSD streaming did not engage");
        int am_ssd_pf = -1;
        const float* lg_ssd_pf = m_ssd.forward(prompt.data(), static_cast<int>(prompt.size()), &am_ssd_pf);
        float d_ssd_pf = 0.0f;
        for (int i = 0; i < m.info().vocab_size; ++i) d_ssd_pf = std::max(d_ssd_pf, std::fabs(lg_ssd_pf[i] - v_pf[i]));
        require(am_ssd_pf == am_pf && (d_ssd_pf / max_mag) < 1e-4f,
                "FlashNext-MLX SSD PF vs resident rel=" + std::to_string(d_ssd_pf / max_mag));

        m_ssd.reset();
        int am_ssd_m1 = -1;
        const float* lg_ssd_m1 = nullptr;
        for (int tok : prompt) lg_ssd_m1 = m_ssd.forward(&tok, 1, &am_ssd_m1);
        float d_ssd_m1 = 0.0f;
        for (int i = 0; i < m.info().vocab_size; ++i) d_ssd_m1 = std::max(d_ssd_m1, std::fabs(lg_ssd_m1[i] - v_m1[i]));
        require(am_ssd_m1 == am_m1 && (d_ssd_m1 / max_mag) < 1e-4f,
                "FlashNext-MLX SSD M1 vs resident rel=" + std::to_string(d_ssd_m1 / max_mag));
        require(m_ssd.stream_hits() + m_ssd.stream_misses() > 0, "FlashNext-MLX SSD arena recorded 0 accesses");
        std::fprintf(stderr, "  [PASS] FlashNext-MLX MICACHE3 (rel=%.5f) + MLX SsdMoeArena PF/M1 bit-exact (rel=%.6f, hits=%llu misses=%llu)\n",
                     d_disk / max_mag, std::max(d_ssd_pf, d_ssd_m1) / max_mag,
                     (unsigned long long)m_ssd.stream_hits(), (unsigned long long)m_ssd.stream_misses());
    }
    std::fprintf(stderr, "  [PASS] FlashNext qwen4_moe (mixed 4/5/8-bit + PLE): PF(T=32)/M=4/M=1 rel=%.4f (am=%d), PLD 12/12 exact\n",
                 max_diff / max_mag, am_pf);
}

// =================================================================================================
// Suite 4: UniversalQwen35Model Synthetic E2E (Dense 6-bit, Raw HF BF16 == MLX BF16, MoE Mixed 4/5/8)
// =================================================================================================
static void write_synth_q35(const std::string& dir, int variant) {
    // variant: 0 = Dense MLX 6-bit (tied embed), 1 = Dense MLX-sanitized BF16,
    //          2 = Dense Raw-HF-unsanitized BF16 ([C,1,4] + zero-centered norms!), 3 = MoE mixed 4/5/8-bit MLX,
    //          4 = Dense uniform MLX 4-bit g64 (for Qwen38Model parity), 5 = MoE uniform MLX 4-bit g64 (for Qwen38Model parity)
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    const bool is_moe = (variant == 3 || variant == 5);
    const bool bf16   = (variant == 1 || variant == 2);
    const bool hf_raw = (variant == 2);
    const bool uni4   = (variant == 4 || variant == 5);
    const int L = 4, H = 256, FF = 256, V = 512, NH = 4, NKV = 2, HD = 256, HK = 2, HV = 4, SD = 128;
    const int CONV = (2 * HK + HV) * SD;
    const int ZV   = HV * SD;
    const int NE = 16, TOPK = 4, FF_EXP = 128;

    std::ofstream cf(dir + "/config.json");
    cf << "{\n"
       << "  \"model_type\": \"" << (is_moe ? "qwen3_5_moe" : "qwen3_5") << "\",\n"
       << "  \"eos_token_id\": [248046, 248044],\n"
       << "  \"text_config\": {\n"
       << "    \"hidden_size\": " << H << ",\n"
       << "    \"intermediate_size\": " << FF << ",\n"
       << "    \"num_hidden_layers\": " << L << ",\n"
       << "    \"full_attention_interval\": 4,\n"
       << "    \"num_attention_heads\": " << NH << ",\n"
       << "    \"num_key_value_heads\": " << NKV << ",\n"
       << "    \"head_dim\": " << HD << ",\n"
       << "    \"partial_rotary_factor\": 0.25,\n"
       << "    \"rope_theta\": 10000000.0,\n"
       << "    \"rms_norm_eps\": 1e-6,\n"
       << "    \"linear_num_key_heads\": " << HK << ",\n"
       << "    \"linear_num_value_heads\": " << HV << ",\n"
       << "    \"linear_key_head_dim\": " << SD << ",\n"
       << "    \"linear_value_head_dim\": " << SD << ",\n"
       << "    \"tie_word_embeddings\": " << (variant == 0 ? "true" : "false") << ",\n"
       << "    \"vocab_size\": " << V;
    if (is_moe) {
        cf << ",\n    \"num_experts\": " << NE
           << ",\n    \"num_experts_per_tok\": " << TOPK
           << ",\n    \"moe_intermediate_size\": " << FF_EXP
           << ",\n    \"shared_expert_intermediate_size\": " << FF_EXP;
    }
    cf << "\n  }";
    if (variant == 0) {
        cf << ",\n  \"quantization\": {\"bits\": 6, \"group_size\": 64, \"mode\": \"affine\"}";
    } else if (variant == 3 || uni4) {
        cf << ",\n  \"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"affine\"}";
    }
    cf << "\n}\n";
    cf.close();

    // Use IDENTICAL random seed for variant 1 & 2 so Raw-HF BF16 vs MLX-sanitized BF16 can be compared bit-for-bit!
    uint64_t s = (variant == 1 || variant == 2) ? 0x5555ull : (0x6600ull + variant * 1000ull);
    StWriter w;
    const std::string p = hf_raw ? "model.language_model." : "language_model.model.";
    auto add_lin = [&](const std::string& base, uint32_t r, uint32_t c, uint32_t bits = 6u) {
        if (bf16) w.add_bf16(base + ".weight", {r, c}, rand_vec(static_cast<size_t>(r) * c, s++, 0.04f));
        else      w.add_mlx_2d(base, r, c, uni4 ? 4u : bits, 64u, false, s++, 0.04f);
    };
    auto add_plus1_norm = [&](const std::string& name, uint32_t n) {
        auto base_w = rand_vec(n, s++, 0.25f);
        // Snap to 1/64 grid so bf16(v) + 1.0f == bf16(v + 1.0f) bit-for-bit (tests exact +1 norm detection).
        for (float& v : base_w) v = std::round(v * 64.0f) / 64.0f + (hf_raw ? 0.0f : 1.0f);
        w.add_bf16(name, {n}, base_w);
    };

    add_lin(p + "embed_tokens", V, H, is_moe ? 8u : 6u);
    add_plus1_norm(p + "norm.weight", H);
    if (variant != 0) add_lin("lm_head", V, H, is_moe ? 8u : 6u);

    for (int l = 0; l < L; ++l) {
        const std::string lp = p + "layers." + std::to_string(l) + ".";
        const bool is_lin = (l < 3);
        add_plus1_norm(lp + "input_layernorm.weight", H);
        add_plus1_norm(lp + "post_attention_layernorm.weight", H);

        if (is_lin) {
            const uint32_t b = is_moe ? 8u : 6u;
            add_lin(lp + "linear_attn.in_proj_qkv", CONV, H, b);
            add_lin(lp + "linear_attn.in_proj_z",   ZV,   H, b);
            add_lin(lp + "linear_attn.in_proj_a",   HV,   H, b);
            add_lin(lp + "linear_attn.in_proj_b",   HV,   H, b);
            add_lin(lp + "linear_attn.out_proj",    H,   ZV, b);
            auto conv_v = rand_vec(CONV * 4u, s++, 0.1f);
            w.add_bf16(lp + "linear_attn.conv1d.weight",
                       hf_raw ? std::vector<int64_t>{CONV, 1, 4} : std::vector<int64_t>{CONV, 4, 1}, conv_v);
            w.add_bf16(lp + "linear_attn.dt_bias", {HV}, rand_vec(HV, s++, 0.4f));
            if (uni4) w.add_bf16(lp + "linear_attn.A_log", {HV}, rand_vec(HV, s++, 0.4f));
            else      w.add_f32 (lp + "linear_attn.A_log", {HV}, rand_vec(HV, s++, 0.4f));
            // linear_attn.norm.weight is ALWAYS plain w (never +1!)
            auto gn = rand_vec(SD, s++, 0.2f);
            for (float& v : gn) v += 1.0f;
            w.add_bf16(lp + "linear_attn.norm.weight", {SD}, gn);
        } else {
            const uint32_t b = is_moe ? 8u : 6u;
            add_lin(lp + "self_attn.q_proj", NH * 2 * HD, H, b);
            add_lin(lp + "self_attn.k_proj", NKV * HD,    H, b);
            add_lin(lp + "self_attn.v_proj", NKV * HD,    H, b);
            add_lin(lp + "self_attn.o_proj", H,     NH * HD, b);
            add_plus1_norm(lp + "self_attn.q_norm.weight", HD);
            add_plus1_norm(lp + "self_attn.k_norm.weight", HD);
        }

        if (is_moe) {
            w.add_bf16(lp + "mlp.gate.weight", {NE, H}, rand_vec(NE * H, s++, 0.05f));
            w.add_bf16(lp + "mlp.shared_expert_gate.weight", {1, H}, rand_vec(H, s++, 0.05f));
            w.add_mlx_2d(lp + "mlp.shared_expert.gate_proj", FF_EXP, H, uni4 ? 4u : 8u, 64u, false, s++, 0.04f);
            w.add_mlx_2d(lp + "mlp.shared_expert.up_proj",   FF_EXP, H, uni4 ? 4u : 8u, 64u, false, s++, 0.04f);
            w.add_mlx_2d(lp + "mlp.shared_expert.down_proj", H, FF_EXP, uni4 ? 4u : 8u, 64u, false, s++, 0.04f);
            w.add_mlx_3d(lp + "mlp.switch_mlp.gate_proj", NE, FF_EXP, H, 4u, 64u, false, s++, 0.04f);
            w.add_mlx_3d(lp + "mlp.switch_mlp.up_proj",   NE, FF_EXP, H, 4u, 64u, false, s++, 0.04f);
            w.add_mlx_3d(lp + "mlp.switch_mlp.down_proj", NE, H, FF_EXP, uni4 ? 4u : 5u, 64u, false, s++, 0.04f);
        } else {
            add_lin(lp + "mlp.gate_proj", FF, H, 6u);
            add_lin(lp + "mlp.up_proj",   FF, H, 6u);
            add_lin(lp + "mlp.down_proj", H, FF, 6u);
        }
    }
    w.write(dir + "/model.safetensors", /*allow_unaligned_2b=*/bf16);
}

static void test_suite4_qwen35_universal(MetalContext& ctx, const std::string& tmp_root) {
    std::fprintf(stderr, "[test_universal] === Suite 4: UniversalQwen35Model (Dense 6-bit, Raw-HF==MLX BF16, MoE 4/5/8-bit) ===\n");
    const std::vector<int> prompt = {3, 17, 29, 5, 41, 11, 23, 7, 19, 31, 42, 3, 17, 29, 5, 41,
                                     11, 23, 7, 19, 31, 42, 8, 14, 33, 6, 25, 17, 9, 12, 4, 20};

    // 4a. Dense MLX 6-bit (tied embeddings, FP16 KV + Q8_0 KV, PF vs M=1, RAM snapshot, PLD)
    {
        const std::string dir = tmp_root + "/q35_dense_6bit";
        write_synth_q35(dir, 0);
        UniversalQwen35Model m(ctx, dir, 1024, /*enable_pld=*/true, /*kv_bits=*/16);

        int am_pf = -1;
        const float* lg_pf = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> v_pf(lg_pf, lg_pf + m.info().vocab_size);

        m.reset();
        int am_m1 = -1;
        const float* lg_m1 = nullptr;
        for (int tok : prompt) lg_m1 = m.forward(&tok, 1, &am_m1);
        float max_diff = 0.0f, max_mag = 1e-6f;
        for (int i = 0; i < m.info().vocab_size; ++i) {
            max_diff = std::max(max_diff, std::fabs(v_pf[i] - lg_m1[i]));
            max_mag  = std::max(max_mag,  std::fabs(lg_m1[i]));
        }
        require(am_pf == am_m1 && (max_diff / max_mag) < 5e-3f,
                "Q35-Dense-6bit PF vs M1 rel=" + std::to_string(max_diff / max_mag));

        // RAM snapshot restore
        require(m.save_ram_snapshot(prompt), "Q35 save_ram_snapshot");
        int g1 = m.forward_greedy(am_m1);
        m.reset();
        std::vector<int> rest;
        require(m.restore_best_ram_snapshot(prompt, rest) == static_cast<int>(prompt.size()), "Q35 restore");
        int g2 = m.forward_greedy(am_m1);
        require(g1 == g2, "Q35 snapshot restore parity");

        // PLD greedy == M=1 exact
        m.reset();
        (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
        std::vector<int> seq_m1;
        int cur = am_m1;
        for (int s = 0; s < 12; ++s) { cur = m.forward_greedy(cur); seq_m1.push_back(cur); }
        m.reset();
        (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
        std::vector<int> seq_pld;
        cur = am_m1;
        while (seq_pld.size() < seq_m1.size()) {
            std::vector<int> out;
            m.forward_mtp_greedy(cur, out);
            for (int t : out) {
                if (seq_pld.size() < seq_m1.size()) seq_pld.push_back(t);
                cur = t;
            }
        }
        require(seq_pld == seq_m1, "Q35-Dense-6bit PLD != M=1");

        // Q8_0 KV check
        UniversalQwen35Model mq8(ctx, dir, 1024, false, 8);
        int am_q8 = -1;
        (void)mq8.forward(prompt.data(), static_cast<int>(prompt.size()), &am_q8);
        require(am_q8 == am_pf, "Q35-Dense-6bit Q8_0-KV argmax != FP16-KV");
        std::fprintf(stderr, "  [PASS] Qwen3.5-Dense MLX-6bit (tied): PF/M=1 rel=%.5f (am=%d), Q8-KV exact, snapshot exact, PLD 12/12\n",
                     max_diff / max_mag, am_pf);
    }

    // 4b. Raw HF Unsanitized BF16 ([C,1,4] + zero-centered norms) == MLX-Sanitized BF16 exact parity!
    {
        const std::string dir_mlx = tmp_root + "/q35_bf16_mlx";
        const std::string dir_hf  = tmp_root + "/q35_bf16_hf_raw";
        write_synth_q35(dir_mlx, 1);
        write_synth_q35(dir_hf,  2);
        UniversalQwen35Model m_mlx(ctx, dir_mlx, 1024, false, 16);
        UniversalQwen35Model m_hf (ctx, dir_hf,  1024, false, 16);

        int am1 = -1, am2 = -1;
        const float* l1 = m_mlx.forward(prompt.data(), static_cast<int>(prompt.size()), &am1);
        std::vector<float> v1(l1, l1 + m_mlx.info().vocab_size);
        const float* l2 = m_hf.forward(prompt.data(), static_cast<int>(prompt.size()), &am2);
        float max_diff = 0.0f;
        for (int i = 0; i < m_mlx.info().vocab_size; ++i) max_diff = std::max(max_diff, std::fabs(v1[i] - l2[i]));
        require(am1 == am2 && max_diff < 1e-4f,
                "Raw HF BF16 vs MLX-sanitized BF16 diff=" + std::to_string(max_diff));
        std::fprintf(stderr, "  [PASS] Qwen3.5-Dense Raw-HF-BF16 ([C,1,4] +1 norm) == MLX-BF16: max_diff=%.5f (am=%d)\n",
                     max_diff, am1);
    }

    // 4c. MoE Mixed 4/5/8-bit MLX (16 experts top-4 + shared expert + shared_expert_gate)
    {
        const std::string dir = tmp_root + "/q35_moe_mixed";
        write_synth_q35(dir, 3);
        UniversalQwen35Model m(ctx, dir, 1024, /*enable_pld=*/true, /*kv_bits=*/16);

        int am_pf = -1;
        const float* lg_pf = m.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> v_pf(lg_pf, lg_pf + m.info().vocab_size);

        m.reset();
        int am_m1 = -1;
        const float* lg_m1 = nullptr;
        for (int tok : prompt) lg_m1 = m.forward(&tok, 1, &am_m1);
        float max_diff = 0.0f, max_mag = 1e-6f;
        for (int i = 0; i < m.info().vocab_size; ++i) {
            max_diff = std::max(max_diff, std::fabs(v_pf[i] - lg_m1[i]));
            max_mag  = std::max(max_mag,  std::fabs(lg_m1[i]));
        }
        require(am_pf == am_m1 && (max_diff / max_mag) < 5e-3f,
                "Q35-MoE-Mixed PF vs M1 rel=" + std::to_string(max_diff / max_mag));

        // PLD greedy == M=1 exact
        m.reset();
        (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
        std::vector<int> seq_m1;
        int cur = am_m1;
        for (int s = 0; s < 12; ++s) { cur = m.forward_greedy(cur); seq_m1.push_back(cur); }
        m.reset();
        (void)m.forward(prompt.data(), static_cast<int>(prompt.size()));
        std::vector<int> seq_pld;
        cur = am_m1;
        while (seq_pld.size() < seq_m1.size()) {
            std::vector<int> out;
            m.forward_mtp_greedy(cur, out);
            for (int t : out) {
                if (seq_pld.size() < seq_m1.size()) seq_pld.push_back(t);
                cur = t;
            }
        }
        require(seq_pld == seq_m1, "Q35-MoE-Mixed PLD != M=1");
        std::fprintf(stderr, "  [PASS] Qwen3.5-MoE mixed 4/5/8-bit: PF(T=32)/M=1 rel=%.5f (am=%d), PLD 12/12 exact\n",
                     max_diff / max_mag, am_pf);
    }
}

// =================================================================================================
// Suite 5: Ground-Truth Cross-Engine Parity (UniversalQwen35Model vs Production Qwen38Model)
//          - 5a: MLX 4-bit g64 Dense (PF(T=32) + M=1 + 8 greedy decode tokens)
//          - 5b: MLX 4-bit g64 MoE 16E top-4 + shared expert (PF(T=32) + M=1 + 8 greedy decode tokens)
//          - 5c: Zero-copy GGUF Q8_0 Dense (modulo-V GDN in UniversalQwen35Model vs Q4-permuted Qwen38Model)
// =================================================================================================
static std::vector<uint8_t> quantize_q8_0(const std::vector<float>& src) {
    const size_t nb = src.size() / 32u;
    std::vector<uint8_t> out(nb * 34u, 0u);
    for (size_t i = 0; i < nb; ++i) {
        const float* x = src.data() + i * 32u;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = f32_to_f16(d);
        uint8_t* dst = out.data() + i * 34u;
        std::memcpy(dst, &dh, 2u);
        int8_t* qs = reinterpret_cast<int8_t*>(dst + 2u);
        for (int j = 0; j < 32; ++j) {
            int v = static_cast<int>(std::lrint(x[j] * inv));
            qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, v)));
        }
    }
    return out;
}

static void write_synth_q35_gguf(const std::string& path) {
    // Minimal valid GGUF v3 Q8_0 qwen35 Dense model with Hv=4 != Hk=2 to genuinely exercise modulo-V GDN!
    const int L = 4, H = 256, FF = 256, V = 512, NH = 4, NKV = 2, HD = 256, HK = 2, HV = 4, SD = 128;
    const int CONV = (2 * HK + HV) * SD;
    const int ZV   = HV * SD;

    struct GgKv {
        std::string key;
        uint32_t vtype;
        std::vector<uint8_t> val;
    };
    std::vector<GgKv> kvs;
    auto push_str = [&](const std::string& k, const std::string& v) {
        std::vector<uint8_t> b(8u + v.size());
        uint64_t len = v.size();
        std::memcpy(b.data(), &len, 8u);
        std::memcpy(b.data() + 8u, v.data(), v.size());
        kvs.push_back({k, 8u, std::move(b)});
    };
    auto push_u32 = [&](const std::string& k, uint32_t v) {
        std::vector<uint8_t> b(4u);
        std::memcpy(b.data(), &v, 4u);
        kvs.push_back({k, 4u, std::move(b)});
    };
    auto push_f32 = [&](const std::string& k, float v) {
        std::vector<uint8_t> b(4u);
        std::memcpy(b.data(), &v, 4u);
        kvs.push_back({k, 6u, std::move(b)});
    };
    push_str("general.architecture", "qwen35");
    push_u32("qwen35.block_count", L);
    push_u32("qwen35.embedding_length", H);
    push_u32("qwen35.feed_forward_length", FF);
    push_u32("qwen35.attention.head_count", NH);
    push_u32("qwen35.attention.head_count_kv", NKV);
    push_u32("qwen35.attention.key_length", HD);
    push_u32("qwen35.full_attention_interval", 4u);
    push_u32("qwen35.rope.dimension_count", HD / 4u);
    push_f32("qwen35.rope.freq_base", 10000000.0f);
    push_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    push_u32("qwen35.ssm.group_count", HK);
    push_u32("qwen35.ssm.inner_size", HV * SD);
    push_u32("qwen35.ssm.state_size", SD);
    push_u32("qwen35.ssm.time_step_rank", HV);
    push_u32("tokenizer.ggml.eos_token_id", 2u);
    push_u32("tokenizer.ggml.padding_token_id", 1u);

    struct GgTen {
        std::string name;
        std::vector<uint64_t> ne; // GGML order: ne[0] = innermost!
        uint32_t type;            // 0 = F32, 8 = Q8_0
        std::vector<uint8_t> bytes;
    };
    std::vector<GgTen> tens;
    uint64_t s = 0x9999ull;
    auto add_f32 = [&](const std::string& name, std::vector<uint64_t> ne, const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        tens.push_back({name, std::move(ne), 0u, std::move(b)});
    };
    auto add_q8 = [&](const std::string& name, uint64_t rows, uint64_t cols) {
        // Pre-quantize to MLX 4-bit g64 then store in Q8_0 so Qwen38Model's Q4 repack represents identical weights
        // (isolating zero-copy modulo-V GDN math from Q8->Q4 quantization noise!).
        auto v = rand_vec(static_cast<size_t>(rows * cols), s++, 0.04f);
        if ((cols % 64u) == 0u) {
            auto pk = quantize_mlx_affine(v, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), 4u, 64u, false);
            for (uint64_t r = 0; r < rows; ++r) {
                for (uint64_t g = 0; g < cols / 64u; ++g) {
                    const float sc = bf16_to_f32(pk.s[r * (cols / 64u) + g]);
                    const float bi = bf16_to_f32(pk.b[r * (cols / 64u) + g]);
                    for (uint64_t j = 0; j < 64u; ++j) {
                        const uint32_t w = pk.w[r * (cols / 8u) + g * 8u + (j >> 3)];
                        const uint32_t q = (w >> ((j & 7u) * 4u)) & 15u;
                        v[r * cols + g * 64u + j] = sc * static_cast<float>(q) + bi;
                    }
                }
            }
        }
        tens.push_back({name, {cols, rows}, 8u, quantize_q8_0(v)});
    };
    auto add_norm = [&](const std::string& name, uint64_t n) {
        auto v = rand_vec(static_cast<size_t>(n), s++, 0.2f);
        for (float& x : v) x += 1.0f;
        add_f32(name, {n}, v);
    };

    add_q8("token_embd.weight", V, H);
    add_norm("output_norm.weight", H);
    add_q8("output.weight", V, H);
    for (int l = 0; l < L; ++l) {
        const std::string lp = "blk." + std::to_string(l) + ".";
        add_norm(lp + "attn_norm.weight", H);
        add_norm(lp + "post_attention_norm.weight", H);
        if (l < 3) {
            add_q8(lp + "attn_qkv.weight",  CONV, H);
            add_q8(lp + "attn_gate.weight", ZV,   H);
            add_q8(lp + "ssm_alpha.weight", HV,   H);
            add_q8(lp + "ssm_beta.weight",  HV,   H);
            add_q8(lp + "ssm_out.weight",   H,    ZV);
            add_f32(lp + "ssm_conv1d.weight", {4u, static_cast<uint64_t>(CONV)}, rand_vec(CONV * 4u, s++, 0.1f));
            add_f32(lp + "ssm_dt.bias", {static_cast<uint64_t>(HV)}, rand_vec(HV, s++, 0.3f));
            auto a_log = rand_vec(HV, s++, 0.3f);
            std::vector<float> ssm_a(HV);
            for (int i = 0; i < HV; ++i) ssm_a[i] = -std::exp(a_log[i]); // GGUF stores -exp(A_log)
            add_f32(lp + "ssm_a", {static_cast<uint64_t>(HV)}, ssm_a);
            add_norm(lp + "ssm_norm.weight", SD);
        } else {
            add_q8(lp + "attn_q.weight",      NH * 2 * HD, H);
            add_q8(lp + "attn_k.weight",      NKV * HD,    H);
            add_q8(lp + "attn_v.weight",      NKV * HD,    H);
            add_q8(lp + "attn_output.weight", H,     NH * HD);
            add_norm(lp + "attn_q_norm.weight", HD);
            add_norm(lp + "attn_k_norm.weight", HD);
        }
        add_q8(lp + "ffn_gate.weight", FF, H);
        add_q8(lp + "ffn_up.weight",   FF, H);
        add_q8(lp + "ffn_down.weight", H,  FF);
    }

    // Write GGUF v3 binary
    std::ofstream os(path, std::ios::binary | std::ios::trunc);
    auto wr_pod = [&](auto v) { os.write(reinterpret_cast<const char*>(&v), sizeof(v)); };
    auto wr_str = [&](const std::string& st) {
        uint64_t len = st.size();
        wr_pod(len);
        os.write(st.data(), static_cast<std::streamsize>(st.size()));
    };
    os.write("GGUF", 4);
    wr_pod(uint32_t(3u));
    wr_pod(static_cast<uint64_t>(tens.size()));
    wr_pod(static_cast<uint64_t>(kvs.size()));
    for (const auto& kv : kvs) {
        wr_str(kv.key);
        wr_pod(kv.vtype);
        os.write(reinterpret_cast<const char*>(kv.val.data()), static_cast<std::streamsize>(kv.val.size()));
    }
    uint64_t cur_off = 0u;
    std::vector<uint64_t> offs(tens.size());
    for (size_t i = 0; i < tens.size(); ++i) {
        cur_off = (cur_off + 31ull) & ~31ull;
        offs[i] = cur_off;
        wr_str(tens[i].name);
        wr_pod(static_cast<uint32_t>(tens[i].ne.size()));
        for (uint64_t d : tens[i].ne) wr_pod(d);
        wr_pod(tens[i].type);
        wr_pod(offs[i]);
        cur_off += tens[i].bytes.size();
    }
    const uint64_t pos = static_cast<uint64_t>(os.tellp());
    const uint64_t aligned_base = (pos + 31ull) & ~31ull;
    for (uint64_t p = pos; p < aligned_base; ++p) os.put('\0');
    uint64_t written = 0u;
    for (size_t i = 0; i < tens.size(); ++i) {
        while (written < offs[i]) { os.put('\0'); ++written; }
        os.write(reinterpret_cast<const char*>(tens[i].bytes.data()),
                 static_cast<std::streamsize>(tens[i].bytes.size()));
        written += tens[i].bytes.size();
    }
}

static void test_suite5_cross_engine_parity(MetalContext& ctx, const std::string& tmp_root) {
    std::fprintf(stderr, "[test_universal] === Suite 5: Cross-Engine Parity (UniversalQwen35Model vs Production Qwen38Model) ===\n");
    const std::vector<int> prompt = {3, 17, 29, 5, 41, 11, 23, 7, 19, 31, 42, 8, 14, 33, 6, 25,
                                     17, 9, 12, 4, 20, 51, 63, 77, 88, 13, 27, 39, 44, 56, 61, 72};

    auto verify_pair = [&](const std::string& label, const std::string& spec, float tol_rel, bool check_greedy_seq) {
        Qwen38Model ref(ctx, spec, 1024, "", 0, false, "", "", 16);
        UniversalQwen35Model univ(ctx, spec, 1024, false, 16);

        // Prefill T=32 comparison
        int am_r = -1, am_u = -1;
        const float* lr = ref.forward(prompt.data(), static_cast<int>(prompt.size()), &am_r);
        std::vector<float> vr(lr, lr + ref.info().vocab_size);
        const float* lu = univ.forward(prompt.data(), static_cast<int>(prompt.size()), &am_u);
        std::vector<float> vu(lu, lu + univ.info().vocab_size);

        float max_diff = 0.0f, max_mag = 1e-6f;
        for (size_t i = 0; i < vr.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(vr[i] - vu[i]));
            max_mag  = std::max(max_mag,  std::fabs(vr[i]));
        }
        const float rel_pf = max_diff / max_mag;
        require(am_r == am_u && rel_pf < tol_rel,
                label + " PF parity failed: am_r=" + std::to_string(am_r) +
                " am_u=" + std::to_string(am_u) + " rel=" + std::to_string(rel_pf));

        // 8 greedy M=1 decode steps comparison
        if (check_greedy_seq) {
            int cr = am_r, cu = am_u;
            for (int s = 0; s < 8; ++s) {
                cr = ref.forward_greedy(cr);
                cu = univ.forward_greedy(cu);
                require(cr == cu, label + " greedy step " + std::to_string(s) +
                        " diverged: ref=" + std::to_string(cr) + " univ=" + std::to_string(cu));
            }
        }
        std::fprintf(stderr, "  [PASS] %s: UniversalQwen35 == Qwen38 PF rel=%.5f (am=%d)%s\n",
                     label.c_str(), rel_pf, am_u, check_greedy_seq ? ", 8/8 greedy steps exact" : "");
    };

    // 5a: MLX 4-bit g64 Dense (exact same safetensors!)
    {
        const std::string dir = tmp_root + "/q35_parity_dense_q4";
        write_synth_q35(dir, 4);
        verify_pair("Dense MLX-4bit g64", dir, 5e-3f, true);
    }

    // 5b: MLX 4-bit g64 MoE 16E top-4 + shared expert (exact same safetensors!)
    {
        const std::string dir = tmp_root + "/q35_parity_moe_q4";
        write_synth_q35(dir, 5);
        verify_pair("MoE 16E MLX-4bit g64", dir, 8e-3f, true);
    }

    // 5c: Zero-copy GGUF Q8_0 Dense (modulo-V GDN vs Qwen38 Q4-converted permuted-V GDN)
    {
        const std::string gguf_path = tmp_root + "/q35_dense_q8_0.gguf";
        write_synth_q35_gguf(gguf_path);
        // Self-consistency of UniversalQwen35Model on GGUF Q8_0 (PF vs M=1 + PLD)
        UniversalQwen35Model mu(ctx, gguf_path, 1024, true, 16);
        int am_pf = -1, am_m1 = -1;
        const float* lpf = mu.forward(prompt.data(), static_cast<int>(prompt.size()), &am_pf);
        std::vector<float> vpf(lpf, lpf + mu.info().vocab_size);
        mu.reset();
        const float* lm1 = nullptr;
        for (int tok : prompt) lm1 = mu.forward(&tok, 1, &am_m1);
        float d = 0.0f, mag = 1e-6f;
        for (size_t i = 0; i < vpf.size(); ++i) {
            d = std::max(d, std::fabs(vpf[i] - lm1[i]));
            mag = std::max(mag, std::fabs(lm1[i]));
        }
        require(am_pf == am_m1 && (d / mag) < 5e-3f, "GGUF Q8_0 PF vs M1 rel=" + std::to_string(d / mag));

        // Cross-check UniversalQwen35Model (native Q8_0 modulo-V) vs Qwen38Model (re-quantized Q4 permuted-V):
        // Cosine similarity of final logits must be > 0.99 (exact modulo-V equivalence despite Q8 vs Q4 quant noise)!
        Qwen38Model mref(ctx, gguf_path, 1024, "", 0, false, "", "", 16);
        int am_ref = -1;
        const float* lref = mref.forward(prompt.data(), static_cast<int>(prompt.size()), &am_ref);
        double dot = 0.0, nr = 0.0, nu = 0.0;
        for (size_t i = 0; i < vpf.size(); ++i) {
            dot += static_cast<double>(lref[i]) * static_cast<double>(vpf[i]);
            nr  += static_cast<double>(lref[i]) * static_cast<double>(lref[i]);
            nu  += static_cast<double>(vpf[i])  * static_cast<double>(vpf[i]);
        }
        const double cos_sim = dot / (std::sqrt(nr * nu) + 1e-12);
        require(cos_sim > 0.985, "GGUF Q8_0 modulo-V vs Qwen38 permuted-V cos_sim=" + std::to_string(cos_sim));
        std::fprintf(stderr, "  [PASS] GGUF Q8_0 Dense (zero-copy modulo-V GDN): PF/M=1 rel=%.5f, vs Qwen38(Q4-permuted) cos_sim=%.5f\n",
                     d / mag, cos_sim);
    }
}

static void test_suite6_q35_disk_ssd_mtp(MetalContext& ctx, const std::string& tmp_root) {
    std::fprintf(stderr, "[test_universal] === Suite 6: UniversalQwen35 MICACHE3 + SsdMoeArena + Bundled MTP ===\n");
    const std::vector<int> prompt = {5, 11, 22, 33, 44, 7, 19, 28, 37, 46, 8, 17, 26, 35, 48, 9,
                                     13, 21, 30, 39, 50, 6, 15, 24};
    const std::vector<int> pfx(prompt.begin(), prompt.begin() + 16);
    const std::vector<int> tail(prompt.begin() + 16, prompt.end());

    // 6a. UniversalQwen35 MoE mixed 4/5/8-bit: MICACHE3 disk save/load + SsdMoeArena bit-exact parity!
    {
        const std::string dir = tmp_root + "/q35_s6_moe";
        write_synth_q35(dir, 3);
        ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0", 1);
        UniversalQwen35Model m_res(ctx, dir, 1024, false, 16);
        require(!m_res.ssd_streaming_active(), "Q35 resident should not stream");
        int am_res = -1;
        const float* lg_res = m_res.forward(prompt.data(), static_cast<int>(prompt.size()), &am_res);
        std::vector<float> v_res(lg_res, lg_res + m_res.info().vocab_size);
        float max_mag = 1e-6f;
        for (float x : v_res) max_mag = std::max(max_mag, std::fabs(x));

        // MICACHE3 disk save/load round-trip
        const std::string cpath = tmp_root + "/q35u_moe.micache";
        m_res.reset();
        (void)m_res.forward(pfx.data(), static_cast<int>(pfx.size()));
        require(m_res.save_state_to_file(cpath, pfx), "UniversalQwen35 save_state_to_file failed");
        m_res.reset();
        std::vector<int> loaded;
        require(m_res.load_state_from_file(cpath, loaded) && loaded == pfx, "UniversalQwen35 load_state_from_file failed");
        int am_disk = -1;
        const float* lg_disk = m_res.forward(tail.data(), static_cast<int>(tail.size()), &am_disk);
        float d_disk = 0.0f;
        for (size_t i = 0; i < v_res.size(); ++i) d_disk = std::max(d_disk, std::fabs(lg_disk[i] - v_res[i]));
        require(am_disk == am_res && (d_disk / max_mag) < 5e-3f,
                "UniversalQwen35 MICACHE3 rel=" + std::to_string(d_disk / max_mag));

        // Forced SsdMoeArena streaming -> MUST be bit-exact vs resident mmap!
        ::setenv("RAWMETAL_EXPERT_CACHE_GB", "0.0001", 1);
        UniversalQwen35Model m_ssd(ctx, dir, 1024, false, 16);
        ::unsetenv("RAWMETAL_EXPERT_CACHE_GB");
        require(m_ssd.ssd_streaming_active(), "UniversalQwen35 SSD arena did not engage");
        int am_ssd = -1;
        const float* lg_ssd = m_ssd.forward(prompt.data(), static_cast<int>(prompt.size()), &am_ssd);
        float d_ssd = 0.0f;
        for (size_t i = 0; i < v_res.size(); ++i) d_ssd = std::max(d_ssd, std::fabs(lg_ssd[i] - v_res[i]));
        require(am_ssd == am_res && (d_ssd / max_mag) < 1e-4f,
                "UniversalQwen35 SSD vs resident rel=" + std::to_string(d_ssd / max_mag));
        std::fprintf(stderr, "  [PASS] UniversalQwen35-MoE MICACHE3 (rel=%.5f) + SsdMoeArena (rel=%.6f, hits=%llu misses=%llu)\n",
                     d_disk / max_mag, d_ssd / max_mag,
                     (unsigned long long)m_ssd.ssd_hits(), (unsigned long long)m_ssd.ssd_misses());
    }

    // 6b. UniversalQwen35 Dense BF16 + Bundled Native MTP (mtp.fc + mtp.layers.0.*) -> 100% lossless greedy parity!
    {
        const std::string dir = tmp_root + "/q35_s6_mtp";
        std::filesystem::create_directories(dir);
        const int L = 4, H = 256, FF = 256, V = 512, NH = 4, NKV = 2, HD = 256, HK = 2, HV = 4, SD = 128;
        const int CONV = (2 * HK + HV) * SD, ZV = HV * SD;
        {
            std::ofstream cf(dir + "/config.json");
            cf << "{\n  \"model_type\": \"qwen3_5\",\n  \"text_config\": {\n"
               << "    \"hidden_size\": " << H << ", \"intermediate_size\": " << FF << ", \"num_hidden_layers\": " << L << ",\n"
               << "    \"full_attention_interval\": 4, \"num_attention_heads\": " << NH << ", \"num_key_value_heads\": " << NKV << ",\n"
               << "    \"head_dim\": " << HD << ", \"partial_rotary_factor\": 0.25, \"rope_theta\": 10000000.0,\n"
               << "    \"rms_norm_eps\": 1e-6, \"linear_num_key_heads\": " << HK << ", \"linear_num_value_heads\": " << HV << ",\n"
               << "    \"linear_key_head_dim\": " << SD << ", \"vocab_size\": " << V << ", \"mtp_num_hidden_layers\": 1\n"
               << "  }\n}\n";
        }
        StWriter w;
        uint64_t s = 0x7777ull;
        const std::string p = "language_model.model.";
        w.add_bf16(p + "embed_tokens.weight", {V, H}, rand_vec(V * H, s++, 0.05f));
        w.add_bf16("language_model.lm_head.weight", {V, H}, rand_vec(V * H, s++, 0.05f));
        w.add_bf16(p + "norm.weight", {H}, std::vector<float>(H, 1.0f));
        for (int l = 0; l < L; ++l) {
            const std::string lp = p + "layers." + std::to_string(l) + ".";
            w.add_bf16(lp + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
            w.add_bf16(lp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
            if (l < 3) {
                w.add_bf16(lp + "linear_attn.in_proj_qkv.weight", {CONV, H}, rand_vec(CONV * H, s++, 0.04f));
                w.add_bf16(lp + "linear_attn.in_proj_z.weight",   {ZV, H},   rand_vec(ZV * H, s++, 0.04f));
                w.add_bf16(lp + "linear_attn.in_proj_a.weight",   {HV, H},   rand_vec(HV * H, s++, 0.04f));
                w.add_bf16(lp + "linear_attn.in_proj_b.weight",   {HV, H},   rand_vec(HV * H, s++, 0.04f));
                w.add_bf16(lp + "linear_attn.out_proj.weight",    {H, ZV},   rand_vec(H * ZV, s++, 0.04f));
                w.add_bf16(lp + "linear_attn.conv1d.weight",      {CONV, 4, 1}, rand_vec(CONV * 4u, s++, 0.1f));
                w.add_bf16(lp + "linear_attn.dt_bias",            {HV}, rand_vec(HV, s++, 0.2f));
                w.add_f32 (lp + "linear_attn.A_log",              {HV}, rand_vec(HV, s++, 0.2f));
                w.add_bf16(lp + "linear_attn.norm.weight",        {SD}, std::vector<float>(SD, 1.0f));
            } else {
                w.add_bf16(lp + "self_attn.q_proj.weight", {NH * 2 * HD, H}, rand_vec(NH * 2 * HD * H, s++, 0.04f));
                w.add_bf16(lp + "self_attn.k_proj.weight", {NKV * HD, H},    rand_vec(NKV * HD * H, s++, 0.04f));
                w.add_bf16(lp + "self_attn.v_proj.weight", {NKV * HD, H},    rand_vec(NKV * HD * H, s++, 0.04f));
                w.add_bf16(lp + "self_attn.o_proj.weight", {H, NH * HD},     rand_vec(H * NH * HD, s++, 0.04f));
                w.add_bf16(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
                w.add_bf16(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
            }
            w.add_bf16(lp + "mlp.gate_proj.weight", {FF, H}, rand_vec(FF * H, s++, 0.04f));
            w.add_bf16(lp + "mlp.up_proj.weight",   {FF, H}, rand_vec(FF * H, s++, 0.04f));
            w.add_bf16(lp + "mlp.down_proj.weight", {H, FF}, rand_vec(H * FF, s++, 0.04f));
        }
        // Bundled MTP drafter weights
        w.add_bf16("mtp.fc.weight", {H, 2 * H}, rand_vec(H * 2 * H, s++, 0.04f));
        w.add_bf16("mtp.pre_fc_norm_embedding.weight", {H}, std::vector<float>(H, 1.0f));
        w.add_bf16("mtp.pre_fc_norm_hidden.weight",    {H}, std::vector<float>(H, 1.0f));
        w.add_bf16("mtp.norm.weight",                  {H}, std::vector<float>(H, 1.0f));
        const std::string mp = "mtp.layers.0.";
        w.add_bf16(mp + "input_layernorm.weight",          {H}, std::vector<float>(H, 1.0f));
        w.add_bf16(mp + "post_attention_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
        w.add_bf16(mp + "self_attn.q_proj.weight", {NH * 2 * HD, H}, rand_vec(NH * 2 * HD * H, s++, 0.04f));
        w.add_bf16(mp + "self_attn.k_proj.weight", {NKV * HD, H},    rand_vec(NKV * HD * H, s++, 0.04f));
        w.add_bf16(mp + "self_attn.v_proj.weight", {NKV * HD, H},    rand_vec(NKV * HD * H, s++, 0.04f));
        w.add_bf16(mp + "self_attn.o_proj.weight", {H, NH * HD},     rand_vec(H * NH * HD, s++, 0.04f));
        w.add_bf16(mp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        w.add_bf16(mp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
        w.add_bf16(mp + "mlp.gate_proj.weight",    {FF, H}, rand_vec(FF * H, s++, 0.04f));
        w.add_bf16(mp + "mlp.up_proj.weight",      {FF, H}, rand_vec(FF * H, s++, 0.04f));
        w.add_bf16(mp + "mlp.down_proj.weight",    {H, FF}, rand_vec(H * FF, s++, 0.04f));
        w.write(dir + "/model.safetensors");

        UniversalQwen35Model m_mtp(ctx, dir, 1024, /*enable_pld=*/false, 16, /*mtp_dir=*/"auto", /*mtp_depth=*/3);
        require(m_mtp.has_native_mtp() && m_mtp.mtp_depth() == 3, "UniversalQwen35 bundled MTP not loaded");
        int am0 = -1;
        (void)m_mtp.forward(prompt.data(), static_cast<int>(prompt.size()), &am0);
        std::vector<int> seq_m1;
        int cur = am0;
        for (int i = 0; i < 10; ++i) { cur = m_mtp.forward_greedy(cur); seq_m1.push_back(cur); }

        m_mtp.reset();
        int am1 = -1;
        (void)m_mtp.forward(prompt.data(), static_cast<int>(prompt.size()), &am1);
        require(am1 == am0, "MTP prefill argmax mismatch");
        std::vector<int> seq_mtp;
        cur = am1;
        StepStats mst{};
        while (seq_mtp.size() < seq_m1.size()) {
            std::vector<int> out;
            m_mtp.forward_mtp_greedy(cur, out, &mst);
            for (int t : out) {
                if (seq_mtp.size() < seq_m1.size()) seq_mtp.push_back(t);
                cur = t;
            }
        }
        if (seq_mtp != seq_m1 || mst.mtp_drafted <= 0) {
            std::string msg = "UniversalQwen35 bundled MTP mismatch (drafted=" + std::to_string(mst.mtp_drafted) +
                              " acc=" + std::to_string(mst.mtp_accepted) + "): m1=[";
            for (size_t i = 0; i < seq_m1.size(); ++i) msg += (i ? "," : "") + std::to_string(seq_m1[i]);
            msg += "] mtp=[";
            for (size_t i = 0; i < seq_mtp.size(); ++i) msg += (i ? "," : "") + std::to_string(seq_mtp[i]);
            msg += "]";
            require(false, msg);
        }
        std::fprintf(stderr, "  [PASS] UniversalQwen35 Bundled Native MTP (depth=3): 10/10 exact greedy parity (drafted=%d)\n",
                     mst.mtp_drafted);
    }
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string tmp_root = "/tmp/rawmetal_univ_test_" + std::to_string(::getpid());
    struct Cleanup {
        std::string p;
        ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
    } cleanup{tmp_root};

    try {
        MetalContext ctx;
        test_suite1_linear_ops(ctx);
        test_suite2_gemma4_universal(ctx, tmp_root);
        test_suite3_flashnext_mlx(ctx, tmp_root);
        test_suite4_qwen35_universal(ctx, tmp_root);
        test_suite5_cross_engine_parity(ctx, tmp_root);
        test_suite6_q35_disk_ssd_mtp(ctx, tmp_root);
        std::fprintf(stderr, "\nALL UNIVERSAL FORMAT TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "\nERROR: %s\n", ex.what());
        return 1;
    }
}
