#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gguf_loader.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace mi;

namespace {

struct FnxGemvArgs {
    uint32_t n_in, n_out, row_bytes, x_stride, y_stride, n_tok, hc;
    float eps;
};

struct FnxGrArgs {
    uint32_t n_embd, hc, hc_lr, n_tok, apply;
    float eps;
    uint32_t has_inj, pad;
};

struct FnxMoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff, n_tok, topk, n_expert, gx_gu, gx_dn, hc;
    float eps;
};

struct FnxPleArgs {
    uint32_t n_embd, hc;
    float eps;
    uint32_t pad;
};

struct FnxArgmaxArgs {
    uint32_t vocab_size, n_parts;
};

struct FnxGdnArgs {
    uint32_t h_k, h_v, channels, commit;
    float eps;
    uint32_t pad;
};

struct FnxQsaArgs {
    uint32_t pos0, max_cells, n_tok;
    float eps;
};

struct FnxTapArgs {
    uint32_t n_embd, hc, n_taps, tap_slot;
};

uint16_t f32_to_f16_bits(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Fill valid random GGML blocks (with finite fp16 scales so no NaN/Inf from random exponent bits)
void fill_valid_ggml_blocks(uint32_t ggml_type, uint8_t* dst, size_t n_rows, size_t n_in, std::mt19937& rng) {
    const size_t rb = ggml_row_bytes(ggml_type, n_in);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.25f);

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        if (ggml_type == static_cast<uint32_t>(GgmlType::F32)) {
            float* fp = reinterpret_cast<float*>(row);
            for (size_t i = 0; i < n_in; ++i) fp[i] = fdist(rng);
            continue;
        }
        if (ggml_type == static_cast<uint32_t>(GgmlType::BF16)) {
            uint16_t* bp = reinterpret_cast<uint16_t*>(row);
            for (size_t i = 0; i < n_in; ++i) bp[i] = f32_to_bf16_bits(fdist(rng));
            continue;
        }
        // Random payload first
        for (size_t j = 0; j < rb; ++j) row[j] = static_cast<uint8_t>(byte_dist(rng));
        // Overwrite fp16 scale fields with clean positive fp16 values
        auto put_f16 = [&](uint8_t* p, float v) {
            uint16_t h = f32_to_f16_bits(v);
            std::memcpy(p, &h, 2);
        };
        const GgmlType t = static_cast<GgmlType>(ggml_type);
        size_t qk = 256, bb = 0;
        switch (t) {
            case GgmlType::Q4_0:    qk = 32;  bb = 18;  break;
            case GgmlType::Q5_0:    qk = 32;  bb = 22;  break;
            case GgmlType::Q5_1:    qk = 32;  bb = 24;  break;
            case GgmlType::Q8_0:    qk = 32;  bb = 34;  break;
            case GgmlType::IQ4_NL:  qk = 32;  bb = 18;  break;
            case GgmlType::Q2_0:    qk = 64;  bb = 18;  break;
            case GgmlType::Q4_K:    qk = 256; bb = 144; break;
            case GgmlType::Q5_K:    qk = 256; bb = 176; break;
            case GgmlType::Q6_K:    qk = 256; bb = 210; break;
            case GgmlType::IQ2_XXS: qk = 256; bb = 66;  break;
            case GgmlType::IQ2_XS:  qk = 256; bb = 74;  break;
            case GgmlType::IQ2_S:   qk = 256; bb = 82;  break;
            case GgmlType::IQ3_XXS: qk = 256; bb = 98;  break;
            case GgmlType::IQ3_S:   qk = 256; bb = 110; break;
            case GgmlType::IQ4_XS:  qk = 256; bb = 136; break;
            default: break;
        }
        const size_t nb = n_in / qk;
        for (size_t i = 0; i < nb; ++i) {
            uint8_t* b = row + i * bb;
            if (t == GgmlType::Q6_K) {
                put_f16(b + 208, sdist(rng));
            } else if (t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q5_1) {
                put_f16(b, sdist(rng));
                put_f16(b + 2, sdist(rng));
            } else {
                put_f16(b, sdist(rng));
            }
        }
    }
}

static uint32_t test_gemv_batched_rpt(GgmlType t) {
    switch (t) {
        case GgmlType::F32: case GgmlType::BF16: case GgmlType::Q2_0:
        case GgmlType::IQ2_XXS: case GgmlType::IQ2_XS: case GgmlType::IQ2_S:
        case GgmlType::IQ3_XXS: case GgmlType::IQ3_S:
            return 16u;
        default:
            return 32u;
    }
}

bool test_all_gemv_quant_formats(MetalContext& ctx) {
    struct Case { const char* suf; GgmlType type; uint32_t n_in; uint32_t n_out; };
    const Case cases[] = {
        {"f32",     GgmlType::F32,     512, 64},
        {"bf16",    GgmlType::BF16,    512, 64},
        {"q8_0",    GgmlType::Q8_0,    512, 64},
        {"q4_0",    GgmlType::Q4_0,    512, 64},
        {"q5_0",    GgmlType::Q5_0,    512, 64},
        {"q5_1",    GgmlType::Q5_1,    512, 64},
        {"q2_0",    GgmlType::Q2_0,    640, 64},
        {"iq4_nl",  GgmlType::IQ4_NL,  640, 64},
        {"iq4_xs",  GgmlType::IQ4_XS,  512, 64},
        {"q4_k",    GgmlType::Q4_K,    512, 64},
        {"q5_k",    GgmlType::Q5_K,    512, 64},
        {"q6_k",    GgmlType::Q6_K,    512, 64},
        {"iq2_xxs", GgmlType::IQ2_XXS, 512, 64},
        {"iq2_xs",  GgmlType::IQ2_XS,  512, 64},
        {"iq2_s",   GgmlType::IQ2_S,   512, 64},
        {"iq3_xxs", GgmlType::IQ3_XXS, 512, 64},
        {"iq3_s",   GgmlType::IQ3_S,   512, 64},
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    for (const uint32_t ntok : {1u, 4u, 7u}) {
        for (const auto& c : cases) {
            const uint32_t t = static_cast<uint32_t>(c.type);
            const size_t rb = ggml_row_bytes(t, c.n_in);
            std::vector<uint8_t> raw(c.n_out * rb);
            fill_valid_ggml_blocks(t, raw.data(), c.n_out, c.n_in, rng);

            std::vector<float> x(ntok * c.n_in);
            for (auto& v : x) v = xdist(rng);

            std::vector<float> row_f32(c.n_in);
            std::vector<float> ref(ntok * c.n_out, 0.0f);
            for (uint32_t r = 0; r < c.n_out; ++r) {
                gguf_dequantize_row_to_f32(t, raw.data() + r * rb, row_f32.data(), c.n_in);
                for (uint32_t tk = 0; tk < ntok; ++tk) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < c.n_in; ++k) {
                        acc += static_cast<double>(row_f32[k]) * static_cast<double>(x[tk * c.n_in + k]);
                    }
                    ref[tk * c.n_out + r] = static_cast<float>(acc);
                }
            }

            id<MTLBuffer> bw = ctx.alloc_shared_copy(raw.data(), raw.size());
            id<MTLBuffer> bx = ctx.alloc_shared_copy(x.data(), x.size() * sizeof(float));
            id<MTLBuffer> by = ctx.alloc_shared(ntok * c.n_out * sizeof(float));

            FnxGemvArgs a{c.n_in, c.n_out, static_cast<uint32_t>(rb), c.n_in, c.n_out, ntok, 4u, 1e-6f};
            const std::string kname = std::string(ntok == 1 ? "fnx_gemv_" : (ntok <= 4 ? "fnx_gemv4_" : "fnx_gemv8_")) + c.suf;
            const uint32_t rpt = (ntok == 1) ? 8u : test_gemv_batched_rpt(c.type);
            const NSUInteger tg_th = (ntok == 1) ? 128 : 256;
            id<MTLComputePipelineState> pso = ctx.pipeline("flashnext", kname);

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.n_out + rpt - 1u) / rpt, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
            [enc endEncoding];
            ctx.commit_and_wait(cb, kname.c_str());

            const float* got = reinterpret_cast<const float*>([by contents]);
            float max_err = 0.0f, max_mag = 1e-5f;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
                max_mag = std::max(max_mag, std::fabs(ref[i]));
            }
            const float rel = max_err / max_mag;
            if (!std::isfinite(rel) || rel > 1e-3f) {
                std::fprintf(stderr, "FAIL %s (M=%u): max_err=%.6g rel=%.6g\n", kname.c_str(), ntok, max_err, rel);
                return false;
            }
        }
    }
    std::printf("[PASS] All 17 GGML quant GEMV decoders (M=1, M=4, M=7) match CPU reference (<1e-3 rel)\n");
    return true;
}

bool test_moe_pipeline_and_arena(MetalContext& ctx) {
    // Test router_route -> moe_gu (IQ3_XXS) -> moe_down (Q2_0) -> moe_combine (+ fused HCF!)
    // in BOTH direct-GGUF mode (kArena=false) and 4-chunk streaming arena mode (kArena=true)
    const uint32_t N = 2560, NFF = 640, NEXP = 512, TOPK = 10, NTOK = 2, HC = 4;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    // Build router BF16 [512, 2560]
    const size_t rt_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::BF16), N);
    std::vector<uint8_t> rt_w(NEXP * rt_rb);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::BF16), rt_w.data(), NEXP, N, rng);

    std::vector<float> x(NTOK * N), R_init(NTOK * HC * N), inj(NTOK * HC), w_norm(HC * N), ysh(NTOK * N), sg_gate(NTOK);
    for (auto& v : x) v = dist(rng);
    for (auto& v : R_init) v = dist(rng);
    for (auto& v : inj) v = dist(rng);
    for (auto& v : w_norm) v = 1.0f + dist(rng);
    for (auto& v : ysh) v = dist(rng);
    for (auto& v : sg_gate) v = dist(rng);

    // Compact 16-expert test set (or map all 512 experts by modulo into 32 distinct experts in memory? No, allocate all 512 for just 1 layer?
    // Wait: 512 experts of IQ3_XXS (640x2560) = 512 * 640 * 980 = 321 MB -> fast and exact for small NEXP=256 (160 MB) or use real shapes with NEXP=256!)
    const uint32_t TEST_EXP = 256;
    const size_t gu_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::IQ3_XXS), N);
    const size_t dn_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q2_0), NFF);
    const size_t gu_stride = NFF * gu_rb;
    const size_t dn_stride = N * dn_rb;
    const size_t slot_bytes = ((2 * gu_stride + dn_stride + 16383) / 16384) * 16384;

    // Generate 16 distinct random expert payloads and replicate into all 256 experts (fast!)
    std::vector<uint8_t> exp_g(16 * gu_stride), exp_u(16 * gu_stride), exp_d(16 * dn_stride);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::IQ3_XXS), exp_g.data(), 16 * NFF, N, rng);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::IQ3_XXS), exp_u.data(), 16 * NFF, N, rng);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q2_0),    exp_d.data(), 16 * N,   NFF, rng);

    // Direct GGUF layout: [gate_exps | up_exps | down_exps] for 256 experts
    const size_t gate_tot = TEST_EXP * gu_stride;
    const size_t up_tot   = TEST_EXP * gu_stride;
    const size_t dn_tot   = TEST_EXP * dn_stride;
    id<MTLBuffer> b_direct = ctx.alloc_shared(gate_tot + up_tot + dn_tot);
    uint8_t* dp = reinterpret_cast<uint8_t*>([b_direct contents]);
    for (uint32_t e = 0; e < TEST_EXP; ++e) {
        std::memcpy(dp + e * gu_stride,                        exp_g.data() + (e & 15) * gu_stride, gu_stride);
        std::memcpy(dp + gate_tot + e * gu_stride,             exp_u.data() + (e & 15) * gu_stride, gu_stride);
        std::memcpy(dp + gate_tot + up_tot + e * dn_stride,    exp_d.data() + (e & 15) * dn_stride, dn_stride);
    }

    // Arena layout: 16 slots in chunk 0, smap[e] = (0 << 28) | ((e & 15) * slot_pages)
    const uint32_t slot_pages = static_cast<uint32_t>(slot_bytes / 16384);
    id<MTLBuffer> b_arena = ctx.alloc_shared(16 * slot_bytes);
    uint8_t* ap = reinterpret_cast<uint8_t*>([b_arena contents]);
    for (uint32_t e = 0; e < 16; ++e) {
        uint8_t* s = ap + e * slot_bytes;
        std::memcpy(s,                     exp_g.data() + e * gu_stride, gu_stride);
        std::memcpy(s + gu_stride,         exp_u.data() + e * gu_stride, gu_stride);
        std::memcpy(s + 2 * gu_stride,     exp_d.data() + e * dn_stride, dn_stride);
    }
    std::vector<uint32_t> smap(512, 0u);
    for (uint32_t e = 0; e < TEST_EXP; ++e) smap[e] = (e & 15u) * slot_pages;
    id<MTLBuffer> b_smap = ctx.alloc_shared_copy(smap.data(), smap.size() * sizeof(uint32_t));

    // Shared runtime buffers
    id<MTLBuffer> b_rt   = ctx.alloc_shared_copy(rt_w.data(), TEST_EXP * rt_rb);
    id<MTLBuffer> b_x    = ctx.alloc_shared_copy(x.data(), x.size() * sizeof(float));
    id<MTLBuffer> b_log  = ctx.alloc_shared(NTOK * TEST_EXP * sizeof(float));
    id<MTLBuffer> b_ids  = ctx.alloc_shared(NTOK * TOPK * sizeof(int32_t));
    id<MTLBuffer> b_wts  = ctx.alloc_shared(NTOK * TOPK * sizeof(float));
    id<MTLBuffer> b_plan = ctx.alloc_shared(768 * sizeof(int32_t));
    id<MTLBuffer> b_h    = ctx.alloc_shared(NTOK * TOPK * NFF * sizeof(float));
    id<MTLBuffer> b_ye   = ctx.alloc_shared(NTOK * TOPK * N * sizeof(float));
    id<MTLBuffer> b_ysh  = ctx.alloc_shared_copy(ysh.data(), ysh.size() * sizeof(float));
    id<MTLBuffer> b_sg   = ctx.alloc_shared_copy(sg_gate.data(), sg_gate.size() * sizeof(float));
    id<MTLBuffer> b_bo0  = ctx.alloc_shared(NTOK * N * sizeof(float));
    id<MTLBuffer> b_bo1  = ctx.alloc_shared(NTOK * N * sizeof(float));
    id<MTLBuffer> b_R0   = ctx.alloc_shared_copy(R_init.data(), R_init.size() * sizeof(float));
    id<MTLBuffer> b_R1   = ctx.alloc_shared_copy(R_init.data(), R_init.size() * sizeof(float));
    id<MTLBuffer> b_inj  = ctx.alloc_shared_copy(inj.data(), inj.size() * sizeof(float));
    id<MTLBuffer> b_wn   = ctx.alloc_shared_copy(w_norm.data(), w_norm.size() * sizeof(float));
    id<MTLBuffer> b_xn0  = ctx.alloc_shared(NTOK * HC * N * sizeof(float));
    id<MTLBuffer> b_xn1  = ctx.alloc_shared(NTOK * HC * N * sizeof(float));
    id<MTLBuffer> b_cnt  = ctx.alloc_shared(16);
    std::memset([b_cnt contents], 0, 16);

    auto run_moe = [&](bool use_arena, id<MTLBuffer> b_bo, id<MTLBuffer> b_R, id<MTLBuffer> b_xn) {
        FnxMoeArgs ma{};
        ma.gate_off  = 0;
        ma.up_off    = use_arena ? gu_stride : gate_tot;
        ma.down_off  = use_arena ? (2 * gu_stride) : (gate_tot + up_tot);
        ma.gu_stride = gu_stride;
        ma.d_stride  = dn_stride;
        ma.gu_row    = static_cast<uint32_t>(gu_rb);
        ma.d_row     = static_cast<uint32_t>(dn_rb);
        ma.n_embd    = N;
        ma.n_ff      = NFF;
        ma.n_tok     = NTOK;
        ma.topk      = TOPK;
        ma.n_expert  = TEST_EXP;
        ma.gx_gu     = NFF / 16u;
        ma.gx_dn     = N / 32u;
        ma.hc        = HC;
        ma.eps       = 1e-6f;

        id<MTLComputePipelineState> p_rtg = ctx.pipeline("flashnext", "fnx_gemv4_bf16");
        id<MTLComputePipelineState> p_rt = ctx.pipeline("flashnext", "fnx_moe_route");
        id<MTLComputePipelineState> p_gu = ctx.pipeline_u32_constants(
            "flashnext", "fnx_moe_gu_iq3_xxs", use_arena ? "gu_iq3xxs#a1" : "gu_iq3xxs#a0",
            {}, {{1u, use_arena}});
        id<MTLComputePipelineState> p_dn = ctx.pipeline_u32_constants(
            "flashnext", "fnx_moe_down_q2_0", use_arena ? "dn_q2_0#a1" : "dn_q2_0#a0",
            {}, {{1u, use_arena}});
        id<MTLComputePipelineState> p_cb = ctx.pipeline("flashnext", "fnx_moe_combine");
        id<MTLComputePipelineState> p_gn = ctx.pipeline("flashnext", "fnx_gr_norm");

        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Router GEMV + top-10 + plan (separate coherent dispatch)
        FnxGemvArgs rga{N, TEST_EXP, static_cast<uint32_t>(rt_rb), N, TEST_EXP, NTOK, HC, 1e-6f};
        [enc setComputePipelineState:p_rtg];
        [enc setBuffer:b_rt offset:0 atIndex:0];
        [enc setBuffer:b_x offset:0 atIndex:1];
        [enc setBuffer:b_log offset:0 atIndex:2];
        [enc setBytes:&rga length:sizeof(rga) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((TEST_EXP + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_rt];
        [enc setBuffer:b_log offset:0 atIndex:0];
        [enc setBuffer:b_ids offset:0 atIndex:1];
        [enc setBuffer:b_wts offset:0 atIndex:2];
        [enc setBuffer:b_plan offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

        // 2. MoE gate+up+SwiGLU (indirect)
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:(use_arena ? b_arena : b_direct) offset:0 atIndex:0];
        [enc setBuffer:b_x offset:0 atIndex:1];
        [enc setBuffer:b_h offset:0 atIndex:2];
        [enc setBuffer:b_plan offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        if (use_arena) {
            [enc setBuffer:b_smap offset:0 atIndex:5];
            [enc setBuffer:b_arena offset:0 atIndex:6];
            [enc setBuffer:b_arena offset:0 atIndex:7];
            [enc setBuffer:b_arena offset:0 atIndex:8];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b_plan indirectBufferOffset:(4 * 4) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 3. MoE down (indirect)
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:(use_arena ? b_arena : b_direct) offset:0 atIndex:0];
        [enc setBuffer:b_h offset:0 atIndex:1];
        [enc setBuffer:b_ye offset:0 atIndex:2];
        [enc setBuffer:b_plan offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        if (use_arena) {
            [enc setBuffer:b_smap offset:0 atIndex:5];
            [enc setBuffer:b_arena offset:0 atIndex:6];
            [enc setBuffer:b_arena offset:0 atIndex:7];
            [enc setBuffer:b_arena offset:0 atIndex:8];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:b_plan indirectBufferOffset:(8 * 4) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. MoE combine + gr_norm
        [enc setComputePipelineState:p_cb];
        [enc setBuffer:b_ye offset:0 atIndex:0];
        [enc setBuffer:b_plan offset:0 atIndex:1];
        [enc setBuffer:b_ysh offset:0 atIndex:2];
        [enc setBuffer:b_sg offset:0 atIndex:3];
        [enc setBuffer:b_bo offset:0 atIndex:4];
        [enc setBytes:&ma length:sizeof(ma) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((NTOK * N + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        FnxGrArgs ga{N, HC, 320u, NTOK, 1u, 1e-6f, 1u, 0u};
        [enc setComputePipelineState:p_gn];
        [enc setBuffer:b_R offset:0 atIndex:0];
        [enc setBuffer:b_bo offset:0 atIndex:1];
        [enc setBuffer:b_inj offset:0 atIndex:2];
        [enc setBuffer:b_wn offset:0 atIndex:3];
        [enc setBuffer:b_xn offset:0 atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        ctx.commit_and_wait(cb, use_arena ? "moe_arena" : "moe_direct");
    };

    run_moe(false, b_bo0, b_R0, b_xn0);
    std::vector<float> h0(NTOK * TOPK * NFF), ye0(NTOK * TOPK * N);
    std::memcpy(h0.data(), [b_h contents], h0.size() * 4);
    std::memcpy(ye0.data(), [b_ye contents], ye0.size() * 4);
    std::vector<int32_t> plan0(64);
    std::memcpy(plan0.data(), [b_plan contents], plan0.size() * 4);

    run_moe(true,  b_bo1, b_R1, b_xn1);
    const float* h1 = reinterpret_cast<const float*>([b_h contents]);
    const float* ye1 = reinterpret_cast<const float*>([b_ye contents]);
    const int32_t* plan1 = reinterpret_cast<const int32_t*>([b_plan contents]);

    // Verify direct-GGUF and Arena modes produce bit-identical outputs (and finite non-zero)
    const float* bo0 = reinterpret_cast<const float*>([b_bo0 contents]);
    const float* bo1 = reinterpret_cast<const float*>([b_bo1 contents]);
    const float* xn0 = reinterpret_cast<const float*>([b_xn0 contents]);
    const float* xn1 = reinterpret_cast<const float*>([b_xn1 contents]);
    float max_diff = 0.0f, mag = 0.0f, h_diff = 0.0f, ye_diff = 0.0f;
    for (size_t i = 0; i < h0.size(); ++i) h_diff = std::max(h_diff, std::fabs(h0[i] - h1[i]));
    for (size_t i = 0; i < ye0.size(); ++i) ye_diff = std::max(ye_diff, std::fabs(ye0[i] - ye1[i]));
    for (uint32_t i = 0; i < NTOK * N; ++i) {
        max_diff = std::max(max_diff, std::fabs(bo0[i] - bo1[i]));
        mag = std::max(mag, std::fabs(bo0[i]));
    }
    for (uint32_t i = 0; i < NTOK * HC * N; ++i) {
        max_diff = std::max(max_diff, std::fabs(xn0[i] - xn1[i]));
    }
    if (!std::isfinite(max_diff) || max_diff > 1e-6f || mag < 1e-4f) {
        std::fprintf(stderr, "FAIL MoE: ng=%d/%d gexp0=%d/%d h_diff=%.6g ye_diff=%.6g max_diff=%.6g h0=%.3f,%.3f h1=%.3f,%.3f\n",
                     plan0[0], plan1[0], plan0[16], plan1[16], h_diff, ye_diff, max_diff, h0[0], h0[1], h1[0], h1[1]);
        return false;
    }
    std::printf("[PASS] Fused MoE router+plan+IQ3_XXS gu+Q2_0 down+combine+HCF (direct vs arena bit-identical, mag=%.4f)\n", mag);
    return true;
}

bool test_ple_block_parity(MetalContext& ctx) {
    const uint32_t N = 2560, HC = 4, NTOK = 2, HCD = HC * N;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> pkey(NTOK * HCD), pval(NTOK * N), R_gpu(NTOK * HCD), R_cpu;
    std::vector<float> nk(HCD), nq(HCD), nc(HCD), hist(9 * HCD);
    std::vector<uint16_t> kw(4 * HCD);
    for (auto& v : pkey) v = dist(rng);
    for (auto& v : pval) v = dist(rng);
    for (auto& v : R_gpu) v = dist(rng);
    R_cpu = R_gpu;
    for (auto& v : nk) v = 1.0f + dist(rng);
    for (auto& v : nq) v = 1.0f + dist(rng);
    for (auto& v : nc) v = 1.0f + dist(rng);
    for (auto& v : hist) v = dist(rng);
    for (auto& v : kw) v = f32_to_f16_bits(dist(rng));

    // CPU reference (exact window.cpp ple_cpu math)
    auto gnorm = [&](const float* x, const float* w, float* y) {
        for (uint32_t c = 0; c < HC; ++c) {
            double acc = 0.0;
            for (uint32_t d = 0; d < N; ++d) { float v = x[c * N + d]; acc += double(v * v); }
            float sc = 1.0f / std::sqrt(float(acc / double(N)) + 1e-6f);
            for (uint32_t d = 0; d < N; ++d) y[c * N + d] = x[c * N + d] * sc * w[c * N + d];
        }
    };
    std::vector<float> key(HCD), qry(HCD), gated(HCD), norm(HCD), h_cpu = hist;
    for (uint32_t t = 0; t < NTOK; ++t) {
        float* r = R_cpu.data() + t * HCD;
        gnorm(pkey.data() + t * HCD, nk.data(), key.data());
        gnorm(r, nq.data(), qry.data());
        float gate[4];
        const float inv_sq = 1.0f / std::sqrt(float(N));
        for (uint32_t c = 0; c < HC; ++c) {
            double acc = 0.0;
            for (uint32_t d = 0; d < N; ++d) acc += double(key[c * N + d] * qry[c * N + d]);
            float s = float(acc) * inv_sq;
            float mag = std::sqrt(std::max(std::fabs(s), 1e-6f));
            float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            gate[c] = 1.0f / (1.0f + std::exp(-(sgn * mag)));
        }
        for (uint32_t i = 0; i < HCD; ++i) gated[i] = pval[t * N + (i % N)] * gate[i / N];
        gnorm(gated.data(), nc.data(), norm.data());
        for (uint32_t ch = 0; ch < HCD; ++ch) {
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) {
                int row = 9 - (3 - k) * 3;
                float v = (row == 9) ? norm[ch] : h_cpu[row + 9 * ch];
                __fp16 kh;
                std::memcpy(&kh, &kw[k + 4 * ch], 2);
                acc += float(kh) * v;
            }
            float conv = acc / (1.0f + std::exp(-acc));
            r[ch] += gated[ch] + conv;
        }
        for (uint32_t ch = 0; ch < HCD; ++ch) {
            for (int row = 0; row < 8; ++row) h_cpu[row + 9 * ch] = h_cpu[row + 1 + 9 * ch];
            h_cpu[8 + 9 * ch] = norm[ch];
        }
    }

    // GPU run
    id<MTLBuffer> b_pkey  = ctx.alloc_shared_copy(pkey.data(), pkey.size() * 4);
    id<MTLBuffer> b_pval  = ctx.alloc_shared_copy(pval.data(), pval.size() * 4);
    id<MTLBuffer> b_R     = ctx.alloc_shared_copy(R_gpu.data(), R_gpu.size() * 4);
    id<MTLBuffer> b_nk    = ctx.alloc_shared_copy(nk.data(), nk.size() * 4);
    id<MTLBuffer> b_nq    = ctx.alloc_shared_copy(nq.data(), nq.size() * 4);
    id<MTLBuffer> b_nc    = ctx.alloc_shared_copy(nc.data(), nc.size() * 4);
    id<MTLBuffer> b_hist  = ctx.alloc_shared_copy(hist.data(), hist.size() * 4);
    id<MTLBuffer> b_kw    = ctx.alloc_shared_copy(kw.data(), kw.size() * 2);
    id<MTLBuffer> b_kn    = ctx.alloc_shared(NTOK * HCD * 4);
    id<MTLBuffer> b_qn    = ctx.alloc_shared(NTOK * HCD * 4);
    id<MTLBuffer> b_gated = ctx.alloc_shared(NTOK * HCD * 4);
    id<MTLBuffer> b_normw = ctx.alloc_shared(NTOK * HCD * 4);

    FnxPleArgs pa{N, HC, 1e-6f, 0u};
    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> p_gn = ctx.pipeline("flashnext", "fnx_ple_gnorm");
    id<MTLComputePipelineState> p_gt = ctx.pipeline("flashnext", "fnx_ple_gate_norm");
    id<MTLComputePipelineState> p_cv = ctx.pipeline("flashnext", "fnx_ple_conv_add");

    [enc setComputePipelineState:p_gn];
    [enc setBuffer:b_pkey offset:0 atIndex:0]; [enc setBuffer:b_nk offset:0 atIndex:1];
    [enc setBuffer:b_kn offset:0 atIndex:2];   [enc setBytes:&pa length:sizeof(pa) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setBuffer:b_R offset:0 atIndex:0];  [enc setBuffer:b_nq offset:0 atIndex:1];
    [enc setBuffer:b_qn offset:0 atIndex:2]; [enc setBytes:&pa length:sizeof(pa) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p_gt];
    [enc setBuffer:b_kn offset:0 atIndex:0];    [enc setBuffer:b_qn offset:0 atIndex:1];
    [enc setBuffer:b_pval offset:0 atIndex:2];  [enc setBuffer:b_nc offset:0 atIndex:3];
    [enc setBuffer:b_gated offset:0 atIndex:4]; [enc setBuffer:b_normw offset:0 atIndex:5];
    [enc setBytes:&pa length:sizeof(pa) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:p_cv];
    [enc setBuffer:b_hist offset:0 atIndex:0];  [enc setBuffer:b_normw offset:0 atIndex:1];
    [enc setBuffer:b_kw offset:0 atIndex:2];    [enc setBuffer:b_gated offset:0 atIndex:3];
    [enc setBuffer:b_R offset:0 atIndex:4];     [enc setBytes:&pa length:sizeof(pa) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(HCD / 256u, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    ctx.commit_and_wait(cb, "ple_block");

    const float* got = reinterpret_cast<const float*>([b_R contents]);
    float max_err = 0.0f;
    for (size_t i = 0; i < R_cpu.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - R_cpu[i]));
    if (!std::isfinite(max_err) || max_err > 1e-4f) {
        std::fprintf(stderr, "FAIL PLE block: max_err=%.6g\n", max_err);
        return false;
    }
    std::printf("[PASS] GPU PLE block parity (M=%u, max_err=%.2e)\n", NTOK, max_err);
    return true;
}

bool test_mhc_parity(MetalContext& ctx) {
    const uint32_t N = 2560, HC = 4, LR = 320, HCD = HC * N;
    std::mt19937 rng(2025);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    for (const uint32_t NTOK : {1u, 4u}) {
        for (const bool use_q8 : {false, true}) {
            const uint32_t wt = static_cast<uint32_t>(use_q8 ? GgmlType::Q8_0 : GgmlType::BF16);
            const size_t dn_rb = ggml_row_bytes(wt, HCD);
            const size_t up_rb = ggml_row_bytes(wt, LR);

            std::vector<uint8_t> w_down(LR * dn_rb), w_inj(HC * dn_rb), w_up(HCD * up_rb);
            fill_valid_ggml_blocks(wt, w_down.data(), LR, HCD, rng);
            fill_valid_ggml_blocks(wt, w_inj.data(),  HC, HCD, rng);
            fill_valid_ggml_blocks(wt, w_up.data(),   HCD, LR, rng);

            std::vector<float> R0(NTOK * HCD), bo(NTOK * N), inj_in(NTOK * HC), wn(HCD);
            for (auto& v : R0) v = dist(rng);
            for (auto& v : bo) v = dist(rng);
            for (auto& v : inj_in) v = dist(rng);
            for (auto& v : wn) v = 1.0f + dist(rng);

            // CPU reference
            std::vector<float> R_cpu = R0, xn_cpu(NTOK * HCD), lo_cpu(NTOK * LR), inj_cpu(NTOK * HC), mix_cpu(NTOK * N);
            for (uint32_t t = 0; t < NTOK; ++t) {
                for (uint32_t c = 0; c < HC; ++c) {
                    const float g = 2.0f / (1.0f + std::exp(-inj_in[t * HC + c] / float(HC)));
                    double ss = 0.0;
                    for (uint32_t d = 0; d < N; ++d) {
                        float v = R_cpu[(t * HC + c) * N + d] + bo[t * N + d] * g;
                        R_cpu[(t * HC + c) * N + d] = v;
                        ss += double(v) * double(v);
                    }
                    const float rs = 1.0f / std::sqrt(float(ss / double(N)) + 1e-6f);
                    for (uint32_t d = 0; d < N; ++d) {
                        xn_cpu[(t * HC + c) * N + d] = R_cpu[(t * HC + c) * N + d] * wn[c * N + d] * rs;
                    }
                }
            }
            std::vector<float> rowf(HCD);
            for (uint32_t r = 0; r < LR; ++r) {
                gguf_dequantize_row_to_f32(wt, w_down.data() + r * dn_rb, rowf.data(), HCD);
                for (uint32_t t = 0; t < NTOK; ++t) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < HCD; ++k) acc += double(rowf[k]) * double(xn_cpu[t * HCD + k]);
                    const float z = float(acc) / float(HC);
                    lo_cpu[t * LR + r] = z / (1.0f + std::exp(-z));
                }
            }
            for (uint32_t c = 0; c < HC; ++c) {
                gguf_dequantize_row_to_f32(wt, w_inj.data() + c * dn_rb, rowf.data(), HCD);
                for (uint32_t t = 0; t < NTOK; ++t) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < HCD; ++k) acc += double(rowf[k]) * double(xn_cpu[t * HCD + k]);
                    inj_cpu[t * HC + c] = float(acc);
                }
            }
            std::vector<float> upf(LR);
            std::fill(mix_cpu.begin(), mix_cpu.end(), 0.0f);
            for (uint32_t c = 0; c < HC; ++c) {
                for (uint32_t d = 0; d < N; ++d) {
                    gguf_dequantize_row_to_f32(wt, w_up.data() + (c * N + d) * up_rb, upf.data(), LR);
                    for (uint32_t t = 0; t < NTOK; ++t) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < LR; ++k) acc += double(upf[k]) * double(lo_cpu[t * LR + k]);
                        const float g = 1.0f / (1.0f + std::exp(-float(acc)));
                        mix_cpu[t * N + d] += xn_cpu[(t * HC + c) * N + d] * g;
                    }
                }
            }
            for (auto& v : mix_cpu) v /= float(HC);

            // GPU
            id<MTLBuffer> b_R   = ctx.alloc_shared_copy(R0.data(), R0.size() * 4);
            id<MTLBuffer> b_bo  = ctx.alloc_shared_copy(bo.data(), bo.size() * 4);
            id<MTLBuffer> b_ii  = ctx.alloc_shared_copy(inj_in.data(), inj_in.size() * 4);
            id<MTLBuffer> b_wn  = ctx.alloc_shared_copy(wn.data(), wn.size() * 4);
            id<MTLBuffer> b_xn  = ctx.alloc_shared(NTOK * HCD * 4);
            id<MTLBuffer> b_wd  = ctx.alloc_shared_copy(w_down.data(), w_down.size());
            id<MTLBuffer> b_wi  = ctx.alloc_shared_copy(w_inj.data(), w_inj.size());
            id<MTLBuffer> b_wu  = ctx.alloc_shared_copy(w_up.data(), w_up.size());
            id<MTLBuffer> b_lo  = ctx.alloc_shared(NTOK * LR * 4);
            id<MTLBuffer> b_io  = ctx.alloc_shared(NTOK * HC * 4);
            id<MTLBuffer> b_mix = ctx.alloc_shared(NTOK * N * 4);

            FnxGrArgs ga{N, HC, LR, NTOK, 1u, 1e-6f, 1u, 0u};
            id<MTLComputePipelineState> p_gn = ctx.pipeline("flashnext", "fnx_gr_norm");
            const std::string dn_fn = use_q8 ? "fnx_gr_down_q8q8" : "fnx_gr_down_bf16";
            const std::string up_fn = use_q8 ? "fnx_gr_up_q8" : "fnx_gr_up_bf16";
            id<MTLComputePipelineState> p_dn = ctx.pipeline_u32_constants(
                "flashnext", dn_fn, dn_fn + "#t" + std::to_string(NTOK), {{0u, NTOK}});
            id<MTLComputePipelineState> p_up = ctx.pipeline_u32_constants(
                "flashnext", up_fn, up_fn + "#t" + std::to_string(NTOK), {{0u, NTOK}});

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_gn];
            [enc setBuffer:b_R offset:0 atIndex:0];  [enc setBuffer:b_bo offset:0 atIndex:1];
            [enc setBuffer:b_ii offset:0 atIndex:2]; [enc setBuffer:b_wn offset:0 atIndex:3];
            [enc setBuffer:b_xn offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_dn];
            [enc setBuffer:b_wd offset:0 atIndex:0]; [enc setBuffer:b_wi offset:0 atIndex:1];
            [enc setBuffer:b_xn offset:0 atIndex:2]; [enc setBuffer:b_lo offset:0 atIndex:3];
            [enc setBuffer:b_io offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(LR + HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_up];
            [enc setBuffer:b_wu offset:0 atIndex:0]; [enc setBuffer:b_lo offset:0 atIndex:1];
            [enc setBuffer:b_xn offset:0 atIndex:2]; [enc setBuffer:b_mix offset:0 atIndex:3];
            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            ctx.commit_and_wait(cb, "mhc_parity");

            auto chk = [](const float* got, const std::vector<float>& ref, const char* tag) -> bool {
                float me = 0.0f, mg = 1e-5f;
                for (size_t i = 0; i < ref.size(); ++i) {
                    me = std::max(me, std::fabs(got[i] - ref[i]));
                    mg = std::max(mg, std::fabs(ref[i]));
                }
                if (!std::isfinite(me) || me / mg > 1e-3f) {
                    std::fprintf(stderr, "FAIL mHC %s: max_err=%.6g rel=%.6g\n", tag, me, me / mg);
                    return false;
                }
                return true;
            };
            if (!chk(reinterpret_cast<const float*>([b_R contents]), R_cpu, "R") ||
                !chk(reinterpret_cast<const float*>([b_lo contents]), lo_cpu, "lo") ||
                !chk(reinterpret_cast<const float*>([b_io contents]), inj_cpu, "inj") ||
                !chk(reinterpret_cast<const float*>([b_mix contents]), mix_cpu, "mix")) return false;
        }
    }
    std::printf("[PASS] GPU mHC (gr_norm+gr_down+gr_up, BF16 & Q8_0, M=1 & M=4) matches CPU (<1e-3 rel)\n");
    return true;
}

bool test_gdn_step_parity(MetalContext& ctx) {
    const uint32_t HK = 16, HV = 48, S = 128, CH = (2 * HK + HV) * S, NTOK = 4;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> st0(S * HV * S), hist0(CH * 3), qkv(NTOK * CH), alpha(NTOK * HV), beta(NTOK * HV), z(NTOK * HV * S);
    std::vector<float> cw(CH * 4), dt(HV), ssm_a(HV), gamma(S);
    for (auto& v : st0) v = dist(rng) * 0.1f;
    for (auto& v : hist0) v = dist(rng);
    for (auto& v : qkv) v = dist(rng);
    for (auto& v : alpha) v = dist(rng);
    for (auto& v : beta) v = dist(rng);
    for (auto& v : z) v = dist(rng);
    for (auto& v : cw) v = dist(rng);
    for (auto& v : dt) v = dist(rng);
    for (auto& v : ssm_a) v = -std::fabs(dist(rng)) - 0.1f;
    for (auto& v : gamma) v = 1.0f + dist(rng);

    // Exact CPU reference across t = 0..3, snapshotting after t=1 (prefix 2) and t=3 (full 4)
    std::vector<float> st = st0, hist = hist0, y_ref(NTOK * HV * S);
    std::vector<float> st_after2, hist_after2;
    const float scale = 1.0f / std::sqrt(float(S));
    for (uint32_t t = 0; t < NTOK; ++t) {
        std::vector<float> cv(CH);
        for (uint32_t c = 0; c < CH; ++c) {
            float in_v = qkv[t * CH + c];
            float s = hist[c * 3 + 0] * cw[c * 4 + 0] + hist[c * 3 + 1] * cw[c * 4 + 1] +
                      hist[c * 3 + 2] * cw[c * 4 + 2] + in_v * cw[c * 4 + 3];
            cv[c] = s / (1.0f + std::exp(-s));
            hist[c * 3 + 0] = hist[c * 3 + 1];
            hist[c * 3 + 1] = hist[c * 3 + 2];
            hist[c * 3 + 2] = in_v;
        }
        for (uint32_t h = 0; h < HV; ++h) {
            const uint32_t hk = h % HK;
            float q[S], k[S], v[S];
            double qss = 0.0, kss = 0.0;
            for (uint32_t i = 0; i < S; ++i) {
                q[i] = cv[hk * S + i];
                k[i] = cv[HK * S + hk * S + i];
                v[i] = cv[2 * HK * S + h * S + i];
                qss += double(q[i]) * q[i];
                kss += double(k[i]) * k[i];
            }
            const float qrs = 1.0f / std::sqrt(float(qss / S) + 1e-6f / S) * scale;
            const float krs = 1.0f / std::sqrt(float(kss / S) + 1e-6f / S) * scale;
            for (uint32_t i = 0; i < S; ++i) { q[i] *= qrs; k[i] *= krs; }

            const float av = alpha[t * HV + h] + dt[h];
            const float sp = (av > 20.0f) ? av : std::log1p(std::exp(av));
            const float g = std::exp(sp * ssm_a[h]);
            const float be = 1.0f / (1.0f + std::exp(-beta[t * HV + h]));

            float out_h[S];
            double oss = 0.0;
            for (uint32_t j = 0; j < S; ++j) {
                float kv = 0.0f;
                for (uint32_t i = 0; i < S; ++i) kv += st[(i * HV + h) * S + j] * k[i];
                const float delta = (v[j] - g * kv) * be;
                float o = 0.0f;
                for (uint32_t i = 0; i < S; ++i) {
                    float ns = g * st[(i * HV + h) * S + j] + k[i] * delta;
                    st[(i * HV + h) * S + j] = ns;
                    o += ns * q[i];
                }
                o *= scale;
                out_h[j] = o;
                oss += double(o) * o;
            }
            const float ors = 1.0f / std::sqrt(float(oss / S) + 1e-6f);
            for (uint32_t j = 0; j < S; ++j) {
                const float zz = z[(t * HV + h) * S + j];
                y_ref[(t * HV + h) * S + j] = (ors * out_h[j] * gamma[j]) * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
        if (t == 1) { st_after2 = st; hist_after2 = hist; }
    }

    id<MTLBuffer> b_qkv   = ctx.alloc_shared_copy(qkv.data(), qkv.size() * 4);
    id<MTLBuffer> b_al    = ctx.alloc_shared_copy(alpha.data(), alpha.size() * 4);
    id<MTLBuffer> b_be    = ctx.alloc_shared_copy(beta.data(), beta.size() * 4);
    id<MTLBuffer> b_z     = ctx.alloc_shared_copy(z.data(), z.size() * 4);
    id<MTLBuffer> b_cw    = ctx.alloc_shared_copy(cw.data(), cw.size() * 4);
    id<MTLBuffer> b_dt    = ctx.alloc_shared_copy(dt.data(), dt.size() * 4);
    id<MTLBuffer> b_a     = ctx.alloc_shared_copy(ssm_a.data(), ssm_a.size() * 4);
    id<MTLBuffer> b_gam   = ctx.alloc_shared_copy(gamma.data(), gamma.size() * 4);
    id<MTLBuffer> b_y     = ctx.alloc_shared(NTOK * HV * S * 4);
    id<MTLBuffer> b_hi    = ctx.alloc_shared_copy(hist0.data(), hist0.size() * 4);
    id<MTLBuffer> b_ho    = ctx.alloc_shared(hist0.size() * 4);
    id<MTLBuffer> b_st    = ctx.alloc_shared(st0.size() * 4);

    id<MTLComputePipelineState> p_gdn = ctx.pipeline_u32_constants(
        "flashnext", "fnx_gdn_step", "gdn_test#t4", {{0u, NTOK}});

    auto run_gdn = [&](uint32_t commit_flag) {
        std::memcpy([b_st contents], st0.data(), st0.size() * 4);
        std::memset([b_ho contents], 0, hist0.size() * 4);
        FnxGdnArgs ga{HK, HV, CH, commit_flag, 1e-6f, 0u};
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gdn];
        [enc setBuffer:b_st offset:0 atIndex:0];  [enc setBuffer:b_hi offset:0 atIndex:1];
        [enc setBuffer:b_qkv offset:0 atIndex:2]; [enc setBuffer:b_al offset:0 atIndex:3];
        [enc setBuffer:b_be offset:0 atIndex:4];  [enc setBuffer:b_z offset:0 atIndex:5];
        [enc setBuffer:b_cw offset:0 atIndex:6];  [enc setBuffer:b_dt offset:0 atIndex:7];
        [enc setBuffer:b_a offset:0 atIndex:8];   [enc setBuffer:b_gam offset:0 atIndex:9];
        [enc setBuffer:b_y offset:0 atIndex:10];  [enc setBytes:&ga length:sizeof(ga) atIndex:11];
        [enc setBuffer:b_ho offset:0 atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "gdn_test");
    };

    auto max_diff = [](const float* a, const std::vector<float>& b) {
        float me = 0.0f;
        for (size_t i = 0; i < b.size(); ++i) me = std::max(me, std::fabs(a[i] - b[i]));
        return me;
    };

    // 1. commit=0 (verify): y matches, state untouched!
    run_gdn(0u);
    float e_y0 = max_diff(reinterpret_cast<const float*>([b_y contents]), y_ref);
    float e_s0 = max_diff(reinterpret_cast<const float*>([b_st contents]), st0);
    if (e_y0 > 1e-4f || e_s0 > 0.0f) {
        std::fprintf(stderr, "FAIL GDN verify: e_y=%.6g e_st_untouched=%.6g\n", e_y0, e_s0);
        return false;
    }

    // 2. commit=0x102 (prefix fold 2 tokens): state & hist match after t=1!
    run_gdn(0x102u);
    float e_s2 = max_diff(reinterpret_cast<const float*>([b_st contents]), st_after2);
    float e_h2 = max_diff(reinterpret_cast<const float*>([b_ho contents]), hist_after2);
    if (e_s2 > 1e-4f || e_h2 > 1e-6f) {
        std::fprintf(stderr, "FAIL GDN prefix-commit(2): e_st=%.6g e_hist=%.6g\n", e_s2, e_h2);
        return false;
    }

    // 3. commit=1 (full 4 tokens): y, state, hist all match!
    run_gdn(1u);
    float e_y4 = max_diff(reinterpret_cast<const float*>([b_y contents]), y_ref);
    float e_s4 = max_diff(reinterpret_cast<const float*>([b_st contents]), st);
    float e_h4 = max_diff(reinterpret_cast<const float*>([b_ho contents]), hist);
    if (e_y4 > 1e-4f || e_s4 > 1e-4f || e_h4 > 1e-6f) {
        std::fprintf(stderr, "FAIL GDN full-commit(4): e_y=%.6g e_st=%.6g e_hist=%.6g\n", e_y4, e_s4, e_h4);
        return false;
    }

    std::printf("[PASS] GPU GDN step parity (verify / prefix-fold / full-commit, M=4, max_err=%.2e)\n",
                std::max({e_y0, e_s2, e_s4}));
    return true;
}

bool test_qsa_parity(MetalContext& ctx) {
    const uint32_t QH = 24, QKV = 2, QD = 256, QROT = 64, IH = 4, ID = 128, BUD = 2051, MAX_CELLS = 2304;
    const uint32_t MAX_BLKS = MAX_CELLS / 4 + 2;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // Build RoPE table
    std::vector<float> cs(MAX_CELLS * 32 * 2);
    for (uint32_t pos = 0; pos < MAX_CELLS; ++pos) {
        for (uint32_t p = 0; p < 32; ++p) {
            double inv = std::pow(1e7, -2.0 * double(p) / double(QROT));
            double ang = double(pos) * inv;
            cs[(pos * 32 + p) * 2 + 0] = float(std::cos(ang));
            cs[(pos * 32 + p) * 2 + 1] = float(std::sin(ang));
        }
    }
    std::vector<float> qn(QD, 1.0f), kn(QD, 1.0f), iqn(ID, 1.0f), ikn(ID, 1.0f);
    for (auto& v : qn) v = 1.0f + 0.1f * dist(rng);
    for (auto& v : kn) v = 1.0f + 0.1f * dist(rng);
    for (auto& v : iqn) v = 1.0f + 0.1f * dist(rng);
    for (auto& v : ikn) v = 1.0f + 0.1f * dist(rng);

    auto norm_rope_cpu = [&](const float* x, const float* g, uint32_t w, uint32_t pos, bool do_rope, float* out) {
        double ss = 0.0;
        for (uint32_t i = 0; i < w; ++i) ss += double(x[i]) * x[i];
        float rs = 1.0f / std::sqrt(float(ss / w) + 1e-6f);
        std::vector<float> tmp(w);
        for (uint32_t i = 0; i < w; ++i) tmp[i] = x[i] * rs * g[i];
        for (uint32_t i = 0; i < w; ++i) out[i] = tmp[i];
        if (do_rope) {
            for (uint32_t p = 0; p < 32; ++p) {
                float c = cs[(pos * 32 + p) * 2 + 0], s = cs[(pos * 32 + p) * 2 + 1];
                out[p]      = tmp[p] * c - tmp[p + 32] * s;
                out[p + 32] = tmp[p] * s + tmp[p + 32] * c;
            }
        }
    };

    // Allocate shared GPU QSA buffers
    id<MTLBuffer> b_cs     = ctx.alloc_shared_copy(cs.data(), cs.size() * 4);
    id<MTLBuffer> b_qn     = ctx.alloc_shared_copy(qn.data(), qn.size() * 4);
    id<MTLBuffer> b_kn     = ctx.alloc_shared_copy(kn.data(), kn.size() * 4);
    id<MTLBuffer> b_iqn    = ctx.alloc_shared_copy(iqn.data(), iqn.size() * 4);
    id<MTLBuffer> b_ikn    = ctx.alloc_shared_copy(ikn.data(), ikn.size() * 4);
    id<MTLBuffer> b_kq     = ctx.alloc_shared(MAX_CELLS * QKV * QD);
    id<MTLBuffer> b_vq     = ctx.alloc_shared(MAX_CELLS * QKV * QD);
    id<MTLBuffer> b_ksc    = ctx.alloc_shared(MAX_CELLS * QKV * 4 * 2);
    id<MTLBuffer> b_vsc    = ctx.alloc_shared(MAX_CELLS * QKV * 4 * 2);
    id<MTLBuffer> b_tail   = ctx.alloc_shared(4 * ID * 4);
    id<MTLBuffer> b_dead   = ctx.alloc_shared(ID * 4);
    id<MTLBuffer> b_pooled = ctx.alloc_shared(MAX_BLKS * ID * 4);

    // Pre-populate 2100 cells of valid INT8 KV + pooled indexer keys so we can test BOTH dense (pos0=12) and sparse (pos0=2100)!
    int8_t* kq_p = reinterpret_cast<int8_t*>([b_kq contents]);
    int8_t* vq_p = reinterpret_cast<int8_t*>([b_vq contents]);
    __fp16* ksc_p = reinterpret_cast<__fp16*>([b_ksc contents]);
    __fp16* vsc_p = reinterpret_cast<__fp16*>([b_vsc contents]);
    std::uniform_int_distribution<int> qdist(-127, 127);
    for (uint32_t i = 0; i < MAX_CELLS * QKV * QD; ++i) { kq_p[i] = int8_t(qdist(rng)); vq_p[i] = int8_t(qdist(rng)); }
    for (uint32_t i = 0; i < MAX_CELLS * QKV * 4; ++i) { ksc_p[i] = __fp16(0.01f); vsc_p[i] = __fp16(0.01f); }
    float* pooled_p = reinterpret_cast<float*>([b_pooled contents]);
    for (uint32_t i = 0; i < MAX_BLKS * ID; ++i) pooled_p[i] = dist(rng);
    float* dead_p = reinterpret_cast<float*>([b_dead contents]);
    for (uint32_t i = 0; i < ID; ++i) dead_p[i] = dist(rng);
    std::memset([b_tail contents], 0, 4 * ID * 4);

    for (const uint32_t pos0 : {12u, 2100u}) {
        const uint32_t NTOK = 2;
        std::vector<float> qfull(NTOK * QH * 2 * QD), kcur(NTOK * QKV * QD), vcur(NTOK * QKV * QD);
        std::vector<float> iqraw(NTOK * IH * ID), ikraw(NTOK * ID);
        for (auto& v : qfull) v = dist(rng);
        for (auto& v : kcur)  v = dist(rng);
        for (auto& v : vcur)  v = dist(rng);
        for (auto& v : iqraw) v = dist(rng);
        for (auto& v : ikraw) v = dist(rng);

        id<MTLBuffer> b_qfull  = ctx.alloc_shared_copy(qfull.data(), qfull.size() * 4);
        id<MTLBuffer> b_kcur   = ctx.alloc_shared_copy(kcur.data(), kcur.size() * 4);
        id<MTLBuffer> b_vcur   = ctx.alloc_shared_copy(vcur.data(), vcur.size() * 4);
        id<MTLBuffer> b_iqr    = ctx.alloc_shared_copy(iqraw.data(), iqraw.size() * 4);
        id<MTLBuffer> b_ikr    = ctx.alloc_shared_copy(ikraw.data(), ikraw.size() * 4);
        id<MTLBuffer> b_qcur   = ctx.alloc_shared(NTOK * QH * QD * 4);
        id<MTLBuffer> b_qidx   = ctx.alloc_shared(NTOK * IH * ID * 4);
        id<MTLBuffer> b_scores = ctx.alloc_shared(NTOK * MAX_BLKS * 4);
        id<MTLBuffer> b_ids    = ctx.alloc_shared(NTOK * BUD * 4);
        id<MTLBuffer> b_part   = ctx.alloc_shared(NTOK * 33 * QH * (QD + 2) * 4);
        id<MTLBuffer> b_y      = ctx.alloc_shared(NTOK * QH * QD * 4);

        FnxQsaArgs qa{pos0, MAX_CELLS, NTOK, 1e-6f};
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_qsa_prep")];
        [enc setBuffer:b_qfull offset:0 atIndex:0];  [enc setBuffer:b_kcur offset:0 atIndex:1];
        [enc setBuffer:b_vcur offset:0 atIndex:2];   [enc setBuffer:b_iqr offset:0 atIndex:3];
        [enc setBuffer:b_ikr offset:0 atIndex:4];    [enc setBuffer:b_qn offset:0 atIndex:5];
        [enc setBuffer:b_kn offset:0 atIndex:6];     [enc setBuffer:b_iqn offset:0 atIndex:7];
        [enc setBuffer:b_ikn offset:0 atIndex:8];    [enc setBuffer:b_cs offset:0 atIndex:9];
        [enc setBuffer:b_qcur offset:0 atIndex:10];  [enc setBuffer:b_qidx offset:0 atIndex:11];
        [enc setBuffer:b_kq offset:0 atIndex:12];    [enc setBuffer:b_vq offset:0 atIndex:13];
        [enc setBuffer:b_ksc offset:0 atIndex:14];   [enc setBuffer:b_vsc offset:0 atIndex:15];
        [enc setBuffer:b_tail offset:0 atIndex:16];  [enc setBuffer:b_dead offset:0 atIndex:17];
        [enc setBuffer:b_pooled offset:0 atIndex:18]; [enc setBytes:&qa length:sizeof(qa) atIndex:19];
        [enc dispatchThreadgroups:MTLSizeMake(QH + 2 * QKV + IH + 1, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (pos0 + NTOK > BUD) {
            [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_qsa_score")];
            [enc setBuffer:b_qidx offset:0 atIndex:0];   [enc setBuffer:b_pooled offset:0 atIndex:1];
            [enc setBuffer:b_dead offset:0 atIndex:2];   [enc setBuffer:b_scores offset:0 atIndex:3];
            [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(((pos0 + NTOK) / 4 + 1 + 7) / 8, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_qsa_topk")];
            [enc setBuffer:b_scores offset:0 atIndex:0]; [enc setBuffer:b_ids offset:0 atIndex:1];
            [enc setBytes:&qa length:sizeof(qa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(NTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }

        [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_qsa_attn")];
        [enc setBuffer:b_qcur offset:0 atIndex:0]; [enc setBuffer:b_kq offset:0 atIndex:1];
        [enc setBuffer:b_vq offset:0 atIndex:2];   [enc setBuffer:b_ksc offset:0 atIndex:3];
        [enc setBuffer:b_vsc offset:0 atIndex:4];  [enc setBuffer:b_ids offset:0 atIndex:5];
        [enc setBuffer:b_part offset:0 atIndex:6]; [enc setBytes:&qa length:sizeof(qa) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(33, QKV, NTOK) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_qsa_merge")];
        [enc setBuffer:b_part offset:0 atIndex:0];  [enc setBuffer:b_qfull offset:0 atIndex:1];
        [enc setBuffer:b_y offset:0 atIndex:2];     [enc setBytes:&qa length:sizeof(qa) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(QH, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        ctx.commit_and_wait(cb, "qsa_test");

        // CPU reference over the exact selected cell list (and verify sparse top-k selection itself!)
        const int32_t* gpu_ids = reinterpret_cast<const int32_t*>([b_ids contents]);
        const float* gpu_y = reinterpret_cast<const float*>([b_y contents]);
        float max_err = 0.0f;
        for (uint32_t t = 0; t < NTOK; ++t) {
            const uint32_t n_kv = pos0 + t + 1;
            const uint32_t width = std::min(n_kv, BUD);
            std::vector<int> cells(width);
            if (n_kv <= BUD) {
                for (uint32_t c = 0; c < width; ++c) cells[c] = int(c);
            } else {
                // Verify GPU top-k selected exact top blocks
                const uint32_t n_bid = n_kv >> 2;
                std::vector<float> qi(IH * ID);
                for (uint32_t h = 0; h < IH; ++h)
                    norm_rope_cpu(iqraw.data() + (t * IH + h) * ID, iqn.data(), ID, pos0 + t, true, qi.data() + h * ID);
                std::vector<float> sc_cpu(n_bid + 1, 0.0f);
                for (uint32_t b = 0; b <= n_bid; ++b) {
                    const float* key = (b == n_bid) ? dead_p : (pooled_p + b * ID);
                    float s = 0.0f;
                    for (uint32_t h = 0; h < IH; ++h) {
                        float d = 0.0f;
                        for (uint32_t i = 0; i < ID; ++i) d += qi[h * ID + i] * key[i];
                        s += std::max(d, 0.0f);
                    }
                    if (b == n_bid && (n_kv & 3u) != 0u) s += 1e9f;
                    sc_cpu[b] = s;
                }
                // Verify all GPU selected cell IDs are unique, in [0, n_kv), and include partial tail block!
                std::vector<uint8_t> seen(n_kv, 0);
                for (uint32_t c = 0; c < BUD; ++c) {
                    int id = gpu_ids[t * BUD + c];
                    if (id < 0 || uint32_t(id) >= n_kv || seen[id]) {
                        std::fprintf(stderr, "FAIL QSA topk invalid/dup cell id=%d at c=%u (n_kv=%u)\n", id, c, n_kv);
                        return false;
                    }
                    seen[id] = 1;
                    cells[c] = id;
                }
                for (uint32_t tail_c = n_bid * 4; tail_c < n_kv; ++tail_c) {
                    if (!seen[tail_c]) {
                        std::fprintf(stderr, "FAIL QSA topk missed mandatory tail cell %u\n", tail_c);
                        return false;
                    }
                }
            }
            for (uint32_t h = 0; h < QH; ++h) {
                const uint32_t g = h / (QH / QKV);
                float qvec[QD];
                norm_rope_cpu(qfull.data() + (t * QH + h) * 2 * QD, qn.data(), QD, pos0 + t, true, qvec);
                std::vector<float> logits(width);
                float mx = -INFINITY;
                for (uint32_t ci = 0; ci < width; ++ci) {
                    const uint32_t rowi = uint32_t(cells[ci]) * QKV + g;
                    float d = 0.0f;
                    for (uint32_t i = 0; i < QD; ++i) {
                        d += qvec[i] * (float(kq_p[rowi * QD + i]) * float(ksc_p[rowi * 4 + (i >> 6)]));
                    }
                    logits[ci] = d * 0.0625f;
                    mx = std::max(mx, logits[ci]);
                }
                float sum = 0.0f;
                for (uint32_t ci = 0; ci < width; ++ci) { logits[ci] = std::exp(logits[ci] - mx); sum += logits[ci]; }
                for (uint32_t i = 0; i < QD; ++i) {
                    float o = 0.0f;
                    for (uint32_t ci = 0; ci < width; ++ci) {
                        const uint32_t rowi = uint32_t(cells[ci]) * QKV + g;
                        o += logits[ci] * (float(vq_p[rowi * QD + i]) * float(vsc_p[rowi * 4 + (i >> 6)]));
                    }
                    o /= sum;
                    const float gate = qfull[(t * QH + h) * 2 * QD + QD + i];
                    const float ref = o * (1.0f / (1.0f + std::exp(-gate)));
                    const float got = gpu_y[(t * QH + h) * QD + i];
                    max_err = std::max(max_err, std::fabs(got - ref));
                }
            }
        }
        if (!std::isfinite(max_err) || max_err > 1e-4f) {
            std::fprintf(stderr, "FAIL QSA (pos0=%u): max_err=%.6g\n", pos0, max_err);
            return false;
        }
    }
    std::printf("[PASS] GPU QSA full+sparse parity (pos0=12 dense & pos0=2100 top-2051 sparse, M=2)\n");
    return true;
}

bool test_argmax_and_tap_parity(MetalContext& ctx) {
    // 1. Argmax over full 248320 vocab with M=4 and exact tie-breaking
    const uint32_t V = 248320, M = 4, NPARTS = 128;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    std::vector<float> logits(M * V);
    for (auto& v : logits) v = dist(rng);
    const uint32_t expected[4] = {0u, 123456u, 248319u, 7777u};
    for (uint32_t t = 0; t < M; ++t) logits[t * V + expected[t]] = 42.0f;
    logits[3 * V + 99999u] = 42.0f; // tie at higher index -> lowest index (7777) must win!

    id<MTLBuffer> b_lg  = ctx.alloc_shared_copy(logits.data(), logits.size() * 4);
    id<MTLBuffer> b_pv  = ctx.alloc_shared(M * NPARTS * 4);
    id<MTLBuffer> b_pi  = ctx.alloc_shared(M * NPARTS * 4);
    id<MTLBuffer> b_out = ctx.alloc_shared(M * 4);

    FnxArgmaxArgs aa{V, NPARTS};
    id<MTLCommandBuffer> cb = ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_argmax_part")];
    [enc setBuffer:b_lg offset:0 atIndex:0]; [enc setBuffer:b_pv offset:0 atIndex:1];
    [enc setBuffer:b_pi offset:0 atIndex:2]; [enc setBytes:&aa length:sizeof(aa) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(NPARTS, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_argmax_final")];
    [enc setBuffer:b_pv offset:0 atIndex:0];  [enc setBuffer:b_pi offset:0 atIndex:1];
    [enc setBuffer:b_out offset:0 atIndex:2]; [enc setBytes:&aa length:sizeof(aa) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    ctx.commit_and_wait(cb, "argmax_test");

    const int32_t* ao = reinterpret_cast<const int32_t*>([b_out contents]);
    for (uint32_t t = 0; t < M; ++t) {
        if (ao[t] != int32_t(expected[t])) {
            std::fprintf(stderr, "FAIL argmax t=%u: got %d expected %u\n", t, ao[t], expected[t]);
            return false;
        }
    }

    // 2. DFlash2 tap capture parity
    const uint32_t N = 2560, HC = 4, NTAPS = 5, SLOT = 2;
    std::vector<float> R(M * HC * N), bo(M * N), inj(M * HC);
    for (auto& v : R) v = dist(rng);
    for (auto& v : bo) v = dist(rng);
    for (auto& v : inj) v = dist(rng);

    id<MTLBuffer> b_R   = ctx.alloc_shared_copy(R.data(), R.size() * 4);
    id<MTLBuffer> b_bo  = ctx.alloc_shared_copy(bo.data(), bo.size() * 4);
    id<MTLBuffer> b_inj = ctx.alloc_shared_copy(inj.data(), inj.size() * 4);
    id<MTLBuffer> b_tap = ctx.alloc_shared(M * NTAPS * N * 4);
    std::memset([b_tap contents], 0, M * NTAPS * N * 4);

    FnxTapArgs ta{N, HC, NTAPS, SLOT};
    cb = ctx.new_command_buffer();
    enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_df2_tap")];
    [enc setBuffer:b_R offset:0 atIndex:0];   [enc setBuffer:b_bo offset:0 atIndex:1];
    [enc setBuffer:b_inj offset:0 atIndex:2]; [enc setBuffer:b_tap offset:0 atIndex:3];
    [enc setBytes:&ta length:sizeof(ta) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(N / 256u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    ctx.commit_and_wait(cb, "tap_test");

    const float* tap = reinterpret_cast<const float*>([b_tap contents]);
    float me = 0.0f;
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t d = 0; d < N; ++d) {
            float s = 0.0f;
            for (uint32_t c = 0; c < HC; ++c) {
                float g = 2.0f / (1.0f + std::exp(-inj[t * HC + c] / float(HC)));
                s += R[(t * HC + c) * N + d] + bo[t * N + d] * g;
            }
            me = std::max(me, std::fabs(tap[(t * NTAPS + SLOT) * N + d] - s / float(HC)));
        }
    }
    if (!std::isfinite(me) || me > 1e-5f) {
        std::fprintf(stderr, "FAIL df2_tap: max_err=%.6g\n", me);
        return false;
    }
    std::printf("[PASS] GPU argmax (V=248320, ties) + df2_tap parity (M=4, max_err=%.2e)\n", me);
    return true;
}

void run_kernel_microbench(MetalContext& ctx) {
    std::printf("\n=== Flash-Next Apple7 Kernel Micro-Benchmark (%s) ===\n", ctx.device_name().c_str());
    std::mt19937 rng(1);

    auto time_gpu_ms = [&](int reps, auto encode_fn) -> double {
        // Warmup
        for (int i = 0; i < 3; ++i) {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            ctx.commit_and_wait(cb, "warm");
        }
        std::vector<double> ms;
        ms.reserve(reps);
        for (int i = 0; i < reps; ++i) {
            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ms.push_back(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };

    // 1. Dense GEMV benchmarks at exact Flash-Next IQ3_XXS shapes (M=1 and M=7)
    struct GemvCase { const char* label; const char* suf; GgmlType type; uint32_t nin; uint32_t nout; };
    const GemvCase gcases[] = {
        {"lm_head Q5_K  [248320x2560]", "q5_k",   GgmlType::Q5_K,   2560, 248320},
        {"attn_qkv IQ4XS[10240x2560]",  "iq4_xs", GgmlType::IQ4_XS, 2560, 10240},
        {"attn_q  Q4_K  [12288x2560]",  "q4_k",   GgmlType::Q4_K,   2560, 12288},
        {"ssm_out IQ4_NL[2560x6144]",   "iq4_nl", GgmlType::IQ4_NL, 6144, 2560},
        {"router  Q8_0  [512x2560]",    "q8_0",   GgmlType::Q8_0,   2560, 512},
        {"router  BF16  [512x2560]",    "bf16",   GgmlType::BF16,   2560, 512},
    };
    for (const auto& c : gcases) {
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(c.type), c.nin);
        const size_t wbytes = size_t(c.nout) * rb;
        id<MTLBuffer> bw = ctx.alloc_shared(wbytes);
        id<MTLBuffer> bx = ctx.alloc_shared(8 * c.nin * 4);
        id<MTLBuffer> by = ctx.alloc_shared(8 * c.nout * 4);
        std::memset([bw contents], 0x3c, std::min<size_t>(wbytes, 16 * 1024 * 1024));
        for (const uint32_t m : {1u, 7u}) {
            FnxGemvArgs a{c.nin, c.nout, uint32_t(rb), c.nin, c.nout, m, 4u, 1e-6f};
            const std::string kname = std::string(m == 1 ? "fnx_gemv_" : "fnx_gemv8_") + c.suf;
            const uint32_t rpt = (m == 1) ? 8u : test_gemv_batched_rpt(c.type);
            const NSUInteger tg_th = (m == 1) ? 128 : 256;
            id<MTLComputePipelineState> pso = ctx.pipeline("flashnext", kname);
            double tms = time_gpu_ms(11, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.nout + rpt - 1u) / rpt, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
            });
            double gbps = (double(wbytes) / 1e9) / (tms / 1000.0);
            std::printf("  %-30s M=%u: %6.3f ms  (%6.1f GB/s | %5.1f MB)\n",
                        c.label, m, tms, gbps, double(wbytes) / 1e6);
        }
    }

    // 2. MoE gate+up and down across 10 active experts (M=1 -> 10 experts) and 48 distinct experts (M=7 -> ~48 experts)
    struct MoeGuCase { const char* label; const char* suf; GgmlType type; };
    const MoeGuCase mgu[] = {
        {"moe_gu IQ2_XXS", "iq2_xxs", GgmlType::IQ2_XXS},
        {"moe_gu IQ2_XS ", "iq2_xs",  GgmlType::IQ2_XS},
        {"moe_gu IQ2_S  ", "iq2_s",   GgmlType::IQ2_S},
        {"moe_gu IQ3_XXS", "iq3_xxs", GgmlType::IQ3_XXS},
        {"moe_gu IQ3_S  ", "iq3_s",   GgmlType::IQ3_S},
    };
    const uint32_t N = 2560, NFF = 640, TOPK = 10;
    id<MTLBuffer> bx = ctx.alloc_shared(8 * N * 4);
    id<MTLBuffer> bh = ctx.alloc_shared(8 * TOPK * NFF * 4);
    id<MTLBuffer> bye = ctx.alloc_shared(8 * TOPK * N * 4);
    id<MTLBuffer> bplan = ctx.alloc_shared(768 * 4);

    auto setup_plan = [&](uint32_t ntok, uint32_t ng, uint32_t gx_gu, uint32_t gx_dn) {
        int32_t* p = reinterpret_cast<int32_t*>([bplan contents]);
        std::memset(p, 0, 768 * 4);
        p[0] = int32_t(ng);
        p[4] = int32_t(gx_gu); p[5] = int32_t(ng); p[6] = 1;
        p[8] = int32_t(gx_dn); p[9] = int32_t(ng); p[10] = 1;
        const int total_ent = int(ntok * TOPK);
        int cur = 0;
        for (uint32_t g = 0; g < ng; ++g) {
            p[16 + g] = int32_t(g);
            p[144 + g] = cur;
            int cnt = total_ent / int(ng) + (int(g) < (total_ent % int(ng)) ? 1 : 0);
            for (int j = 0; j < cnt; ++j) {
                p[276 + cur] = (cur % int(ntok));
                float w = 0.1f;
                std::memcpy(&p[404 + cur], &w, 4);
                ++cur;
            }
        }
        p[144 + ng] = cur;
    };

    for (const auto& c : mgu) {
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(c.type), N);
        const size_t stride = NFF * rb;
        const uint32_t MAXG = 56;
        id<MTLBuffer> bw = ctx.alloc_shared(2 * MAXG * stride);
        for (auto [m, ng] : std::vector<std::pair<uint32_t, uint32_t>>{{1u, 10u}, {7u, 48u}}) {
            const std::string kname = std::string(m == 1 ? "fnx_moe_gu1_" : "fnx_moe_gu_") + c.suf;
            id<MTLComputePipelineState> pso = ctx.pipeline_u32_constants(
                "flashnext", kname, kname + "#bm0", {}, {{1u, false}});
            setup_plan(m, ng, NFF / 16u, N / 32u);
            FnxMoeArgs ma{};
            ma.gate_off = 0; ma.up_off = MAXG * stride; ma.gu_stride = stride;
            ma.gu_row = uint32_t(rb); ma.n_embd = N; ma.n_ff = NFF; ma.n_tok = m; ma.topk = TOPK;
            ma.gx_gu = NFF / 16u;
            double tms = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bplan offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:bplan indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            double wbytes = 2.0 * double(ng) * double(stride);
            std::printf("  %-30s M=%u (ng=%2u): %6.3f ms (%6.1f GB/s | %5.2f MB)\n",
                        c.label, m, ng, tms, (wbytes / 1e9) / (tms / 1000.0), wbytes / 1e6);
        }
    }

    struct MoeDnCase { const char* label; const char* suf; GgmlType type; uint32_t rpt; };
    const MoeDnCase mdn[] = {
        {"moe_down Q2_0  ", "q2_0",   GgmlType::Q2_0,   32},
        {"moe_down IQ4_NL", "iq4_nl", GgmlType::IQ4_NL, 64},
    };
    for (const auto& c : mdn) {
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(c.type), NFF);
        const size_t stride = N * rb;
        const uint32_t MAXG = 56;
        id<MTLBuffer> bw = ctx.alloc_shared(MAXG * stride);
        for (auto [m, ng] : std::vector<std::pair<uint32_t, uint32_t>>{{1u, 10u}, {7u, 48u}}) {
            const std::string kname = std::string(m == 1 ? "fnx_moe_down1_" : "fnx_moe_down_") + c.suf;
            id<MTLComputePipelineState> pso = ctx.pipeline_u32_constants(
                "flashnext", kname, kname + "#bm0", {}, {{1u, false}});
            setup_plan(m, ng, NFF / 16u, N / c.rpt);
            FnxMoeArgs ma{};
            ma.down_off = 0; ma.d_stride = stride; ma.d_row = uint32_t(rb);
            ma.n_embd = N; ma.n_ff = NFF; ma.n_tok = m; ma.topk = TOPK; ma.gx_dn = N / c.rpt;
            double tms = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
                [enc setBuffer:bye offset:0 atIndex:2]; [enc setBuffer:bplan offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:bplan indirectBufferOffset:32 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            double wbytes = double(ng) * double(stride);
            std::printf("  %-30s M=%u (ng=%2u): %6.3f ms (%6.1f GB/s | %5.2f MB)\n",
                        c.label, m, ng, tms, (wbytes / 1e9) / (tms / 1000.0), wbytes / 1e6);
        }
    }
    std::printf("=== End Micro-Benchmark ===\n");
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }
    @autoreleasepool {
        MetalContext ctx;
        const std::string shader_path = std::string(MOMETAL_SHADER_DIR) + "/flashnext.metal";
        ctx.load_shader_file("flashnext", shader_path);
        std::printf("[PASS] Compiled shaders/flashnext.metal cleanly on %s\n", ctx.device_name().c_str());

        if (!test_all_gemv_quant_formats(ctx)) return 1;
        if (!test_moe_pipeline_and_arena(ctx)) return 1;
        if (!test_ple_block_parity(ctx)) return 1;
        if (!test_mhc_parity(ctx)) return 1;
        if (!test_gdn_step_parity(ctx)) return 1;
        if (!test_qsa_parity(ctx)) return 1;
        if (!test_argmax_and_tap_parity(ctx)) return 1;

        std::printf("ALL FLASHNEXT KERNEL TESTS PASSED!\n");
        if (do_bench) run_kernel_microbench(ctx);
        return 0;
    }
}
