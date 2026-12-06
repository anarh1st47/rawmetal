#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "flashnext.hpp"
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
    uint32_t n_head;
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

    for (const uint32_t ntok : {1u, 4u, 7u, 64u}) {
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
            const bool is_pf = (ntok > 8u);
            const std::string kname = std::string(is_pf ? "fnx_gemm_pf_" : (ntok == 1 ? "fnx_gemv_" : (ntok <= 4 ? "fnx_gemv4_" : "fnx_gemv8_"))) + c.suf;
            const uint32_t rpt = is_pf ? 32u : test_gemv_batched_rpt(c.type);
            const NSUInteger tg_th = is_pf ? 128 : 256;
            const NSUInteger gy = is_pf ? ((ntok + 63u) / 64u) : 1u;
            id<MTLComputePipelineState> pso = ctx.pipeline("flashnext", kname);

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.n_out + rpt - 1u) / rpt, gy, 1)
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
            if (!std::isfinite(rel) || rel > 2e-3f) {
                std::fprintf(stderr, "FAIL %s (M=%u): max_err=%.6g rel=%.6g\n", kname.c_str(), ntok, max_err, rel);
                return false;
            }
            if (ntok == 7u && (c.type == GgmlType::Q8_0 || c.type == GgmlType::Q6_K)) {
                const std::string mname = std::string("fnx_gemv_mma8_") + c.suf;
                id<MTLComputePipelineState> mpso = ctx.pipeline("flashnext", mname);
                id<MTLCommandBuffer> mcb = ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
                [menc setComputePipelineState:mpso];
                [menc setBuffer:bw offset:0 atIndex:0];
                [menc setBuffer:bx offset:0 atIndex:1];
                [menc setBuffer:by offset:0 atIndex:2];
                [menc setBytes:&a length:sizeof(a) atIndex:3];
                [menc dispatchThreadgroups:MTLSizeMake((c.n_out + 31u) / 32u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [menc endEncoding];
                ctx.commit_and_wait(mcb, mname.c_str());
                const float* mgot = reinterpret_cast<const float*>([by contents]);
                float merr = 0.0f;
                for (size_t i = 0; i < ref.size(); ++i) merr = std::max(merr, std::fabs(mgot[i] - ref[i]));
                const float mrel = merr / max_mag;
                if (!std::isfinite(mrel) || mrel > 2e-3f) {
                    std::fprintf(stderr, "FAIL %s (M=%u): max_err=%.6g rel=%.6g\n", mname.c_str(), ntok, merr, mrel);
                    return false;
                }
            }
        }
    }
    std::printf("[PASS] All 17 GGML quant GEMV+MMA GEMM decoders (M=1, M=4, M=7, M=64) match CPU reference (<2e-3 rel)\n");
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
        ma.gx_dn     = N / 64u;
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
        id<MTLBuffer> b_xnh_tmp = ctx.alloc_shared(NTOK * HC * N * 2u);
        [enc setComputePipelineState:p_gn];
        [enc setBuffer:b_R offset:0 atIndex:0];
        [enc setBuffer:b_bo offset:0 atIndex:1];
        [enc setBuffer:b_inj offset:0 atIndex:2];
        [enc setBuffer:b_wn offset:0 atIndex:3];
        [enc setBuffer:b_xn offset:0 atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc setBuffer:b_xnh_tmp offset:0 atIndex:6];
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

    for (const uint32_t NTOK : {1u, 4u, 7u}) {
        for (const bool use_q8 : {false, true}) {
            const uint32_t wt = static_cast<uint32_t>(use_q8 ? GgmlType::Q8_0 : GgmlType::BF16);
            const size_t dn_rb = ggml_row_bytes(wt, HCD);
            const size_t up_rb = ggml_row_bytes(wt, LR);

            std::vector<uint8_t> w_down(LR * dn_rb), w_inj(HC * dn_rb), w_up(HCD * up_rb);
            fill_valid_ggml_blocks(wt, w_down.data(), LR, HCD, rng);
            fill_valid_ggml_blocks(wt, w_inj.data(),  HC, HCD, rng);
            fill_valid_ggml_blocks(wt, w_up.data(),   HCD, LR, rng);
            if (use_q8) {
                // Keep Q8_0 weights in ~[-0.5, 0.5] like BF16 (avoid 64x-inflated ±32 scales blowing up sigmoid(w_up*lo)!)
                std::mt19937 rng_sc(42 + NTOK);
                std::uniform_real_distribution<float> sd(0.0005f, 0.004f);
                auto rescale_q8 = [&](std::vector<uint8_t>& buf) {
                    for (size_t off = 0; off + 34 <= buf.size(); off += 34) {
                        uint16_t h2 = f32_to_f16_bits(sd(rng_sc));
                        std::memcpy(buf.data() + off, &h2, 2);
                    }
                };
                rescale_q8(w_down); rescale_q8(w_inj); rescale_q8(w_up);
            }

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
            id<MTLBuffer> b_xnh = ctx.alloc_shared(8u * HCD * 2);
            id<MTLBuffer> b_wd  = ctx.alloc_shared_copy(w_down.data(), w_down.size());
            id<MTLBuffer> b_wi  = ctx.alloc_shared_copy(w_inj.data(), w_inj.size());
            id<MTLBuffer> b_wu  = ctx.alloc_shared_copy(w_up.data(), w_up.size());
            id<MTLBuffer> b_lo  = ctx.alloc_shared(NTOK * LR * 4);
            id<MTLBuffer> b_io  = ctx.alloc_shared(NTOK * HC * 4);
            id<MTLBuffer> b_mix = ctx.alloc_shared(NTOK * N * 4);

            FnxGrArgs ga{N, HC, LR, NTOK, 1u, 1e-6f, 1u, 0u};
            const std::string nt_tag = use_q8
                ? (std::to_string(NTOK) + "_")
                : std::string((NTOK == 1u) ? "1_" : ((NTOK <= 4u) ? "4_" : "8_"));
            const std::string dn_fn = std::string("fnx_gr_down") + nt_tag + (use_q8 ? "q8q8" : "bf16");
            const std::string up_fn = std::string("fnx_gr_up") + std::to_string(NTOK) + "_" + (use_q8 ? "q8" : "bf16");
            id<MTLComputePipelineState> p_gn = ctx.pipeline("flashnext", "fnx_gr_norm");
            id<MTLComputePipelineState> p_dn = ctx.pipeline("flashnext", dn_fn);
            id<MTLComputePipelineState> p_up = ctx.pipeline("flashnext", up_fn);

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_gn];
            [enc setBuffer:b_R offset:0 atIndex:0];  [enc setBuffer:b_bo offset:0 atIndex:1];
            [enc setBuffer:b_ii offset:0 atIndex:2]; [enc setBuffer:b_wn offset:0 atIndex:3];
            [enc setBuffer:b_xn offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc setBuffer:b_xnh offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(HC, NTOK, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_dn];
            const bool use_mma = (!use_q8 && NTOK > 1u);
            [enc setBuffer:b_wd offset:0 atIndex:0]; [enc setBuffer:b_wi offset:0 atIndex:1];
            [enc setBuffer:(use_mma ? b_xnh : b_xn) offset:0 atIndex:2]; [enc setBuffer:b_lo offset:0 atIndex:3];
            [enc setBuffer:b_io offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            const uint32_t dn_rpt = use_q8 ? 2u : ((NTOK == 1u) ? 2u : 8u);
            const NSUInteger dn_gx = (LR + HC + dn_rpt - 1u) / dn_rpt;
            const NSUInteger dn_th = use_q8 ? 128 : ((NTOK == 1u) ? 64 : 256);
            [enc dispatchThreadgroups:MTLSizeMake(dn_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(dn_th, 1, 1)];

            [enc setComputePipelineState:p_up];
            [enc setBuffer:b_wu offset:0 atIndex:0]; [enc setBuffer:b_lo offset:0 atIndex:1];
            [enc setBuffer:b_xn offset:0 atIndex:2]; [enc setBuffer:b_mix offset:0 atIndex:3];
            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
            const uint32_t up_rpt = use_q8 ? ((NTOK == 1u) ? 16u : ((NTOK == 2u) ? 8u : 4u)) : 16u;
            const NSUInteger up_th = use_q8 ? 128 : ((NTOK == 1u) ? 128 : 256);
            [enc dispatchThreadgroups:MTLSizeMake((N + up_rpt - 1u) / up_rpt, 1, 1) threadsPerThreadgroup:MTLSizeMake(up_th, 1, 1)];

            [enc endEncoding];
            ctx.commit_and_wait(cb, "mhc_parity");

            auto chk = [&](const float* got, const std::vector<float>& ref, const char* tag) -> bool {
                float me = 0.0f, mg = 1e-5f;
                size_t worst_i = 0;
                for (size_t i = 0; i < ref.size(); ++i) {
                    float e = std::fabs(got[i] - ref[i]);
                    if (e > me) { me = e; worst_i = i; }
                    mg = std::max(mg, std::fabs(ref[i]));
                }
                if (!std::isfinite(me) || me / mg > 1e-3f) {
                    std::fprintf(stderr, "FAIL mHC %s (NTOK=%u q8=%d): max_err=%.6g rel=%.6g worst_i=%zu (t=%zu d=%zu) got=%.6g ref=%.6g\n",
                                 tag, NTOK, use_q8 ? 1 : 0, me, me / mg, worst_i, worst_i / N, worst_i % N, got[worst_i], ref[worst_i]);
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

        FnxQsaArgs qa{pos0, MAX_CELLS, NTOK, 1e-6f, QH};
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

bool test_dflash2_kernels_and_ngram(MetalContext& ctx) {
    // 1. Compile shaders/flashnext_dflash2.metal cleanly
    ctx.load_shader_file("fnx_df2", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_dflash2.metal");

    // 2. Test Q4_0 fragment-order repacking + fnx_df2_mma4s (Apple7 simdgroup_matrix MMA!)
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    {
        const uint32_t K = 512, ROWS = 64, NCOL = 8, NB = K / 32, NRT = ROWS / 8;
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q4_0), K);
        std::vector<uint8_t> raw(ROWS * rb);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q4_0), raw.data(), ROWS, K, rng);

        // Repack to fragment order (exact init_dflash2 logic)
        std::vector<uint32_t> qw(NRT * NB * 32, 0u);
        std::vector<uint16_t> sc(NRT * NB * 8, 0u);
        auto code = [&](uint32_t r, uint32_t b, int j) -> uint32_t {
            const uint8_t* blk = raw.data() + (r * NB + b) * 18u;
            return (j < 16) ? (blk[2 + j] & 15u) : (blk[2 + j - 16] >> 4);
        };
        for (uint32_t rt = 0; rt < NRT; ++rt) {
            for (uint32_t b = 0; b < NB; ++b) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int qid = lane >> 2, fm = (qid & 4) + ((lane >> 1) & 3), fn = (qid & 2) * 2 + (lane & 1) * 2;
                    uint32_t w = 0u;
                    for (int s2 = 0; s2 < 4; ++s2)
                        for (int e = 0; e < 2; ++e) w |= code(rt * 8 + fm, b, 8 * s2 + fn + e) << (4 * (2 * s2 + e));
                    qw[(rt * NB + b) * 32 + lane] = w;
                }
                for (int r8 = 0; r8 < 8; ++r8)
                    std::memcpy(&sc[(rt * NB + b) * 8 + r8], raw.data() + ((rt * 8 + r8) * NB + b) * 18u, 2);
            }
        }

        std::vector<float> xf(NCOL * K);
        std::vector<__fp16> xh(NCOL * K);
        for (size_t i = 0; i < xf.size(); ++i) { xf[i] = xdist(rng); xh[i] = __fp16(xf[i]); xf[i] = float(xh[i]); }

        std::vector<float> rowf(K), ref(NCOL * ROWS, 0.0f);
        for (uint32_t r = 0; r < ROWS; ++r) {
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q4_0), raw.data() + r * rb, rowf.data(), K);
            for (uint32_t c = 0; c < NCOL; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += double(rowf[k]) * double(xf[c * K + k]);
                ref[c * ROWS + r] = float(acc);
            }
        }

        id<MTLBuffer> b_qw = ctx.alloc_shared_copy(qw.data(), qw.size() * 4);
        id<MTLBuffer> b_sc = ctx.alloc_shared_copy(sc.data(), sc.size() * 2);
        id<MTLBuffer> b_xh = ctx.alloc_shared_copy(xh.data(), xh.size() * 2);
        id<MTLBuffer> b_y  = ctx.alloc_shared(NCOL * ROWS * 4);
        struct { uint32_t K, rows, ys, xs; } ma{K, ROWS, ROWS, K};

        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_mma4s")];
        [enc setBuffer:b_qw offset:0 atIndex:0]; [enc setBuffer:b_sc offset:0 atIndex:1];
        [enc setBuffer:b_xh offset:0 atIndex:2]; [enc setBuffer:b_y offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NRT + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_mma4s");

        const float* got = reinterpret_cast<const float*>([b_y contents]);
        float me = 0.0f, mg = 1e-5f;
        for (size_t i = 0; i < ref.size(); ++i) { me = std::max(me, std::fabs(got[i] - ref[i])); mg = std::max(mg, std::fabs(ref[i])); }
        if (!std::isfinite(me) || me / mg > 1e-3f) {
            std::fprintf(stderr, "FAIL fnx_df2_mma4s: max_err=%.6g rel=%.6g\n", me, me / mg);
            return false;
        }
    }

    // 3. Test Q8_0 fragment-order MMA draft head (fnx_df2_mma8) + Q8_0 repacked GEMM (fnx_df2_mm_q8)
    {
        const uint32_t K = 512, ROWS = 128, NCOL = 8, NB = K / 32, NRT = ROWS / 8;
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), K);
        std::vector<uint8_t> raw(ROWS * rb);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q8_0), raw.data(), ROWS, K, rng);

        std::vector<int8_t> hq(NRT * NB * 32 * 8, 0);
        std::vector<uint16_t> hsc(NRT * NB * 8, 0);
        std::vector<int8_t> qs(ROWS * K, 0);
        std::vector<uint16_t> qsc(ROWS * NB, 0);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t rt = r / 8, fmr = r % 8;
            for (uint32_t b = 0; b < NB; ++b) {
                const uint8_t* blk = raw.data() + (r * NB + b) * 34u;
                std::memcpy(&qsc[r * NB + b], blk, 2);
                std::memcpy(qs.data() + r * K + b * 32, blk + 2, 32);
                std::memcpy(&hsc[(rt * NB + b) * 8 + fmr], blk, 2);
                const int8_t* q8 = reinterpret_cast<const int8_t*>(blk + 2);
                for (int lane = 0; lane < 32; ++lane) {
                    const int qid = lane >> 2, fm = (qid & 4) + ((lane >> 1) & 3), fn = (qid & 2) * 2 + (lane & 1) * 2;
                    if (uint32_t(fm) != fmr) continue;
                    int8_t* dst = hq.data() + ((rt * NB + b) * 32 + lane) * 8;
                    for (int s2 = 0; s2 < 4; ++s2)
                        for (int e = 0; e < 2; ++e) dst[2 * s2 + e] = q8[8 * s2 + fn + e];
                }
            }
        }

        std::vector<float> xf(NCOL * K);
        std::vector<__fp16> xh(NCOL * K);
        for (size_t i = 0; i < xf.size(); ++i) { xf[i] = xdist(rng); xh[i] = __fp16(xf[i]); xf[i] = float(xh[i]); }

        std::vector<float> rowf(K), ref(NCOL * ROWS, 0.0f);
        for (uint32_t r = 0; r < ROWS; ++r) {
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q8_0), raw.data() + r * rb, rowf.data(), K);
            for (uint32_t c = 0; c < NCOL; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < K; ++k) acc += double(rowf[k]) * double(xf[c * K + k]);
                ref[c * ROWS + r] = float(acc);
            }
        }

        id<MTLBuffer> b_hq  = ctx.alloc_shared_copy(hq.data(), hq.size());
        id<MTLBuffer> b_hsc = ctx.alloc_shared_copy(hsc.data(), hsc.size() * 2);
        id<MTLBuffer> b_xh  = ctx.alloc_shared_copy(xh.data(), xh.size() * 2);
        id<MTLBuffer> b_y1  = ctx.alloc_shared(NCOL * ROWS * 4);
        id<MTLBuffer> b_qs  = ctx.alloc_shared_copy(qs.data(), qs.size());
        id<MTLBuffer> b_qsc = ctx.alloc_shared_copy(qsc.data(), qsc.size() * 2);
        id<MTLBuffer> b_xf  = ctx.alloc_shared_copy(xf.data(), xf.size() * 4);
        id<MTLBuffer> b_y2  = ctx.alloc_shared(NCOL * ROWS * 4);
        struct { uint32_t K, rows, ys, xs; } ma{K, ROWS, ROWS, K};

        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_mma8")];
        [enc setBuffer:b_hq offset:0 atIndex:0]; [enc setBuffer:b_hsc offset:0 atIndex:1];
        [enc setBuffer:b_xh offset:0 atIndex:2]; [enc setBuffer:b_y1 offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NRT + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        id<MTLComputePipelineState> pm8 = ctx.pipeline_u32_constants("fnx_df2", "fnx_df2_mm_q8", "df2_mm8_t8", {{0u, NCOL}});
        [enc setComputePipelineState:pm8];
        [enc setBuffer:b_qs offset:0 atIndex:0]; [enc setBuffer:b_qsc offset:0 atIndex:1];
        [enc setBuffer:b_xf offset:0 atIndex:2]; [enc setBuffer:b_y2 offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((ROWS + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_mma8_q8");

        const float* g1 = reinterpret_cast<const float*>([b_y1 contents]);
        const float* g2 = reinterpret_cast<const float*>([b_y2 contents]);
        float m1 = 0.0f, m2 = 0.0f, mg = 1e-5f;
        for (size_t i = 0; i < ref.size(); ++i) {
            m1 = std::max(m1, std::fabs(g1[i] - ref[i]));
            m2 = std::max(m2, std::fabs(g2[i] - ref[i]));
            mg = std::max(mg, std::fabs(ref[i]));
        }
        if (!std::isfinite(m1) || m1 / mg > 1e-3f || !std::isfinite(m2) || m2 / mg > 1e-3f) {
            std::fprintf(stderr, "FAIL df2_mma8/mm_q8: rel1=%.6g rel2=%.6g\n", m1 / mg, m2 / mg);
            return false;
        }
    }

    // 4. Test PLE compute_ngram_rows exactness (EOS forward cut, -1 null vs token 0, XOR + prime modulo)
    {
        const uint64_t mult[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
        const uint64_t vocab[16] = {
            20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
            20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171
        };
        uint64_t off[16];
        uint64_t acc = 0;
        for (int h = 0; h < 16; ++h) { off[h] = acc; acc += vocab[h]; }
        const int32_t eos = 248044;
        const int32_t prev[2] = {-1, 100};
        const int32_t toks[3] = {200, eos, 300};
        uint32_t rows[3 * 16];
        FlashNextModel::compute_ngram_rows(toks, prev, 3, mult, vocab, off, eos, rows);

        // Token 0 (t=0): history is (-1, 100, 200) -> s=1: 100, s=2: -1 -> cut -> eos!
        // Token 2 (t=2): prev was (200, eos), so EOS cut maps BOTH s=1 and s=2 to eos_id!
        const uint64_t h2_t0 = (uint64_t(200) * mult[0]) ^ (uint64_t(100) * mult[1]);
        const uint64_t h3_t0 = h2_t0 ^ (uint64_t(eos) * mult[2]);
        const uint64_t h2_t2 = (uint64_t(300) * mult[0]) ^ (uint64_t(eos) * mult[1]);
        const uint64_t h3_t2 = h2_t2 ^ (uint64_t(eos) * mult[2]);
        if (rows[0] != uint32_t(off[0] + (h2_t0 % vocab[0])) ||
            rows[8] != uint32_t(off[8] + (h3_t0 % vocab[8])) ||
            rows[2 * 16 + 0] != uint32_t(off[0] + (h2_t2 % vocab[0])) ||
            rows[2 * 16 + 8] != uint32_t(off[8] + (h3_t2 % vocab[8]))) {
            std::fprintf(stderr, "FAIL PLE compute_ngram_rows hash/EOS-cut mismatch!\n");
            return false;
        }
    }

    // 5. Test fnx_df2_rms_h, fnx_df2_conv_h, fnx_df2_swiglu_h, fnx_df2_attn_part + merge_h
    {
        const uint32_t ROWS = 8, H = 512, GRP = 64, DYN = 2 * (H / GRP);
        std::vector<float> x(ROWS * H), w(H), dyn(ROWS * DYN), base(2 * H), resid(ROWS * H), u(ROWS * H);
        for (auto& v : x) v = xdist(rng);
        for (auto& v : w) v = 0.5f + xdist(rng);
        for (auto& v : dyn) v = xdist(rng);
        for (auto& v : base) v = xdist(rng);
        for (auto& v : resid) v = xdist(rng);
        for (auto& v : u) v = xdist(rng);

        id<MTLBuffer> bx = ctx.alloc_shared_copy(x.data(), x.size() * 4);
        id<MTLBuffer> bw = ctx.alloc_shared_copy(w.data(), w.size() * 4);
        id<MTLBuffer> by = ctx.alloc_shared(ROWS * H * 4);
        id<MTLBuffer> byh = ctx.alloc_shared(ROWS * H * 2);
        id<MTLBuffer> bdyn = ctx.alloc_shared_copy(dyn.data(), dyn.size() * 4);
        id<MTLBuffer> bbase = ctx.alloc_shared_copy(base.data(), base.size() * 4);
        id<MTLBuffer> bres = ctx.alloc_shared_copy(resid.data(), resid.size() * 4);
        id<MTLBuffer> bc = ctx.alloc_shared(ROWS * H * 4);
        id<MTLBuffer> bch = ctx.alloc_shared(ROWS * H * 2);
        id<MTLBuffer> bu = ctx.alloc_shared_copy(u.data(), u.size() * 4);
        id<MTLBuffer> bsw = ctx.alloc_shared(ROWS * H * 4);
        id<MTLBuffer> bswh = ctx.alloc_shared(ROWS * H * 2);

        struct { uint32_t n; float eps; } ra{H, 1e-6f};
        struct { uint32_t rows, H, group, dyn_stride, has_resid; } ca{ROWS, H, GRP, DYN, 1u};
        struct { uint32_t n; } sa{ROWS * H};

        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_rms_h")];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:&ra length:sizeof(ra) atIndex:3];
        [enc setBuffer:byh offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ROWS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_conv_h")];
        [enc setBuffer:by offset:0 atIndex:0]; [enc setBuffer:bdyn offset:0 atIndex:1];
        [enc setBuffer:bbase offset:0 atIndex:2]; [enc setBuffer:bres offset:0 atIndex:3];
        [enc setBuffer:bc offset:0 atIndex:4]; [enc setBytes:&ca length:sizeof(ca) atIndex:5];
        [enc setBuffer:bch offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((ROWS * H + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_swiglu_h")];
        [enc setBuffer:bc offset:0 atIndex:0]; [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBuffer:bsw offset:0 atIndex:2]; [enc setBytes:&sa length:sizeof(sa) atIndex:3];
        [enc setBuffer:bswh offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((ROWS * H + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_elem_ops");

        std::vector<float> ref_y(ROWS * H), ref_c(ROWS * H), ref_sw(ROWS * H);
        for (uint32_t r = 0; r < ROWS; ++r) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < H; ++d) ss += x[r * H + d] * x[r * H + d];
            float rs = 1.0f / std::sqrt(ss / float(H) + 1e-6f);
            for (uint32_t d = 0; d < H; ++d) ref_y[r * H + d] = x[r * H + d] * rs * w[d];
        }
        const uint32_t groups = H / GRP;
        for (uint32_t b = 0; b < ROWS; ++b) {
            for (uint32_t c = 0; c < H; ++c) {
                float acc = 0.0f;
                for (uint32_t o = 0; o < 2u; ++o) {
                    if (b < o) continue;
                    float k = base[o * H + c] + dyn[b * DYN + o * groups + c / GRP];
                    acc += k * ref_y[(b - o) * H + c];
                }
                ref_c[b * H + c] = resid[b * H + c] + acc;
                float gv = ref_c[b * H + c];
                ref_sw[b * H + c] = (gv / (1.0f + std::exp(-gv))) * u[b * H + c];
            }
        }
        const float* gy = reinterpret_cast<const float*>([by contents]);
        const float* gc = reinterpret_cast<const float*>([bc contents]);
        const float* gsw = reinterpret_cast<const float*>([bsw contents]);
        float me = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) {
            me = std::max(me, std::fabs(gy[i] - ref_y[i]));
            me = std::max(me, std::fabs(gc[i] - ref_c[i]));
            me = std::max(me, std::fabs(gsw[i] - ref_sw[i]));
        }
        if (!std::isfinite(me) || me > 1e-4f) {
            std::fprintf(stderr, "FAIL df2 rms/conv/swiglu: max_err=%.6g\n", me);
            return false;
        }
    }

    // 6. Test fnx_df2_attn_part + fnx_df2_attn_merge_h (context ring + 8 block non-causal keys)
    {
        const uint32_t RING = 128, WIN = 96, NCTX = 70, S = 70, NCHUNKS = 3;
        std::vector<float> q(8 * 32 * 128), kr(RING * 8 * 128), vr(RING * 8 * 128), kb(8 * 8 * 128), vb(8 * 8 * 128);
        for (auto& v : q)  v = xdist(rng);
        for (auto& v : kr) v = xdist(rng);
        for (auto& v : vr) v = xdist(rng);
        for (auto& v : kb) v = xdist(rng);
        for (auto& v : vb) v = xdist(rng);
        const int32_t anchor[2] = {int32_t(S), 0};
        struct { uint32_t ring, window; } aa{RING, WIN};

        id<MTLBuffer> bq = ctx.alloc_shared_copy(q.data(), q.size() * 4);
        id<MTLBuffer> bkr = ctx.alloc_shared_copy(kr.data(), kr.size() * 4);
        id<MTLBuffer> bvr = ctx.alloc_shared_copy(vr.data(), vr.size() * 4);
        id<MTLBuffer> bkb = ctx.alloc_shared_copy(kb.data(), kb.size() * 4);
        id<MTLBuffer> bvb = ctx.alloc_shared_copy(vb.data(), vb.size() * 4);
        id<MTLBuffer> banc = ctx.alloc_shared_copy(anchor, sizeof(anchor));
        id<MTLBuffer> bpart = ctx.alloc_shared(NCHUNKS * 8 * 32 * 130 * 4);
        id<MTLBuffer> bout = ctx.alloc_shared(8 * 32 * 128 * 4);
        id<MTLBuffer> bouth = ctx.alloc_shared(8 * 32 * 128 * 2);

        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_attn_part")];
        [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bkr offset:0 atIndex:1];
        [enc setBuffer:bvr offset:0 atIndex:2]; [enc setBuffer:bkb offset:0 atIndex:3];
        [enc setBuffer:bvb offset:0 atIndex:4]; [enc setBuffer:banc offset:0 atIndex:5];
        [enc setBuffer:bpart offset:0 atIndex:6]; [enc setBytes:&aa length:sizeof(aa) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(8, NCHUNKS, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_attn_merge_h")];
        [enc setBuffer:bpart offset:0 atIndex:0]; [enc setBuffer:banc offset:0 atIndex:1];
        [enc setBuffer:bout offset:0 atIndex:2]; [enc setBytes:&aa length:sizeof(aa) atIndex:3];
        [enc setBuffer:bouth offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_attn");

        const float* got = reinterpret_cast<const float*>([bout contents]);
        const float scale = 1.0f / std::sqrt(128.0f);
        float me = 0.0f;
        for (uint32_t row = 0; row < 8; ++row) {
            for (uint32_t h = 0; h < 32; ++h) {
                const uint32_t kvh = h / 4;
                const uint32_t nkeys = NCTX + 8;
                std::vector<float> sc(nkeys, -INFINITY);
                float mx = -INFINITY;
                for (uint32_t k = 0; k < nkeys; ++k) {
                    if (k < NCTX && int(k) <= int(S + row) - int(WIN)) continue;
                    const float* kp = (k < NCTX) ? (kr.data() + ((k % RING) * 8 + kvh) * 128)
                                                 : (kb.data() + ((k - NCTX) * 8 + kvh) * 128);
                    float d = 0.0f;
                    for (uint32_t i = 0; i < 128; ++i) d += q[(row * 32 + h) * 128 + i] * kp[i];
                    sc[k] = d * scale;
                    mx = std::max(mx, sc[k]);
                }
                float sum = 0.0f;
                for (uint32_t k = 0; k < nkeys; ++k) {
                    sc[k] = (sc[k] == -INFINITY) ? 0.0f : std::exp(sc[k] - mx);
                    sum += sc[k];
                }
                for (uint32_t i = 0; i < 128; ++i) {
                    float o = 0.0f;
                    for (uint32_t k = 0; k < nkeys; ++k) {
                        const float* vp = (k < NCTX) ? (vr.data() + ((k % RING) * 8 + kvh) * 128)
                                                     : (vb.data() + ((k - NCTX) * 8 + kvh) * 128);
                        o += sc[k] * vp[i];
                    }
                    me = std::max(me, std::fabs(got[(row * 32 + h) * 128 + i] - (o / sum)));
                }
            }
        }
        if (!std::isfinite(me) || me > 1e-4f) {
            std::fprintf(stderr, "FAIL df2_attn: max_err=%.6g\n", me);
            return false;
        }
    }

    // 7. Test fnx_df2_topk_part + fnx_df2_topk_merge + fnx_df2_select_bf16 + fnx_df2_select_q4
    {
        const uint32_t ROWS = 7, DV = 1024, RANK = 256, FULL_V = 2048;
        std::vector<float> logits(ROWS * DV);
        for (auto& v : logits) v = xdist(rng) * 5.0f;
        std::vector<int32_t> vmap(DV);
        for (uint32_t i = 0; i < DV; ++i) vmap[i] = int32_t(i * 2 + 1); // maps draft id -> odd full id

        id<MTLBuffer> blg = ctx.alloc_shared_copy(logits.data(), logits.size() * 4);
        id<MTLBuffer> bcv = ctx.alloc_shared(ROWS * 64 * 16 * 4);
        id<MTLBuffer> bci = ctx.alloc_shared(ROWS * 64 * 16 * 4);
        id<MTLBuffer> bvm = ctx.alloc_shared_copy(vmap.data(), vmap.size() * 4);
        id<MTLBuffer> bval = ctx.alloc_shared(ROWS * 16 * 4);
        id<MTLBuffer> btok = ctx.alloc_shared(ROWS * 16 * 4);

        struct { int n; } tka{int(DV)};
        struct { int use_map; } tkma{1};
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_topk_part")];
        [enc setBuffer:blg offset:0 atIndex:0]; [enc setBuffer:bcv offset:0 atIndex:1];
        [enc setBuffer:bci offset:0 atIndex:2]; [enc setBytes:&tka length:sizeof(tka) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ROWS, 64, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_topk_merge")];
        [enc setBuffer:bcv offset:0 atIndex:0]; [enc setBuffer:bci offset:0 atIndex:1];
        [enc setBuffer:bvm offset:0 atIndex:2]; [enc setBuffer:bval offset:0 atIndex:3];
        [enc setBuffer:btok offset:0 atIndex:4]; [enc setBytes:&tkma length:sizeof(tkma) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ROWS, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_topk");

        const float* gval = reinterpret_cast<const float*>([bval contents]);
        const int32_t* gtok = reinterpret_cast<const int32_t*>([btok contents]);
        for (uint32_t r = 0; r < ROWS; ++r) {
            std::vector<std::pair<float, int>> items;
            for (uint32_t i = 0; i < DV; ++i) items.push_back({logits[r * DV + i], int(i)});
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            for (int k = 0; k < 16; ++k) {
                if (gtok[r * 16 + k] != vmap[items[k].second] || std::fabs(gval[r * 16 + k] - items[k].first) > 1e-5f) {
                    std::fprintf(stderr, "FAIL df2_topk row=%u k=%d: got (%d, %g) exp (%d, %g)\n",
                                 r, k, gtok[r * 16 + k], gval[r * 16 + k], vmap[items[k].second], items[k].first);
                    return false;
                }
            }
        }

        // Selector BF16 & Q4_0 parity
        std::vector<float> hp(ROWS * RANK);
        for (auto& v : hp) v = xdist(rng);
        std::vector<uint16_t> pred_bf(FULL_V * RANK), succ_bf(FULL_V * RANK);
        for (size_t i = 0; i < pred_bf.size(); ++i) {
            float a = xdist(rng), b = xdist(rng);
            uint32_t ua, ub; std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
            pred_bf[i] = uint16_t(ua >> 16);
            succ_bf[i] = uint16_t(ub >> 16);
        }
        const size_t q4rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q4_0), RANK);
        std::vector<uint8_t> pred_q4(FULL_V * q4rb), succ_q4(FULL_V * q4rb);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q4_0), pred_q4.data(), FULL_V, RANK, rng);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q4_0), succ_q4.data(), FULL_V, RANK, rng);

        const int32_t anc_tok = 17;
        id<MTLBuffer> bhp = ctx.alloc_shared_copy(hp.data(), hp.size() * 4);
        id<MTLBuffer> bpbf = ctx.alloc_shared_copy(pred_bf.data(), pred_bf.size() * 2);
        id<MTLBuffer> bsbf = ctx.alloc_shared_copy(succ_bf.data(), succ_bf.size() * 2);
        id<MTLBuffer> bpq4 = ctx.alloc_shared_copy(pred_q4.data(), pred_q4.size());
        id<MTLBuffer> bsq4 = ctx.alloc_shared_copy(succ_q4.data(), succ_q4.size());
        id<MTLBuffer> banc = ctx.alloc_shared_copy(&anc_tok, 4);
        id<MTLBuffer> bot1 = ctx.alloc_shared(ROWS * 4), bop1 = ctx.alloc_shared(ROWS * 4);
        id<MTLBuffer> bot2 = ctx.alloc_shared(ROWS * 4), bop2 = ctx.alloc_shared(ROWS * 4);
        struct { uint32_t rank, rows; } sela{RANK, ROWS};

        cb = ctx.new_command_buffer();
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_select_bf16")];
        [enc setBuffer:bhp offset:0 atIndex:0]; [enc setBuffer:bval offset:0 atIndex:1];
        [enc setBuffer:btok offset:0 atIndex:2]; [enc setBuffer:bpbf offset:0 atIndex:3];
        [enc setBuffer:bsbf offset:0 atIndex:4]; [enc setBuffer:banc offset:0 atIndex:5];
        [enc setBuffer:bot1 offset:0 atIndex:6]; [enc setBuffer:bop1 offset:0 atIndex:7];
        [enc setBytes:&sela length:sizeof(sela) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx.pipeline("fnx_df2", "fnx_df2_select_q4")];
        [enc setBuffer:bhp offset:0 atIndex:0]; [enc setBuffer:bval offset:0 atIndex:1];
        [enc setBuffer:btok offset:0 atIndex:2]; [enc setBuffer:bpq4 offset:0 atIndex:3];
        [enc setBuffer:bsq4 offset:0 atIndex:4]; [enc setBuffer:banc offset:0 atIndex:5];
        [enc setBuffer:bot2 offset:0 atIndex:6]; [enc setBuffer:bop2 offset:0 atIndex:7];
        [enc setBytes:&sela length:sizeof(sela) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "df2_select");

        auto bf16f = [](uint16_t h) -> float { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; };
        const int32_t* ot1 = reinterpret_cast<const int32_t*>([bot1 contents]);
        const float* op1 = reinterpret_cast<const float*>([bop1 contents]);
        const int32_t* ot2 = reinterpret_cast<const int32_t*>([bot2 contents]);
        const float* op2 = reinterpret_cast<const float*>([bop2 contents]);
        int prev1 = anc_tok, prev2 = anc_tok;
        std::vector<float> pr(RANK), sr(RANK);
        for (uint32_t i = 0; i < ROWS; ++i) {
            // BF16 ref
            float best1 = -INFINITY, sc1[16]; int bi1 = 0;
            for (int j = 0; j < 16; ++j) {
                int t = gtok[i * 16 + j];
                float acc = gval[i * 16 + j];
                for (uint32_t d = 0; d < RANK; ++d)
                    acc += bf16f(pred_bf[prev1 * RANK + d]) * hp[i * RANK + d] * bf16f(succ_bf[t * RANK + d]);
                sc1[j] = acc;
                if (acc > best1) { best1 = acc; bi1 = j; }
            }
            float z1 = 0.0f; for (int j = 0; j < 16; ++j) z1 += std::exp(sc1[j] - best1);
            if (ot1[i] != gtok[i * 16 + bi1] || std::fabs(op1[i] - 1.0f / z1) > 1e-4f) {
                std::fprintf(stderr, "FAIL df2_select_bf16 i=%u\n", i); return false;
            }
            prev1 = ot1[i];
            // Q4 ref
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q4_0), pred_q4.data() + prev2 * q4rb, pr.data(), RANK);
            float best2 = -INFINITY, sc2[16]; int bi2 = 0;
            for (int j = 0; j < 16; ++j) {
                int t = gtok[i * 16 + j];
                gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q4_0), succ_q4.data() + t * q4rb, sr.data(), RANK);
                float acc = gval[i * 16 + j];
                for (uint32_t d = 0; d < RANK; ++d) acc += pr[d] * hp[i * RANK + d] * sr[d];
                sc2[j] = acc;
                if (acc > best2) { best2 = acc; bi2 = j; }
            }
            float z2 = 0.0f; for (int j = 0; j < 16; ++j) z2 += std::exp(sc2[j] - best2);
            if (ot2[i] != gtok[i * 16 + bi2] || std::fabs(op2[i] - 1.0f / z2) > 1e-4f) {
                std::fprintf(stderr, "FAIL df2_select_q4 i=%u\n", i); return false;
            }
            prev2 = ot2[i];
        }
    }

    std::printf("[PASS] DFlash2 full Metal shader suite (mma4s, mma8, mm_q8, rms/conv/swiglu, attn, topk, select bf16/q4) + PLE n-gram parity\n");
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
        {"attn_gate IQ3S[6144x2560]",   "iq3_s",  GgmlType::IQ3_S,  2560, 6144},
        {"ssm_out IQ3_S [2560x6144]",   "iq3_s",  GgmlType::IQ3_S,  6144, 2560},
        {"attn_q  Q4_K  [12288x2560]",  "q4_k",   GgmlType::Q4_K,   2560, 12288},
        {"attn_out Q6_K [2560x6144]",   "q6_k",   GgmlType::Q6_K,   6144, 2560},
        {"ssm_out IQ4_NL[2560x6144]",   "iq4_nl", GgmlType::IQ4_NL, 6144, 2560},
        {"router  BF16  [512x2560]",    "bf16",   GgmlType::BF16,   2560, 512},
    };
    for (const auto& c : gcases) {
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(c.type), c.nin);
        const size_t wbytes = size_t(c.nout) * rb;
        id<MTLBuffer> bw = ctx.alloc_shared(wbytes);
        id<MTLBuffer> bx = ctx.alloc_shared(256 * c.nin * 4);
        id<MTLBuffer> bxh = ctx.alloc_shared(256 * c.nin * 2);
        id<MTLBuffer> bwh = ctx.alloc_shared(size_t(c.nout) * size_t(c.nin) * 2);
        id<MTLBuffer> by = ctx.alloc_shared(256 * c.nout * 4);
        std::memset([bw contents], 0x3c, std::min<size_t>(wbytes, 16 * 1024 * 1024));
        const bool has_m4 = ctx.load_library_metal4("fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal", true);
        for (const uint32_t m : {1u, 4u, 7u, 256u}) {
            if (m == 256u && c.nout > 32768u) continue; // lm_head only runs M=1 in prefill
            FnxGemvArgs a{c.nin, c.nout, uint32_t(rb), c.nin, c.nout, m, 4u, 1e-6f};
            if (m == 256u && has_m4) {
                id<MTLComputePipelineState> p_dq = ctx.pipeline("flashnext", std::string("fnx_dq_f16_") + c.suf);
                const char* mpp_fn = (c.nout <= 512u) ? "fnx_mpp_64_32_4" : "fnx_mpp_128_64_4";
                const uint32_t tm = (c.nout <= 512u) ? 64u : 128u;
                const uint32_t tn = (c.nout <= 512u) ? 32u : 64u;
                id<MTLComputePipelineState> p_mm = ctx.pipeline("fnx_m4", mpp_fn);
                struct { int32_t M, N, K, pad; } ma{int32_t(m), int32_t(c.nout), int32_t(c.nin), 0};
                double tms = time_gpu_ms(11, [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setComputePipelineState:p_dq];
                    [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bwh offset:0 atIndex:1];
                    [enc setBytes:&a length:sizeof(a) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(c.nout, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setComputePipelineState:p_mm];
                    [enc setBuffer:bxh offset:0 atIndex:0]; [enc setBuffer:bwh offset:0 atIndex:1];
                    [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:&ma length:sizeof(ma) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((c.nout + tn - 1u) / tn, (m + tm - 1u) / tm, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                double tflops = (2.0 * double(m) * double(c.nout) * double(c.nin) / 1e12) / (tms / 1000.0);
                std::printf("  %-30s M=%3u (M4 MPP): %6.3f ms (%5.2f TFLOP/s | %.3f ms/tok)\n",
                            c.label, m, tms, tflops, tms / double(m));
                continue;
            }
            const bool is_pf = (m > 8u);
            const std::string kname = std::string(is_pf ? "fnx_gemm_pf_" : (m == 1 ? "fnx_gemv_" : (m <= 4 ? "fnx_gemv4_" : "fnx_gemv8_"))) + c.suf;
            const uint32_t rpt = is_pf ? 32u : test_gemv_batched_rpt(c.type);
            const NSUInteger tg_th = is_pf ? 128 : 256;
            const NSUInteger gy = is_pf ? ((m + 63u) / 64u) : 1u;
            id<MTLComputePipelineState> pso = ctx.pipeline("flashnext", kname);
            double tms = time_gpu_ms(11, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((c.nout + rpt - 1u) / rpt, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
            });
            double gbps = (double(wbytes) / 1e9) / (tms / 1000.0);
            std::printf("  %-30s M=%3u: %6.3f ms  (%6.1f GB/s | %5.1f MB)\n",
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
        {"moe_down Q2_0  ", "q2_0",   GgmlType::Q2_0,   64},
        {"moe_down IQ4_NL", "iq4_nl", GgmlType::IQ4_NL, 32},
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

    // 3. DFlash2 MMA micro-benchmark (Q4_0 layer MLP [10240x2560] & Q8_0 draft head [106240x2560], 8 cols)
    {
        const uint32_t K = 2560, NB = K / 32, ROWS_L = 10240, NRT_L = ROWS_L / 8;
        id<MTLBuffer> bqw = ctx.alloc_shared(size_t(NRT_L) * NB * 32 * 4);
        id<MTLBuffer> bsc = ctx.alloc_shared(size_t(NRT_L) * NB * 8 * 2);
        id<MTLBuffer> bxh = ctx.alloc_shared(8 * K * 2);
        id<MTLBuffer> by  = ctx.alloc_shared(8 * ROWS_L * 4);
        struct { uint32_t K, rows, ys, xs; } ma{K, ROWS_L, ROWS_L, K};
        id<MTLComputePipelineState> p4 = ctx.pipeline("fnx_df2", "fnx_df2_mma4s");
        double t4 = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p4];
            [enc setBuffer:bqw offset:0 atIndex:0]; [enc setBuffer:bsc offset:0 atIndex:1];
            [enc setBuffer:bxh offset:0 atIndex:2]; [enc setBuffer:by offset:0 atIndex:3];
            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NRT_L + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        double wb4 = double(ROWS_L) * double(NB) * 18.0;
        std::printf("  %-30s M=8: %6.3f ms  (%6.1f GB/s | %5.1f MB)\n",
                    "df2_mma4s Q4_0 [10240x2560]", t4, (wb4 / 1e9) / (t4 / 1000.0), wb4 / 1e6);

        const uint32_t ROWS_H = 106240, NRT_H = ROWS_H / 8;
        id<MTLBuffer> bhq = ctx.alloc_shared(size_t(NRT_H) * NB * 32 * 8);
        id<MTLBuffer> bhsc = ctx.alloc_shared(size_t(NRT_H) * NB * 8 * 2);
        id<MTLBuffer> byh = ctx.alloc_shared(8 * ROWS_H * 4);
        struct { uint32_t K, rows, ys, xs; } mah{K, ROWS_H, ROWS_H, K};
        id<MTLComputePipelineState> p8 = ctx.pipeline("fnx_df2", "fnx_df2_mma8");
        double t8 = time_gpu_ms(11, [&](id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:p8];
            [enc setBuffer:bhq offset:0 atIndex:0]; [enc setBuffer:bhsc offset:0 atIndex:1];
            [enc setBuffer:bxh offset:0 atIndex:2]; [enc setBuffer:byh offset:0 atIndex:3];
            [enc setBytes:&mah length:sizeof(mah) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((NRT_H + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        double wb8 = double(ROWS_H) * double(NB) * 34.0;
        std::printf("  %-30s M=8: %6.3f ms  (%6.1f GB/s | %5.1f MB)\n",
                    "df2_mma8 Q8_0 [106240x2560]", t8, (wb8 / 1e9) / (t8 / 1000.0), wb8 / 1e6);
    }

    // 4. mHC (gr_norm + gr_down + gr_up) x97 per token! Measure BF16 vs Q8_0 at M=1 and M=7
    {
        const uint32_t HC = 4, HCLR = 320, NIN = HC * N;
        const size_t dn_q8_b  = HCLR * ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), NIN);
        const size_t dn_bf_b  = HCLR * ggml_row_bytes(static_cast<uint32_t>(GgmlType::BF16), NIN);
        const size_t inj_bf_b = HC   * ggml_row_bytes(static_cast<uint32_t>(GgmlType::BF16), NIN);
        const size_t up_q8_b  = NIN  * ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), HCLR);
        const size_t up_bf_b  = NIN  * ggml_row_bytes(static_cast<uint32_t>(GgmlType::BF16), HCLR);

        id<MTLBuffer> b_R    = ctx.alloc_shared(8 * NIN * 4);
        id<MTLBuffer> b_bo   = ctx.alloc_shared(8 * N * 4);
        id<MTLBuffer> b_inj  = ctx.alloc_shared(8 * HC * 4);
        id<MTLBuffer> b_wn   = ctx.alloc_shared(NIN * 4);
        id<MTLBuffer> b_xn   = ctx.alloc_shared(8 * NIN * 4);
        id<MTLBuffer> b_xnh  = ctx.alloc_shared(8 * NIN * 2);
        id<MTLBuffer> b_lo   = ctx.alloc_shared(8 * HCLR * 4);
        id<MTLBuffer> b_out  = ctx.alloc_shared(8 * N * 4);
        id<MTLBuffer> b_dnq  = ctx.alloc_shared(dn_q8_b);
        id<MTLBuffer> b_dnb  = ctx.alloc_shared(dn_bf_b);
        id<MTLBuffer> b_injb = ctx.alloc_shared(inj_bf_b);
        id<MTLBuffer> b_upq  = ctx.alloc_shared(up_q8_b);
        id<MTLBuffer> b_upb  = ctx.alloc_shared(up_bf_b);

        for (const uint32_t m : {1u, 7u}) {
            FnxGrArgs ga{N, HC, HCLR, m, 1u, 1e-6f, 1u, 0u};
            const char* nt_tag = (m == 1u) ? "1_" : "8_";
            id<MTLComputePipelineState> p_gn = ctx.pipeline("flashnext", "fnx_gr_norm");
            id<MTLComputePipelineState> p_dq = ctx.pipeline("flashnext", std::string("fnx_gr_down") + nt_tag + "q8");
            id<MTLComputePipelineState> p_db = ctx.pipeline("flashnext", std::string("fnx_gr_down") + nt_tag + "bf16");
            id<MTLComputePipelineState> p_uq = ctx.pipeline("flashnext", std::string("fnx_gr_up") + nt_tag + "q8");
            id<MTLComputePipelineState> p_ub = ctx.pipeline("flashnext", std::string("fnx_gr_up") + nt_tag + "bf16");
            const NSUInteger dn_gx = (m == 1u) ? ((HCLR + HC + 1u) / 2u) : ((HCLR + HC + 7u) / 8u);

            double t_gn = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_gn];
                [enc setBuffer:b_R offset:0 atIndex:0]; [enc setBuffer:b_bo offset:0 atIndex:1];
                [enc setBuffer:b_inj offset:0 atIndex:2]; [enc setBuffer:b_wn offset:0 atIndex:3];
                [enc setBuffer:b_xn offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc setBuffer:b_xnh offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(HC, m, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            double t_dq = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_dq];
                [enc setBuffer:b_dnq offset:0 atIndex:0]; [enc setBuffer:b_injb offset:0 atIndex:1];
                [enc setBuffer:(m == 1u ? b_xn : b_xnh) offset:0 atIndex:2]; [enc setBuffer:b_lo offset:0 atIndex:3];
                [enc setBuffer:b_inj offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(dn_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(m == 1u ? 64 : 256, 1, 1)];
            });
            double t_db = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_db];
                [enc setBuffer:b_dnb offset:0 atIndex:0]; [enc setBuffer:b_injb offset:0 atIndex:1];
                [enc setBuffer:(m == 1u ? b_xn : b_xnh) offset:0 atIndex:2]; [enc setBuffer:b_lo offset:0 atIndex:3];
                [enc setBuffer:b_inj offset:0 atIndex:4]; [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(dn_gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(m == 1u ? 64 : 256, 1, 1)];
            });
            double t_uq = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_uq];
                [enc setBuffer:b_upq offset:0 atIndex:0]; [enc setBuffer:b_lo offset:0 atIndex:1];
                [enc setBuffer:b_xn offset:0 atIndex:2]; [enc setBuffer:b_out offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(m == 1u ? 128 : 256, 1, 1)];
            });
            double t_ub = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:p_ub];
                [enc setBuffer:b_upb offset:0 atIndex:0]; [enc setBuffer:b_lo offset:0 atIndex:1];
                [enc setBuffer:b_xn offset:0 atIndex:2]; [enc setBuffer:b_out offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(m == 1u ? 128 : 256, 1, 1)];
            });
            std::printf("  mHC M=%u: gr_norm=%.3f | dn_q8=%.3f (%.0f GB/s) dn_bf16=%.3f (%.0f GB/s) | up_q8=%.3f (%.0f GB/s) up_bf16=%.3f (%.0f GB/s) | x97 Q8=%.1f BF16=%.1f ms\n",
                        m, t_gn,
                        t_dq, (double(dn_q8_b + inj_bf_b) / 1e9) / (t_dq / 1000.0),
                        t_db, (double(dn_bf_b + inj_bf_b) / 1e9) / (t_db / 1000.0),
                        t_uq, (double(up_q8_b) / 1e9) / (t_uq / 1000.0),
                        t_ub, (double(up_bf_b) / 1e9) / (t_ub / 1000.0),
                        97.0 * (t_gn + t_dq + t_uq),
                        97.0 * (t_gn + t_db + t_ub));
        }
    }

    // 5. GDN recurrence (x36 per token!) + QSA sparse attention (x12 per token!)
    {
        const uint32_t HK = 16, HV = 48, S = 128, CONV = (2 * HK + HV) * S;
        id<MTLBuffer> bs   = ctx.alloc_shared(size_t(HV) * S * S * 4);
        id<MTLBuffer> bh0  = ctx.alloc_shared(size_t(CONV) * 3 * 4);
        id<MTLBuffer> bh1  = ctx.alloc_shared(size_t(CONV) * 3 * 4);
        id<MTLBuffer> bqkv = ctx.alloc_shared(8u * CONV * 4);
        id<MTLBuffer> bal  = ctx.alloc_shared(8u * HV * 4);
        id<MTLBuffer> bbe  = ctx.alloc_shared(8u * HV * 4);
        id<MTLBuffer> bz   = ctx.alloc_shared(8u * HV * S * 4);
        id<MTLBuffer> bcw  = ctx.alloc_shared(size_t(CONV) * 4 * 4);
        id<MTLBuffer> bdt  = ctx.alloc_shared(HV * 4);
        id<MTLBuffer> bsa  = ctx.alloc_shared(HV * 4);
        id<MTLBuffer> bsn  = ctx.alloc_shared(S * 4);
        id<MTLBuffer> by   = ctx.alloc_shared(8u * HV * S * 4);
        for (const uint32_t m : {1u, 7u}) {
            FnxGdnArgs ga{HK, HV, CONV, (m == 1u ? 1u : 0u), 1e-6f, 0u};
            id<MTLComputePipelineState> pg = ctx.pipeline_u32_constants(
                "flashnext", "fnx_gdn_step", "b_gdn#t" + std::to_string(m), {{0u, m}});
            double tg = time_gpu_ms(15, [&](id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pg];
                [enc setBuffer:bs offset:0 atIndex:0];  [enc setBuffer:bh0 offset:0 atIndex:1];
                [enc setBuffer:bqkv offset:0 atIndex:2]; [enc setBuffer:bal offset:0 atIndex:3];
                [enc setBuffer:bbe offset:0 atIndex:4];  [enc setBuffer:bz offset:0 atIndex:5];
                [enc setBuffer:bcw offset:0 atIndex:6];  [enc setBuffer:bdt offset:0 atIndex:7];
                [enc setBuffer:bsa offset:0 atIndex:8];  [enc setBuffer:bsn offset:0 atIndex:9];
                [enc setBuffer:by offset:0 atIndex:10];  [enc setBytes:&ga length:sizeof(ga) atIndex:11];
                [enc setBuffer:bh1 offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            });
            std::printf("  fnx_gdn_step M=%u: %.3f ms  (x36 = %5.1f ms)\n", m, tg, 36.0 * tg);
        }
    }
    std::printf("=== End Micro-Benchmark ===\n");
}

bool test_q4k_q5k_moe_and_shexp_parity(MetalContext& ctx) {
    // Verify coalesced fnx_shexp_gu1_q8_0, Q4_K/Q5_K MoE half2 decode (M=1 & M=4), and Metal 4 superblock-hoisted
    // Q4_K/Q5_K MoE prefill (kMoeH16=true, covering both small ne=1..2 and MPP ne=20!) against exact CPU FP32 reference.
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.08f, 0.08f);
    const uint32_t N = 512, NFF = 256;

    // 1. Coalesced fnx_shexp_gu1_q8_0 + F32 w_sg
    {
        struct FnxShexpGuArgs { uint32_t n_embd, n_ff, gu_row, sg_type; };
        const size_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q8_0), N);
        std::vector<uint8_t> wg(NFF * rb), wu(NFF * rb);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q8_0), wg.data(), NFF, N, rng);
        fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q8_0), wu.data(), NFF, N, rng);
        std::vector<float> wsg(N), x(N);
        for (auto& v : wsg) v = xdist(rng);
        for (auto& v : x) v = xdist(rng);

        std::vector<float> ref_h(NFF, 0.0f), rtmp(N);
        for (uint32_t r = 0; r < NFF; ++r) {
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q8_0), wg.data() + r * rb, rtmp.data(), N);
            double dg = 0.0; for (uint32_t k = 0; k < N; ++k) dg += double(rtmp[k]) * x[k];
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q8_0), wu.data() + r * rb, rtmp.data(), N);
            double du = 0.0; for (uint32_t k = 0; k < N; ++k) du += double(rtmp[k]) * x[k];
            ref_h[r] = float((dg / (1.0 + std::exp(-dg))) * du);
        }
        double ref_sg = 0.0; for (uint32_t k = 0; k < N; ++k) ref_sg += double(wsg[k]) * x[k];

        id<MTLBuffer> bwg = ctx.alloc_shared_copy(wg.data(), wg.size());
        id<MTLBuffer> bwu = ctx.alloc_shared_copy(wu.data(), wu.size());
        id<MTLBuffer> bsg = ctx.alloc_shared_copy(wsg.data(), wsg.size() * 4);
        id<MTLBuffer> bx  = ctx.alloc_shared_copy(x.data(), x.size() * 4);
        id<MTLBuffer> bh  = ctx.alloc_shared(NFF * 4);
        id<MTLBuffer> bo  = ctx.alloc_shared(16);
        FnxShexpGuArgs sa{N, NFF, static_cast<uint32_t>(rb), 0u};
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipeline("flashnext", "fnx_shexp_gu1_q8_0")];
        [enc setBuffer:bwg offset:0 atIndex:0]; [enc setBuffer:bwu offset:0 atIndex:1];
        [enc setBuffer:bsg offset:0 atIndex:2]; [enc setBuffer:bx  offset:0 atIndex:3];
        [enc setBuffer:bh  offset:0 atIndex:4]; [enc setBuffer:bo  offset:0 atIndex:5];
        [enc setBytes:&sa length:sizeof(sa) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NFF + 7u) / 8u + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "shexp_gu1_q8_0");

        const float* gh = reinterpret_cast<const float*>([bh contents]);
        const float gsg = reinterpret_cast<const float*>([bo contents])[0];
        float me = 0.0f, mm = 1e-5f;
        for (uint32_t r = 0; r < NFF; ++r) { me = std::max(me, std::fabs(gh[r] - ref_h[r])); mm = std::max(mm, std::fabs(ref_h[r])); }
        if (me / mm > 2e-3f || std::fabs(gsg - float(ref_sg)) / std::max(1e-4f, std::fabs(float(ref_sg))) > 1e-4f) {
            std::fprintf(stderr, "FAIL fnx_shexp_gu1_q8_0: rel=%.6g sg_err=%.6g\n", me / mm, std::fabs(gsg - float(ref_sg)));
            return false;
        }
    }

    // 2. Q4_K GU + Q5_K Down MoE decode (M=1 & M=4 with ne=1,2,3) & Metal 4 superblock-hoisted kMoeH16 prefill (M=24)
    const uint32_t NEXP = 4;
    const size_t gu_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q4_K), N);
    const size_t dn_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), NFF);
    const size_t gu_st = NFF * gu_rb, dn_st = N * dn_rb;
    const size_t gate_tot = NEXP * gu_st, up_tot = NEXP * gu_st, dn_tot = NEXP * dn_st;
    id<MTLBuffer> bw = ctx.alloc_shared(gate_tot + up_tot + dn_tot);
    uint8_t* wp = reinterpret_cast<uint8_t*>([bw contents]);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q4_K), wp,                   NEXP * NFF, N,   rng);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q4_K), wp + gate_tot,        NEXP * NFF, N,   rng);
    fill_valid_ggml_blocks(static_cast<uint32_t>(GgmlType::Q5_K), wp + gate_tot + up_tot, NEXP * N, NFF, rng);

    // Pre-dequantize all 4 experts on CPU for reference
    std::vector<float> ref_g(NEXP * NFF * N), ref_u(NEXP * NFF * N), ref_d(NEXP * N * NFF);
    for (uint32_t e = 0; e < NEXP; ++e) {
        for (uint32_t r = 0; r < NFF; ++r) {
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q4_K), wp + e * gu_st + r * gu_rb, &ref_g[(e * NFF + r) * N], N);
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q4_K), wp + gate_tot + e * gu_st + r * gu_rb, &ref_u[(e * NFF + r) * N], N);
        }
        for (uint32_t r = 0; r < N; ++r) {
            gguf_dequantize_row_to_f32(static_cast<uint32_t>(GgmlType::Q5_K), wp + gate_tot + up_tot + e * dn_st + r * dn_rb, &ref_d[(e * N + r) * NFF], NFF);
        }
    }

    auto cpu_moe_entry = [&](uint32_t e, const float* xp, float ew, float* out_h, float* out_ye) {
        for (uint32_t r = 0; r < NFF; ++r) {
            double dg = 0.0, du = 0.0;
            const float* gr = &ref_g[(e * NFF + r) * N];
            const float* ur = &ref_u[(e * NFF + r) * N];
            for (uint32_t k = 0; k < N; ++k) { dg += double(gr[k]) * xp[k]; du += double(ur[k]) * xp[k]; }
            out_h[r] = float((dg / (1.0 + std::exp(-dg))) * du);
        }
        for (uint32_t r = 0; r < N; ++r) {
            double dd = 0.0;
            const float* dr = &ref_d[(e * N + r) * NFF];
            for (uint32_t k = 0; k < NFF; ++k) dd += double(dr[k]) * out_h[k];
            out_ye[r] = ew * float(dd);
        }
    };

    // 2A. Decode M=4 (groups: e=0 ne=3, e=1 ne=2, e=2 ne=1, e=3 ne=2 -> covers ne=1,2,3!)
    {
        const uint32_t NTOK = 4, TOPK = 2, NENT = NTOK * TOPK;
        std::vector<float> x(NTOK * N);
        for (auto& v : x) v = xdist(rng);
        std::vector<int32_t> plan(768, 0);
        // Decode plan offsets: P_NG=0, P_GEXP=16, P_GSTART=144, P_ETOK=276, P_EW=404
        const uint32_t gexp[4] = {0, 1, 2, 3};
        const int gstart[5] = {0, 3, 5, 6, 8};
        const int etok[8] = {0, 1, 2, 0, 3, 1, 2, 3};
        const float ew[8] = {0.4f, 0.6f, 0.5f, 0.6f, 0.3f, 0.4f, 0.5f, 0.7f};
        plan[0] = 4;
        for (int g = 0; g < 4; ++g) plan[16 + g] = int(gexp[g]);
        for (int g = 0; g <= 4; ++g) plan[144 + g] = gstart[g];
        for (int i = 0; i < 8; ++i) {
            plan[276 + i] = etok[i];
            int bits = 0; std::memcpy(&bits, &ew[i], 4);
            plan[404 + i] = bits;
        }
        std::vector<float> ref_h(NENT * NFF), ref_ye(NENT * N);
        for (int g = 0; g < 4; ++g) {
            for (int c = gstart[g]; c < gstart[g + 1]; ++c) {
                cpu_moe_entry(gexp[g], &x[etok[c] * N], ew[c], &ref_h[c * NFF], &ref_ye[c * N]);
            }
        }
        id<MTLBuffer> bx = ctx.alloc_shared_copy(x.data(), x.size() * 4);
        id<MTLBuffer> bp = ctx.alloc_shared_copy(plan.data(), plan.size() * 4);
        id<MTLBuffer> bh = ctx.alloc_shared(NENT * NFF * 4);
        id<MTLBuffer> by = ctx.alloc_shared(NENT * N * 4);
        FnxMoeArgs ma{0ull, gate_tot, gate_tot + up_tot, gu_st, dn_st, uint32_t(gu_rb), uint32_t(dn_rb),
                      N, NFF, NTOK, TOPK, NEXP, (NFF + 15u) / 16u, (N + 31u) / 32u, 4u, 1e-6f};
        id<MTLComputePipelineState> p_gu = ctx.pipeline_u32_constants("flashnext", "fnx_moe_gu_q4_k", "fnx_moe_gu_q4_k#a0", {}, {{1u, false}});
        id<MTLComputePipelineState> p_dn = ctx.pipeline_u32_constants("flashnext", "fnx_moe_down_q5_k", "fnx_moe_down_q5_k#a0", {}, {{1u, false}});
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "moe_k_h2_m4");

        const float* gy = reinterpret_cast<const float*>([by contents]);
        float me = 0.0f, mm = 1e-5f;
        for (size_t i = 0; i < ref_ye.size(); ++i) { me = std::max(me, std::fabs(gy[i] - ref_ye[i])); mm = std::max(mm, std::fabs(ref_ye[i])); }
        if (!std::isfinite(me / mm) || me / mm > 3e-3f) {
            std::fprintf(stderr, "FAIL Q4_K/Q5_K MoE decode (M=4): max_err=%.6g rel=%.6g\n", me, me / mm);
            return false;
        }
    }

    // 2B. Metal 4 superblock-hoisted Q4_K/Q5_K MoE prefill with kMoeH16=true (covers small ne=1,2 AND MPP ne=20!)
    const char* no_m4 = std::getenv("RAWMETAL_FNX_NO_M4");
    bool m4_ok = (!no_m4 || std::atoi(no_m4) == 0) &&
                 ctx.load_library_metal4("fnx_m4", std::string(RAWMETAL_SHADER_DIR) + "/flashnext_m4.metal", true);
    if (m4_ok) {
        const uint32_t NTOK = 24, TOPK = 1, NENT = 24;
        std::vector<float> x(NTOK * N);
        std::vector<uint16_t> xh(NTOK * N);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = xdist(rng);
            __fp16 h = static_cast<__fp16>(x[i]);
            std::memcpy(&xh[i], &h, 2);
        }
        // PF plan offsets: PF_NG=0, PF_GEXP=16, PF_GSTART=528, PF_ETOK=1044, PF_EW=33812
        std::vector<int32_t> plan(36000, 0);
        const uint32_t gexp[4] = {0, 1, 2, 3};
        const int gstart[5] = {0, 20, 21, 23, 24}; // ne = 20 (MPP has_hi!), 1 (small), 2 (small), 1 (small)
        plan[0] = 4;
        for (int g = 0; g < 4; ++g) plan[16 + g] = int(gexp[g]);
        for (int g = 0; g <= 4; ++g) plan[528 + g] = gstart[g];
        std::vector<float> ref_h(NENT * NFF), ref_ye(NENT * N);
        for (int g = 0; g < 4; ++g) {
            for (int c = gstart[g]; c < gstart[g + 1]; ++c) {
                plan[1044 + c] = c;
                float ew = 0.25f + 0.02f * float(c);
                int bits = 0; std::memcpy(&bits, &ew, 4);
                plan[33812 + c] = bits;
                cpu_moe_entry(gexp[g], &x[c * N], ew, &ref_h[c * NFF], &ref_ye[c * N]);
            }
        }
        id<MTLBuffer> bxh = ctx.alloc_shared_copy(xh.data(), xh.size() * 2);
        id<MTLBuffer> bp  = ctx.alloc_shared_copy(plan.data(), plan.size() * 4);
        id<MTLBuffer> bh  = ctx.alloc_shared(NENT * NFF * 2); // FP16 moe_h!
        id<MTLBuffer> by  = ctx.alloc_shared(NENT * N * 4);
        FnxMoeArgs ma{0ull, gate_tot, gate_tot + up_tot, gu_st, dn_st, uint32_t(gu_rb), uint32_t(dn_rb),
                      N, NFF, NTOK, TOPK, NEXP, (NFF + 31u) / 32u, (N + 63u) / 64u, 4u, 1e-6f};
        id<MTLComputePipelineState> p_gu = ctx.pipeline_u32_constants("fnx_m4", "fnx_m4_moe_gu_pf_q4_k", "fnx_m4_moe_gu_pf_q4_k#a0#h16", {}, {{1u, false}, {2u, true}});
        id<MTLComputePipelineState> p_dn = ctx.pipeline_u32_constants("fnx_m4", "fnx_m4_moe_down_pf_q5_k", "fnx_m4_moe_down_pf_q5_k#a0#h16", {}, {{1u, false}, {2u, true}});
        id<MTLCommandBuffer> cb = ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:p_gu];
        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bxh offset:0 atIndex:1];
        [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bp  offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_gu, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:p_dn];
        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
        [enc setBytes:&ma length:sizeof(ma) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ma.gx_dn, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        ctx.commit_and_wait(cb, "m4_moe_pf_k_h16");

        const float* gy = reinterpret_cast<const float*>([by contents]);
        float me = 0.0f, mm = 1e-5f;
        for (size_t i = 0; i < ref_ye.size(); ++i) { me = std::max(me, std::fabs(gy[i] - ref_ye[i])); mm = std::max(mm, std::fabs(ref_ye[i])); }
        if (!std::isfinite(me / mm) || me / mm > 4e-3f) {
            std::fprintf(stderr, "FAIL Metal 4 Q4_K/Q5_K MoE prefill (kMoeH16=true): max_err=%.6g rel=%.6g\n", me, me / mm);
            return false;
        }
    }

    std::printf("[PASS] Coalesced shexp_gu1_q8_0 + Q4_K/Q5_K MoE decode (M=4) & Metal 4 kMoeH16 prefill (%s) match CPU\n",
                m4_ok ? "M4 verified" : "M4 skipped");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
    }
    @autoreleasepool {
        MetalContext ctx;
        const std::string shader_path = std::string(RAWMETAL_SHADER_DIR) + "/flashnext.metal";
        ctx.load_shader_file("flashnext", shader_path);
        std::printf("[PASS] Compiled shaders/flashnext.metal cleanly on %s\n", ctx.device_name().c_str());

        if (!test_all_gemv_quant_formats(ctx)) return 1;
        if (!test_moe_pipeline_and_arena(ctx)) return 1;
        if (!test_q4k_q5k_moe_and_shexp_parity(ctx)) return 1;
        if (!test_ple_block_parity(ctx)) return 1;
        if (!test_mhc_parity(ctx)) return 1;
        if (!test_gdn_step_parity(ctx)) return 1;
        if (!test_qsa_parity(ctx)) return 1;
        if (!test_argmax_and_tap_parity(ctx)) return 1;
        if (!test_dflash2_kernels_and_ngram(ctx)) return 1;

        std::printf("ALL FLASHNEXT KERNEL TESTS PASSED!\n");
        if (do_bench) run_kernel_microbench(ctx);
        return 0;
    }
}
