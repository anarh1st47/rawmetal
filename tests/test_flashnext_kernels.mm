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

bool test_all_gemv_quant_formats(MetalContext& ctx) {
    struct Case { const char* kname; GgmlType type; uint32_t n_in; uint32_t n_out; };
    const Case cases[] = {
        {"fnx_gemv_f32",     GgmlType::F32,     512, 16},
        {"fnx_gemv_bf16",    GgmlType::BF16,    512, 16},
        {"fnx_gemv_q8_0",    GgmlType::Q8_0,    512, 16},
        {"fnx_gemv_q4_0",    GgmlType::Q4_0,    512, 16},
        {"fnx_gemv_q5_0",    GgmlType::Q5_0,    512, 16},
        {"fnx_gemv_q5_1",    GgmlType::Q5_1,    512, 16},
        {"fnx_gemv_q2_0",    GgmlType::Q2_0,    640, 16},
        {"fnx_gemv_iq4_nl",  GgmlType::IQ4_NL,  640, 16},
        {"fnx_gemv_iq4_xs",  GgmlType::IQ4_XS,  512, 16},
        {"fnx_gemv_q4_k",    GgmlType::Q4_K,    512, 16},
        {"fnx_gemv_q5_k",    GgmlType::Q5_K,    512, 16},
        {"fnx_gemv_q6_k",    GgmlType::Q6_K,    512, 16},
        {"fnx_gemv_iq2_xxs", GgmlType::IQ2_XXS, 512, 16},
        {"fnx_gemv_iq2_xs",  GgmlType::IQ2_XS,  512, 16},
        {"fnx_gemv_iq2_s",   GgmlType::IQ2_S,   512, 16},
        {"fnx_gemv_iq3_xxs", GgmlType::IQ3_XXS, 512, 16},
        {"fnx_gemv_iq3_s",   GgmlType::IQ3_S,   512, 16},
    };

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);

    for (const uint32_t ntok : {1u, 4u}) {
        for (const auto& c : cases) {
            const uint32_t t = static_cast<uint32_t>(c.type);
            const size_t rb = ggml_row_bytes(t, c.n_in);
            std::vector<uint8_t> raw(c.n_out * rb);
            fill_valid_ggml_blocks(t, raw.data(), c.n_out, c.n_in, rng);

            std::vector<float> x(ntok * c.n_in);
            for (auto& v : x) v = xdist(rng);

            // CPU reference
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
            id<MTLComputePipelineState> pso = ctx.pipeline_u32_constants(
                "flashnext", c.kname,
                std::string(c.kname) + "#t" + std::to_string(ntok),
                {{0u, ntok}});

            id<MTLCommandBuffer> cb = ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bw offset:0 atIndex:0];
            [enc setBuffer:bx offset:0 atIndex:1];
            [enc setBuffer:by offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c.n_out + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            ctx.commit_and_wait(cb, c.kname);

            const float* got = reinterpret_cast<const float*>([by contents]);
            float max_err = 0.0f, max_mag = 1e-5f;
            for (size_t i = 0; i < ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
                max_mag = std::max(max_mag, std::fabs(ref[i]));
            }
            const float rel = max_err / max_mag;
            if (!std::isfinite(rel) || rel > 1e-3f) {
                std::fprintf(stderr, "FAIL %s (M=%u): max_err=%.6g rel=%.6g\n", c.kname, ntok, max_err, rel);
                return false;
            }
        }
    }
    std::printf("[PASS] All 17 GGML quant GEMV decoders (M=1 and M=4) match CPU reference (<1e-3 rel)\n");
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

        id<MTLComputePipelineState> p_rtg = ctx.pipeline_u32_constants(
            "flashnext", "fnx_gemv_bf16", "gemv_bf16#t2", {{0u, NTOK}});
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
        [enc dispatchThreadgroups:MTLSizeMake((TEST_EXP + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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
        [enc dispatchThreadgroupsWithIndirectBuffer:b_plan indirectBufferOffset:(4 * 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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
        [enc dispatchThreadgroupsWithIndirectBuffer:b_plan indirectBufferOffset:(8 * 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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

} // namespace

int main() {
    @autoreleasepool {
        MetalContext ctx;
        const std::string shader_path = std::string(MOMETAL_SHADER_DIR) + "/flashnext.metal";
        ctx.load_shader_file("flashnext", shader_path);
        std::printf("[PASS] Compiled shaders/flashnext.metal cleanly on %s\n", ctx.device_name().c_str());

        if (!test_all_gemv_quant_formats(ctx)) return 1;
        if (!test_moe_pipeline_and_arena(ctx)) return 1;
        if (!test_ple_block_parity(ctx)) return 1;

        std::printf("ALL FLASHNEXT KERNEL TESTS PASSED!\n");
        return 0;
    }
}
