// Wave 0 GPU Metal Kernel Regression Test Suite
// Compiled directly to /tmp/test_wave0_gpu linking Metal & Foundation.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_include.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg, ...)                                                          \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "  [FAIL] %s:%d: " msg "\n", __FILE__, __LINE__,      \
                         ##__VA_ARGS__);                                               \
            return false;                                                              \
        }                                                                              \
    } while (0)

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

std::string read_text_file(const std::string& path) {
    try {
        return mi::read_metal_source_with_includes(path);
    } catch (...) {
        return {};
    }
}

// Compile a .metal source file from disk under MTLMathModeRelaxed (matching src/metal_ctx.mm).
id<MTLLibrary> compile_metal_file(id<MTLDevice> dev, const std::string& path, bool use_m31,
                                  double& out_ms, std::string& out_err) {
    const std::string src = read_text_file(path);
    if (src.empty()) {
        out_err = "Failed to read file: " + path;
        return nil;
    }
    NSString* ns_src = [[NSString alloc] initWithBytes:src.data()
                                                length:src.size()
                                              encoding:NSUTF8StringEncoding];
    if (!ns_src) {
        out_err = "Invalid UTF-8 in: " + path;
        return nil;
    }

    MTLCompileOptions* opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeRelaxed;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
    if (use_m31) {
        if (@available(macOS 14.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        } else {
            opts.languageVersion = MTLLanguageVersion3_0;
        }
    } else {
        opts.languageVersion = MTLLanguageVersion3_0;
    }

    auto t0 = std::chrono::steady_clock::now();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:ns_src options:opts error:&err];
    out_ms = elapsed_ms(t0);
    if (!lib) {
        out_err = err ? std::string([[err localizedDescription] UTF8String]) : "unknown compile error";
        return nil;
    }
    return lib;
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name,
                                     MTLFunctionConstantValues* fcv = nil) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    NSError* err = nil;
    id<MTLFunction> fn = nil;
    if (fcv != nil) {
        fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    } else {
        fn = [lib newFunctionWithName:name];
    }
    if ((!fn || fn.functionConstantsDictionary.count > 0) && fcv == nil) {
        MTLFunctionConstantValues* empty = [MTLFunctionConstantValues new];
        fn = [lib newFunctionWithName:name constantValues:empty error:&err];
    }
    if (!fn) {
        std::fprintf(stderr, "  [FAIL] Function '%s' not found: %s\n", fn_name,
                     err ? [[err localizedDescription] UTF8String] : "nil");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "  [FAIL] PSO '%s' failed: %s\n", fn_name,
                     err ? [[err localizedDescription] UTF8String] : "nil");
        return nil;
    }
    return pso;
}

// Metal ABI mirror structs
struct QmmParams {
    uint32_t M, N, K, add_residual;
};

struct ArgmaxOut {
    uint32_t idx;
    float val;
};

struct BitScreenParams {
    uint32_t V, B, n_extra, R;
};

struct GdnRecParams {
    uint32_t M, Hk, Hv, Dk, Dv, C;
};

struct FullAttnParams {
    uint32_t M, Hq, Hkv, D, rotary_dim, pos, kv_len;
    float rope_theta, eps, scale;
    uint32_t num_splits;
    int32_t rope_offset;
    uint32_t win_sink, win_recent;
};

struct QuestParams {
    uint32_t kv_len, Hq, Hkv, M, start_page, end_page, total_pages;
    uint32_t sink_pages, recent_start_page, budget_pages, max_active_pages, score_stride;
};

struct DFlashCaptureParams {
    uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off;
};

struct GpuCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib_common = nil;
    id<MTLLibrary> lib_qwen38 = nil;
    id<MTLLibrary> lib_dflash = nil;
    id<MTLLibrary> lib_vision = nil;
    id<MTLLibrary> lib_inkling2 = nil;
    std::string shader_dir;
};

// Helper: pack a synthetic Q4_AFFINE_G64 matrix [N, K] with both small scales (0.002) and huge scales
// (80.0 -> 1024 * 80 = 81920 > 65504 FP16 max, which exploded under the old `-1024.0h*sc_h` bias fold!).
struct Q4HostMat {
    uint32_t N, K, KW, KG;
    std::vector<uint32_t> W; // [N * KW]
    std::vector<uint16_t> S; // bf16 [N * KG]
    std::vector<uint16_t> B; // bf16 [N * KG]
    std::vector<double>   W_f64; // exact dequantized [N * K]
};

Q4HostMat make_q4_mat(uint32_t N, uint32_t K, uint64_t seed, bool include_huge_scales) {
    Q4HostMat m{};
    m.N = N; m.K = K;
    m.KW = (K + 7u) >> 3;
    m.KG = (K + 63u) >> 6;
    m.W.assign(static_cast<size_t>(N) * m.KW, 0u);
    m.S.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.B.assign(static_cast<size_t>(N) * m.KG, 0u);
    m.W_f64.assign(static_cast<size_t>(N) * K, 0.0);

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> qdist(0u, 15u);
    std::uniform_real_distribution<float> bdist(-1.0f, 1.0f);

    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < m.KG; ++g) {
            // Alternate between tiny scale (exposes mantissa loss under old -1024*sc_h)
            // and huge scale 80.0 (1024*80 > 65504 -> INF/NaN under old -1024*sc_h!).
            float sc = 0.0f;
            float bi = 0.0f;
            if (include_huge_scales && (g == m.KG - 1u) && (n % 4u == 0u)) {
                sc = 80.0f;
                bi = -600.0f; // centered around 0 for q in 0..15 -> W in [-600, +600]
            } else if (g % 2u == 0u) {
                sc = 0.002f + 0.001f * (n % 5u);
                bi = -7.5f * sc + 0.0005f * bdist(rng);
            } else {
                sc = 0.15f + 0.05f * (n % 3u);
                bi = -7.5f * sc + 0.05f * bdist(rng);
            }
            const uint16_t sb = f32_to_bf16(sc);
            const uint16_t bb = f32_to_bf16(bi);
            m.S[static_cast<size_t>(n) * m.KG + g] = sb;
            m.B[static_cast<size_t>(n) * m.KG + g] = bb;
            const double sd = static_cast<double>(bf16_to_f32(sb));
            const double bd = static_cast<double>(bf16_to_f32(bb));

            for (uint32_t local = 0; local < 64u && g * 64u + local < K; ++local) {
                const uint32_t k = g * 64u + local;
                const uint32_t q = qdist(rng);
                const uint32_t wi = k >> 3;
                const uint32_t sh = (k & 7u) * 4u;
                m.W[static_cast<size_t>(n) * m.KW + wi] |= (q << sh);
                m.W_f64[static_cast<size_t>(n) * K + k] = static_cast<double>(q) * sd + bd;
            }
        }
    }
    return m;
}

// ============================================================================
// 1. Runtime Compilation of All 5 .metal Files under MTLMathModeRelaxed
// ============================================================================

bool test_compile_all_shaders(GpuCtx& g) {
    const bool has_apple9 = [g.dev supportsFamily:MTLGPUFamilyApple9];
    struct Target { const char* name; bool use_m31; };
    const Target targets[] = {
        {"common.metal",       false},
        {"ane_mlp.metal",      false},
        {"unified_attn.metal", false},
        {"qwen38.metal",       false},
        {"dflash.metal",       false},
        {"vision.metal",       false},
        {"vision.metal",       true},
        {"inkling2.metal",     false},
    };
    id<MTLLibrary> libs[8] = {nil, nil, nil, nil, nil, nil, nil, nil};
    for (int i = 0; i < 8; ++i) {
        const auto& t = targets[i];
        if (t.use_m31 && !has_apple9) continue;
        double ms = 0.0;
        std::string err;
        const std::string full = g.shader_dir + "/" + t.name;
        id<MTLLibrary> lib = compile_metal_file(g.dev, full, t.use_m31, ms, err);
        std::printf("    compile %-18s (%s, MTLMathModeRelaxed): %s (%.1f ms)\n",
                    t.name, t.use_m31 ? "m3.1" : "m3.0", lib ? "OK" : "FAIL", ms);
        CHECK(lib != nil, "shader %s (%s) failed to compile: %s",
              t.name, t.use_m31 ? "m3.1" : "m3.0", err.c_str());
        libs[i] = lib;
    }
    g.lib_common   = libs[0];
    g.lib_qwen38   = libs[3];
    g.lib_dflash   = libs[4];
    g.lib_vision   = has_apple9 ? libs[6] : libs[5];
    g.lib_inkling2 = libs[7];
    return true;
}

// ============================================================================
// 2. Exact FP64-Referenced Q4 `-1024.0h*sc_h` Bias Fix Test (3 Kernels)
// ============================================================================

bool test_q4_bias_fix_fp64(GpuCtx& g) {
    constexpr uint32_t M = 64u;
    constexpr uint32_t N = 128u;
    constexpr uint32_t K = 256u;

    // Input X [M, K] in FP16; keep last K-group small (~0.001) so even sc_h=80.0 (W~600) stays cleanly in FP16 range
    std::mt19937_64 rng(202601);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<uint16_t> X_h(M * K);
    std::vector<double> X_f64(M * K);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            float scale_x = (k >= K - 64u) ? 0.0015f : 0.25f;
            float xv = xdist(rng) * scale_x;
            uint16_t xh = f32_to_f16(xv);
            X_h[m * K + k] = xh;
            X_f64[m * K + k] = static_cast<double>(f16_to_f32(xh));
        }
    }

    Q4HostMat W1 = make_q4_mat(N, K, 101, /*include_huge_scales=*/true);
    Q4HostMat W2 = make_q4_mat(N, K, 202, /*include_huge_scales=*/true);

    // Exact FP64 references
    std::vector<double> Y1_ref(M * N, 0.0);
    std::vector<double> Y2_ref(M * N, 0.0);
    std::vector<double> Swi_ref(M * N, 0.0);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double acc1 = 0.0, acc2 = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double x = X_f64[m * K + k];
                acc1 += x * W1.W_f64[n * K + k];
                acc2 += x * W2.W_f64[n * K + k];
            }
            Y1_ref[m * N + n] = acc1;
            Y2_ref[m * N + n] = acc2;
            double silu = acc1 / (1.0 + std::exp(-acc1));
            Swi_ref[m * N + n] = silu * acc2;
        }
    }

    auto mk_buf = [&](const void* data, size_t bytes) -> id<MTLBuffer> {
        id<MTLBuffer> b = [g.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (data) std::memcpy([b contents], data, bytes);
        else std::memset([b contents], 0, bytes);
        return b;
    };

    id<MTLBuffer> bW1 = mk_buf(W1.W.data(), W1.W.size() * 4);
    id<MTLBuffer> bS1 = mk_buf(W1.S.data(), W1.S.size() * 2);
    id<MTLBuffer> bB1 = mk_buf(W1.B.data(), W1.B.size() * 2);
    id<MTLBuffer> bW2 = mk_buf(W2.W.data(), W2.W.size() * 4);
    id<MTLBuffer> bS2 = mk_buf(W2.S.data(), W2.S.size() * 2);
    id<MTLBuffer> bB2 = mk_buf(W2.B.data(), W2.B.size() * 2);
    id<MTLBuffer> bX  = mk_buf(X_h.data(), X_h.size() * 2);
    id<MTLBuffer> bY_tiled = mk_buf(nullptr, M * N * sizeof(float));
    id<MTLBuffer> bY_swiglu = mk_buf(nullptr, M * N * sizeof(uint16_t));
    const uint32_t n_tiles = ceil_div(N, 64u);
    id<MTLBuffer> bParts = mk_buf(nullptr, M * n_tiles * sizeof(ArgmaxOut));

    id<MTLComputePipelineState> pso_tiled = make_pso(g.dev, g.lib_common, "qmm_q4_g64_tiled_f16x");
    id<MTLComputePipelineState> pso_swiglu = make_pso(g.dev, g.lib_common, "qmm_q4_g64_swiglu_f16x");
    id<MTLComputePipelineState> pso_lmmax = make_pso(g.dev, g.lib_common, "qmm_q4_g64_tiled_lmhead_max_f16x");
    CHECK(pso_tiled && pso_swiglu && pso_lmmax, "failed to create Q4 PSOs");

    QmmParams qp{M, N, K, 0u};
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // (a) qmm_q4_g64_tiled_f16x
    [enc setComputePipelineState:pso_tiled];
    [enc setBuffer:bW1 offset:0 atIndex:0];
    [enc setBuffer:bS1 offset:0 atIndex:1];
    [enc setBuffer:bB1 offset:0 atIndex:2];
    [enc setBuffer:bX  offset:0 atIndex:3];
    [enc setBuffer:bY_tiled offset:0 atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // (b) qmm_q4_g64_swiglu_f16x
    [enc setComputePipelineState:pso_swiglu];
    [enc setBuffer:bW1 offset:0 atIndex:0];
    [enc setBuffer:bS1 offset:0 atIndex:1];
    [enc setBuffer:bB1 offset:0 atIndex:2];
    [enc setBuffer:bW2 offset:0 atIndex:3];
    [enc setBuffer:bS2 offset:0 atIndex:4];
    [enc setBuffer:bB2 offset:0 atIndex:5];
    [enc setBuffer:bX  offset:0 atIndex:6];
    [enc setBuffer:bY_swiglu offset:0 atIndex:7];
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(N, 32u), ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // (c) qmm_q4_g64_tiled_lmhead_max_f16x
    [enc setComputePipelineState:pso_lmmax];
    [enc setBuffer:bW1 offset:0 atIndex:0];
    [enc setBuffer:bS1 offset:0 atIndex:1];
    [enc setBuffer:bB1 offset:0 atIndex:2];
    [enc setBuffer:bX  offset:0 atIndex:3];
    [enc setBuffer:bParts offset:0 atIndex:4];
    [enc setBytes:&qp length:sizeof(qp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(n_tiles, ceil_div(M, 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(!cb.error, "Q4 CB error: %s", [[cb.error localizedDescription] UTF8String]);

    // Check tiled_f16x relRMSE vs FP64
    const float* yt = static_cast<const float*>([bY_tiled contents]);
    double sq_err = 0.0, sq_ref = 0.0;
    for (size_t i = 0; i < M * N; ++i) {
        CHECK(std::isfinite(yt[i]), "tiled_f16x produced NaN/Inf at %zu", i);
        double d = static_cast<double>(yt[i]) - Y1_ref[i];
        sq_err += d * d;
        sq_ref += Y1_ref[i] * Y1_ref[i];
    }
    const double rmse_tiled = std::sqrt(sq_err / std::max(sq_ref, 1e-18));

    // Check swiglu_f16x relRMSE vs FP64
    const uint16_t* ys = static_cast<const uint16_t*>([bY_swiglu contents]);
    double sw_err = 0.0, sw_ref = 0.0;
    for (size_t i = 0; i < M * N; ++i) {
        float vf = f16_to_f32(ys[i]);
        CHECK(std::isfinite(vf), "swiglu_f16x produced NaN/Inf at %zu", i);
        double d = static_cast<double>(vf) - Swi_ref[i];
        sw_err += d * d;
        sw_ref += Swi_ref[i] * Swi_ref[i];
    }
    const double rmse_swiglu = std::sqrt(sw_err / std::max(sw_ref, 1e-18));

    // Check tiled_lmhead_max_f16x tile argmax & value relRMSE vs FP64
    const ArgmaxOut* parts = static_cast<const ArgmaxOut*>([bParts contents]);
    double lm_err = 0.0, lm_ref = 0.0;
    uint32_t idx_matches = 0u;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t nt = 0; nt < n_tiles; ++nt) {
            uint32_t ref_i = nt * 64u;
            double ref_v = -1e300;
            for (uint32_t n = nt * 64u; n < std::min(N, (nt + 1u) * 64u); ++n) {
                if (Y1_ref[m * N + n] > ref_v) {
                    ref_v = Y1_ref[m * N + n];
                    ref_i = n;
                }
            }
            const ArgmaxOut got = parts[m * n_tiles + nt];
            CHECK(std::isfinite(got.val), "tiled_lmhead_max produced NaN/Inf at (%u,%u)", m, nt);
            double d = static_cast<double>(got.val) - ref_v;
            lm_err += d * d;
            lm_ref += ref_v * ref_v;
            if (got.idx == ref_i) ++idx_matches;
        }
    }
    const double rmse_lm = std::sqrt(lm_err / std::max(lm_ref, 1e-18));
    std::printf("    Q4 relRMSE vs FP64 (incl. sc=80 -> 1024*sc>65504): tiled=%.3e, swiglu=%.3e, lmhead_max=%.3e (idx %u/%u)\n",
                rmse_tiled, rmse_swiglu, rmse_lm, idx_matches, M * n_tiles);
    CHECK(rmse_tiled < 1e-3, "qmm_q4_g64_tiled_f16x relRMSE=%.3e >= 1e-3", rmse_tiled);
    CHECK(rmse_swiglu < 1e-3, "qmm_q4_g64_swiglu_f16x relRMSE=%.3e >= 1e-3", rmse_swiglu);
    CHECK(rmse_lm < 1e-3, "qmm_q4_g64_tiled_lmhead_max_f16x relRMSE=%.3e >= 1e-3", rmse_lm);
    CHECK(idx_matches == M * n_tiles, "lmhead_max argmax mismatch (%u/%u)", idx_matches, M * n_tiles);
    return true;
}

// ============================================================================
// 3. GPU Test of `qwen_quest_select_topk` (`c==0.0` Needle Survives 400 Ties + -INF)
// ============================================================================

bool test_quest_select_topk_needle(GpuCtx& g) {
    constexpr uint32_t Hq = 24u, Hkv = 4u;
    constexpr uint32_t total_pages = 512u;
    constexpr uint32_t sink_pages = 4u;
    constexpr uint32_t recent_start = 496u;
    constexpr uint32_t budget_pages = 64u; // 4 sink + 16 recent + 44 mid
    constexpr uint32_t max_active = 128u;
    constexpr uint32_t stride = 1024u;
    constexpr uint32_t needle_pg = 250u;

    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    bool is_mblock8 = false;
    [fcv setConstantValue:&is_mblock8 type:MTLDataTypeBool atIndex:10];
    id<MTLComputePipelineState> pso = make_pso(g.dev, g.lib_qwen38, "qwen_quest_select_topk_unified", fcv);
    CHECK(pso != nil, "failed to create qwen_quest_select_topk_unified PSO");

    std::vector<float> scores(Hkv * 7u * stride, -std::numeric_limits<float>::infinity());
    for (uint32_t hkv = 0; hkv < Hkv; ++hkv) {
        // Fill 400 middle pages [10..409] with tight tied scores (c = -0.001f below needle)
        for (uint32_t pg = 10u; pg < 410u; ++pg) {
            for (uint32_t hl = 0; hl < 6u; ++hl) {
                scores[(hkv * 7u + hl) * stride + pg] = 99.999f;
            }
        }
        // Mix wide dynamic range background (score = 0.0f -> c = -100.0f), -INF, and NaN on [410..495]
        for (uint32_t pg = 410u; pg < recent_start; ++pg) {
            for (uint32_t hl = 0; hl < 6u; ++hl) {
                scores[(hkv * 7u + hl) * stride + pg] =
                    (pg % 3u == 0u) ? 0.0f
                    : ((pg % 3u == 1u) ? -std::numeric_limits<float>::infinity()
                                       : std::numeric_limits<float>::quiet_NaN());
            }
        }
        // Unique needle at pg = 250 across all 6 GQA heads -> ONLY pg=250 has c==0.0f; 400 ties have c==-0.001f!
        for (uint32_t hl = 0; hl < 6u; ++hl) {
            scores[(hkv * 7u + hl) * stride + needle_pg] = 100.0f;
        }
    }

    id<MTLBuffer> bScores = [g.dev newBufferWithBytes:scores.data()
                                               length:scores.size() * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> bPages  = [g.dev newBufferWithLength:Hkv * max_active * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCounts = [g.dev newBufferWithLength:Hkv * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
    std::memset([bPages contents], 0, Hkv * max_active * sizeof(uint32_t));
    std::memset([bCounts contents], 0, Hkv * sizeof(uint32_t));

    QuestParams qp{total_pages * 32u, Hq, Hkv, 1u, 0u, recent_start, total_pages,
                   sink_pages, recent_start, budget_pages, max_active, stride};

    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bScores offset:0 atIndex:0];
    [enc setBuffer:bPages  offset:0 atIndex:1];
    [enc setBuffer:bCounts offset:0 atIndex:2];
    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(Hkv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(!cb.error, "quest CB error: %s", [[cb.error localizedDescription] UTF8String]);

    const uint32_t* counts = static_cast<const uint32_t*>([bCounts contents]);
    const uint32_t* pages = static_cast<const uint32_t*>([bPages contents]);
    for (uint32_t hkv = 0; hkv < Hkv; ++hkv) {
        CHECK(counts[hkv] == budget_pages, "hkv=%u active_count=%u != %u", hkv, counts[hkv], budget_pages);
        bool found_needle = false;
        const uint32_t* row = pages + hkv * max_active;
        for (uint32_t i = 0; i < counts[hkv]; ++i) {
            if (i > 0u) CHECK(row[i] > row[i - 1u], "hkv=%u active_pages not strictly ascending at %u", hkv, i);
            if (row[i] == needle_pg) found_needle = true;
        }
        CHECK(found_needle, "hkv=%u c==0.0 needle page %u EVICTED by 400 ties!", hkv, needle_pg);
    }
    std::printf("    qwen_quest_select_topk: needle pg=%u survived 400 ties + -INF/NaN on all %u/%u heads\n",
                needle_pg, Hkv, Hkv);
    return true;
}

// ============================================================================
// 4. GPU Test of `qwen_gqa_prefill_flash_hier_f16_f16` Extreme Q·K (0 NaN/Inf)
// ============================================================================

bool test_prefill_flash_hier_extreme_qk(GpuCtx& g) {
    constexpr uint32_t M = 64u, Hq = 8u, Hkv = 4u, D = 256u;
    constexpr uint32_t gqa = Hq / Hkv; // 2
    constexpr uint32_t pos = 512u;     // forces 2 CHUNK_K=512 chunks -> exercises inter-chunk rescale!
    constexpr uint32_t kv_len = pos + M; // 576
    const uint32_t M_pad = ceil_div(M, 64u) * 64u;

    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    uint32_t kv_bits = 16u;
    bool kv_paged = false;
    [fcv setConstantValue:&kv_bits  type:MTLDataTypeUInt atIndex:0];
    [fcv setConstantValue:&kv_paged type:MTLDataTypeBool atIndex:2];
    id<MTLComputePipelineState> pso = make_pso(g.dev, g.lib_qwen38, "qwen_gqa_prefill_flash_hier_unified", fcv);
    CHECK(pso != nil, "failed to create qwen_gqa_prefill_flash_hier_unified PSO");

    // Pre-scaled Q [Hq, M_pad, 256] FP16: extreme magnitude -> Q·K reaches +/- 25,600 (would overflow FP16 QK^T
    // or produce exp2(-inf)=0 / 0*inf NaN on chunk rescale without FP32 QK^T & zero-guards!)
    std::vector<uint16_t> Q_h(Hq * M_pad * D, f32_to_f16(10.0f));
    std::vector<uint16_t> K_h(kv_len * Hkv * D, 0);
    std::vector<uint16_t> V_h(kv_len * Hkv * D, 0);
    std::vector<float>    G_f(M * Hq * D, 0.0f); // sigmoid(0) = 0.5

    // Chunk 0 (0..511): extreme negative Q·K = -25,600, large V = 4.0
    // Chunk 1 (512..575): extreme positive Q·K = +25,600 on even keys, -25,600 on odd keys; V = 1.5
    for (uint32_t t = 0; t < kv_len; ++t) {
        const float kval = (t < 512u) ? -10.0f : ((t % 2u == 0u) ? 10.0f : -10.0f);
        const float vval = (t < 512u) ? 4.0f : ((t % 2u == 0u) ? 1.5f : -3.0f);
        const uint16_t kh = f32_to_f16(kval);
        const uint16_t vh = f32_to_f16(vval);
        for (uint32_t hkv = 0; hkv < Hkv; ++hkv) {
            const size_t base = (static_cast<size_t>(t) * Hkv + hkv) * D;
            for (uint32_t d = 0; d < D; ++d) {
                K_h[base + d] = kh;
                V_h[base + d] = vh;
            }
        }
    }

    id<MTLBuffer> bQ = [g.dev newBufferWithBytes:Q_h.data() length:Q_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bG = [g.dev newBufferWithBytes:G_f.data() length:G_f.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK = [g.dev newBufferWithBytes:K_h.data() length:K_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV = [g.dev newBufferWithBytes:V_h.data() length:V_h.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bO = [g.dev newBufferWithLength:M * Hq * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bOf32 = [g.dev newBufferWithLength:M * Hq * D * 4 options:MTLResourceStorageModeShared];
    std::memset([bO contents], 0, M * Hq * D * 2);
    std::memset([bOf32 contents], 0, M * Hq * D * 4);

    FullAttnParams fp{};
    fp.M = M; fp.Hq = Hq; fp.Hkv = Hkv; fp.D = D; fp.rotary_dim = 64u;
    fp.pos = pos; fp.kv_len = kv_len;
    fp.rope_theta = 1e6f; fp.eps = 1e-6f; fp.scale = 1.0f / std::sqrt(static_cast<float>(D));
    fp.num_splits = 1u;

    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bQ offset:0 atIndex:0];
    [enc setBuffer:bG offset:0 atIndex:1];
    [enc setBuffer:bO offset:0 atIndex:2];
    [enc setBuffer:bOf32 offset:0 atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc setBuffer:bK offset:0 atIndex:5];
    [enc setBuffer:bV offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(gqa, Hkv * (M_pad / 64u), 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(!cb.error, "prefill_flash_hier CB error: %s", [[cb.error localizedDescription] UTF8String]);

    // Every token t in [0..63] sees kv_pos <= 512+t, which always includes even pos 512 (Q·K=+25600, V=1.5),
    // so exact gated softmax output = 1.5 * sigmoid(0) = 0.75 for every element!
    const uint16_t* out_h = static_cast<const uint16_t*>([bO contents]);
    uint32_t non_finite = 0u;
    double max_abs_err = 0.0;
    for (size_t i = 0; i < M * Hq * D; ++i) {
        float v = f16_to_f32(out_h[i]);
        if (!std::isfinite(v)) {
            ++non_finite;
        } else {
            max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(v) - 0.75));
        }
    }
    std::printf("    prefill_flash_hier (Q·K=+/-25600, 2 chunks): non_finite=%u/%u, max_err=%.4f (expected 0.75)\n",
                non_finite, M * Hq * D, max_abs_err);
    CHECK(non_finite == 0u, "prefill_flash_hier emitted %u NaN/Inf values!", non_finite);
    CHECK(max_abs_err < 0.02, "prefill_flash_hier accuracy error %.4f >= 0.02", max_abs_err);
    return true;
}

// ============================================================================
// 5. GPU Test of BF16 Stochastic Rounding Decay over 1,200 Steps at g = 0.9995
// ============================================================================

bool test_bf16_stochastic_rounding_decay(GpuCtx& g) {
    constexpr uint32_t Hk = 1u, Hv = 4u, Dk = 128u, Dv = 128u;
    constexpr uint32_t C_raw = 2u * Hk * Dk + Hv * Dv; // 768
    constexpr uint32_t N_STEPS = 1200u;
    constexpr float G_DECAY = 0.9995f;
    const double exact_decay = std::pow(static_cast<double>(G_DECAY), static_cast<double>(N_STEPS));

    MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
    bool is_f16 = false;
    [fcv setConstantValue:&is_f16 type:MTLDataTypeBool atIndex:5];
    id<MTLComputePipelineState> pso = make_pso(g.dev, g.lib_qwen38, "qwen_gdn_recurrence_unified", fcv);
    CHECK(pso != nil, "failed to create qwen_gdn_recurrence_unified PSO");

    const size_t st_elems = static_cast<size_t>(Hv) * Dv * Dk; // 65,536 BF16 elements
    std::vector<uint16_t> init_st(st_elems, f32_to_bf16(1.0f));

    // Pre-generate step-varying k_in & qkv_conv (with beta = 0.0 so update is purely s *= g,
    // while qwen_sr_step_seed hashes fresh kv & vv on every step just like real token decode!).
    std::mt19937_64 rng(99951200);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> k_steps(N_STEPS * Hk * Dk);
    std::vector<float> qkv_steps(N_STEPS * C_raw);
    for (float& v : k_steps) v = fdist(rng);
    for (float& v : qkv_steps) v = fdist(rng);

    std::vector<float> g_buf(Hv, G_DECAY);
    std::vector<float> beta_buf(Hv, 0.0f);

    id<MTLBuffer> bQ     = [g.dev newBufferWithLength:Hk * Dk * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK     = [g.dev newBufferWithBytes:k_steps.data() length:k_steps.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bQkv   = [g.dev newBufferWithBytes:qkv_steps.data() length:qkv_steps.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bG     = [g.dev newBufferWithBytes:g_buf.data() length:g_buf.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBeta  = [g.dev newBufferWithBytes:beta_buf.data() length:beta_buf.size() * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bStA   = [g.dev newBufferWithBytes:init_st.data() length:st_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bStB   = [g.dev newBufferWithLength:st_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY     = [g.dev newBufferWithLength:Hv * Dv * sizeof(float) options:MTLResourceStorageModeShared];

    // State-only flag (bit 31 of C) skips y_out writes; M = 1 commits BF16 SR every single step!
    GdnRecParams rp{1u, Hk, Hv, Dk, Dv, C_raw | 0x80000000u};

    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bQ    offset:0 atIndex:0];
    [enc setBuffer:bG    offset:0 atIndex:3];
    [enc setBuffer:bBeta offset:0 atIndex:4];
    [enc setBuffer:bY    offset:0 atIndex:6];
    [enc setBytes:&rp length:sizeof(rp) atIndex:7];

    const size_t k_stride = static_cast<size_t>(Hk) * Dk * sizeof(float);
    const size_t c_stride = static_cast<size_t>(C_raw) * sizeof(float);
    for (uint32_t s = 0; s < N_STEPS; ++s) {
        id<MTLBuffer> st_in  = (s & 1u) ? bStB : bStA;
        id<MTLBuffer> st_out = (s & 1u) ? bStA : bStB;
        [enc setBuffer:bK    offset:s * k_stride atIndex:1];
        [enc setBuffer:bQkv  offset:s * c_stride atIndex:2];
        [enc setBuffer:st_in  offset:0 atIndex:5];
        [enc setBuffer:st_out offset:0 atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32, Dv / 4u, Hv)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(!cb.error, "GDN SR decay CB error: %s", [[cb.error localizedDescription] UTF8String]);

    id<MTLBuffer> final_buf = (N_STEPS & 1u) ? bStB : bStA;
    const uint16_t* st = static_cast<const uint16_t*>([final_buf contents]);
    double sum = 0.0;
    uint32_t non_finite = 0u;
    for (size_t i = 0; i < st_elems; ++i) {
        float vf = bf16_to_f32(st[i]);
        if (!std::isfinite(vf)) ++non_finite;
        else sum += static_cast<double>(vf);
    }
    const double mean = sum / static_cast<double>(st_elems);
    const double rel_err = std::fabs(mean - exact_decay) / exact_decay;
    std::printf("    BF16 SR decay (%u steps @ g=%.4f): mean=%.5f, exact=%.5f, rel_err=%.3f%% (RNE would freeze at 1.0000)\n",
                N_STEPS, G_DECAY, mean, exact_decay, rel_err * 100.0);
    CHECK(non_finite == 0u, "BF16 SR produced %u non-finite elements", non_finite);
    CHECK(mean < 0.70, "BF16 state froze near 1.0! mean=%.5f", mean);
    CHECK(rel_err < 0.05, "BF16 SR decay rel_err=%.4f >= 5%% (mean=%.5f vs exact=%.5f)", rel_err, mean, exact_decay);
    return true;
}

// ============================================================================
// 6. GPU Test of `bitscreen_select_cands` (R==1 + bin-63 argmax) & `dflash_capture_hidden`
// ============================================================================

bool test_bitscreen_and_dflash_capture(GpuCtx& g) {
    // 6a-i: R == 1 end-to-end (bitscreen_score_b1 -> bitscreen_select_cands)
    {
        uint32_t fc_d = 128u; // bs_kw = 4
        uint32_t fc_nb = 1u;
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&fc_nb type:MTLDataTypeUInt atIndex:6];
        [fcv setConstantValue:&fc_d  type:MTLDataTypeUInt atIndex:10];
        id<MTLComputePipelineState> pso_score = make_pso(g.dev, g.lib_common, "bitscreen_score_unified", fcv);
        id<MTLComputePipelineState> pso_sel   = make_pso(g.dev, g.lib_common, "bitscreen_select_cands");
        CHECK(pso_score && pso_sel, "failed to create bitscreen PSOs");

        constexpr uint32_t V = 2048u, B = 1u, R = 1u, n_extra = 8u, bs_kw = 4u;
        constexpr uint32_t target_row = 1337u;

        std::vector<uint32_t> W_bits(V * bs_kw, 0x00000000u);
        std::vector<float>    W_meta(V * 2u, 0.0f);
        for (uint32_t s = 0; s < V; ++s) {
            W_meta[s * 2u + 0u] = 1.0f; // scale
            W_meta[s * 2u + 1u] = 0.0f; // bias
            if (s == target_row) {
                for (uint32_t k = 0; k < bs_kw; ++k) W_bits[s * bs_kw + k] = 0xFFFFFFFFu;
                W_meta[s * 2u + 0u] = 2.0f;
            }
        }
        std::vector<uint32_t> X_bp(3u * bs_kw, 0xFFFFFFFFu);
        float X_pc = static_cast<float>(128u * 7u);
        std::vector<uint32_t> extra_ids(n_extra);
        for (uint32_t i = 0; i < n_extra; ++i) extra_ids[i] = 50000u + i;

        id<MTLBuffer> bWb  = [g.dev newBufferWithBytes:W_bits.data() length:W_bits.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWm  = [g.dev newBufferWithBytes:W_meta.data() length:W_meta.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXbp = [g.dev newBufferWithBytes:X_bp.data() length:X_bp.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bXpc = [g.dev newBufferWithBytes:&X_pc length:sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTop2 = [g.dev newBufferWithLength:4096u * sizeof(ArgmaxOut) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEx  = [g.dev newBufferWithBytes:extra_ids.data() length:extra_ids.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCd  = [g.dev newBufferWithLength:256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCnt = [g.dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];

        BitScreenParams bsp{V, B, n_extra, R};
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:pso_score];
        [enc setBuffer:bWb offset:0 atIndex:0];
        [enc setBuffer:bWm offset:0 atIndex:1];
        [enc setBuffer:bXbp offset:0 atIndex:2];
        [enc setBuffer:bXpc offset:0 atIndex:3];
        [enc setBuffer:bTop2 offset:0 atIndex:4];
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [enc setComputePipelineState:pso_sel];
        [enc setBuffer:bTop2 offset:0 atIndex:0];
        [enc setBuffer:bEx offset:0 atIndex:1];
        [enc setBuffer:bCd offset:0 atIndex:2];
        [enc setBuffer:bCnt offset:0 atIndex:3];
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(!cb.error, "bitscreen R==1 CB error: %s", [[cb.error localizedDescription] UTF8String]);

        const uint32_t cnt = *static_cast<const uint32_t*>([bCnt contents]);
        const uint32_t* cds = static_cast<const uint32_t*>([bCd contents]);
        CHECK(cnt >= 16u && cnt <= 256u, "bitscreen R==1 invalid cand_cnt=%u", cnt);
        CHECK(cds[0] == target_row, "bitscreen R==1 argmax %u != expected %u", cds[0], target_row);
        std::printf("    bitscreen_select_cands (R==1, 2048 -INF slots): cand_cnt=%u, cands[0]=%u (exact #1)\n",
                    cnt, cds[0]);
    }

    // 6a-ii: Bin-63 saturation overflow + -INF/NaN -> exact #1 argmax + top bin-63 refinement survival
    {
        id<MTLComputePipelineState> pso_sel = make_pso(g.dev, g.lib_common, "bitscreen_select_cands");
        CHECK(pso_sel != nil, "failed to create bitscreen_select_cands PSO");

        constexpr uint32_t n_extra = 16u;
        constexpr uint32_t winner_id = 12345u;
        std::vector<ArgmaxOut> top2(4096u);
        for (uint32_t i = 0; i < 4096u; ++i) {
            if (i == 3777u) {
                top2[i] = ArgmaxOut{winner_id, 100.0f};
            } else if (i < 400u) {
                // 400 candidates packed tightly into bin 63 ([99.90..99.99], > max_bs=240!)
                top2[i] = ArgmaxOut{1000u + i, 99.90f + 0.09f * (static_cast<float>(i) / 399.0f)};
            } else if (i < 1400u) {
                top2[i] = ArgmaxOut{2000u + i,
                    (i & 1u) ? -std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::quiet_NaN()};
            } else {
                top2[i] = ArgmaxOut{5000u + i, 0.0f};
            }
        }
        std::vector<uint32_t> extra_ids(n_extra);
        for (uint32_t i = 0; i < n_extra; ++i) extra_ids[i] = 90000u + i;

        id<MTLBuffer> bTop2 = [g.dev newBufferWithBytes:top2.data() length:top2.size() * sizeof(ArgmaxOut) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bEx   = [g.dev newBufferWithBytes:extra_ids.data() length:extra_ids.size() * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCd   = [g.dev newBufferWithLength:256u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCnt  = [g.dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        BitScreenParams bsp{65536u, 1u, n_extra, 32u};

        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_sel];
        [enc setBuffer:bTop2 offset:0 atIndex:0];
        [enc setBuffer:bEx   offset:0 atIndex:1];
        [enc setBuffer:bCd   offset:0 atIndex:2];
        [enc setBuffer:bCnt  offset:0 atIndex:3];
        [enc setBytes:&bsp length:sizeof(bsp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(!cb.error, "bitscreen bin-63 CB error: %s", [[cb.error localizedDescription] UTF8String]);

        const uint32_t cnt = *static_cast<const uint32_t*>([bCnt contents]);
        const uint32_t* cds = static_cast<const uint32_t*>([bCd contents]);
        CHECK(cnt >= 160u && cnt <= 256u, "bin-63 invalid cand_cnt=%u", cnt);
        CHECK(cds[0] == winner_id, "bin-63 dropped #1 argmax! cds[0]=%u != %u", cds[0], winner_id);
        std::unordered_set<uint32_t> cset(cds, cds + cnt);
        // Top-10 bin-63 runners-up (ids 1390..1399) must survive 2nd-pass refinement!
        for (uint32_t id = 1390u; id < 1400u; ++id) {
            CHECK(cset.count(id) > 0u, "bin-63 refinement dropped high runner-up id=%u", id);
        }
        // All extra_ids must be appended
        for (uint32_t ex : extra_ids) {
            CHECK(cset.count(ex) > 0u, "extra_id %u missing", ex);
        }
        std::printf("    bitscreen_select_cands (bin-63 400-tie overflow): cand_cnt=%u, cands[0]=%u + top-10 & extras survived\n",
                    cnt, cds[0]);
    }

    // 6b: `dflash_capture_hidden` FP16 spike clamping (>65504 -> finite +/-65504, NaN -> 0.0, 0 NaN)
    {
        id<MTLComputePipelineState> pso_cap = make_pso(g.dev, g.lib_dflash, "dflash_capture_hidden");
        CHECK(pso_cap != nil, "failed to create dflash_capture_hidden PSO");

        // Test BOTH vectorized float4 path (D=256) and scalar fallback path (D=258)
        for (uint32_t D : {256u, 258u}) {
            constexpr uint32_t M = 4u, num_targets = 5u, slot_idx = 2u;
            std::vector<float> src(M * D, 1.5f);
            for (uint32_t r = 0; r < M; ++r) {
                src[r * D + 0u] =  120000.0f;                              // > +65504 -> +65504
                src[r * D + 1u] = -250000.0f;                              // < -65504 -> -65504
                src[r * D + 2u] =  std::numeric_limits<float>::infinity(); // +INF     -> +65504
                src[r * D + 3u] = -std::numeric_limits<float>::infinity(); // -INF     -> -65504
                src[r * D + 4u] =  std::numeric_limits<float>::quiet_NaN();// NaN      -> 0.0
                src[r * D + 5u] = -3.25f;                                  // exact    -> -3.25
                src[r * D + D - 1u] = 99999.0f;                            // tail spike -> +65504
            }

            id<MTLBuffer> bSrc = [g.dev newBufferWithBytes:src.data() length:src.size() * sizeof(float) options:MTLResourceStorageModeShared];
            const size_t dst_elems = static_cast<size_t>(M) * num_targets * D;
            id<MTLBuffer> bDst = [g.dev newBufferWithLength:dst_elems * sizeof(uint16_t) options:MTLResourceStorageModeShared];
            std::memset([bDst contents], 0, dst_elems * sizeof(uint16_t));

            DFlashCaptureParams cp{M, D, num_targets, slot_idx, 0u, 0u};
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_cap];
            [enc setBuffer:bSrc offset:0 atIndex:0];
            [enc setBuffer:bDst offset:0 atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(ceil_div(D, 4u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(!cb.error, "dflash_capture_hidden CB error: %s", [[cb.error localizedDescription] UTF8String]);

            const uint16_t* dst = static_cast<const uint16_t*>([bDst contents]);
            for (uint32_t r = 0; r < M; ++r) {
                const size_t base = static_cast<size_t>(r) * num_targets * D + static_cast<size_t>(slot_idx) * D;
                for (uint32_t c = 0; c < D; ++c) {
                    float vf = f16_to_f32(dst[base + c]);
                    CHECK(std::isfinite(vf), "dflash_capture_hidden D=%u emitted NaN/Inf at (%u,%u)", D, r, c);
                }
                CHECK(f16_to_f32(dst[base + 0u]) ==  65504.0f, "D=%u +spike=%f != 65504", D, f16_to_f32(dst[base + 0u]));
                CHECK(f16_to_f32(dst[base + 1u]) == -65504.0f, "D=%u -spike=%f != -65504", D, f16_to_f32(dst[base + 1u]));
                CHECK(f16_to_f32(dst[base + 2u]) ==  65504.0f, "D=%u +INF=%f != 65504", D, f16_to_f32(dst[base + 2u]));
                CHECK(f16_to_f32(dst[base + 3u]) == -65504.0f, "D=%u -INF=%f != -65504", D, f16_to_f32(dst[base + 3u]));
                CHECK(f16_to_f32(dst[base + 4u]) ==      0.0f, "D=%u NaN=%f != 0", D, f16_to_f32(dst[base + 4u]));
                CHECK(f16_to_f32(dst[base + 5u]) ==     -3.25f, "D=%u normal=%f != -3.25", D, f16_to_f32(dst[base + 5u]));
                CHECK(f16_to_f32(dst[base + D - 1u]) == 65504.0f, "D=%u tail spike=%f != 65504", D, f16_to_f32(dst[base + D - 1u]));
            }
        }
        std::printf("    dflash_capture_hidden (D=256 vec4 & D=258 scalar): +/-spikes & +/-INF -> +/-65504, NaN -> 0.0, 0 NaN/Inf\n");
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::printf("=== Wave 0 GPU Metal Kernel Regression Suite ===\n");
        GpuCtx g{};
        g.shader_dir = (argc >= 2) ? std::string(argv[1]) : std::string("shaders");
        g.dev = MTLCreateSystemDefaultDevice();
        if (!g.dev) {
            std::fprintf(stderr, "[FATAL] No Metal GPU device available\n");
            return 2;
        }
        g.queue = [g.dev newCommandQueue];
        std::printf("Device: %s\n", [[g.dev name] UTF8String]);

        auto run = [&](const char* name, bool (*fn)(GpuCtx&)) {
            std::printf("[RUN ] %s\n", name);
            auto t0 = std::chrono::steady_clock::now();
            bool ok = fn(g);
            double ms = elapsed_ms(t0);
            if (ok) {
                ++g_passed;
                std::printf("[PASS] %s (%.2f ms)\n", name, ms);
            } else {
                ++g_failed;
                std::printf("[FAIL] %s (%.2f ms)\n", name, ms);
            }
        };

        run("1. Runtime compile ALL 5 .metal shaders (MTLMathModeRelaxed)", test_compile_all_shaders);
        if (g.lib_common && g.lib_qwen38 && g.lib_dflash) {
            run("2. Q4 -1024.0h*sc_h bias fix vs FP64 (tiled + swiglu + lmhead_max)", test_q4_bias_fix_fp64);
            run("3. qwen_quest_select_topk c==0.0 needle vs 400 ties + -INF/NaN", test_quest_select_topk_needle);
            run("4. qwen_gqa_prefill_flash_hier extreme Q·K (0 NaN/Inf)", test_prefill_flash_hier_extreme_qk);
            run("5. BF16 stochastic rounding decay (1,200 steps @ g=0.9995)", test_bf16_stochastic_rounding_decay);
            run("6. bitscreen_select_cands (R==1 & bin-63) + dflash_capture_hidden clamp", test_bitscreen_and_dflash_capture);
        } else {
            std::fprintf(stderr, "[FATAL] Skipping kernel dispatch tests due to shader compile failure\n");
            ++g_failed;
        }

        std::printf("=== GPU Summary: %d PASSED, %d FAILED ===\n", g_passed, g_failed);
        return (g_failed == 0) ? 0 : 1;
    }
}
